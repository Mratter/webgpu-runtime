//! Resize and Upsample: nearest, linear and cubic interpolation with every coordinate
//! transformation, antialiasing, axes and aspect ratio policies.
//!
//! This follows the ONNX reference implementation. Each output coordinate maps to a
//! position in the input, the interpolation kernel gives weights for the neighbouring
//! input elements (the input is extended by repeating its edges), and the result is the
//! weighted sum in f64. The N-dimensional reference recursion is separable, so this
//! applies one 1-D pass per axis, innermost first as the reference does. An output
//! position that falls outside a crop region takes the extrapolation value on any axis.
use crate::{
    Error, Result,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Transform {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    CropAndResize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Rounding {
    PreferFloor,
    PreferCeil,
    Floor,
    Ceil,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum AspectRatio {
    Stretch,
    NotLarger,
    NotSmaller,
}

/// One separable interpolation: for each output position along `axis`, the source
/// indices and weights, or None to write the extrapolation value.
pub(crate) struct Pass {
    pub axis: usize,
    pub taps: Vec<Option<Vec<(usize, f64)>>>,
}

#[derive(Debug, Clone)]
pub struct Resize {
    mode: Mode,
    transform: Transform,
    rounding: Rounding,
    cubic: f64,
    antialias: bool,
    exclude_outside: bool,
    extrapolation: f64,
    policy: AspectRatio,
    axes: Option<Vec<i64>>,
    /// Upsample-7 takes its scales as an attribute.
    scales: Option<Vec<f32>>,
    /// Inputs are (X, scales) before opset 11 and (X, roi, scales, sizes) after.
    legacy_inputs: bool,
}

pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<Resize>> {
    let string = |name: &str, default: &str| -> Result<String> {
        Ok(attr(n, name, 3)?.map_or(default.to_owned(), |a| {
            String::from_utf8_lossy(&a.s).into_owned()
        }))
    };
    let flag = |name: &str| -> Result<bool> { Ok(attr(n, name, 2)?.is_some_and(|a| a.i != 0)) };
    let (legacy, default_transform, default_rounding) = match n.op.as_str() {
        // That case stays `Op::ResizeNearest`, which both backends run.
        "Resize" if version >= 11 && core_nearest(n) => return Ok(None),
        "Resize" if version >= 11 => {
            check_attributes(
                n,
                &[
                    "antialias",
                    "axes",
                    "coordinate_transformation_mode",
                    "cubic_coeff_a",
                    "exclude_outside",
                    "extrapolation_value",
                    "keep_aspect_ratio_policy",
                    "mode",
                    "nearest_mode",
                ],
            )?;
            (false, "half_pixel", "round_prefer_floor")
        }
        // Resize-10 and Upsample index the input as `floor(x / scale)`.
        "Resize" | "Upsample" => {
            check_attributes(n, &["mode", "scales"])?;
            (true, "asymmetric", "floor")
        }
        _ => return Ok(None),
    };
    let unknown = |what: &str, value: &str| Error::Invalid(format!("Resize {what} {value}"));
    let mode = match string("mode", "nearest")?.as_str() {
        "nearest" => Mode::Nearest,
        "linear" | "bilinear" => Mode::Linear,
        "cubic" => Mode::Cubic,
        m => return Err(unknown("mode", m)),
    };
    let transform = match string("coordinate_transformation_mode", default_transform)?.as_str() {
        "half_pixel" => Transform::HalfPixel,
        "half_pixel_symmetric" => Transform::HalfPixelSymmetric,
        "pytorch_half_pixel" => Transform::PytorchHalfPixel,
        "align_corners" => Transform::AlignCorners,
        "asymmetric" => Transform::Asymmetric,
        "tf_crop_and_resize" => Transform::CropAndResize,
        m => return Err(unknown("coordinate transformation", m)),
    };
    let rounding = match string("nearest_mode", default_rounding)?.as_str() {
        "round_prefer_floor" => Rounding::PreferFloor,
        "round_prefer_ceil" => Rounding::PreferCeil,
        "floor" => Rounding::Floor,
        "ceil" => Rounding::Ceil,
        m => return Err(unknown("nearest mode", m)),
    };
    let policy = match string("keep_aspect_ratio_policy", "stretch")?.as_str() {
        "stretch" => AspectRatio::Stretch,
        "not_larger" => AspectRatio::NotLarger,
        "not_smaller" => AspectRatio::NotSmaller,
        m => return Err(unknown("aspect ratio policy", m)),
    };
    let resize = Resize {
        mode,
        transform,
        rounding,
        cubic: f64::from(attr(n, "cubic_coeff_a", 1)?.map_or(-0.75, |a| a.f)),
        antialias: flag("antialias")?,
        exclude_outside: flag("exclude_outside")?,
        extrapolation: f64::from(attr(n, "extrapolation_value", 1)?.map_or(0., |a| a.f)),
        policy,
        axes: attr(n, "axes", 7)?.map(|a| a.ints.clone()),
        scales: attr(n, "scales", 6)?.map(|a| a.floats.clone()),
        legacy_inputs: legacy,
    };
    if resize.antialias && mode == Mode::Nearest {
        return Err(Error::Invalid(
            "antialias requires linear or cubic Resize".into(),
        ));
    }
    Ok(Some(resize))
}

/// The case that `Op::ResizeNearest` handles on both backends: nearest, asymmetric and
/// floor rounding with explicit sizes.
fn core_nearest(n: &Node) -> bool {
    let is = |name: &str, value: &[u8]| n.attrs.iter().any(|a| a.name == name && a.s == value);
    n.attrs.iter().all(|a| {
        [
            "mode",
            "coordinate_transformation_mode",
            "nearest_mode",
            "cubic_coeff_a",
        ]
        .contains(&a.name.as_str())
    }) && is("coordinate_transformation_mode", b"asymmetric")
        && is("nearest_mode", b"floor")
        && n.attrs
            .iter()
            .all(|a| a.name != "mode" || a.s == b"nearest")
        && n.inputs.len() == 4
        && !n.inputs[0].is_empty()
        && n.inputs[1].is_empty()
        && n.inputs[2].is_empty()
        && !n.inputs[3].is_empty()
}

/// Read a float vector input, treating an empty tensor as absent.
fn floats(t: Option<&Tensor>) -> Result<Option<Vec<f64>>> {
    let Some(t) = t else { return Ok(None) };
    if volume(&t.shape)? == 0 {
        return Ok(None);
    }
    match t.data.cast(11)? {
        Data::F64(v) => Ok(Some(v)),
        _ => unreachable!(),
    }
}

impl Resize {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        if self.legacy_inputs {
            ((1, 2), (1, 1))
        } else {
            ((1, 4), (1, 1))
        }
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "Resize")?;
        let passes = self.plan(&x.shape, args)?;
        let Data::F64(mut values) = x.data.cast(11)? else {
            unreachable!()
        };
        let mut shape = x.shape.clone();
        for p in &passes {
            values = self.pass(&values, &shape, p);
            shape[p.axis] = p.taps.len();
        }
        Ok(vec![Tensor {
            shape,
            data: Data::F64(values).cast(i64::from(x.data.dtype()))?,
        }])
    }

    /// The 1-D interpolations that resize an input of this shape, innermost axis first.
    /// `args` are the operator inputs; only the parameters after the data are read.
    pub(crate) fn plan(&self, input: &[usize], args: &[Option<&Tensor>]) -> Result<Vec<Pass>> {
        let rank = input.len();
        let (roi, scales, sizes) = if self.legacy_inputs {
            let scales = match &self.scales {
                Some(s) => Some(s.iter().map(|&v| f64::from(v)).collect()),
                None => floats(optional(args, 1))?,
            };
            (None, scales, None)
        } else {
            let sizes = optional(args, 3)
                .filter(|t| !t.shape.contains(&0))
                .map(crate::shape::int_vector)
                .transpose()?
                .map(<[i64]>::to_vec);
            (
                floats(optional(args, 1))?,
                floats(optional(args, 2))?,
                sizes,
            )
        };
        let axes = match &self.axes {
            Some(a) => a
                .iter()
                .map(|&d| crate::reduce::axis(d, rank))
                .collect::<Result<Vec<_>>>()?,
            None => (0..rank).collect(),
        };
        // Expand per-axis parameters to every axis of the input.
        let mut scale = vec![1f64; rank];
        let mut size = input.to_vec();
        match (scales, sizes) {
            (Some(s), None) => {
                if s.len() != axes.len() {
                    return Err(Error::Invalid("Resize scales length".into()));
                }
                for (&d, &v) in axes.iter().zip(&s) {
                    if v <= 0. {
                        return Err(Error::Invalid("Resize scale must be positive".into()));
                    }
                    scale[d] = v;
                    size[d] = (v * input[d] as f64) as usize;
                }
            }
            (None, Some(s)) => {
                if s.len() != axes.len() {
                    return Err(Error::Invalid("Resize sizes length".into()));
                }
                for (&d, &v) in axes.iter().zip(&s) {
                    size[d] = usize::try_from(v)
                        .map_err(|_| Error::Invalid("negative Resize size".into()))?;
                    scale[d] = size[d] as f64 / input[d] as f64;
                }
                if self.policy != AspectRatio::Stretch {
                    let chosen = axes.iter().map(|&d| scale[d]);
                    let s = if self.policy == AspectRatio::NotLarger {
                        chosen.fold(f64::INFINITY, f64::min)
                    } else {
                        chosen.fold(0., f64::max)
                    };
                    for &d in &axes {
                        scale[d] = s;
                        size[d] = (s * input[d] as f64 + 0.5) as usize;
                    }
                }
            }
            _ => {
                return Err(Error::Invalid(
                    "Resize needs exactly one of scales and sizes".into(),
                ));
            }
        }
        let mut region = vec![(0f64, 1f64); rank];
        if self.transform == Transform::CropAndResize {
            let roi = roi.ok_or_else(|| Error::Invalid("tf_crop_and_resize needs roi".into()))?;
            if roi.len() != 2 * axes.len() {
                return Err(Error::Invalid("Resize roi length".into()));
            }
            for (j, &d) in axes.iter().enumerate() {
                region[d] = (roi[j], roi[axes.len() + j]);
            }
        }
        let mut passes = Vec::new();
        for d in (0..rank).rev() {
            if input[d] == size[d] && scale[d] == 1. && region[d] == (0., 1.) {
                continue;
            }
            if input[d] == 0 {
                return Err(Error::Invalid("Resize of an empty axis".into()));
            }
            passes.push(Pass {
                axis: d,
                taps: (0..size[d])
                    .map(|j| self.taps(j, input[d], size[d], scale[d], region[d]))
                    .collect(),
            });
        }
        Ok(passes)
    }

    /// Apply one pass to values laid out with `shape`.
    fn pass(&self, values: &[f64], shape: &[usize], p: &Pass) -> Vec<f64> {
        let (d, input) = (p.axis, shape[p.axis]);
        let inner: usize = shape[d + 1..].iter().product();
        let outer: usize = shape[..d].iter().product();
        let mut out = Vec::with_capacity(outer * p.taps.len() * inner);
        for o in 0..outer {
            for tap in &p.taps {
                for k in 0..inner {
                    let at = |i: usize| values[(o * input + i) * inner + k];
                    out.push(match tap {
                        None => self.extrapolation,
                        Some(weights) => weights.iter().map(|&(i, w)| w * at(i)).sum(),
                    });
                }
            }
        }
        out
    }

    pub(crate) fn extrapolation(&self) -> f64 {
        self.extrapolation
    }
    /// The input position of output element `x`, as the coordinate transformation gives it.
    fn source(
        &self,
        x: usize,
        input: usize,
        length: usize,
        scale: f64,
        region: (f64, f64),
    ) -> Option<f64> {
        let (x, input_width, output_width) = (x as f64, input as f64, scale * input as f64);
        Some(match self.transform {
            Transform::AlignCorners if output_width == 1. => 0.,
            Transform::AlignCorners => x * (input_width - 1.) / (output_width - 1.),
            Transform::Asymmetric => x / scale,
            Transform::CropAndResize => {
                let (start, end) = region;
                let position = if output_width == 1. {
                    (end - start) * (input_width - 1.) / 2.
                } else {
                    x * (end - start) * (input_width - 1.) / (output_width - 1.)
                } + start * (input_width - 1.);
                if position < 0. || position > input_width - 1. {
                    return None;
                }
                position
            }
            Transform::PytorchHalfPixel if output_width == 1. => -0.5,
            Transform::PytorchHalfPixel | Transform::HalfPixel => (x + 0.5) / scale - 0.5,
            Transform::HalfPixelSymmetric => {
                let adjustment = length as f64 / output_width;
                let offset = input_width / 2. * (1. - adjustment);
                offset + (x + 0.5) / scale - 0.5
            }
        })
    }

    /// Source indices and weights for one output position, or None to extrapolate.
    fn taps(
        &self,
        x: usize,
        input: usize,
        length: usize,
        scale: f64,
        region: (f64, f64),
    ) -> Option<Vec<(usize, f64)>> {
        let position = self.source(x, input, length, scale, region)?;
        // The ratio lies in (0, 1]: an integer position counts as the right neighbour.
        let ratio = if position.fract() == 0. {
            1.
        } else {
            position - position.floor()
        };
        let mut weights = self.weights(ratio, scale);
        let n = weights.len();
        // The reference takes the n indices nearest the position, preferring lower ones on
        // ties, from a copy of the input whose edges repeat. With the ratio in (0, 1] those
        // start n/2 below the right neighbour, and out-of-range indices read the edge.
        let centre = position.floor() as i64 + if ratio == 1. { 0 } else { 1 };
        let first = centre - (n as i64) / 2;
        let indices: Vec<i64> = (first..first + n as i64).collect();
        if self.exclude_outside {
            for (w, &i) in weights.iter_mut().zip(&indices) {
                if i < 0 || i >= input as i64 {
                    *w = 0.;
                }
            }
            let total: f64 = weights.iter().sum();
            weights.iter_mut().for_each(|w| *w /= total);
        }
        let last = input as i64 - 1;
        Some(
            indices
                .iter()
                .zip(weights)
                .map(|(&i, w)| (i.clamp(0, last) as usize, w))
                .collect(),
        )
    }

    /// Interpolation weights for the neighbours of a position with this ratio.
    fn weights(&self, ratio: f64, scale: f64) -> Vec<f64> {
        let a = self.cubic;
        match (self.mode, self.antialias) {
            (Mode::Nearest, _) => {
                let right = match self.rounding {
                    _ if ratio == 1. => true,
                    Rounding::PreferFloor => ratio > 0.5,
                    Rounding::PreferCeil => ratio >= 0.5,
                    Rounding::Floor => false,
                    Rounding::Ceil => true,
                };
                if right { vec![0., 1.] } else { vec![1., 0.] }
            }
            (Mode::Linear, false) => vec![1. - ratio, ratio],
            (Mode::Linear, true) => {
                let scale = scale.min(1.);
                let start = (-1. / scale).floor() as i64 + 1;
                let footprint = 2 - 2 * start;
                let w: Vec<f64> = (start..start + footprint)
                    .map(|i| (1. - ((i as f64 - ratio) * scale).abs()).clamp(0., 1.))
                    .collect();
                let total: f64 = w.iter().sum();
                w.into_iter().map(|v| v / total).collect()
            }
            (Mode::Cubic, false) => {
                let (r, s) = (ratio, 1. - ratio);
                vec![
                    ((a * (r + 1.) - 5. * a) * (r + 1.) + 8. * a) * (r + 1.) - 4. * a,
                    ((a + 2.) * r - (a + 3.)) * r * r + 1.,
                    ((a + 2.) * s - (a + 3.)) * s * s + 1.,
                    ((a * (s + 1.) - 5. * a) * (s + 1.) + 8. * a) * (s + 1.) - 4. * a,
                ]
            }
            (Mode::Cubic, true) => {
                let scale = scale.min(1.);
                let kernel = |x: f64| {
                    let x = x.abs();
                    if x <= 1. {
                        (a + 2.) * x * x * x - (a + 3.) * x * x + 1.
                    } else if x < 2. {
                        a * x * x * x - 5. * a * x * x + 8. * a * x - 4. * a
                    } else {
                        0.
                    }
                };
                let start = (-2. / scale).floor() as i64 + 1;
                let w: Vec<f64> = (start..2 - start)
                    .map(|i| kernel(scale * (i as f64 - ratio)))
                    .collect();
                let total: f64 = w.iter().sum();
                w.into_iter().map(|v| v / total).collect()
            }
        }
    }
}

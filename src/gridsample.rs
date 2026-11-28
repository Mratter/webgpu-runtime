//! GridSample on the CPU, in any number of spatial dimensions, following the reference:
//! denormalize each grid coordinate, fold it back inside the border for the border and
//! reflection modes, then interpolate with reads that apply the padding mode per axis.
use crate::{
    Error, Result,
    extended::{check_attributes, required},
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
enum Padding {
    Zeros,
    Border,
    Reflection,
}

#[derive(Debug, Clone)]
pub struct GridSample {
    mode: Mode,
    padding: Padding,
    align_corners: bool,
}

pub(crate) fn lower(n: &Node) -> Result<Option<GridSample>> {
    if n.op != "GridSample" {
        return Ok(None);
    }
    check_attributes(n, &["align_corners", "mode", "padding_mode"])?;
    let mode = match attr(n, "mode", 3)?.map_or(&b"linear"[..], |a| &a.s) {
        b"nearest" => Mode::Nearest,
        b"linear" | b"bilinear" => Mode::Linear,
        b"cubic" | b"bicubic" => Mode::Cubic,
        _ => return Err(Error::Invalid("GridSample mode".into())),
    };
    let padding = match attr(n, "padding_mode", 3)?.map_or(&b"zeros"[..], |a| &a.s) {
        b"zeros" => Padding::Zeros,
        b"border" => Padding::Border,
        b"reflection" => Padding::Reflection,
        _ => return Err(Error::Invalid("GridSample padding_mode".into())),
    };
    Ok(Some(GridSample {
        mode,
        padding,
        align_corners: attr(n, "align_corners", 2)?.is_some_and(|a| a.i != 0),
    }))
}

/// Reflect a coordinate by the nearer border until it lies within [low, high].
fn reflect(x: f64, low: f64, high: f64) -> f64 {
    let range = high - low;
    if x < low {
        let dx = low - x;
        let n = (dx / range) as i64;
        let r = dx - n as f64 * range;
        if n % 2 == 0 { low + r } else { high - r }
    } else if x > high {
        let dx = x - high;
        let n = (dx / range) as i64;
        let r = dx - n as f64 * range;
        if n % 2 == 0 { high - r } else { low + r }
    } else {
        x
    }
}

fn cubic(x: f64) -> [f64; 4] {
    let a = -0.75;
    let x = x.abs();
    [
        ((a * (x + 1.) - 5. * a) * (x + 1.) + 8. * a) * (x + 1.) - 4. * a,
        ((a + 2.) * x - (a + 3.)) * x * x + 1.,
        ((a + 2.) * (1. - x) - (a + 3.)) * (1. - x) * (1. - x) + 1.,
        ((a * (2. - x) - 5. * a) * (2. - x) + 8. * a) * (2. - x) - 4. * a,
    ]
}

impl GridSample {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        ((2, 2), (1, 1))
    }

    /// The index an axis read uses, or None for a zero read.
    fn read_index(&self, i: i64, n: usize, border: (f64, f64)) -> Option<usize> {
        match self.padding {
            Padding::Zeros => usize::try_from(i).ok().filter(|&i| i < n),
            Padding::Border => Some(i.clamp(0, n as i64 - 1) as usize),
            Padding::Reflection => {
                Some(reflect(i as f64, border.0, border.1) as i64 as usize).filter(|&i| i < n)
            }
        }
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "GridSample")?;
        let grid = required(args, 1, "GridSample")?;
        let [batch, channels, dims @ ..] = &x.shape[..] else {
            return Err(Error::Invalid("GridSample input rank".into()));
        };
        let rank = dims.len();
        if grid.shape.len() != rank + 2 || grid.shape[0] != *batch || grid.shape[rank + 1] != rank {
            return Err(Error::Invalid("GridSample grid shape".into()));
        }
        let (Data::F64(xs), Data::F64(gs)) = (x.data.cast(11)?, grid.data.cast(11)?) else {
            unreachable!()
        };
        let points = volume(&grid.shape[1..rank + 1])?;
        let plane = volume(dims)?;
        let borders: Vec<(f64, f64)> = dims
            .iter()
            .map(|&d| {
                if self.align_corners {
                    (0., d as f64 - 1.)
                } else {
                    (-0.5, d as f64 - 0.5)
                }
            })
            .collect();
        let mut out = Vec::with_capacity(batch * channels * points);
        for n in 0..*batch {
            for c in 0..*channels {
                let data = &xs[(n * channels + c) * plane..][..plane];
                for p in 0..points {
                    // Grid points list x first; reverse them to match the axis order.
                    let at = |d: usize| gs[(n * points + p) * rank + (rank - 1 - d)];
                    let mut coords: Vec<f64> = (0..rank)
                        .map(|d| {
                            let (v, len) = (at(d) as f32, dims[d] as f32);
                            // The reference denormalizes in float32.
                            let x = if self.align_corners {
                                (v + 1.) / 2. * (len - 1.)
                            } else {
                                ((v + 1.) * len - 1.) / 2.
                            };
                            f64::from(x)
                        })
                        .collect();
                    if self.mode == Mode::Nearest {
                        coords.iter_mut().for_each(|v| *v = v.round_ties_even());
                    }
                    for (d, v) in coords.iter_mut().enumerate() {
                        let (low, high) = borders[d];
                        if *v < low || *v > high {
                            match self.padding {
                                Padding::Border => *v = v.clamp(0., dims[d] as f64 - 1.),
                                Padding::Reflection => *v = reflect(*v, low, high),
                                Padding::Zeros => (),
                            }
                        }
                    }
                    // Per axis: the candidate indices and their weights.
                    let per_axis: Vec<Vec<(i64, f64)>> = coords
                        .iter()
                        .map(|&v| match self.mode {
                            Mode::Nearest => vec![(v as i64, 1.)],
                            Mode::Linear => {
                                let base = v.floor();
                                let t = v - base;
                                vec![(base as i64, 1. - t), (base as i64 + 1, t)]
                            }
                            Mode::Cubic => {
                                let base = v.floor();
                                let w = cubic(v - base);
                                (0..4).map(|k| (base as i64 - 1 + k as i64, w[k])).collect()
                            }
                        })
                        .collect();
                    let combos: usize = per_axis.iter().map(Vec::len).product();
                    let mut sum = 0.;
                    for combo in 0..combos {
                        let (mut rest, mut weight, mut index, mut zero) =
                            (combo, 1., 0usize, false);
                        for d in (0..rank).rev() {
                            let (i, w) = per_axis[d][rest % per_axis[d].len()];
                            rest /= per_axis[d].len();
                            weight *= w;
                            match self.read_index(i, dims[d], borders[d]) {
                                Some(j) => index += j * volume(&dims[d + 1..]).unwrap(),
                                None => zero = true,
                            }
                        }
                        if !zero {
                            sum += weight * data[index];
                        }
                    }
                    out.push(sum);
                }
            }
        }
        let mut shape = vec![*batch, *channels];
        shape.extend_from_slice(&grid.shape[1..rank + 1]);
        Ok(vec![Tensor {
            shape,
            data: Data::F64(out).cast(i64::from(x.data.dtype()))?,
        }])
    }
}

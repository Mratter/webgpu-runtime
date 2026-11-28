//! Assorted tensor operators on the CPU: Dropout, Pad, CenterCropPad, TopK and Hardmax.
use crate::{
    Error, Result,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    reduce::axis,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PadMode {
    Constant,
    Reflect,
    Edge,
    Wrap,
}

#[derive(Debug, Clone)]
pub enum Misc {
    Dropout {
        ratio: f32,
        legacy: bool,
    },
    Pad {
        mode: PadMode,
        pads: Option<Vec<i64>>,
        value: f32,
    },
    CenterCropPad {
        axes: Option<Vec<i64>>,
    },
    TopK {
        axis: i64,
        largest: bool,
    },
    Hardmax {
        axis: i64,
        flatten: bool,
    },
}

pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<Misc>> {
    let int = |name: &str, default: i64| -> Result<i64> {
        Ok(attr(n, name, 2)?.map_or(default, |a| a.i))
    };
    Ok(Some(match n.op.as_str() {
        "Dropout" => {
            // The seed only matters for random masks, which this backend does not draw.
            check_attributes(n, &["seed", "ratio", "is_test"])?;
            Misc::Dropout {
                ratio: attr(n, "ratio", 1)?.map_or(0.5, |a| a.f),
                legacy: version < 12,
            }
        }
        "Pad" => {
            check_attributes(n, &["mode", "pads", "value"])?;
            let mode = match attr(n, "mode", 3)?.map_or(&b"constant"[..], |a| &a.s) {
                b"constant" => PadMode::Constant,
                b"reflect" => PadMode::Reflect,
                b"edge" => PadMode::Edge,
                b"wrap" => PadMode::Wrap,
                _ => return Err(Error::Invalid("Pad mode".into())),
            };
            Misc::Pad {
                mode,
                pads: attr(n, "pads", 7)?.map(|a| a.ints.clone()),
                value: attr(n, "value", 1)?.map_or(0., |a| a.f),
            }
        }
        "CenterCropPad" => {
            check_attributes(n, &["axes"])?;
            Misc::CenterCropPad {
                axes: attr(n, "axes", 7)?.map(|a| a.ints.clone()),
            }
        }
        "TopK" if version >= 10 => {
            check_attributes(n, &["axis", "largest", "sorted"])?;
            Misc::TopK {
                axis: int("axis", -1)?,
                largest: int("largest", 1)? != 0,
            }
        }
        "Hardmax" => {
            check_attributes(n, &["axis"])?;
            Misc::Hardmax {
                axis: int("axis", if version < 13 { 1 } else { -1 })?,
                flatten: version < 13,
            }
        }
        _ => return Ok(None),
    }))
}

fn integers(t: &Tensor) -> Result<Vec<i64>> {
    match t.data.cast(7)? {
        Data::I64(v) => Ok(v),
        _ => unreachable!(),
    }
}

/// The index along one axis that an output position reads under a padding mode, or None
/// for the constant fill.
fn source(mode: PadMode, i: i64, n: i64) -> Option<i64> {
    if (0..n).contains(&i) {
        return Some(i);
    }
    match mode {
        PadMode::Constant => None,
        PadMode::Edge => Some(i.clamp(0, n - 1)),
        PadMode::Wrap => Some(i.rem_euclid(n)),
        PadMode::Reflect if n == 1 => Some(0),
        PadMode::Reflect => {
            // Mirror without repeating the edge element: period 2(n - 1).
            let period = 2 * (n - 1);
            let r = i.rem_euclid(period);
            Some(if r < n { r } else { period - r })
        }
    }
}

/// Pad (or, with negative amounts, crop) every axis by (begin, end).
fn pad(x: &Tensor, amounts: &[(i64, i64)], mode: PadMode, fill: &Tensor) -> Result<Tensor> {
    let rank = x.shape.len();
    let mut shape = Vec::with_capacity(rank);
    for (d, &(b, e)) in amounts.iter().enumerate() {
        let n = x.shape[d] as i64 + b + e;
        shape.push(usize::try_from(n).map_err(|_| Error::Invalid("Pad removes too much".into()))?);
    }
    if mode != PadMode::Constant && x.shape.contains(&0) && volume(&shape)? > 0 {
        return Err(Error::Invalid(
            "cannot pad an empty axis from its contents".into(),
        ));
    }
    let strides: Vec<usize> = (0..rank)
        .map(|d| volume(&x.shape[d + 1..]).unwrap())
        .collect();
    let n = volume(&shape)?;
    let mut data = x.data.select(std::iter::empty());
    for flat in 0..n {
        let mut rest = flat;
        let mut at = Some(0usize);
        for d in (0..rank).rev() {
            let o = (rest % shape[d]) as i64;
            rest /= shape[d];
            let i = source(mode, o - amounts[d].0, x.shape[d] as i64);
            at = match (at, i) {
                (Some(a), Some(i)) => Some(a + i as usize * strides[d]),
                _ => None,
            };
        }
        match at {
            Some(a) => data.extend_slice(&x.data, a..a + 1)?,
            None => data.extend_slice(&fill.data, 0..1)?,
        }
    }
    Ok(Tensor { shape, data })
}

impl Misc {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        match self {
            Self::Dropout { .. } => ((1, 3), (1, 2)),
            Self::Pad { .. } => ((1, 4), (1, 1)),
            Self::CenterCropPad { .. } => ((2, 2), (1, 1)),
            Self::TopK { .. } => ((2, 2), (2, 2)),
            Self::Hardmax { .. } => ((1, 1), (1, 1)),
        }
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>], outputs: usize) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "operator")?;
        Ok(match self {
            Self::Dropout { ratio, legacy } => {
                let training = !*legacy
                    && optional(args, 2)
                        .is_some_and(|t| matches!(&t.data, Data::Bool(v) if v == &[true]));
                let ratio = match optional(args, 1) {
                    Some(r) if !*legacy => match r.data.cast(1)? {
                        Data::F32(v) if v.len() == 1 => v[0],
                        _ => return Err(Error::Invalid("Dropout ratio".into())),
                    },
                    _ => *ratio,
                };
                if training && ratio != 0. {
                    return Err(Error::Unsupported("Dropout with a random mask".into()));
                }
                let mut out = vec![x.clone()];
                if outputs > 1 {
                    out.push(Tensor {
                        shape: x.shape.clone(),
                        data: Data::Bool(vec![true; volume(&x.shape)?]),
                    });
                }
                out
            }
            Self::Pad { mode, pads, value } => {
                let rank = x.shape.len();
                let pads = match (pads, optional(args, 1)) {
                    (_, Some(p)) => integers(p)?,
                    (Some(p), None) => p.clone(),
                    (None, None) => return Err(Error::Invalid("Pad needs pads".into())),
                };
                let axes = match optional(args, 3) {
                    Some(a) => integers(a)?
                        .iter()
                        .map(|&d| axis(d, rank))
                        .collect::<Result<Vec<_>>>()?,
                    None => (0..rank).collect(),
                };
                if pads.len() != 2 * axes.len() {
                    return Err(Error::Invalid("Pad amounts length".into()));
                }
                let mut amounts = vec![(0, 0); rank];
                for (j, &d) in axes.iter().enumerate() {
                    amounts[d] = (pads[j], pads[axes.len() + j]);
                }
                let fill = match optional(args, 2) {
                    Some(v) if v.shape.iter().product::<usize>() == 1 => v.clone(),
                    Some(_) => return Err(Error::Invalid("Pad constant must be one value".into())),
                    None => Tensor {
                        shape: vec![],
                        data: Data::F32(vec![*value]).cast(i64::from(x.data.dtype()))?,
                    },
                };
                if fill.data.dtype() != x.data.dtype() {
                    return Err(Error::Invalid("Pad constant type".into()));
                }
                vec![pad(x, &amounts, *mode, &fill)?]
            }
            Self::CenterCropPad { axes } => {
                let rank = x.shape.len();
                let target = integers(required(args, 1, "CenterCropPad")?)?;
                let axes = match axes {
                    Some(a) => a
                        .iter()
                        .map(|&d| axis(d, rank))
                        .collect::<Result<Vec<_>>>()?,
                    None => (0..rank).collect(),
                };
                if target.len() != axes.len() {
                    return Err(Error::Invalid("CenterCropPad shape length".into()));
                }
                let mut amounts = vec![(0, 0); rank];
                for (&d, &t) in axes.iter().zip(&target) {
                    // Crop or pad by half the difference, the extra element at the end.
                    let diff = t - x.shape[d] as i64;
                    let begin = if diff < 0 { -((-diff) / 2) } else { diff / 2 };
                    amounts[d] = (begin, diff - begin);
                }
                let zero = Tensor {
                    shape: vec![],
                    data: Data::F32(vec![0.]).cast(i64::from(x.data.dtype()))?,
                };
                vec![pad(x, &amounts, PadMode::Constant, &zero)?]
            }
            Self::TopK { axis: a, largest } => {
                let k = integers(required(args, 1, "TopK")?)?;
                let [k] = k[..] else {
                    return Err(Error::Invalid("TopK needs one k".into()));
                };
                let d = axis(*a, x.shape.len())?;
                let len = x.shape[d];
                let k = usize::try_from(k)
                    .ok()
                    .filter(|&k| k <= len)
                    .ok_or_else(|| Error::Invalid("TopK k out of range".into()))?;
                let Data::F64(values) = x.data.cast(11)? else {
                    unreachable!()
                };
                let inner = volume(&x.shape[d + 1..])?;
                let outer = volume(&x.shape[..d])?;
                let mut shape = x.shape.clone();
                shape[d] = k;
                let mut picks = vec![0usize; outer * k * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |j: usize| values[(o * len + j) * inner + i];
                        let mut order: Vec<usize> = (0..len).collect();
                        // A stable sort keeps equal values in index order.
                        order.sort_by(|&p, &q| {
                            let c = at(p).total_cmp(&at(q));
                            if *largest { c.reverse() } else { c }
                        });
                        for (r, &j) in order[..k].iter().enumerate() {
                            picks[(o * k + r) * inner + i] = j;
                        }
                    }
                }
                let sources = picks
                    .iter()
                    .enumerate()
                    .map(|(p, &j)| (p / inner / k * len + j) * inner + p % inner);
                vec![
                    Tensor {
                        shape: shape.clone(),
                        data: x.data.select(sources),
                    },
                    Tensor {
                        shape,
                        data: Data::I64(picks.iter().map(|&j| j as i64).collect()),
                    },
                ]
            }
            Self::Hardmax { axis: a, flatten } => {
                let d = axis(*a, x.shape.len())?;
                let (outer, len, inner) = if *flatten {
                    (volume(&x.shape[..d])?, volume(&x.shape[d..])?, 1)
                } else {
                    (
                        volume(&x.shape[..d])?,
                        x.shape[d],
                        volume(&x.shape[d + 1..])?,
                    )
                };
                let Data::F64(values) = x.data.cast(11)? else {
                    unreachable!()
                };
                let mut out = vec![0.; values.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let at = |j: usize| (o * len + j) * inner + i;
                        // The first maximum wins.
                        let best = (0..len)
                            .fold(0, |b, j| if values[at(j)] > values[at(b)] { j } else { b });
                        if len > 0 {
                            out[at(best)] = 1.;
                        }
                    }
                }
                vec![Tensor {
                    shape: x.shape.clone(),
                    data: Data::F64(out).cast(i64::from(x.data.dtype()))?,
                }]
            }
        })
    }
}

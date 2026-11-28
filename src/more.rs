//! More CPU operators: elementwise functions (IsInf, Gelu, Celu, Mish, Shrink), index
//! operators (OneHot, EyeLike, GatherND, Compress, NonZero, ReverseSequence, the Scatter
//! family), layout operators (DepthToSpace, SpaceToDepth), window functions, Det and LpPool.
use crate::{
    Error, Result,
    extended::{check_attributes, required},
    ir::attr,
    onnx::Node,
    reduce::axis,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reduction {
    None,
    Add,
    Mul,
    Max,
    Min,
}

#[derive(Debug, Clone)]
pub enum More {
    IsInf {
        positive: bool,
        negative: bool,
    },
    Gelu {
        tanh: bool,
    },
    Celu(f64),
    Mish,
    Shrink {
        lambda: f64,
        bias: f64,
    },
    OneHot {
        axis: i64,
    },
    EyeLike {
        dtype: Option<i32>,
        k: i64,
    },
    GatherNd {
        batch: usize,
    },
    Compress {
        axis: Option<i64>,
    },
    NonZero,
    ReverseSequence {
        batch: i64,
        time: i64,
    },
    ScatterElements {
        axis: i64,
        reduction: Reduction,
    },
    ScatterNd {
        reduction: Reduction,
    },
    DepthToSpace {
        block: usize,
        column_first: bool,
    },
    SpaceToDepth {
        block: usize,
    },
    Window {
        kind: Window,
        periodic: bool,
        dtype: i32,
    },
    Det,
    LpPool {
        window: crate::conv::Conv,
        p: f64,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum Window {
    Hann,
    Hamming,
    Blackman,
}

pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<More>> {
    let int = |name: &str, default: i64| -> Result<i64> {
        Ok(attr(n, name, 2)?.map_or(default, |a| a.i))
    };
    let float = |name: &str, default: f32| -> Result<f64> {
        Ok(f64::from(attr(n, name, 1)?.map_or(default, |a| a.f)))
    };
    let reduction = || -> Result<Reduction> {
        Ok(
            match attr(n, "reduction", 3)?.map_or(&b"none"[..], |a| &a.s) {
                b"none" => Reduction::None,
                b"add" => Reduction::Add,
                b"mul" => Reduction::Mul,
                b"max" => Reduction::Max,
                b"min" => Reduction::Min,
                _ => return Err(Error::Invalid("unknown reduction".into())),
            },
        )
    };
    let block = || -> Result<usize> {
        usize::try_from(int("blocksize", 0)?)
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| Error::Invalid("blocksize must be positive".into()))
    };
    let known: &[&str] = match n.op.as_str() {
        "IsInf" => &["detect_positive", "detect_negative"],
        "Gelu" => &["approximate"],
        "Celu" => &["alpha"],
        "Shrink" => &["lambd", "bias"],
        "OneHot" | "Compress" => &["axis"],
        "EyeLike" => &["dtype", "k"],
        "GatherND" => &["batch_dims"],
        "ReverseSequence" => &["batch_axis", "time_axis"],
        "ScatterElements" | "Scatter" => &["axis", "reduction"],
        "ScatterND" => &["reduction"],
        "DepthToSpace" => &["blocksize", "mode"],
        "SpaceToDepth" => &["blocksize"],
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => &["periodic", "output_datatype"],
        "LpPool" => &[
            "auto_pad",
            "ceil_mode",
            "dilations",
            "kernel_shape",
            "p",
            "pads",
            "strides",
        ],
        "Mish" | "NonZero" | "Det" => &[],
        _ => return Ok(None),
    };
    check_attributes(n, known)?;
    Ok(Some(match n.op.as_str() {
        "IsInf" => More::IsInf {
            positive: int("detect_positive", 1)? != 0,
            negative: int("detect_negative", 1)? != 0,
        },
        "Gelu" => More::Gelu {
            tanh: match attr(n, "approximate", 3)?.map_or(&b"none"[..], |a| &a.s) {
                b"none" => false,
                b"tanh" => true,
                _ => return Err(Error::Invalid("Gelu approximate".into())),
            },
        },
        "Celu" => More::Celu(float("alpha", 1.)?),
        "Mish" => More::Mish,
        "Shrink" => More::Shrink {
            lambda: float("lambd", 0.5)?,
            bias: float("bias", 0.)?,
        },
        "OneHot" => More::OneHot {
            axis: int("axis", -1)?,
        },
        "EyeLike" => More::EyeLike {
            dtype: attr(n, "dtype", 2)?.map(|a| a.i as i32),
            k: int("k", 0)?,
        },
        "GatherND" => More::GatherNd {
            batch: usize::try_from(int("batch_dims", 0)?)
                .map_err(|_| Error::Invalid("batch_dims".into()))?,
        },
        "Compress" => More::Compress {
            axis: attr(n, "axis", 2)?.map(|a| a.i),
        },
        "NonZero" => More::NonZero,
        "ReverseSequence" => More::ReverseSequence {
            batch: int("batch_axis", 1)?,
            time: int("time_axis", 0)?,
        },
        "ScatterElements" | "Scatter" => More::ScatterElements {
            axis: int("axis", 0)?,
            reduction: reduction()?,
        },
        "ScatterND" => More::ScatterNd {
            reduction: reduction()?,
        },
        "DepthToSpace" => More::DepthToSpace {
            block: block()?,
            column_first: match attr(n, "mode", 3)?.map_or(&b"DCR"[..], |a| &a.s) {
                b"DCR" => false,
                b"CRD" => true,
                _ => return Err(Error::Invalid("DepthToSpace mode".into())),
            },
        },
        "SpaceToDepth" => More::SpaceToDepth { block: block()? },
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => More::Window {
            kind: match n.op.as_str() {
                "HannWindow" => Window::Hann,
                "HammingWindow" => Window::Hamming,
                _ => Window::Blackman,
            },
            periodic: int("periodic", 1)? != 0,
            dtype: int("output_datatype", 1)? as i32,
        },
        "Det" => More::Det,
        "LpPool" if version >= 11 => {
            if int("ceil_mode", 0)? != 0 {
                return Err(Error::Unsupported("LpPool ceil_mode".into()));
            }
            More::LpPool {
                window: crate::conv::Conv::load(n)?,
                p: int("p", 2)? as f64,
            }
        }
        _ => return Ok(None),
    }))
}

fn doubles(t: &Tensor) -> Result<Vec<f64>> {
    match t.data.cast(11)? {
        Data::F64(v) => Ok(v),
        _ => unreachable!(),
    }
}

fn integers(t: &Tensor) -> Result<Vec<i64>> {
    match t.data.cast(7)? {
        Data::I64(v) => Ok(v),
        _ => unreachable!(),
    }
}

fn float_like(x: &Tensor, values: Vec<f64>) -> Result<Tensor> {
    Ok(Tensor {
        shape: x.shape.clone(),
        data: Data::F64(values).cast(i64::from(x.data.dtype()))?,
    })
}

/// Resolve an index against a length, allowing negative indices.
fn index(i: i64, n: usize) -> Result<usize> {
    let j = if i < 0 { i + n as i64 } else { i };
    usize::try_from(j)
        .ok()
        .filter(|&j| j < n)
        .ok_or_else(|| Error::Invalid(format!("index {i} out of range for {n}")))
}

/// Row-major coordinates of a flat index.
fn coordinates(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut c = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        c[d] = flat % shape[d];
        flat /= shape[d];
    }
    c
}

fn flat(c: &[usize], shape: &[usize]) -> usize {
    c.iter().zip(shape).fold(0, |a, (&x, &n)| a * n + x)
}

fn combine(r: Reduction, old: f64, new: f64) -> f64 {
    match r {
        Reduction::None => new,
        Reduction::Add => old + new,
        Reduction::Mul => old * new,
        Reduction::Max => old.max(new),
        Reduction::Min => old.min(new),
    }
}

/// Write `updates` into a copy of `data` at the flat positions given, reducing duplicates.
fn scatter(data: &Tensor, positions: &[usize], updates: &Tensor, r: Reduction) -> Result<Tensor> {
    if matches!(data.data, Data::F32(_) | Data::F64(_) | Data::F16(_)) || r != Reduction::None {
        let mut values = doubles(data)?;
        let u = doubles(updates)?;
        for (&p, &v) in positions.iter().zip(&u) {
            values[p] = combine(r, values[p], v);
        }
        return float_like(data, values);
    }
    // Plain assignment of any other type moves elements without conversion.
    let mut source: Vec<Option<usize>> = vec![None; volume(&data.shape)?];
    for (j, &p) in positions.iter().enumerate() {
        source[p] = Some(j);
    }
    let mut out = data.data.select(std::iter::empty());
    for (i, s) in source.iter().enumerate() {
        match s {
            Some(j) => out.extend_slice(&updates.data, *j..j + 1)?,
            None => out.extend_slice(&data.data, i..i + 1)?,
        }
    }
    Ok(Tensor {
        shape: data.shape.clone(),
        data: out,
    })
}

impl More {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        match self {
            Self::OneHot { .. } | Self::ScatterElements { .. } | Self::ScatterNd { .. } => {
                ((3, 3), (1, 1))
            }
            Self::GatherNd { .. } | Self::Compress { .. } | Self::ReverseSequence { .. } => {
                ((2, 2), (1, 1))
            }
            _ => ((1, 1), (1, 1)),
        }
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "operator")?;
        let input = |i| required(args, i, "operator");
        let map = |f: &dyn Fn(f64) -> f64| -> Result<Tensor> {
            float_like(x, doubles(x)?.into_iter().map(f).collect())
        };
        Ok(vec![match self {
            Self::IsInf { positive, negative } => Tensor {
                shape: x.shape.clone(),
                data: Data::Bool(
                    doubles(x)?
                        .iter()
                        .map(|&v| {
                            (*positive && v == f64::INFINITY)
                                || (*negative && v == f64::NEG_INFINITY)
                        })
                        .collect(),
                ),
            },
            Self::Gelu { tanh: false } => map(&|v| 0.5 * v * (1. + erf(v / 2f64.sqrt())))?,
            Self::Gelu { tanh: true } => map(&|v| {
                0.5 * v
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
            })?,
            Self::Celu(a) => map(&|v| v.max(0.) + (a * ((v / a).exp() - 1.)).min(0.))?,
            Self::Mish => map(&|v| v * (1. + v.exp()).ln().tanh())?,
            Self::Shrink { lambda, bias } => map(&|v| {
                if v < -lambda {
                    v + bias
                } else if v > *lambda {
                    v - bias
                } else {
                    0.
                }
            })?,
            Self::OneHot { axis: a } => {
                let depth = doubles(input(1)?)?;
                let [depth] = depth[..] else {
                    return Err(Error::Invalid("OneHot depth must be one value".into()));
                };
                let depth = depth as i64;
                let values = input(2)?;
                if values.shape.iter().product::<usize>() != 2 {
                    return Err(Error::Invalid("OneHot values must hold two entries".into()));
                }
                let indices = doubles(x)?;
                let d =
                    usize::try_from(depth).map_err(|_| Error::Invalid("OneHot depth".into()))?;
                let rank = x.shape.len() + 1;
                let ax = axis(*a, rank)?;
                let mut shape = x.shape.clone();
                shape.insert(ax, d);
                let picks = (0..volume(&shape)?).map(|i| {
                    let mut c = coordinates(i, &shape);
                    let k = c.remove(ax) as i64;
                    let j = indices[flat(&c, &x.shape)] as i64;
                    let j = if j < 0 { j + depth } else { j };
                    usize::from(j == k)
                });
                {
                    let data = values.data.select(picks);
                    Tensor { shape, data }
                }
            }
            Self::EyeLike { dtype, k } => {
                let [rows, cols] = x.shape[..] else {
                    return Err(Error::Invalid("EyeLike needs a matrix".into()));
                };
                let ones = (0..rows * cols)
                    .map(|i| {
                        if (i % cols) as i64 - (i / cols) as i64 == *k {
                            1
                        } else {
                            0
                        }
                    })
                    .collect();
                Tensor {
                    shape: x.shape.clone(),
                    data: Data::I64(ones).cast(i64::from(dtype.unwrap_or(x.data.dtype())))?,
                }
            }
            Self::GatherNd { batch } => {
                let ids = integers(input(1)?)?;
                let ishape = &input(1)?.shape;
                let last = *ishape
                    .last()
                    .ok_or_else(|| Error::Invalid("GatherND indices".into()))?;
                let b = *batch;
                if b + last > x.shape.len() || ishape[..b] != x.shape[..b] {
                    return Err(Error::Invalid("GatherND shapes".into()));
                }
                let slice = volume(&x.shape[b + last..])?;
                let groups = volume(&ishape[..ishape.len() - 1])?;
                let per_batch = groups / volume(&ishape[..b])?.max(1);
                let batch_size = volume(&x.shape[b..])?;
                let mut sources = Vec::new();
                for g in 0..groups {
                    let mut at = 0;
                    for (j, &i) in ids[g * last..(g + 1) * last].iter().enumerate() {
                        at = at * x.shape[b + j] + index(i, x.shape[b + j])?;
                    }
                    let base = g / per_batch.max(1) * batch_size + at * slice;
                    sources.extend(base..base + slice);
                }
                let mut shape = ishape[..ishape.len() - 1].to_vec();
                shape.extend_from_slice(&x.shape[b + last..]);
                Tensor {
                    shape,
                    data: x.data.select(sources.into_iter()),
                }
            }
            Self::Compress { axis: a } => {
                let Data::Bool(keep) = &input(1)?.data else {
                    return Err(Error::Invalid("Compress condition must be boolean".into()));
                };
                match a {
                    None => {
                        let picks: Vec<usize> = (0..volume(&x.shape)?)
                            .filter(|&i| keep.get(i).copied().unwrap_or(false))
                            .collect();
                        Tensor {
                            shape: vec![picks.len()],
                            data: x.data.select(picks.into_iter()),
                        }
                    }
                    Some(a) => {
                        let d = axis(*a, x.shape.len())?;
                        let chosen: Vec<usize> = (0..x.shape[d])
                            .filter(|&i| keep.get(i).copied().unwrap_or(false))
                            .collect();
                        let inner = volume(&x.shape[d + 1..])?;
                        let outer = volume(&x.shape[..d])?;
                        let len = x.shape[d];
                        let picks = (0..outer).flat_map(|o| {
                            chosen
                                .iter()
                                .flat_map(move |&c| {
                                    (0..inner).map(move |k| (o * len + c) * inner + k)
                                })
                                .collect::<Vec<_>>()
                        });
                        let mut shape = x.shape.clone();
                        shape[d] = chosen.len();
                        {
                            let data = x.data.select(picks);
                            Tensor { shape, data }
                        }
                    }
                }
            }
            Self::NonZero => {
                let values = doubles(x)?;
                let hits: Vec<usize> = (0..values.len()).filter(|&i| values[i] != 0.).collect();
                let rank = x.shape.len();
                let mut out = vec![0i64; rank * hits.len()];
                for (j, &i) in hits.iter().enumerate() {
                    for (d, c) in coordinates(i, &x.shape).into_iter().enumerate() {
                        out[d * hits.len() + j] = c as i64;
                    }
                }
                Tensor {
                    shape: vec![rank, hits.len()],
                    data: Data::I64(out),
                }
            }
            Self::ReverseSequence { batch, time } => {
                let lengths = integers(input(1)?)?;
                let (bd, td) = (axis(*batch, x.shape.len())?, axis(*time, x.shape.len())?);
                let picks = (0..volume(&x.shape)?).map(|i| {
                    let mut c = coordinates(i, &x.shape);
                    let n = lengths[c[bd]].clamp(0, x.shape[td] as i64) as usize;
                    if c[td] < n {
                        c[td] = n - 1 - c[td];
                    }
                    flat(&c, &x.shape)
                });
                Tensor {
                    shape: x.shape.clone(),
                    data: x.data.select(picks),
                }
            }
            Self::ScatterElements { axis: a, reduction } => {
                let (ids, updates) = (input(1)?, input(2)?);
                if ids.shape != updates.shape || ids.shape.len() != x.shape.len() {
                    return Err(Error::Invalid("ScatterElements shapes".into()));
                }
                let d = axis(*a, x.shape.len())?;
                let values = integers(ids)?;
                let positions = (0..values.len())
                    .map(|i| {
                        let mut c = coordinates(i, &ids.shape);
                        c[d] = index(values[i], x.shape[d])?;
                        Ok(flat(&c, &x.shape))
                    })
                    .collect::<Result<Vec<_>>>()?;
                scatter(x, &positions, updates, *reduction)?
            }
            Self::ScatterNd { reduction } => {
                let (ids, updates) = (input(1)?, input(2)?);
                let values = integers(ids)?;
                let last = *ids
                    .shape
                    .last()
                    .ok_or_else(|| Error::Invalid("ScatterND indices".into()))?;
                let slice = volume(&x.shape[last..])?;
                let mut positions = Vec::new();
                for g in 0..values.len() / last.max(1) {
                    let mut at = 0;
                    for (j, &i) in values[g * last..(g + 1) * last].iter().enumerate() {
                        at = at * x.shape[j] + index(i, x.shape[j])?;
                    }
                    positions.extend(at * slice..(at + 1) * slice);
                }
                scatter(x, &positions, updates, *reduction)?
            }
            Self::DepthToSpace {
                block,
                column_first,
            } => {
                let [n, c, h, w] = x.shape[..] else {
                    return Err(Error::Invalid("DepthToSpace needs rank 4".into()));
                };
                let b = *block;
                if c % (b * b) != 0 {
                    return Err(Error::Invalid("DepthToSpace channels".into()));
                }
                let oc = c / (b * b);
                let shape = vec![n, oc, h * b, w * b];
                let picks = (0..volume(&shape)?).map(|i| {
                    let [ni, ci, y, xw] = coordinates(i, &shape)[..] else {
                        unreachable!()
                    };
                    let (by, bx) = (y % b, xw % b);
                    let source = if *column_first {
                        ci * b * b + by * b + bx
                    } else {
                        (by * b + bx) * oc + ci
                    };
                    flat(&[ni, source, y / b, xw / b], &x.shape)
                });
                {
                    let data = x.data.select(picks);
                    Tensor { shape, data }
                }
            }
            Self::SpaceToDepth { block } => {
                let [n, c, h, w] = x.shape[..] else {
                    return Err(Error::Invalid("SpaceToDepth needs rank 4".into()));
                };
                let b = *block;
                if h % b != 0 || w % b != 0 {
                    return Err(Error::Invalid("SpaceToDepth size".into()));
                }
                let shape = vec![n, c * b * b, h / b, w / b];
                let picks = (0..volume(&shape)?).map(|i| {
                    let [ni, oc, y, xw] = coordinates(i, &shape)[..] else {
                        unreachable!()
                    };
                    let (ci, rest) = (oc % c, oc / c);
                    flat(&[ni, ci, y * b + rest / b, xw * b + rest % b], &x.shape)
                });
                {
                    let data = x.data.select(picks);
                    Tensor { shape, data }
                }
            }
            Self::Window {
                kind,
                periodic,
                dtype,
            } => {
                let size = integers(x)?;
                let [size] = size[..] else {
                    return Err(Error::Invalid("window size must be one value".into()));
                };
                let n = usize::try_from(size).map_err(|_| Error::Invalid("window size".into()))?;
                let denominator = if *periodic { n as f64 } else { n as f64 - 1. };
                let tau = 2. * std::f64::consts::PI;
                let values = (0..n)
                    .map(|i| {
                        let t = tau * i as f64 / denominator;
                        match kind {
                            Window::Hann => 0.5 - 0.5 * t.cos(),
                            Window::Hamming => 25. / 46. - 21. / 46. * t.cos(),
                            Window::Blackman => 0.42 - 0.5 * t.cos() + 0.08 * (2. * t).cos(),
                        }
                    })
                    .collect();
                Tensor {
                    shape: vec![n],
                    data: Data::F64(values).cast(i64::from(*dtype))?,
                }
            }
            Self::Det => {
                let [batch @ .., m, k] = &x.shape[..] else {
                    return Err(Error::Invalid("Det needs a matrix".into()));
                };
                if m != k {
                    return Err(Error::Invalid("Det needs square matrices".into()));
                }
                let n = *m;
                let values = doubles(x)?;
                let dets = (0..volume(batch)?)
                    .map(|b| determinant(&values[b * n * n..(b + 1) * n * n], n))
                    .collect();
                Tensor {
                    shape: batch.to_vec(),
                    data: Data::F64(dets).cast(i64::from(x.data.dtype()))?,
                }
            }
            Self::LpPool { window, p } => lp_pool(x, window, *p)?,
        }])
    }
}

/// Gaussian elimination with partial pivoting.
fn determinant(m: &[f64], n: usize) -> f64 {
    let mut a = m.to_vec();
    let mut det = 1.;
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))
            .unwrap();
        if a[pivot * n + c] == 0. {
            return 0.;
        }
        if pivot != c {
            for k in 0..n {
                a.swap(c * n + k, pivot * n + k);
            }
            det = -det;
        }
        det *= a[c * n + c];
        for r in c + 1..n {
            let f = a[r * n + c] / a[c * n + c];
            for k in c..n {
                a[r * n + k] -= f * a[c * n + k];
            }
        }
    }
    det
}

/// The p-norm of every pooling window; padding contributes zeros.
fn lp_pool(x: &Tensor, conv: &crate::conv::Conv, p: f64) -> Result<Tensor> {
    let [batch, channels, spatial @ ..] = &x.shape[..] else {
        return Err(Error::Invalid("LpPool input rank".into()));
    };
    let kernel = conv
        .kernel
        .clone()
        .ok_or_else(|| Error::Invalid("LpPool needs kernel_shape".into()))?;
    let w = conv.window(spatial, &kernel, false)?;
    let values = doubles(x)?;
    let plane = volume(spatial)?;
    let positions = volume(&w.shape)?;
    let taps = volume(&kernel)?;
    let mut out = Vec::with_capacity(batch * channels * positions);
    for nc in 0..batch * channels {
        for pos in 0..positions {
            let sum: f64 = (0..taps)
                .filter_map(|tap| w.source(spatial, &kernel, pos, tap))
                .map(|(s, _)| values[nc * plane + s].abs().powf(p))
                .sum();
            out.push(sum.powf(1. / p));
        }
    }
    let mut shape = vec![*batch, *channels];
    shape.extend(&w.shape);
    Ok(Tensor {
        shape,
        data: Data::F64(out).cast(i64::from(x.data.dtype()))?,
    })
}

/// The error function, from the series and continued fraction in f64.
fn erf(x: f64) -> f64 {
    // Abramowitz and Stegun 7.1.26 is too coarse here; use the Taylor series near zero
    // and the complementary continued fraction farther out.
    let a = x.abs();
    let value = if a < 2.5 {
        let (mut term, mut sum) = (a, a);
        for n in 1..60 {
            term *= -a * a / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * 2. / std::f64::consts::PI.sqrt()
    } else {
        // erfc(a) = exp(-a^2)/sqrt(pi) * 1/(a + 1/2/(a + 1/(a + 3/2/(a + ...))))
        let mut f = 0.;
        for k in (1..60).rev() {
            f = (k as f64 / 2.) / (a + f);
        }
        1. - (-a * a).exp() / std::f64::consts::PI.sqrt() / (a + f)
    };
    value.copysign(x)
}

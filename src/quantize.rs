//! Quantization: QuantizeLinear, DequantizeLinear, DynamicQuantizeLinear, and the integer
//! and quantized forms of MatMul and Conv.
//!
//! The arithmetic follows the ONNX reference implementation step by step, including the
//! precision of each step: quotients and products are float32 (or float16 when the
//! operands are float16), integer rounding is half to even, and integer results saturate
//! to the target type. Integer matrix products and convolutions run exactly in f64.
use crate::{
    Error, Result,
    conv::Conv,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset},
};

#[derive(Debug, Clone)]
pub enum Quantize {
    Quantize {
        axis: i64,
        block: usize,
        output_dtype: i32,
        saturate: bool,
    },
    Dequantize {
        axis: i64,
        block: usize,
        output_dtype: i32,
    },
    Dynamic,
    MatMulInteger,
    LinearMatMul,
    ConvInteger(Conv),
    LinearConv(Conv),
}

pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<Quantize>> {
    let int = |name: &str, default: i64| -> Result<i64> {
        Ok(attr(n, name, 2)?.map_or(default, |a| a.i))
    };
    let block = || -> Result<usize> {
        usize::try_from(int("block_size", 0)?)
            .map_err(|_| Error::Invalid("negative block_size".into()))
    };
    const CONV: &[&str] = &[
        "kernel_shape",
        "pads",
        "strides",
        "dilations",
        "group",
        "auto_pad",
    ];
    Ok(Some(match n.op.as_str() {
        "QuantizeLinear" if version >= 10 => {
            check_attributes(n, &["axis", "block_size", "output_dtype", "saturate"])?;
            Quantize::Quantize {
                axis: int("axis", 1)?,
                block: block()?,
                output_dtype: int("output_dtype", 0)? as i32,
                saturate: int("saturate", 1)? != 0,
            }
        }
        "DequantizeLinear" if version >= 10 => {
            check_attributes(n, &["axis", "block_size", "output_dtype"])?;
            Quantize::Dequantize {
                axis: int("axis", 1)?,
                block: block()?,
                output_dtype: int("output_dtype", 0)? as i32,
            }
        }
        "DynamicQuantizeLinear" => {
            check_attributes(n, &[])?;
            Quantize::Dynamic
        }
        "MatMulInteger" => {
            check_attributes(n, &[])?;
            Quantize::MatMulInteger
        }
        "QLinearMatMul" => {
            check_attributes(n, &[])?;
            Quantize::LinearMatMul
        }
        "ConvInteger" => {
            check_attributes(n, CONV)?;
            Quantize::ConvInteger(Conv::load(n)?)
        }
        "QLinearConv" => {
            check_attributes(n, CONV)?;
            Quantize::LinearConv(Conv::load(n)?)
        }
        _ => return Ok(None),
    }))
}

impl Quantize {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        match self {
            Self::Quantize { .. } | Self::Dequantize { .. } => ((2, 3), (1, 1)),
            Self::Dynamic => ((1, 1), (3, 3)),
            Self::MatMulInteger | Self::ConvInteger(_) => ((2, 4), (1, 1)),
            Self::LinearMatMul => ((8, 8), (1, 1)),
            Self::LinearConv(_) => ((8, 9), (1, 1)),
        }
    }

    pub(crate) fn evaluate(
        &self,
        args: &[Option<&Tensor>],
        _outputs: usize,
    ) -> Result<Vec<Tensor>> {
        let name = format!("{self:?}");
        let input = |i| required(args, i, &name);
        Ok(match self {
            Self::Quantize {
                axis,
                block,
                output_dtype,
                saturate,
            } => {
                let zero = optional(args, 2);
                let dtype = match (zero, output_dtype) {
                    (Some(z), _) => z.data.dtype(),
                    (None, 0) => 2,
                    (None, &d) => d,
                };
                let params = Parameters::new(input(0)?, input(1)?, zero, *axis, *block)?;
                vec![quantize(input(0)?, &params, dtype, *saturate)?]
            }
            Self::Dequantize {
                axis,
                block,
                output_dtype,
            } => {
                let params =
                    Parameters::new(input(0)?, input(1)?, optional(args, 2), *axis, *block)?;
                vec![dequantize(input(0)?, &params, *output_dtype)?]
            }
            Self::Dynamic => dynamic(input(0)?)?,
            Self::MatMulInteger => {
                let a = offset_integers(input(0)?, optional(args, 2), Side::Rows)?;
                let b = offset_integers(input(1)?, optional(args, 3), Side::Columns)?;
                vec![integers_to_i32(crate::matrix::matmul(&a, &b)?)?]
            }
            Self::ConvInteger(conv) => {
                let x = offset_integers(input(0)?, optional(args, 2), Side::Scalar)?;
                let w = offset_integers(input(1)?, optional(args, 3), Side::Channels)?;
                vec![integers_to_i32(conv.run(&[&x, &w])?)?]
            }
            Self::LinearMatMul => {
                let a = offset_integers(input(0)?, Some(input(2)?), Side::Rows)?;
                let b = offset_integers(input(3)?, Some(input(5)?), Side::Columns)?;
                let product = crate::matrix::matmul(&a, &b)?;
                let scale = rescale(input(1)?, input(4)?, input(6)?, Side::Rows, Side::Columns)?;
                vec![requantize(&product, &scale, input(7)?)?]
            }
            Self::LinearConv(conv) => {
                let x = offset_integers(input(0)?, Some(input(2)?), Side::Scalar)?;
                let w = offset_integers(input(3)?, Some(input(5)?), Side::Channels)?;
                let bias = optional(args, 8)
                    .map(|b| {
                        as_f64(b).map(|data| Tensor {
                            shape: b.shape.clone(),
                            data,
                        })
                    })
                    .transpose()?;
                let mut operands = vec![&x, &w];
                operands.extend(bias.as_ref());
                let sums = conv.run(&operands)?;
                let scale = rescale(
                    input(1)?,
                    input(4)?,
                    input(6)?,
                    Side::Scalar,
                    Side::Channels,
                )?;
                vec![requantize(&sums, &scale, input(7)?)?]
            }
        })
    }
}

fn as_f64(t: &Tensor) -> Result<Data> {
    t.data.cast(11)
}

fn f64s(t: &Tensor) -> Result<Vec<f64>> {
    match as_f64(t)? {
        Data::F64(v) => Ok(v),
        _ => unreachable!(),
    }
}

/// A scale and optional zero point, with the input element each one applies to.
struct Parameters {
    scale: Vec<f64>,
    scale_dtype: i32,
    zero: Option<Vec<f64>>,
    zero_dtype: Option<i32>,
    /// For each input element, the index of its scale and zero point.
    index: Vec<usize>,
}

impl Parameters {
    fn new(
        x: &Tensor,
        scale: &Tensor,
        zero: Option<&Tensor>,
        axis: i64,
        block: usize,
    ) -> Result<Self> {
        let count = |t: &Tensor| t.shape.iter().product::<usize>();
        if zero.is_some_and(|z| count(z) != count(scale)) {
            return Err(Error::Invalid("zero point and scale shapes differ".into()));
        }
        let index = parameter_index(&x.shape, &scale.shape, axis, block)?;
        Ok(Self {
            scale: f64s(scale)?,
            scale_dtype: scale.data.dtype(),
            zero: zero.map(f64s).transpose()?,
            zero_dtype: zero.map(|z| z.data.dtype()),
            index,
        })
    }
}

/// For each input element, the index of its scale and zero point: one shared value,
/// one per index along `axis`, or one per block of `block` indices along it.
pub(crate) fn parameter_index(
    x_shape: &[usize],
    scale_shape: &[usize],
    axis: i64,
    block: usize,
) -> Result<Vec<usize>> {
    let n = x_shape.iter().product::<usize>();
    Ok(
        if scale_shape.iter().product::<usize>() == 1 && scale_shape.len() <= 1 {
            vec![0; n]
        } else {
            let d = crate::reduce::axis(axis, x_shape.len())?;
            let strides = broadcast_strides(&x_shape, &x_shape)?;
            let inner = strides[d];
            let along = x_shape[d];
            if block == 0 {
                if scale_shape != [along] {
                    return Err(Error::Invalid("per-axis scale length".into()));
                }
                (0..n).map(|i| i / inner % along).collect()
            } else {
                let mut expected = x_shape.to_vec();
                expected[d] = along.div_ceil(block);
                if scale_shape != expected {
                    return Err(Error::Invalid("blocked scale shape".into()));
                }
                let scale_strides = broadcast_strides(&expected, &expected)?;
                (0..n)
                    .map(|i| {
                        let mut at = 0;
                        let mut rest = i;
                        for k in (0..x_shape.len()).rev() {
                            let coordinate = rest % x_shape[k];
                            rest /= x_shape[k];
                            let c = if k == d {
                                coordinate / block
                            } else {
                                coordinate
                            };
                            at += c * scale_strides[k];
                        }
                        at
                    })
                    .collect()
            }
        },
    )
}

/// The integer range of a quantized type.
fn integer_range(dtype: i32) -> Option<(f64, f64)> {
    Some(match dtype {
        2 => (0., 255.),
        3 => (-128., 127.),
        4 => (0., 65535.),
        5 => (-32768., 32767.),
        21 => (0., 15.),
        22 => (-8., 7.),
        _ => return None,
    })
}

/// Divide in the precision of the input type, as the reference does.
fn quotient(x_dtype: i32, x: f64, s: f64) -> Result<f64> {
    Ok(match x_dtype {
        1 => f64::from(x as f32 / s as f32),
        10 => half::f16::from_f32(x as f32 / s as f32).to_f64(),
        _ => {
            return Err(Error::Unsupported(format!(
                "QuantizeLinear input type {x_dtype}"
            )));
        }
    })
}

fn quantize(x: &Tensor, p: &Parameters, dtype: i32, saturate: bool) -> Result<Tensor> {
    let values = f64s(x)?;
    let data = if let Some((low, high)) = integer_range(dtype) {
        let q = values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let j = p.index[i];
                let r = quotient(x.data.dtype(), v, p.scale[j])?.round_ties_even();
                // The reference converts to int32 before adding the zero point.
                let r = f64::from(r as i32) + p.zero.as_ref().map_or(0., |z| z[j]);
                Ok(r.clamp(low, high) as i64)
            })
            .collect::<Result<Vec<_>>>()?;
        Data::I64(q).cast(i64::from(dtype))?
    } else if (17..=20).contains(&dtype) || dtype == 23 {
        let q = values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let s = quotient(x.data.dtype(), v, p.scale[p.index[i]])?;
                Ok(crate::small::encode(dtype, s, saturate || dtype == 23))
            })
            .collect::<Result<Vec<_>>>()?;
        Data::Small(dtype, q)
    } else {
        return Err(Error::Unsupported(format!(
            "QuantizeLinear output type {dtype}"
        )));
    };
    Ok(Tensor {
        shape: x.shape.clone(),
        data,
    })
}

fn dequantize(x: &Tensor, p: &Parameters, output_dtype: i32) -> Result<Tensor> {
    let float8 = (17..=20).contains(&x.data.dtype());
    if p.zero_dtype.is_some_and(|z| z != x.data.dtype()) {
        return Err(Error::Invalid("zero point type differs from input".into()));
    }
    let to = if output_dtype == 0 {
        p.scale_dtype
    } else {
        output_dtype
    };
    if !matches!(to, 1 | 10) || !matches!(p.scale_dtype, 1 | 10) {
        return Err(Error::Unsupported(format!(
            "DequantizeLinear output type {to}"
        )));
    }
    let values = f64s(x)?;
    let y = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let j = p.index[i];
            let zero = match &p.zero {
                Some(z) if !float8 => z[j] as f32,
                _ => 0.,
            };
            f64::from((v as f32 - zero) * p.scale[j] as f32)
        })
        .collect();
    Ok(Tensor {
        shape: x.shape.clone(),
        data: Data::F64(y).cast(i64::from(to))?,
    })
}

fn dynamic(x: &Tensor) -> Result<Vec<Tensor>> {
    let Data::F32(v) = &x.data else {
        return Err(Error::Unsupported(
            "DynamicQuantizeLinear input type".into(),
        ));
    };
    let (qmin, qmax) = (0f32, 255f32);
    let high = v.iter().fold(0f32, |m, &x| m.max(x));
    let low = v.iter().fold(0f32, |m, &x| m.min(x));
    let scale = if high == low { 1. } else { high - low } / (qmax - qmin);
    let zero = (qmin - low / scale).clamp(qmin, qmax).round_ties_even();
    let y = v
        .iter()
        .map(|&x| ((x / scale).round_ties_even() + zero).clamp(qmin, qmax) as u8)
        .collect();
    let scalar = |data| Tensor {
        shape: vec![],
        data,
    };
    Ok(vec![
        Tensor {
            shape: x.shape.clone(),
            data: Data::U8(y),
        },
        scalar(Data::F32(vec![scale])),
        scalar(Data::U8(vec![zero as u8])),
    ])
}

/// How a zero point or scale vector lines up with its operand.
#[derive(Clone, Copy)]
enum Side {
    /// One value for the whole tensor.
    Scalar,
    /// One per row of a matrix: the second-to-last axis.
    Rows,
    /// One per column of a matrix: the last axis.
    Columns,
    /// One per output channel of a convolution weight: the first axis.
    Channels,
}

/// The shape a length-n parameter takes to broadcast against an operand of this rank.
fn parameter_shape(side: Side, n: usize, rank: usize) -> Result<Vec<usize>> {
    if n == 1 {
        return Ok(vec![]);
    }
    Ok(match side {
        Side::Scalar => return Err(Error::Invalid("expected a scalar zero point".into())),
        Side::Rows => vec![n, 1],
        Side::Columns => vec![n],
        Side::Channels => {
            let mut s = vec![1; rank];
            s[0] = n;
            s
        }
    })
}

/// An integer operand minus its zero point, as exact doubles.
fn offset_integers(t: &Tensor, zero: Option<&Tensor>, side: Side) -> Result<Tensor> {
    if !matches!(t.data, Data::U8(_) | Data::I8(_)) {
        return Err(Error::Unsupported("integer product input type".into()));
    }
    let mut values = f64s(t)?;
    if let Some(z) = zero {
        if z.data.dtype() != t.data.dtype() || z.shape.len() > 1 {
            return Err(Error::Invalid("zero point type or rank".into()));
        }
        let zs = f64s(z)?;
        let shape = parameter_shape(side, zs.len(), t.shape.len())?;
        let strides = broadcast_strides(&shape, &t.shape)?;
        for (i, v) in values.iter_mut().enumerate() {
            *v -= zs[offset(i, &t.shape, &strides)];
        }
    }
    Ok(Tensor {
        shape: t.shape.clone(),
        data: Data::F64(values),
    })
}

fn integers_to_i32(t: Tensor) -> Result<Tensor> {
    Ok(Tensor {
        shape: t.shape,
        data: t.data.cast(6)?,
    })
}

/// a_scale * b_scale / y_scale in the scales' precision, shaped to broadcast against the
/// output.
fn rescale(a: &Tensor, b: &Tensor, y: &Tensor, a_side: Side, b_side: Side) -> Result<Tensor> {
    if a.data.dtype() != b.data.dtype() || b.data.dtype() != y.data.dtype() {
        return Err(Error::Invalid("quantization scale types differ".into()));
    }
    let shaped = |t: &Tensor, side| -> Result<Tensor> {
        let n = t.shape.iter().product();
        let rank = if matches!(side, Side::Channels) { 2 } else { 0 };
        let shape = match (side, parameter_shape(side, n, rank)?) {
            (Side::Channels, s) if !s.is_empty() => vec![n, 1],
            (_, s) => s,
        };
        Ok(Tensor {
            shape,
            data: t.data.clone(),
        })
    };
    let (a, b) = (shaped(a, a_side)?, shaped(b, b_side)?);
    let y = shaped(y, Side::Columns)?;
    let pair = crate::cpu::evaluate(&crate::ir::Op::Binary(crate::ir::Binary::Mul), &[&a, &b])?;
    crate::cpu::evaluate(&crate::ir::Op::Binary(crate::ir::Binary::Div), &[&pair, &y])
}

/// Round accumulated integer sums times a scale to the zero point's type, saturating.
fn requantize(sums: &Tensor, scale: &Tensor, zero: &Tensor) -> Result<Tensor> {
    let dtype = zero.data.dtype();
    let (low, high) = integer_range(dtype)
        .ok_or_else(|| Error::Unsupported(format!("quantized output type {dtype}")))?;
    let values = f64s(sums)?;
    let factors = f64s(scale)?;
    let zeros = f64s(zero)?;
    // Channel scales apply along axis 1 of a convolution output.
    let shape_of = |t: &Tensor, n: usize| -> Vec<usize> {
        if n == 1 {
            vec![]
        } else if t.shape == [n, 1] && sums.shape.len() > 2 {
            let mut s = vec![1; sums.shape.len() - 1];
            s[0] = n;
            s
        } else {
            t.shape.clone()
        }
    };
    let scale_shape = shape_of(scale, factors.len());
    let zero_shape = if zeros.len() == 1 {
        vec![]
    } else {
        zero.shape.clone()
    };
    broadcast(&sums.shape, &scale_shape)?;
    let ss = broadcast_strides(&scale_shape, &sums.shape)?;
    let zs = broadcast_strides(&zero_shape, &sums.shape)?;
    let q = values
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let r = (c * factors[offset(i, &sums.shape, &ss)]).round_ties_even()
                + zeros[offset(i, &sums.shape, &zs)];
            r.clamp(low, high) as i64
        })
        .collect();
    Ok(Tensor {
        shape: sums.shape.clone(),
        data: Data::I64(q).cast(i64::from(dtype))?,
    })
}

use crate::{Error, Result, onnx::TensorProto};

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
    F16(Vec<half::f16>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    Small(i32, Vec<u16>),
    Strings(Vec<String>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
}

pub(crate) enum FloatView<'a> {
    Half(&'a [half::f16]),
    Single(&'a [f32]),
    Double(&'a [f64]),
}

impl FloatView<'_> {
    pub fn get(&self, i: usize) -> f64 {
        match self {
            Self::Half(v) => v[i].to_f64(),
            Self::Single(v) => f64::from(v[i]),
            Self::Double(v) => v[i],
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Half(v) => v.len(),
            Self::Single(v) => v.len(),
            Self::Double(v) => v.len(),
        }
    }
    pub fn pack(&self, values: Vec<f64>) -> Data {
        match self {
            Self::Half(_) => Data::F16(values.into_iter().map(half::f16::from_f64).collect()),
            Self::Single(_) => Data::F32(values.into_iter().map(|x| x as f32).collect()),
            Self::Double(_) => Data::F64(values),
        }
    }
}
impl Data {
    pub(crate) fn floats(&self) -> Result<FloatView<'_>> {
        match self {
            Self::F32(v) => Ok(FloatView::Single(v)),
            Self::F16(v) => Ok(FloatView::Half(v)),
            Self::F64(v) => Ok(FloatView::Double(v)),
            _ => Err(Error::Unsupported(format!(
                "floating-point operand required, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn dtype(&self) -> i32 {
        match self {
            Self::F32(_) => 1,
            Self::F64(_) => 11,
            Self::F16(_) => 10,
            Self::U8(_) => 2,
            Self::I8(_) => 3,
            Self::U16(_) => 4,
            Self::I16(_) => 5,
            Self::U32(_) => 12,
            Self::U64(_) => 13,
            Self::Small(k, _) => *k,
            Self::Strings(_) => 8,
            Self::I32(_) => 6,
            Self::I64(_) => 7,
            Self::Bool(_) => 9,
        }
    }

    pub(crate) fn cast(&self, to: i64) -> Result<Self> {
        self.cast_policy(to, true)
    }
    pub(crate) fn cast_policy(&self, to: i64, saturate: bool) -> Result<Self> {
        if i64::from(self.dtype()) == to {
            return Ok(self.clone());
        }
        macro_rules! convert {
            ($values:expr) => {{
                let values = $values;
                match to {
                    1 => Self::F32(values.map(|x| x as f32).collect()),
                    2 => Self::U8(values.map(|x| x as u8).collect()),
                    3 => Self::I8(values.map(|x| x as i8).collect()),
                    4 => Self::U16(values.map(|x| x as u16).collect()),
                    5 => Self::I16(values.map(|x| x as i16).collect()),
                    12 => Self::U32(values.map(|x| x as u32).collect()),
                    13 => Self::U64(values.map(|x| x as u64).collect()),
                    16..=23 => Self::Small(
                        to as i32,
                        values
                            .map(|x| crate::small::encode(to as i32, x as f64, saturate))
                            .collect(),
                    ),
                    8 => Self::Strings(values.map(|x| x.to_string()).collect()),
                    6 => Self::I32(values.map(|x| x as i32).collect()),
                    7 => Self::I64(values.map(|x| x as i64).collect()),
                    9 => Self::Bool(values.map(|x| x as f64 != 0.0).collect()),
                    10 => Self::F16(values.map(|x| half::f16::from_f64(x as f64)).collect()),
                    11 => Self::F64(values.map(|x| x as f64).collect()),
                    _ => return Err(Error::Unsupported(format!("Cast to tensor data type {to}"))),
                }
            }};
        }
        Ok(match self {
            Self::F32(v) => convert!(v.iter().copied()),
            Self::F64(v) => convert!(v.iter().copied()),
            Self::F16(v) => convert!(v.iter().map(|x| x.to_f32())),
            Self::U8(v) => convert!(v.iter().copied()),
            Self::I8(v) => convert!(v.iter().copied()),
            Self::U16(v) => convert!(v.iter().copied()),
            Self::I16(v) => convert!(v.iter().copied()),
            Self::U32(v) => convert!(v.iter().copied()),
            Self::U64(v) => convert!(v.iter().copied()),
            Self::Small(k, v) => convert!(v.iter().map(|&x| crate::small::decode(*k, x))),
            Self::Strings(v) => {
                macro_rules! parse {
                    ($t:ty,$k:ident) => {
                        Self::$k(
                            v.iter()
                                .map(|s| {
                                    s.parse::<$t>().map_err(|_| {
                                        Error::Invalid(format!("invalid numeric string {s:?}"))
                                    })
                                })
                                .collect::<Result<_>>()?,
                        )
                    };
                }
                match to {
                    1 => parse!(f32, F32),
                    11 => parse!(f64, F64),
                    6 => parse!(i32, I32),
                    7 => parse!(i64, I64),
                    2 => parse!(u8, U8),
                    3 => parse!(i8, I8),
                    4 => parse!(u16, U16),
                    5 => parse!(i16, I16),
                    12 => parse!(u32, U32),
                    13 => parse!(u64, U64),
                    _ => return Err(Error::Unsupported(format!("string Cast to {to}"))),
                }
            }
            Self::I32(v) => convert!(v.iter().copied()),
            Self::I64(v) => convert!(v.iter().copied()),
            Self::Bool(v) => convert!(v.iter().map(|&x| u8::from(x))),
        })
    }

    pub(crate) fn extend_slice(
        &mut self,
        other: &Self,
        range: std::ops::Range<usize>,
    ) -> Result<()> {
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => a.extend_from_slice(&b[range]),
            (Self::F16(a), Self::F16(b)) => a.extend_from_slice(&b[range]),
            (Self::F64(a), Self::F64(b)) => a.extend_from_slice(&b[range]),
            (Self::U8(a), Self::U8(b)) => a.extend_from_slice(&b[range]),
            (Self::I8(a), Self::I8(b)) => a.extend_from_slice(&b[range]),
            (Self::U16(a), Self::U16(b)) => a.extend_from_slice(&b[range]),
            (Self::I16(a), Self::I16(b)) => a.extend_from_slice(&b[range]),
            (Self::U32(a), Self::U32(b)) => a.extend_from_slice(&b[range]),
            (Self::U64(a), Self::U64(b)) => a.extend_from_slice(&b[range]),
            (Self::Small(k, a), Self::Small(l, b)) if k == l => a.extend_from_slice(&b[range]),
            (Self::Strings(a), Self::Strings(b)) => a.extend_from_slice(&b[range]),
            (Self::I32(a), Self::I32(b)) => a.extend_from_slice(&b[range]),
            (Self::I64(a), Self::I64(b)) => a.extend_from_slice(&b[range]),
            (Self::Bool(a), Self::Bool(b)) => a.extend_from_slice(&b[range]),
            _ => return Err(Error::Invalid("Concat input data types differ".into())),
        }
        Ok(())
    }
    pub(crate) fn select(&self, indices: impl Iterator<Item = usize>) -> Self {
        match self {
            Self::F32(v) => Self::F32(indices.map(|i| v[i]).collect()),
            Self::F16(v) => Self::F16(indices.map(|i| v[i]).collect()),
            Self::F64(v) => Self::F64(indices.map(|i| v[i]).collect()),
            Self::U8(v) => Self::U8(indices.map(|i| v[i]).collect()),
            Self::I8(v) => Self::I8(indices.map(|i| v[i]).collect()),
            Self::U16(v) => Self::U16(indices.map(|i| v[i]).collect()),
            Self::I16(v) => Self::I16(indices.map(|i| v[i]).collect()),
            Self::U32(v) => Self::U32(indices.map(|i| v[i]).collect()),
            Self::U64(v) => Self::U64(indices.map(|i| v[i]).collect()),
            Self::Small(k, v) => Self::Small(*k, indices.map(|i| v[i]).collect()),
            Self::Strings(v) => Self::Strings(indices.map(|i| v[i].clone()).collect()),
            Self::I32(v) => Self::I32(indices.map(|i| v[i]).collect()),
            Self::I64(v) => Self::I64(indices.map(|i| v[i]).collect()),
            Self::Bool(v) => Self::Bool(indices.map(|i| v[i]).collect()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

pub fn volume(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| Error::Invalid("tensor size overflow".into()))
}

fn raw_values<const N: usize, T>(
    raw: &[u8],
    size: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    if size.checked_mul(N) != Some(raw.len()) {
        return Err(Error::Invalid("raw tensor byte count".into()));
    }
    Ok(raw
        .chunks_exact(N)
        .map(|chunk| decode(chunk.try_into().unwrap()))
        .collect())
}

impl Tensor {
    pub fn small_values(&self) -> Option<Vec<f64>> {
        if let Data::Small(k, v) = &self.data {
            Some(v.iter().map(|&x| crate::small::decode(*k, x)).collect())
        } else {
            None
        }
    }
    pub fn to_proto(&self) -> TensorProto {
        let raw = match &self.data {
            Data::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::F16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::U8(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::I8(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::U16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::U64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::Small(k, v) => crate::small::pack(*k, v),
            Data::Strings(v) => {
                return TensorProto {
                    dtype: 8,
                    dims: self.shape.iter().map(|&d| d as i64).collect(),
                    strings: v.iter().map(|s| s.as_bytes().to_vec()).collect(),
                    ..Default::default()
                };
            }
            Data::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::Bool(v) => v.iter().map(|&x| u8::from(x)).collect(),
        };
        TensorProto {
            dtype: self.data.dtype(),
            dims: self.shape.iter().map(|&d| d as i64).collect(),
            raw: Some(raw),
            ..Default::default()
        }
    }

    pub fn decode(p: &TensorProto) -> Result<Self> {
        if p.location != 0 {
            return Err(Error::Unsupported("external tensor data".into()));
        }
        let shape = p
            .dims
            .iter()
            .map(|&d| usize::try_from(d).map_err(|_| Error::Invalid("negative dimension".into())))
            .collect::<Result<Vec<_>>>()?;
        let size = volume(&shape)?;
        let data = match (p.dtype, &p.raw) {
            (1, Some(raw)) => Data::F32(raw_values(raw, size, f32::from_le_bytes)?),
            (1, None) => Data::F32(p.floats.clone()),
            (10, Some(raw)) => Data::F16(raw_values(raw, size, half::f16::from_le_bytes)?),
            (10, None) => Data::F16(
                p.ints
                    .iter()
                    .map(|&x| {
                        u16::try_from(x)
                            .map(half::f16::from_bits)
                            .map_err(|_| Error::Invalid("float16 bits".into()))
                    })
                    .collect::<Result<_>>()?,
            ),
            (11, Some(raw)) => Data::F64(raw_values(raw, size, f64::from_le_bytes)?),
            (11, None) => Data::F64(p.doubles.clone()),
            (2, Some(raw)) => Data::U8(raw_values(raw, size, u8::from_le_bytes)?),
            (2, None) => Data::U8(p.ints.iter().map(|&x| x as u8).collect()),
            (3, Some(raw)) => Data::I8(raw_values(raw, size, i8::from_le_bytes)?),
            (3, None) => Data::I8(p.ints.iter().map(|&x| x as i8).collect()),
            (4, Some(raw)) => Data::U16(raw_values(raw, size, u16::from_le_bytes)?),
            (4, None) => Data::U16(p.ints.iter().map(|&x| x as u16).collect()),
            (5, Some(raw)) => Data::I16(raw_values(raw, size, i16::from_le_bytes)?),
            (5, None) => Data::I16(p.ints.iter().map(|&x| x as i16).collect()),
            (12, Some(raw)) => Data::U32(raw_values(raw, size, u32::from_le_bytes)?),
            (12, None) => Data::U32(p.unsigned.iter().map(|&x| x as u32).collect()),
            (13, Some(raw)) => Data::U64(raw_values(raw, size, u64::from_le_bytes)?),
            (13, None) => Data::U64(p.unsigned.iter().map(|&x| x as u64).collect()),
            (k @ 16..=23, Some(b)) => Data::Small(k, crate::small::unpack(k, b, size)?),
            (k @ 16..=23, None) => {
                if k == 16 {
                    Data::Small(
                        k,
                        p.ints
                            .iter()
                            .map(|&x| {
                                u16::try_from(x)
                                    .map_err(|_| Error::Invalid("bfloat16 field".into()))
                            })
                            .collect::<Result<_>>()?,
                    )
                } else {
                    let bytes = p
                        .ints
                        .iter()
                        .map(|&x| {
                            u8::try_from(x)
                                .map_err(|_| Error::Invalid("packed tensor field".into()))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Data::Small(k, crate::small::unpack(k, &bytes, size)?)
                }
            }
            (8, None) => Data::Strings(
                p.strings
                    .iter()
                    .map(|b| {
                        String::from_utf8(b.clone())
                            .map_err(|_| Error::Invalid("invalid UTF-8 tensor".into()))
                    })
                    .collect::<Result<_>>()?,
            ),
            (6, Some(raw)) => Data::I32(raw_values(raw, size, i32::from_le_bytes)?),
            (6, None) => Data::I32(p.ints.clone()),
            (7, Some(raw)) => Data::I64(raw_values(raw, size, i64::from_le_bytes)?),
            (7, None) => Data::I64(p.longs.clone()),
            (9, raw) => {
                let values = match raw {
                    Some(bytes) => bytes.iter().map(|&b| i32::from(b)).collect(),
                    None => p.ints.clone(),
                };
                Data::Bool(
                    values
                        .into_iter()
                        .map(|v| match v {
                            0 => Ok(false),
                            1 => Ok(true),
                            _ => Err(Error::Invalid("invalid bool".into())),
                        })
                        .collect::<Result<_>>()?,
                )
            }
            (dtype, _) => return Err(Error::Unsupported(format!("tensor data type {dtype}"))),
        };
        let tensor = Self { shape, data };
        tensor.validate()?;
        Ok(tensor)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let size = volume(&self.shape)?;
        let len = match &self.data {
            Data::F32(v) => v.len(),
            Data::F16(v) => v.len(),
            Data::F64(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::U8(v) => v.len(),
            Data::I8(v) => v.len(),
            Data::U16(v) => v.len(),
            Data::I16(v) => v.len(),
            Data::U32(v) => v.len(),
            Data::U64(v) => v.len(),
            Data::Small(_, v) => v.len(),
            Data::Strings(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::Bool(v) => v.len(),
        };
        if len != size {
            return Err(Error::Invalid(format!(
                "tensor has {len} values, expected {size}"
            )));
        }
        Ok(())
    }
}

/// Align trailing axes. A singleton can also expand to an empty dimension.
pub fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for dims in [a, b] {
        for (dest, &dim) in shape[rank - dims.len()..].iter_mut().zip(dims) {
            if *dest == 1 {
                *dest = dim;
            } else if dim != 1 && *dest != dim {
                return Err(Error::Invalid(format!("cannot broadcast {a:?} and {b:?}")));
            }
        }
    }
    Ok(shape)
}

/// Stride zero repeats an input coordinate along a broadcast axis.
pub fn broadcast_strides(input: &[usize], output: &[usize]) -> Result<Vec<usize>> {
    if input.len() > output.len() {
        return Err(Error::Invalid("broadcast rank".into()));
    }
    let mut strides = vec![0; output.len()];
    let mut step = 1usize;
    for (i, &dim) in input.iter().enumerate().rev() {
        let axis = output.len() - input.len() + i;
        if dim != 1 {
            if dim != output[axis] {
                return Err(Error::Invalid("broadcast dimension".into()));
            }
            strides[axis] = step;
        }
        step = step
            .checked_mul(dim)
            .ok_or_else(|| Error::Invalid("stride overflow".into()))?;
    }
    Ok(strides)
}

pub fn offset(mut flat: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut at = 0;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        at += flat % dim * stride;
        flat /= dim;
    }
    at
}

#[test]
fn empty_and_scalar_broadcast() {
    assert_eq!(broadcast(&[2, 0], &[1]).unwrap(), [2, 0]);
    assert_eq!(broadcast(&[], &[3]).unwrap(), [3]);
    assert!(broadcast(&[0], &[2]).is_err());
    assert_eq!(volume(&[]).unwrap(), 1);
    assert!(volume(&[usize::MAX, 2]).is_err());
}

#[test]
fn raw_tensor_lengths_are_exact() {
    let mut p = TensorProto {
        dims: vec![1],
        dtype: 1,
        raw: Some(0.25f32.to_le_bytes().to_vec()),
        ..Default::default()
    };
    assert_eq!(Tensor::decode(&p).unwrap().data, Data::F32(vec![0.25]));
    p.dims[0] = 2;
    assert!(Tensor::decode(&p).is_err());
}

#[test]
fn half_cast_rounds_ties_and_preserves_special_values() {
    let x = Data::F64(vec![
        1.0 + 2f64.powi(-11),
        1.0 + 3.0 * 2f64.powi(-11),
        2f64.powi(-24),
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]);
    let Data::F16(v) = x.cast(10).unwrap() else {
        panic!()
    };
    assert_eq!(
        v[..6].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [0x3c00, 0x3c02, 1, 0x8000, 0x7c00, 0xfc00]
    );
    assert!(v[6].is_nan());
}

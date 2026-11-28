//! How each ONNX tensor type is stored in device memory.
//!
//! Every element occupies one 32-bit word. WGSL has 32-bit floats and integers but no
//! narrow integers, so narrow types widen into a word:
//!
//! | ONNX type | word | contents |
//! |---|---|---|
//! | float, float16, bool | `f32` | the value (float16 and bool values are exact in f32) |
//! | int8, int16, int32 | `i32` | the value, sign-extended |
//! | uint8, uint16, uint32 | `u32` | the value, zero-extended |
//! | bfloat16, float8, float4, int4, uint4 | `u32` | the ONNX bit pattern |
//! | int64 | `f32` | the value, only when its magnitude is at most 2^24 |
//!
//! Kernels that read a word decide what the bits mean from the operand's ONNX type.
use crate::{Error, Result, tensor::Data};

/// The WGSL element type of a storage binding that holds this ONNX type.
pub(crate) fn wgsl_type(dtype: i32) -> &'static str {
    match dtype {
        3 | 5 | 6 => "i32",
        2 | 4 | 12 | 16..=23 => "u32",
        _ => "f32",
    }
}

/// The literal zero of the binding type, for kernels that fill or mask.
pub(crate) fn zero(dtype: i32) -> &'static str {
    match wgsl_type(dtype) {
        "i32" => "0i",
        "u32" => "0u",
        _ => "0.",
    }
}

/// Bits that an integer type keeps. Wider WGSL results are wrapped back to this width.
pub(crate) fn integer_bits(dtype: i32) -> Option<u32> {
    match dtype {
        2 | 3 => Some(8),
        4 | 5 => Some(16),
        6 | 12 => Some(32),
        _ => None,
    }
}

pub(crate) fn is_signed_integer(dtype: i32) -> bool {
    matches!(dtype, 3 | 5 | 6)
}

/// Device words for host data, or None when an int64 value is too large for an exact f32.
pub(crate) fn encode(data: &Data) -> Result<Option<Vec<u32>>> {
    fn bits<T: Copy>(v: &[T], f: impl Fn(T) -> u32) -> Vec<u32> {
        v.iter().map(|&x| f(x)).collect()
    }
    Ok(Some(match data {
        Data::F32(v) => bits(v, f32::to_bits),
        Data::F16(v) => bits(v, |x| x.to_f32().to_bits()),
        Data::Bool(v) => bits(v, |x| f32::from(u8::from(x)).to_bits()),
        Data::I32(v) => bits(v, |x| x as u32),
        Data::I16(v) => bits(v, |x| i32::from(x) as u32),
        Data::I8(v) => bits(v, |x| i32::from(x) as u32),
        Data::U32(v) => v.clone(),
        Data::U16(v) => bits(v, u32::from),
        Data::U8(v) => bits(v, u32::from),
        Data::Small(_, v) => bits(v, u32::from),
        Data::I64(v) => {
            if !v.iter().all(|x| (-16777216..=16777216).contains(x)) {
                return Ok(None);
            }
            bits(v, |x| (x as f32).to_bits())
        }
        other => {
            return Err(Error::Unsupported(format!(
                "GPU tensor data type {}",
                other.dtype()
            )));
        }
    }))
}

/// Host data for device words of one ONNX type.
pub(crate) fn decode(dtype: i32, words: &[u32]) -> Data {
    let float = |w: u32| f32::from_bits(w);
    match dtype {
        10 => Data::F16(
            words
                .iter()
                .map(|&w| half::f16::from_f32(float(w)))
                .collect(),
        ),
        9 => Data::Bool(words.iter().map(|&w| float(w) != 0.).collect()),
        7 => Data::I64(words.iter().map(|&w| float(w) as i64).collect()),
        6 => Data::I32(words.iter().map(|&w| w as i32).collect()),
        5 => Data::I16(words.iter().map(|&w| w as i16).collect()),
        3 => Data::I8(words.iter().map(|&w| w as i8).collect()),
        12 => Data::U32(words.to_vec()),
        4 => Data::U16(words.iter().map(|&w| w as u16).collect()),
        2 => Data::U8(words.iter().map(|&w| w as u8).collect()),
        k @ 16..=23 => Data::Small(k, words.iter().map(|&w| w as u16).collect()),
        _ => Data::F32(words.iter().map(|&w| float(w)).collect()),
    }
}

#[test]
fn narrow_types_round_trip_through_words() {
    for data in [
        Data::I8(vec![-128, -1, 0, 127]),
        Data::U16(vec![0, 1, 65535]),
        Data::U32(vec![0, u32::MAX]),
        Data::I16(vec![i16::MIN, i16::MAX]),
        Data::Small(17, vec![0, 126, 255]),
        Data::Bool(vec![true, false]),
    ] {
        let words = encode(&data).unwrap().unwrap();
        assert_eq!(decode(data.dtype(), &words), data);
    }
    assert!(encode(&Data::I64(vec![1 << 30])).unwrap().is_none());
}

//! How each ONNX tensor type is stored in device memory.
//!
//! WGSL has 32-bit floats and integers and nothing wider or narrower, so every type maps
//! onto 32-bit words. Narrow types widen into one word per element:
//!
//! | ONNX type | word | contents |
//! |---|---|---|
//! | float, float16, bool | `f32` | the value (float16 and bool values are exact in f32) |
//! | int8, int16, int32 | `i32` | the value, sign-extended |
//! | uint8, uint16, uint32 | `u32` | the value, zero-extended |
//! | bfloat16, float8, float4, int4, uint4 | `u32` | the ONNX bit pattern |
//! | int64, uint64, double | `u32` | the exact 64-bit pattern, split across two planes |
//!
//! A 64-bit tensor of `n` elements stores the low 32 bits of every element in a first
//! plane and the high 32 bits in a second. Each plane is padded to a whole 256-byte
//! block, the WebGPU minimum alignment for binding offsets. Data movement kernels then
//! run unchanged on one plane at a time, and arithmetic kernels read element `j` as
//! `vec2(a[j], a[j + plane])`. Kernels decide what the bits mean from the ONNX type.
use crate::{Error, Result, tensor::Data};

/// True for types that use two words per element.
pub(crate) fn is_wide(dtype: i32) -> bool {
    matches!(dtype, 7 | 11 | 13)
}

/// Words between the two planes of a 64-bit tensor with this many elements.
pub(crate) fn plane(elements: usize) -> usize {
    elements.max(1).next_multiple_of(64)
}

/// Words of storage for a tensor of this type.
pub(crate) fn words(dtype: i32, elements: usize) -> usize {
    if is_wide(dtype) {
        2 * plane(elements)
    } else {
        elements
    }
}

/// The WGSL element type of a storage binding that holds this ONNX type.
pub(crate) fn wgsl_type(dtype: i32) -> &'static str {
    match dtype {
        3 | 5 | 6 => "i32",
        2 | 4 | 12 | 16..=23 => "u32",
        d if is_wide(d) => "u32",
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

/// Bits that a 32-bit or narrower integer type keeps. Wider WGSL results wrap back to it.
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

/// Device words for host data.
pub(crate) fn encode(data: &Data) -> Result<Vec<u32>> {
    fn bits<T: Copy>(v: &[T], f: impl Fn(T) -> u32) -> Vec<u32> {
        v.iter().map(|&x| f(x)).collect()
    }
    fn planes(v: impl ExactSizeIterator<Item = u64> + Clone) -> Vec<u32> {
        let mut words = vec![0; 2 * plane(v.len())];
        let (low, high) = words.split_at_mut(plane(v.len()));
        for (j, x) in v.enumerate() {
            low[j] = x as u32;
            high[j] = (x >> 32) as u32;
        }
        words
    }
    Ok(match data {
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
        Data::I64(v) => planes(v.iter().map(|&x| x as u64)),
        Data::U64(v) => planes(v.iter().copied()),
        Data::F64(v) => planes(v.iter().map(|x| x.to_bits())),
        Data::Strings(_) => {
            return Err(Error::Unsupported(
                "GPU tensor data type 8: strings have no device representation".into(),
            ));
        }
    })
}

/// Host data for the device words of `elements` values of one ONNX type.
pub(crate) fn decode(dtype: i32, words: &[u32], elements: usize) -> Data {
    let float = |w: u32| f32::from_bits(w);
    let wide = || {
        let (low, high) = words.split_at(plane(elements));
        (0..elements).map(move |j| u64::from(low[j]) | u64::from(high[j]) << 32)
    };
    let words = &words[..elements.min(words.len())];
    match dtype {
        7 => Data::I64(wide().map(|x| x as i64).collect()),
        13 => Data::U64(wide().collect()),
        11 => Data::F64(wide().map(f64::from_bits).collect()),
        10 => Data::F16(
            words
                .iter()
                .map(|&w| half::f16::from_f32(float(w)))
                .collect(),
        ),
        9 => Data::Bool(words.iter().map(|&w| float(w) != 0.).collect()),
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
fn every_device_type_round_trips_through_words() {
    for (data, elements) in [
        (Data::I8(vec![-128, -1, 0, 127]), 4),
        (Data::U16(vec![0, 1, 65535]), 3),
        (Data::U32(vec![0, u32::MAX]), 2),
        (Data::I16(vec![i16::MIN, i16::MAX]), 2),
        (Data::Small(17, vec![0, 126, 255]), 3),
        (Data::Bool(vec![true, false]), 2),
        (Data::I64(vec![i64::MIN, -1, 1 << 40, i64::MAX]), 4),
        (Data::U64(vec![u64::MAX, 7]), 2),
        (Data::F64(vec![-0.0, 1e300, f64::MIN_POSITIVE / 3.]), 3),
        (Data::I64(vec![]), 0),
    ] {
        let words = encode(&data).unwrap();
        assert_eq!(words.len(), self::words(data.dtype(), elements));
        assert_eq!(decode(data.dtype(), &words, elements), data);
    }
}

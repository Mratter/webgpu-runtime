//! ONNX sub-byte integers and low precision floats. Keep wire codes until a numeric operation.
use crate::{Error, Result};

/// (fraction bits, exponent bias, largest finite positive encoding)
fn layout(dtype: i32) -> (u16, i32, u16) {
    match dtype {
        17 => (3, 7, 126),
        18 => (3, 8, 127),
        19 => (2, 15, 123),
        20 => (2, 16, 127),
        23 => (1, 1, 7),
        _ => unreachable!(),
    }
}

pub fn decode(dtype: i32, bits: u16) -> f64 {
    match dtype {
        16 => return half::bf16::from_bits(bits).to_f64(),
        21 => return f64::from(bits),
        22 => return f64::from(((bits as i8) << 4) >> 4),
        _ => (),
    }
    let (frac, bias, last) = layout(dtype);
    let sign = if dtype == 23 { 8 } else { 128 };
    let mag = bits & (sign - 1);
    if matches!(dtype, 18 | 20) && bits == 128 {
        return f64::NAN;
    }
    let exponent = mag >> frac;
    let mantissa = f64::from(mag & ((1 << frac) - 1)) / f64::from(1 << frac);
    let x = if mag > last {
        if dtype == 19 && mag == 124 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exponent == 0 {
        mantissa * 2f64.powi(1 - bias)
    } else {
        (1. + mantissa) * 2f64.powi(i32::from(exponent) - bias)
    };
    if bits & sign != 0 { -x } else { x }
}

pub fn encode(dtype: i32, x: f64, saturate: bool) -> u16 {
    match dtype {
        // The Cast specification leaves float to bfloat16 rounding open. The pinned ONNX
        // fixtures keep the upper 16 bits of the float32 value, so conversion truncates.
        16 => return bfloat16_truncate(x as f32),
        21 => return x.clamp(0., 15.) as u16,
        22 => return (x.clamp(-8., 7.) as i16 as u16) & 15,
        _ => (),
    }
    let (_, _, last) = layout(dtype);
    let sign = if x.is_sign_negative() {
        if dtype == 23 { 8 } else { 128 }
    } else {
        0
    };
    let special = match dtype {
        17 => 127 | sign,
        18 | 20 => 128,
        19 => {
            if x.is_nan() {
                127 | sign
            } else {
                124 | sign
            }
        }
        23 => 7 | sign,
        _ => unreachable!(),
    };
    if x.is_nan() {
        return special;
    }
    let a = x.abs();
    let high = decode(dtype, last);
    if a > high {
        let half_step = (high - decode(dtype, last - 1)) * 0.5;
        if !saturate && (a > high + half_step || (a == high + half_step && last % 2 == 1)) {
            return special;
        }
        return last | sign;
    }
    // Positive encodings are monotonically ordered, including subnormals.
    let (mut lo, mut hi) = (0, last);
    while lo < hi {
        let m = (lo + hi) / 2;
        if decode(dtype, m) < a {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    let mut code = lo;
    if lo > 0 {
        let up = decode(dtype, lo) - a;
        let down = a - decode(dtype, lo - 1);
        if down < up || (down == up && lo % 2 == 1) {
            code -= 1;
        }
    }
    if code == 0 && matches!(dtype, 18 | 20) {
        0
    } else {
        code | sign
    }
}

pub fn unpack(dtype: i32, bytes: &[u8], n: usize) -> Result<Vec<u16>> {
    let expected = match dtype {
        16 => n.checked_mul(2),
        21..=23 => Some(n.div_ceil(2)),
        _ => Some(n),
    };
    if expected != Some(bytes.len()) {
        return Err(Error::Invalid("packed tensor byte count".into()));
    }
    Ok(match dtype {
        16 => bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect(),
        21..=23 => (0..n)
            .map(|i| u16::from(bytes[i / 2] >> (4 * (i % 2)) & 15))
            .collect(),
        _ => bytes.iter().copied().map(u16::from).collect(),
    })
}

pub fn pack(dtype: i32, v: &[u16]) -> Vec<u8> {
    match dtype {
        16 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        21..=23 => v
            .chunks(2)
            .map(|c| (c[0] | (c.get(1).copied().unwrap_or(0) << 4)) as u8)
            .collect(),
        _ => v.iter().map(|&x| x as u8).collect(),
    }
}

fn bfloat16_truncate(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        // Keep a quiet NaN even when the payload sits only in the dropped bits.
        return ((bits >> 16) as u16) | 0x0040;
    }
    (bits >> 16) as u16
}

//! ONNX low precision types: bfloat16, the four float8 formats, float4 and the 4-bit
//! integers. Tensors keep the wire code of each element (`Data::Small`) and only decode
//! for arithmetic. The same rules generate the WGSL conversions, so both backends agree.
use crate::{Error, Result};

const BFLOAT16: i32 = 16;
const UINT4: i32 = 21;
const INT4: i32 = 22;

/// The layout of a small float format.
struct Format {
    fraction_bits: u16,
    bias: i32,
    /// The largest finite positive code.
    last: u16,
    sign: u16,
    /// The `FNUZ` formats have no negative zero; that code is their only NaN.
    nan_is_negative_zero: bool,
    /// Only E5M2 has infinities, encoded just above the largest finite code.
    infinity: Option<u16>,
}

fn format(dtype: i32) -> Format {
    let (fraction_bits, bias, last, sign) = match dtype {
        17 => (3, 7, 126, 128),  // FLOAT8E4M3FN
        18 => (3, 8, 127, 128),  // FLOAT8E4M3FNUZ
        19 => (2, 15, 123, 128), // FLOAT8E5M2
        20 => (2, 16, 127, 128), // FLOAT8E5M2FNUZ
        23 => (1, 1, 7, 8),      // FLOAT4E2M1
        _ => unreachable!("not a small float type: {dtype}"),
    };
    Format {
        fraction_bits,
        bias,
        last,
        sign,
        nan_is_negative_zero: matches!(dtype, 18 | 20),
        infinity: (dtype == 19).then_some(124),
    }
}

/// The code that a value with no finite encoding becomes: NaN, or E5M2 infinity.
fn special(dtype: i32, negative: bool, nan: bool) -> u16 {
    let f = format(dtype);
    let sign = if negative { f.sign } else { 0 };
    match dtype {
        18 | 20 => 128,
        19 if !nan => 124 | sign,
        19 => 127 | sign,
        23 => 7 | sign, // FLOAT4E2M1 has no NaN or infinity; it saturates.
        _ => 127 | sign,
    }
}

pub fn decode(dtype: i32, bits: u16) -> f64 {
    match dtype {
        BFLOAT16 => return half::bf16::from_bits(bits).to_f64(),
        UINT4 => return f64::from(bits),
        INT4 => return f64::from(((bits as i8) << 4) >> 4),
        _ => (),
    }
    let f = format(dtype);
    if f.nan_is_negative_zero && bits == f.sign {
        return f64::NAN;
    }
    let magnitude = bits & (f.sign - 1);
    let exponent = i32::from(magnitude >> f.fraction_bits);
    let fraction =
        f64::from(magnitude & ((1 << f.fraction_bits) - 1)) / f64::from(1 << f.fraction_bits);
    let x = if magnitude > f.last {
        if Some(magnitude) == f.infinity {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exponent == 0 {
        fraction * 2f64.powi(1 - f.bias)
    } else {
        (1. + fraction) * 2f64.powi(exponent - f.bias)
    };
    if bits & f.sign != 0 { -x } else { x }
}

/// Round to the nearest code, ties to an even code. Out of range values saturate to the
/// largest finite code, or with `saturate` off become NaN or infinity as the format allows.
pub fn encode(dtype: i32, x: f64, saturate: bool) -> u16 {
    match dtype {
        BFLOAT16 => return bfloat16_truncate(x as f32),
        UINT4 if x.is_nan() => return 0,
        INT4 if x.is_nan() => return 0,
        UINT4 => return x.clamp(0., 15.).round_ties_even() as u16,
        INT4 => return (x.clamp(-8., 7.).round_ties_even() as i16 as u16) & 15,
        _ => (),
    }
    let f = format(dtype);
    let negative = x.is_sign_negative();
    let sign = if negative { f.sign } else { 0 };
    if x.is_nan() {
        return special(dtype, negative, true);
    }
    let a = x.abs();
    let high = decode(dtype, f.last);
    if a > high {
        let half_step = (high - decode(dtype, f.last - 1)) / 2.;
        let rounds_up = a > high + half_step || (a == high + half_step && f.last % 2 == 1);
        if !saturate && rounds_up {
            return special(dtype, negative, false);
        }
        return f.last | sign;
    }
    // Positive codes increase with their values, so search for the first one >= a.
    let (mut lo, mut hi) = (0, f.last);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if decode(dtype, mid) < a {
            lo = mid + 1;
        } else {
            hi = mid;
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
    if code == 0 && f.nan_is_negative_zero {
        return 0;
    }
    code | sign
}

/// The Cast specification leaves float to bfloat16 rounding open. The pinned ONNX
/// fixtures keep the upper 16 bits of the float32 value, so conversion truncates.
fn bfloat16_truncate(x: f32) -> u16 {
    let high = (x.to_bits() >> 16) as u16;
    // Keep a quiet NaN even when the payload sat only in the dropped bits.
    if x.is_nan() { high | 0x0040 } else { high }
}

pub fn unpack(dtype: i32, bytes: &[u8], n: usize) -> Result<Vec<u16>> {
    let expected = match dtype {
        BFLOAT16 => n.checked_mul(2),
        21..=23 => Some(n.div_ceil(2)),
        _ => Some(n),
    };
    if expected != Some(bytes.len()) {
        return Err(Error::Invalid("packed tensor byte count".into()));
    }
    Ok(match dtype {
        BFLOAT16 => bytes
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
        BFLOAT16 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        21..=23 => v
            .chunks(2)
            .map(|c| (c[0] | (c.get(1).copied().unwrap_or(0) << 4)) as u8)
            .collect(),
        _ => v.iter().map(|&x| x as u8).collect(),
    }
}

/// `fn decode_<dtype>(bits:u32)->f32`, the WGSL form of `decode`.
pub(crate) fn wgsl_decoder(dtype: i32) -> String {
    let body = match dtype {
        BFLOAT16 => "return bitcast<f32>(bits<<16u);".to_owned(),
        UINT4 => "return f32(bits);".to_owned(),
        INT4 => "return f32((bitcast<i32>(bits)<<28u)>>28u);".to_owned(),
        _ => {
            let f = format(dtype);
            let nan = if f.nan_is_negative_zero {
                format!("if bits=={}u {{return bitcast<f32>(0x7fc00000u);}}", f.sign)
            } else {
                String::new()
            };
            let infinity = f.infinity.map_or(String::new(), |code| {
                format!("if m=={code}u {{x=bitcast<f32>(0x7f800000u);}}")
            });
            format!(
                "{nan}let m=bits&{mask}u;let e=i32(m>>{fb}u);
                let fraction=ldexp(f32(m&{fmask}u),-{fb});
                var x=select(ldexp(1.+fraction,e-{bias}),ldexp(fraction,1-{bias}),e==0);
                if m>{last}u {{x=bitcast<f32>(0x7fc00000u);{infinity}}}
                return select(x,-x,(bits&{sign}u)!=0u);",
                mask = f.sign - 1,
                fb = f.fraction_bits,
                fmask = (1 << f.fraction_bits) - 1,
                bias = f.bias,
                last = f.last,
                sign = f.sign,
            )
        }
    };
    format!("fn decode_{dtype}(bits:u32)->f32 {{ {body} }}\n")
}

/// `fn encode_<dtype>(x:f32)->u32`, the WGSL form of `encode`. It needs the decoder.
/// Every quantity here is exact in f32: the codes are short dyadic numbers.
pub(crate) fn wgsl_encoder(dtype: i32, saturate: bool) -> String {
    let body = match dtype {
        BFLOAT16 => {
            "let high=bitcast<u32>(x)>>16u; return select(high,high|0x40u,is_nan(x));".into()
        }
        UINT4 => "if is_nan(x) {return 0u;} return u32(round(clamp(x,0.,15.)));".into(),
        INT4 => {
            "if is_nan(x) {return 0u;} return bitcast<u32>(i32(round(clamp(x,-8.,7.))))&15u;".into()
        }
        _ => {
            let f = format(dtype);
            let overflow = if saturate {
                String::new()
            } else {
                format!(
                    "let half_step=(high-decode_{dtype}({below}u))*0.5;
                    if a>high+half_step || (a==high+half_step && {odd}) {{return {inf};}}",
                    below = f.last - 1,
                    odd = f.last % 2 == 1,
                    inf = special_wgsl(dtype, false),
                )
            };
            let zero = if f.nan_is_negative_zero {
                "if code==0u {return 0u;}"
            } else {
                ""
            };
            format!(
                "let negative=(bitcast<u32>(x)>>31u)==1u;let sign=select(0u,{sign}u,negative);
                if is_nan(x) {{return {nan};}}
                let a=abs(x);let high=decode_{dtype}({last}u);
                if a>high {{ {overflow} return {last}u|sign; }}
                var lo=0u;var hi={last}u;
                while lo<hi {{let mid=(lo+hi)/2u; if decode_{dtype}(mid)<a {{lo=mid+1u;}} else {{hi=mid;}}}}
                var code=lo;
                if lo>0u {{let up=decode_{dtype}(lo)-a;let down=a-decode_{dtype}(lo-1u);
                    if down<up || (down==up && lo%2u==1u) {{code-=1u;}}}}
                {zero}
                return code|sign;",
                sign = f.sign,
                last = f.last,
                nan = special_wgsl(dtype, true),
            )
        }
    };
    format!("fn encode_{dtype}(x:f32)->u32 {{ {body} }}\n")
}

/// `special` as a WGSL expression over the local `sign`.
fn special_wgsl(dtype: i32, nan: bool) -> String {
    let positive = special(dtype, false, nan);
    if special(dtype, true, nan) == positive {
        format!("{positive}u")
    } else {
        format!("({positive}u|sign)")
    }
}

#[test]
fn codes_round_trip_and_round_to_even() {
    for dtype in [17, 18, 19, 20, 23] {
        let f = format(dtype);
        for code in 0..=f.last {
            assert_eq!(
                encode(dtype, decode(dtype, code), true),
                code,
                "{dtype} {code}"
            );
        }
    }
    // 4-bit integers round half to even, like NumPy's rint in the ONNX reference.
    assert_eq!(encode(INT4, 2.5, true), 2);
    assert_eq!(encode(UINT4, 3.5, true), 4);
    assert_eq!(encode(INT4, -9.0, true), 8);
}

//! Kernels for integer and low precision tensors. See `layout.rs` for how they are stored.
//!
//! Narrow integers compute in 32-bit WGSL arithmetic and wrap the result back to their
//! width, which gives the same two's complement result as the CPU backend. Low precision
//! floats decode to f32 exactly and encode with the same rounding rules as `small.rs`.
use super::layout::{integer_bits, is_signed_integer, wgsl_type, zero};
use crate::{
    Error, Result,
    gpu::{Gpu, Value},
    ir::{Binary, Logical, Op},
    tensor::broadcast,
    wgsl::index,
};

/// A kernel for this operator and operand types, or None to use the float kernels.
pub(crate) fn execute(gpu: &Gpu, op: &Op, args: &[&Value]) -> Result<Option<Value>> {
    let a = args[0];
    match op {
        Op::Cast(to) => cast(gpu, a, *to, true).map(Some),
        Op::CastUnclamped(to) => {
            let to = to.unwrap_or_else(|| i64::from(args[1].dtype));
            cast(gpu, a, to, false).map(Some)
        }
        Op::CastLike => cast(gpu, a, i64::from(args[1].dtype), true).map(Some),
        _ if integer_bits(a.dtype).is_none() => Ok(None),
        Op::Binary(f) if args[1].dtype == a.dtype => binary(gpu, *f, a, args[1]).map(Some),
        Op::Bitwise(f) if args[1].dtype == a.dtype => {
            let symbol = match f {
                Logical::And => "&",
                Logical::Or => "|",
                Logical::Xor => "^",
            };
            elementwise(gpu, a, args[1], "", &format!("x{symbol}y")).map(Some)
        }
        Op::BitShift(left) if args[1].dtype == a.dtype && !is_signed_integer(a.dtype) => {
            let bits = integer_bits(a.dtype).unwrap();
            let shifted = if *left {
                wrap(a.dtype, "x<<y")
            } else {
                "x>>y".into()
            };
            let expr = format!("select({shifted},0u,y>={bits}u)");
            elementwise(gpu, a, args[1], "", &expr).map(Some)
        }
        Op::BitwiseNot => {
            let body = format!("let x=a0[i];dst[i]={};", wrap(a.dtype, "~x"));
            gpu.dispatch_typed(&[a], a.shape.clone(), &body, 1, a.dtype)
                .map(Some)
        }
        Op::Clip { has_min, .. } => {
            let (low, high) = limits(a.dtype);
            let last = 1 + usize::from(*has_min);
            let lo = if *has_min { "a1[0]".into() } else { low };
            let hi = if args.len() > last {
                format!("a{last}[0]")
            } else {
                high
            };
            let body = format!("dst[i]=min(max(a0[i],{lo}),{hi});");
            gpu.dispatch_typed(args, a.shape.clone(), &body, 1, a.dtype)
                .map(Some)
        }
        _ => Ok(None),
    }
}

/// The smallest and largest values of an integer type as WGSL literals.
fn limits(dtype: i32) -> (String, String) {
    let bits = integer_bits(dtype).unwrap();
    if is_signed_integer(dtype) {
        let high = (1i64 << (bits - 1)) - 1;
        (format!("({}i-1i)", -high), format!("{high}i"))
    } else {
        ("0u".into(), format!("{}u", (1u64 << bits) - 1))
    }
}

/// Keep the low bits of a 32-bit result and, for signed types, sign-extend them.
fn wrap(dtype: i32, expr: &str) -> String {
    match (integer_bits(dtype).unwrap(), is_signed_integer(dtype)) {
        (32, _) => format!("({expr})"),
        (bits, true) => format!("((({expr})<<{s}u)>>{s}u)", s = 32 - bits),
        (bits, false) => format!("(({expr})&{}u)", (1u64 << bits) - 1),
    }
}

/// Apply `expr` over `x` and `y`, broadcast, after any helper `statements`.
fn elementwise(gpu: &Gpu, a: &Value, b: &Value, statements: &str, expr: &str) -> Result<Value> {
    let shape = broadcast(&a.shape, &b.shape)?;
    let x = index(&a.shape, &shape, "i")?;
    let y = index(&b.shape, &shape, "i")?;
    let body = format!("let x=a0[{x}];let y=a1[{y}];{statements}dst[i]={expr};");
    gpu.dispatch_typed(&[a, b], shape, &body, 1, a.dtype)
}

fn binary(gpu: &Gpu, f: Binary, a: &Value, b: &Value) -> Result<Value> {
    if matches!(f, Binary::Div | Binary::Mod { .. }) {
        let divisors = b
            .integers
            .as_deref()
            .ok_or_else(|| Error::Unsupported("device-only integer divisor validation".into()))?;
        if divisors.contains(&0) {
            return Err(Error::Invalid("integer divisor is zero".into()));
        }
    }
    let dtype = a.dtype;
    let expr = match f {
        Binary::Add => wrap(dtype, "x+y"),
        Binary::Sub => wrap(dtype, "x-y"),
        Binary::Mul => wrap(dtype, "x*y"),
        Binary::Div => wrap(dtype, "x/y"),
        Binary::Min => "min(x,y)".into(),
        Binary::Max => "max(x,y)".into(),
        Binary::Mod { .. } if !is_signed_integer(dtype) => "x%y".into(),
        Binary::Mod { fmod } => {
            // Divide magnitudes so that every shader backend agrees, including at INT_MIN.
            let magnitudes =
                "let mx=select(u32(x),0u-u32(x),x<0);let my=select(u32(y),0u-u32(y),y<0);
                let m=i32(mx%my);let r=select(m,-m,x<0);";
            let result = if fmod {
                "r"
            } else {
                "select(r,r+y,r!=0 && ((r<0)!=(y<0)))"
            };
            return elementwise(gpu, a, b, magnitudes, &wrap(dtype, result));
        }
        _ => return Err(Error::Unsupported(format!("GPU integer {f:?}"))),
    };
    elementwise(gpu, a, b, "", &expr)
}

/// A WGSL expression for the f32 value of word `w` of an ONNX type. Low precision codes
/// decode exactly; int64 words already hold their f32 value.
fn as_float(dtype: i32, w: &str) -> Result<String> {
    Ok(match dtype {
        1 | 10 | 9 | 7 => w.to_owned(),
        16..=23 => format!("decode_{dtype}({w})"),
        d if integer_bits(d).is_some() => format!("f32({w})"),
        _ => return Err(Error::Unsupported(format!("GPU Cast from {dtype}"))),
    })
}

fn cast(gpu: &Gpu, a: &Value, to: i64, saturate: bool) -> Result<Value> {
    let to = i32::try_from(to).map_err(|_| Error::Invalid("Cast target".into()))?;
    let from = a.dtype;
    if to == from {
        return Ok(a.clone());
    }
    let mut prelude = String::new();
    if (16..=23).contains(&from) {
        prelude += &crate::small::wgsl_decoder(from);
    }
    let x = as_float(from, "a0[i]")?;
    let expr = match to {
        1 => x,
        9 => format!("select(0.,1.,{x}!=0.)"),
        10 => {
            prelude += F16;
            format!("to_f16({x})")
        }
        16..=23 => {
            prelude += &crate::small::wgsl_decoder(to);
            prelude += &crate::small::wgsl_encoder(to, saturate);
            format!("encode_{to}({x})")
        }
        // Integer to integer conversion keeps the low bits of the two's complement value.
        _ if integer_bits(to).is_some() && integer_bits(from).is_some() => {
            wrap(to, &format!("bitcast<{}>(a0[i])", wgsl_type(to)))
        }
        _ if integer_bits(to).is_some() && from == 7 => {
            wrap(to, &format!("bitcast<{}>(i32(a0[i]))", wgsl_type(to)))
        }
        // Float to integer conversion truncates and saturates, and NaN becomes zero.
        _ if integer_bits(to).is_some() => {
            let (low, high) = limits(to);
            prelude += &format!(
                "fn to_integer(x:f32)->{word} {{ if is_nan(x) {{return {zero};}} if x<=f32({low}) {{return {low};}} if x>=f32({high}) {{return {high};}} return {word}(x); }}
",
                word = wgsl_type(to),
                zero = zero(to),
            );
            format!("to_integer({x})")
        }
        // int64 words hold exact f32 values only up to 2^24, so wider results stay on the host.
        _ => return Err(Error::Unsupported(format!("GPU Cast({to})"))),
    };
    let body = format!("dst[i]={expr};");
    let value = gpu.dispatch_prelude(&[a], a.shape.clone(), &prelude, &body, to)?;
    Ok(value.with_dtype(to))
}

/// Round to float16 and back. `quantizeToF16` is only defined inside the finite range.
const F16: &str = "fn to_f16(x:f32)->f32 {
    if is_nan(x) || abs(x)<=65504. { return quantizeToF16(x); }
    if abs(x)<65520. { return sign(x)*65504.; }
    return sign(x)*from_bits(0x7f800000u);
}
";

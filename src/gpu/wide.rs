//! Exact int64, uint64 and double arithmetic in 32-bit WGSL.
//!
//! WebGPU has no 64-bit types, and native shader extensions for them are absent in
//! browsers. Each 64-bit element is a `vec2<u32>(low, high)` read from the two planes
//! described in `layout.rs`, and the functions below implement the operations on that
//! pair with 32-bit integer instructions only:
//!
//! * Integers: add, subtract and multiply wrap like two's complement hardware; division
//!   is restoring long division, one bit per iteration (64 iterations).
//! * Doubles: comparisons, negation and absolute value work on the bits. Addition,
//!   subtraction and `fmod` follow IEEE 754 with round to nearest even, signed zeros,
//!   subnormals, infinities and NaN. Conversions to float32 and float16 round once,
//!   directly from the double. Multiplication, division and transcendental functions
//!   are not implemented and report as unsupported.
//!
//! Cost: an int64 addition is a few instructions, a multiplication about twenty, and a
//! division or `fmod` a loop. Throughput matters little here; exactness does.
use super::layout::plane;
use crate::{
    Error, Result,
    gpu::{Gpu, Value},
    ir::{Binary, Compare, Logical, Op, Unary},
    tensor::{broadcast, volume},
    wgsl::index,
};

/// WGSL functions on 64-bit integer pairs. Every wide kernel includes them.
const INTEGERS: &str = r#"
fn w_add(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let low=a.x+b.x;
    return vec2<u32>(low,a.y+b.y+select(0u,1u,low<a.x));
}
fn w_neg(a:vec2<u32>)->vec2<u32> { return w_add(~a,vec2<u32>(1u,0u)); }
fn w_sub(a:vec2<u32>,b:vec2<u32>)->vec2<u32> { return w_add(a,w_neg(b)); }
fn w_negative(a:vec2<u32>)->bool { return (a.y>>31u)==1u; }
fn w_abs(a:vec2<u32>)->vec2<u32> { return select(a,w_neg(a),w_negative(a)); }
fn w_eq(a:vec2<u32>,b:vec2<u32>)->bool { return a.x==b.x && a.y==b.y; }
fn w_ult(a:vec2<u32>,b:vec2<u32>)->bool { return a.y<b.y || (a.y==b.y && a.x<b.x); }
fn w_slt(a:vec2<u32>,b:vec2<u32>)->bool {
    let x=bitcast<i32>(a.y); let y=bitcast<i32>(b.y);
    return x<y || (x==y && a.x<b.x);
}
// The full 64-bit product of two words, from 16-bit halves.
fn w_mul32(a:u32,b:u32)->vec2<u32> {
    let a0=a&0xffffu; let a1=a>>16u; let b0=b&0xffffu; let b1=b>>16u;
    let p00=a0*b0; let p01=a0*b1; let p10=a1*b0; let p11=a1*b1;
    let middle=(p00>>16u)+(p01&0xffffu)+(p10&0xffffu);
    return vec2<u32>((p00&0xffffu)|(middle<<16u),p11+(p01>>16u)+(p10>>16u)+(middle>>16u));
}
fn w_mul(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let p=w_mul32(a.x,b.x);
    return vec2<u32>(p.x,p.y+a.x*b.y+a.y*b.x);
}
// Shifts by n in [0, 63].
fn w_shl(a:vec2<u32>,n:u32)->vec2<u32> {
    if n==0u { return a; }
    if n>=32u { return vec2<u32>(0u,a.x<<(n-32u)); }
    return vec2<u32>(a.x<<n,(a.y<<n)|(a.x>>(32u-n)));
}
fn w_shr(a:vec2<u32>,n:u32)->vec2<u32> {
    if n==0u { return a; }
    if n>=32u { return vec2<u32>(a.y>>(n-32u),0u); }
    return vec2<u32>((a.x>>n)|(a.y<<(32u-n)),a.y>>n);
}
// Index of the highest set bit; the value must be nonzero.
fn w_lead(a:vec2<u32>)->u32 {
    return select(firstLeadingBit(a.x),32u+firstLeadingBit(a.y),a.y!=0u);
}
// Unsigned quotient and remainder. The divisor is nonzero; the host checks that.
fn w_divmod(a:vec2<u32>,b:vec2<u32>)->array<vec2<u32>,2> {
    if (b.y>>31u)==1u {
        // A divisor of 2^63 or more fits at most once, and shifting the remainder
        // left below would overflow.
        if w_ult(a,b) { return array<vec2<u32>,2>(vec2<u32>(0u),a); }
        return array<vec2<u32>,2>(vec2<u32>(1u,0u),w_sub(a,b));
    }
    var q=vec2<u32>(0u); var r=vec2<u32>(0u);
    for(var k=63i;k>=0;k--) {
        r=w_shl(r,1u);
        r.x|=(w_shr(a,u32(k)).x)&1u;
        if !w_ult(r,b) {
            r=w_sub(r,b);
            q=q|w_shl(vec2<u32>(1u,0u),u32(k));
        }
    }
    return array<vec2<u32>,2>(q,r);
}
// Truncating signed division and the remainder with the dividend's sign.
fn w_sdiv(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let q=w_divmod(w_abs(a),w_abs(b))[0];
    return select(q,w_neg(q),w_negative(a)!=w_negative(b));
}
fn w_srem(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let r=w_divmod(w_abs(a),w_abs(b))[1];
    return select(r,w_neg(r),w_negative(a));
}
// The remainder with the divisor's sign, as ONNX Mod defines it for integers.
fn w_floor_mod(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let r=w_srem(a,b);
    if (r.x==0u && r.y==0u) || w_negative(r)==w_negative(b) { return r; }
    return w_add(r,b);
}
// Round an unsigned 64-bit value to the nearest f32, ties to even.
fn w_u_to_f32(m:vec2<u32>)->f32 {
    if m.y==0u && m.x<16777216u { return f32(m.x); }
    let drop=w_lead(m)-23u;
    let kept=w_shr(m,drop).x;
    let rest=w_sub(m,w_shl(vec2<u32>(kept,0u),drop));
    let half=w_shl(vec2<u32>(1u,0u),drop-1u);
    var r=kept;
    if w_ult(half,rest) || (w_eq(rest,half) && (kept&1u)==1u) { r+=1u; }
    return ldexp(f32(r),i32(drop));
}
fn w_s_to_f32(a:vec2<u32>)->f32 {
    let f=w_u_to_f32(w_abs(a));
    return select(f,-f,w_negative(a));
}
// Truncate an f32 toward zero into int64 or uint64, saturating; NaN becomes zero.
fn f32_to_w(x:f32,is_signed:bool)->vec2<u32> {
    if is_nan(x) { return vec2<u32>(0u); }
    if is_signed && x>=9223372036854775808.0 { return vec2<u32>(0xffffffffu,0x7fffffffu); }
    if is_signed && x<=-9223372036854775808.0 { return vec2<u32>(0u,0x80000000u); }
    if !is_signed && x<=0. { return vec2<u32>(0u); }
    if !is_signed && x>=18446744073709551616.0 { return vec2<u32>(0xffffffffu); }
    let bits=bitcast<u32>(abs(x));
    let e=i32(bits>>23u)-127;
    if e<0 { return vec2<u32>(0u); }
    var m=vec2<u32>((bits&0x7fffffu)|0x800000u,0u);
    if e>=23 { m=w_shl(m,u32(e-23)); } else { m=w_shr(m,u32(23-e)); }
    return select(m,w_neg(m),x<0.);
}
"#;

/// WGSL functions on doubles, which build on `INTEGERS`. Shader compilation time grows
/// with source length, so integer kernels leave these out.
const DOUBLES: &str = r#"
const D_NAN=vec2<u32>(0u,0x7ff80000u);
fn d_exponent(v:vec2<u32>)->u32 { return (v.y>>20u)&0x7ffu; }
fn d_is_nan(v:vec2<u32>)->bool {
    let h=v.y&0x7fffffffu;
    return h>0x7ff00000u || (h==0x7ff00000u && v.x!=0u);
}
fn d_is_zero(v:vec2<u32>)->bool { return (v.y&0x7fffffffu)==0u && v.x==0u; }
// The significand with its implicit bit, as an integer.
fn d_significand(v:vec2<u32>)->vec2<u32> {
    return vec2<u32>(v.x,(v.y&0xfffffu)|select(0u,0x100000u,d_exponent(v)!=0u));
}
// An unsigned key with the same order as the values, for non-NaN operands.
fn d_key(v:vec2<u32>)->vec2<u32> {
    return select(vec2<u32>(v.x,v.y|0x80000000u),~v,(v.y>>31u)==1u);
}
fn d_lt(a:vec2<u32>,b:vec2<u32>)->bool {
    if d_is_nan(a) || d_is_nan(b) || (d_is_zero(a) && d_is_zero(b)) { return false; }
    return w_ult(d_key(a),d_key(b));
}
fn d_eq(a:vec2<u32>,b:vec2<u32>)->bool {
    if d_is_nan(a) || d_is_nan(b) { return false; }
    return w_eq(a,b) || (d_is_zero(a) && d_is_zero(b));
}
fn d_neg(a:vec2<u32>)->vec2<u32> { return vec2<u32>(a.x,a.y^0x80000000u); }

// Round a double once to a binary format with this many fraction bits and this largest
// exponent: float32 is (23, 127) and float16 is (10, 15). The result is an f32 value.
fn d_round(v:vec2<u32>,fraction_bits:u32,max_exponent:i32)->f32 {
    let e=d_exponent(v);
    var x=0.;
    if e==0x7ffu {
        x=select(from_bits(0x7f800000u),from_bits(0x7fc00000u),d_is_nan(v));
    } else if !d_is_zero(v) {
        // The value is s * 2^q for an integer s below 2^53.
        let s=d_significand(v);
        let q=select(i32(e)-1075,-1074,e==0u);
        let p=q+i32(w_lead(s));
        let ulp=max(p,1-max_exponent)-i32(fraction_bits);
        let drop=ulp-q;
        var r=0u;
        if drop<=0 {
            r=s.x;
        } else if drop<=54 {
            let kept=w_shr(s,u32(drop));
            let rest=w_sub(s,w_shl(kept,u32(drop)));
            let half=w_shl(vec2<u32>(1u,0u),u32(drop-1));
            r=kept.x;
            if w_ult(half,rest) || (w_eq(rest,half) && (r&1u)==1u) { r+=1u; }
        }
        // Assemble the f32 bits directly: arithmetic such as ldexp may flush subnormals.
        var scale=select(ulp,q,drop<=0);
        if r!=0u {
            var lead=i32(firstLeadingBit(r));
            if scale+lead>max_exponent { x=from_bits(0x7f800000u); return bitcast<f32>(bitcast<u32>(x)|(v.y&0x80000000u)); }
            if lead==24 { r=r>>1u; lead=23; scale+=1; }
            let e=scale+lead;
            var bits=0u;
            if e>=-126 { bits=(u32(e+127)<<23u)|((r<<u32(23-lead))&0x7fffffu); }
            else { bits=r<<u32(scale+149); }
            x=bitcast<f32>(bits);
        }
    }
    return bitcast<f32>(bitcast<u32>(x)|(v.y&0x80000000u));
}
// Widen an f32 to a double exactly.
fn f32_to_d(x:f32)->vec2<u32> {
    let bits=bitcast<u32>(x);
    let sign=bits&0x80000000u;
    let e=(bits>>23u)&0xffu;
    var m=bits&0x7fffffu;
    if e==0xffu {
        let quiet=select(0u,0x80000u,m!=0u);
        return vec2<u32>(m<<29u,sign|0x7ff00000u|(m>>3u)|quiet);
    }
    if e==0u {
        if m==0u { return vec2<u32>(0u,sign); }
        let shift=23u-firstLeadingBit(m);
        m=(m<<shift)&0x7fffffu;
        return vec2<u32>(m<<29u,sign|((897u-shift)<<20u)|(m>>3u));
    }
    return vec2<u32>(m<<29u,sign|((e+896u)<<20u)|(m>>3u));
}
// Shift right, keeping a sticky bit for anything shifted out.
fn w_shr_sticky(a:vec2<u32>,n:u32)->vec2<u32> {
    if n>=64u { return vec2<u32>(select(0u,1u,a.x!=0u || a.y!=0u),0u); }
    let r=w_shr(a,n);
    let lost=!w_eq(w_shl(r,n),a);
    return vec2<u32>(r.x|select(0u,1u,lost),r.y);
}
fn d_add(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    if d_is_nan(a) || d_is_nan(b) { return D_NAN; }
    let sa=a.y&0x80000000u; let sb=b.y&0x80000000u;
    if d_exponent(a)==0x7ffu {
        if d_exponent(b)==0x7ffu && sa!=sb { return D_NAN; }
        return a;
    }
    if d_exponent(b)==0x7ffu { return b; }
    if d_is_zero(a) && d_is_zero(b) { return vec2<u32>(0u,sa&sb); }
    if d_is_zero(a) { return b; }
    if d_is_zero(b) { return a; }
    // Order the operands by magnitude, then work with three guard bits.
    var x=a; var y=b;
    if w_ult(vec2<u32>(a.x,a.y&0x7fffffffu),vec2<u32>(b.x,b.y&0x7fffffffu)) { x=b; y=a; }
    let sign=x.y&0x80000000u;
    var ex=i32(max(d_exponent(x),1u));
    let ey=i32(max(d_exponent(y),1u));
    var mx=w_shl(d_significand(x),3u);
    let my=w_shr_sticky(w_shl(d_significand(y),3u),u32(ex-ey));
    if (x.y&0x80000000u)==(y.y&0x80000000u) {
        mx=w_add(mx,my);
        if (mx.y>>24u)!=0u { mx=w_shr_sticky(mx,1u); ex+=1; }
    } else {
        mx=w_sub(mx,my);
        if mx.x==0u && mx.y==0u { return vec2<u32>(0u); }
        let shift=min(55-i32(w_lead(mx)),ex-1);
        if shift>0 { mx=w_shl(mx,u32(shift)); ex-=shift; }
    }
    let guard=mx.x&7u;
    var r=w_shr(mx,3u);
    if guard>4u || (guard==4u && (r.x&1u)==1u) {
        r=w_add(r,vec2<u32>(1u,0u));
        if (r.y>>21u)!=0u { r=w_shr(r,1u); ex+=1; }
    }
    if ex>=0x7ff { return vec2<u32>(0u,sign|0x7ff00000u); }
    let field=select(0u,u32(ex),(r.y&0x100000u)!=0u);
    return vec2<u32>(r.x,sign|(field<<20u)|(r.y&0xfffffu));
}
// The exact remainder of truncating division, as C fmod computes it.
fn d_fmod(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let sign=a.y&0x80000000u;
    if d_is_nan(a) || d_is_nan(b) || d_exponent(a)==0x7ffu || d_is_zero(b) { return D_NAN; }
    let ma=vec2<u32>(a.x,a.y&0x7fffffffu); let mb=vec2<u32>(b.x,b.y&0x7fffffffu);
    if !w_ult(mb,ma) {
        if w_eq(ma,mb) { return vec2<u32>(0u,sign); }
        return a;
    }
    // Normalize both significands so bit 52 is set, letting exponents go below one.
    var ex=i32(d_exponent(a)); var ey=i32(d_exponent(b));
    var x=d_significand(a); var y=d_significand(b);
    if ex==0 { let s=52u-w_lead(x); x=w_shl(x,s); ex=1-i32(s); }
    if ey==0 { let s=52u-w_lead(y); y=w_shl(y,s); ey=1-i32(s); }
    for(;ex>ey;ex--) {
        if !w_ult(x,y) {
            x=w_sub(x,y);
            if x.x==0u && x.y==0u { return vec2<u32>(0u,sign); }
        }
        x=w_shl(x,1u);
    }
    if !w_ult(x,y) {
        x=w_sub(x,y);
        if x.x==0u && x.y==0u { return vec2<u32>(0u,sign); }
    }
    let s=52u-w_lead(x);
    x=w_shl(x,s); ex-=i32(s);
    if ex>0 {
        return vec2<u32>(x.x,sign|(u32(ex)<<20u)|(x.y&0xfffffu));
    }
    x=w_shr(x,u32(1-ex));
    return vec2<u32>(x.x,sign|x.y);
}
"#;

/// The WGSL helpers for kernels whose 64-bit operands include `double` when asked.
pub(crate) fn library(doubles: bool) -> String {
    if doubles {
        format!("{INTEGERS}{DOUBLES}")
    } else {
        INTEGERS.to_owned()
    }
}

/// Read element `at` of operand `j` as a pair.
pub(crate) fn load(j: usize, v: &Value, at: &str) -> String {
    let p = plane(v.shape.iter().product());
    format!("vec2<u32>(a{j}[{at}],a{j}[({at})+{p}u])")
}

/// Write a pair to element `i` of a 64-bit result of this shape.
pub(crate) fn store(shape: &[usize], pair: &str) -> String {
    let p = plane(shape.iter().product());
    format!("{{let r={pair};dst[i]=r.x;dst[i+{p}u]=r.y;}}")
}

/// A kernel for an operator on 64-bit operands, or None to report it unsupported upstream.
pub(crate) fn execute(gpu: &Gpu, op: &Op, args: &[&Value]) -> Result<Option<Value>> {
    let a = args[0];
    let dtype = a.dtype;
    let float = dtype == 11;
    let same = args.iter().all(|v| v.dtype == dtype);
    let unsupported = || Err(Error::Unsupported(format!("GPU {op:?} on type {dtype}")));
    match op {
        Op::Binary(f) if same => {
            let expr = match (f, dtype) {
                (Binary::Add, 11) => "d_add(x,y)",
                (Binary::Sub, 11) => "d_add(x,d_neg(y))",
                (Binary::Max, 11) => "select(select(x,y,d_lt(x,y)),D_NAN,d_is_nan(x)||d_is_nan(y))",
                (Binary::Min, 11) => "select(select(x,y,d_lt(y,x)),D_NAN,d_is_nan(x)||d_is_nan(y))",
                (Binary::Mod { fmod: true }, 11) => "d_fmod(x,y)",
                (_, 11) => return unsupported(),
                (Binary::Add, _) => "w_add(x,y)",
                (Binary::Sub, _) => "w_sub(x,y)",
                (Binary::Mul, _) => "w_mul(x,y)",
                (Binary::Max, 7) => "select(x,y,w_slt(x,y))",
                (Binary::Min, 7) => "select(x,y,w_slt(y,x))",
                (Binary::Max, _) => "select(x,y,w_ult(x,y))",
                (Binary::Min, _) => "select(x,y,w_ult(y,x))",
                (Binary::Div | Binary::Mod { .. }, _) => {
                    check_divisors(args[1])?;
                    match (f, dtype) {
                        (Binary::Div, 7) => "w_sdiv(x,y)",
                        (Binary::Div, _) => "w_divmod(x,y)[0]",
                        (Binary::Mod { .. }, 13) => "w_divmod(x,y)[1]",
                        (Binary::Mod { fmod: true }, _) => "w_srem(x,y)",
                        _ => "w_floor_mod(x,y)",
                    }
                }
                _ => return unsupported(),
            };
            pairwise(gpu, args, expr, dtype).map(Some)
        }
        Op::Bitwise(f) if same && !float => {
            let symbol = match f {
                Logical::And => "&",
                Logical::Or => "|",
                Logical::Xor => "^",
            };
            pairwise(gpu, args, &format!("x{symbol}y"), dtype).map(Some)
        }
        Op::BitShift(left) if same && dtype == 13 => {
            let shift = if *left { "w_shl" } else { "w_shr" };
            let expr = format!("select(vec2<u32>(0u),{shift}(x,y.x),y.y==0u && y.x<64u)");
            pairwise(gpu, args, &expr, dtype).map(Some)
        }
        Op::BitwiseNot if !float => unary(gpu, a, "~x").map(Some),
        Op::Unary(f, ..) => {
            let expr = match (f, dtype) {
                (Unary::Neg, 11) => "d_neg(x)",
                (Unary::Abs, 11) => "vec2<u32>(x.x,x.y&0x7fffffffu)",
                (Unary::Neg, 7) => "w_neg(x)",
                (Unary::Abs, 7) => "w_abs(x)",
                (Unary::Sign, 7) => {
                    "select(select(vec2<u32>(0u),vec2<u32>(1u,0u),x.x!=0u||x.y!=0u),vec2<u32>(0xffffffffu),w_negative(x))"
                }
                _ => return unsupported(),
            };
            unary(gpu, a, expr).map(Some)
        }
        Op::Compare(f) if same => {
            let (lt, eq) = match dtype {
                11 => ("d_lt", "d_eq"),
                7 => ("w_slt", "w_eq"),
                _ => ("w_ult", "w_eq"),
            };
            let test = match f {
                Compare::Equal => format!("{eq}(x,y)"),
                Compare::Less => format!("{lt}(x,y)"),
                Compare::Greater => format!("{lt}(y,x)"),
                Compare::LessOrEqual => format!("{lt}(x,y)||{eq}(x,y)"),
                Compare::GreaterOrEqual => format!("{lt}(y,x)||{eq}(x,y)"),
            };
            let shape = broadcast(&a.shape, &args[1].shape)?;
            let body = format!(
                "let x={};let y={};dst[i]=select(0.,1.,{test});",
                load(0, a, &index(&a.shape, &shape, "i")?),
                load(1, args[1], &index(&args[1].shape, &shape, "i")?),
            );
            gpu.dispatch_wide(args, shape, &library(float), &body, 9)
                .map(Some)
        }
        Op::Variadic {
            binary,
            mean: false,
        } if same => {
            let mut result = a.clone();
            for next in &args[1..] {
                let step = execute(gpu, &Op::Binary(*binary), &[&result, next])?;
                let Some(step) = step else {
                    return unsupported();
                };
                result = step;
            }
            Ok(Some(result))
        }
        Op::CumSum { exclusive, reverse } => {
            cumsum(gpu, a, args[1], *exclusive, *reverse).map(Some)
        }
        _ => Ok(None),
    }
}

fn check_divisors(b: &Value) -> Result<()> {
    let divisors = b
        .integers
        .as_deref()
        .ok_or_else(|| Error::Unsupported("device-only integer divisor validation".into()))?;
    if divisors.contains(&0) {
        return Err(Error::Invalid("integer divisor is zero".into()));
    }
    Ok(())
}

/// Apply `expr` over pairs `x` and `y`, broadcast, giving a result of type `dtype`.
fn pairwise(gpu: &Gpu, args: &[&Value], expr: &str, dtype: i32) -> Result<Value> {
    let (a, b) = (args[0], args[1]);
    let shape = broadcast(&a.shape, &b.shape)?;
    let body = format!(
        "let x={};let y={};{}",
        load(0, a, &index(&a.shape, &shape, "i")?),
        load(1, b, &index(&b.shape, &shape, "i")?),
        store(&shape, expr),
    );
    gpu.dispatch_wide(&[a, b], shape, &library(dtype == 11), &body, dtype)
}

fn unary(gpu: &Gpu, a: &Value, expr: &str) -> Result<Value> {
    let body = format!("let x={};{}", load(0, a, "i"), store(&a.shape, expr));
    gpu.dispatch_wide(
        &[a],
        a.shape.clone(),
        &library(a.dtype == 11),
        &body,
        a.dtype,
    )
}

/// Inclusive or exclusive prefix sums by doubling, as the float kernel does.
fn cumsum(gpu: &Gpu, a: &Value, axis: &Value, exclusive: bool, reverse: bool) -> Result<Value> {
    let add = match a.dtype {
        11 => "d_add",
        _ => "w_add",
    };
    let axis = axis
        .integers
        .as_ref()
        .filter(|_| axis.shape.is_empty())
        .ok_or_else(|| Error::Unsupported("CumSum needs a host-known scalar axis".into()))?[0];
    let d = crate::reduce::axis(axis, a.shape.len())?;
    let (width, inner) = (a.shape[d], volume(&a.shape[d + 1..])?.max(1));
    let step = if reverse { "+" } else { "-" };
    let mut current = a.clone();
    if exclusive && width > 0 {
        let valid = if reverse {
            format!("pos+1u<{width}u")
        } else {
            "pos>=1u".into()
        };
        let body = format!(
            "let pos=i/{inner}u%{width}u;var x=0u;if {valid} {{x=a0[i{step}{inner}u];}}dst[i]=x;"
        );
        current = gpu.dispatch_copy(&[a], a.shape.clone(), &body, a.dtype)?;
    }
    let mut gap = 1;
    while gap < width {
        let valid = if reverse {
            format!("pos+{gap}u<{width}u")
        } else {
            format!("pos>={gap}u")
        };
        let body = format!(
            "let pos=i/{inner}u%{width}u;var x={};if {valid} {{x={add}(x,{});}}{}",
            load(0, &current, "i"),
            load(0, &current, &format!("i{step}{}u", gap * inner)),
            store(&a.shape, "x"),
        );
        current = gpu.dispatch_wide(
            &[&current],
            a.shape.clone(),
            &library(a.dtype == 11),
            &body,
            a.dtype,
        )?;
        gap *= 2;
    }
    Ok(current)
}

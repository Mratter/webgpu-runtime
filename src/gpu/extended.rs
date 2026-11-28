//! WebGPU versions of operators from `extended.rs`. Attention composes the existing
//! kernels; the other families report as unsupported.
use super::{Gpu, Value};
use crate::{
    Error, Result,
    attention::Attention,
    extended::Extended,
    ir::{Binary, Op, Unary},
    misc::{Misc, PadMode},
    quantize::Quantize,
    tensor::{Data, Tensor},
    wgsl::execute,
};

pub(crate) fn run(
    gpu: &Gpu,
    op: &Extended,
    args: &[Option<&Value>],
    outputs: usize,
) -> Result<Vec<Value>> {
    match op {
        Extended::Attention(a) => attention(gpu, a, args, outputs),
        Extended::Resize(r) => resize(gpu, r, args).map(|v| vec![v]),
        Extended::Misc(m @ (Misc::Dropout { .. } | Misc::Pad { .. })) => {
            misc(gpu, m, args, outputs)
        }
        Extended::Quantize(q @ (Quantize::Quantize { .. } | Quantize::Dequantize { .. })) => {
            quantize(gpu, q, args).map(|v| vec![v])
        }
        _ => Err(Error::Unsupported(format!("GPU {op:?}"))),
    }
}

/// Resize as one gather-and-weight kernel per axis. The tap tables come from the CPU
/// plan, so the parameters (scales, sizes, region) must be known while encoding.
fn resize(gpu: &Gpu, r: &crate::resize::Resize, args: &[Option<&Value>]) -> Result<Value> {
    let x = args[0].ok_or_else(|| Error::Invalid("Resize input is missing".into()))?;
    if x.dtype != 1 {
        return Err(Error::Unsupported("GPU Resize requires float32".into()));
    }
    let host = args
        .iter()
        .skip(1)
        .map(|a| {
            a.map(|v| {
                v.known.as_deref().or(v.small.as_deref()).ok_or_else(|| {
                    Error::Unsupported("GPU Resize parameters must be known on the host".into())
                })
            })
            .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut params: Vec<Option<&Tensor>> = vec![None];
    params.extend(host);
    let mut current = x.clone();
    let extrapolation = (r.extrapolation() as f32).to_bits();
    for pass in r.plan(&x.shape, &params)? {
        let d = pass.axis;
        let (input, length) = (current.shape[d], pass.taps.len());
        let inner: usize = current.shape[d + 1..].iter().product();
        let taps = pass
            .taps
            .iter()
            .flatten()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .max(1);
        // Per output position: tap indices and weights, and whether to extrapolate.
        let mut indices = vec![0f32; length * taps];
        let mut weights = vec![0f32; length * taps];
        let mut keep = vec![0f32; length];
        for (j, tap) in pass.taps.iter().enumerate() {
            if let Some(list) = tap {
                keep[j] = 1.;
                for (t, &(i, w)) in list.iter().enumerate() {
                    indices[j * taps + t] = f32::from_bits(i as u32);
                    weights[j * taps + t] = w as f32;
                }
            }
        }
        let table = |values: Vec<f32>| {
            gpu.upload(&Tensor {
                shape: vec![values.len()],
                data: Data::F32(values),
            })
        };
        let (indices, weights, keep) = (table(indices)?, table(weights)?, table(keep)?);
        let mut shape = current.shape.clone();
        shape[d] = length;
        let body = format!(
            "let k=i%{inner}u;let j=i/{inner}u%{length}u;let o=i/{inner}u/{length}u;
            if a3[j]==0. {{dst[i]=from_bits({extrapolation}u);return;}}
            var s=0.;for(var t=0u;t<{taps}u;t++){{let at=j*{taps}u+t;
            s+=a2[at]*a0[(o*{input}u+bitcast<u32>(a1[at]))*{inner}u+k];}}dst[i]=s;"
        );
        current = gpu.dispatch(&[&current, &indices, &weights, &keep], shape, &body)?;
    }
    Ok(current)
}

/// QuantizeLinear and DequantizeLinear as elementwise kernels. A host table gives each
/// element the index of its scale and zero point.
fn quantize(gpu: &Gpu, q: &Quantize, args: &[Option<&Value>]) -> Result<Value> {
    use super::typed::{F16, as_float};
    let x = args[0].ok_or_else(|| Error::Invalid("quantization input is missing".into()))?;
    let scale = args
        .get(1)
        .copied()
        .flatten()
        .ok_or_else(|| Error::Invalid("quantization scale is missing".into()))?;
    let zero = args.get(2).copied().flatten();
    let (axis, block) = match q {
        Quantize::Quantize { axis, block, .. } | Quantize::Dequantize { axis, block, .. } => {
            (*axis, *block)
        }
        _ => return Err(Error::Unsupported(format!("GPU {q:?}"))),
    };
    if !matches!(scale.dtype, 1 | 10)
        || zero.is_some_and(|z| {
            z.shape.iter().product::<usize>() != scale.shape.iter().product::<usize>()
        })
    {
        return Err(Error::Unsupported(
            "GPU quantization parameter types".into(),
        ));
    }
    let index = crate::quantize::parameter_index(&x.shape, &scale.shape, axis, block)?;
    let table = gpu.upload(&Tensor {
        shape: vec![index.len()],
        data: Data::F32(index.iter().map(|&j| f32::from_bits(j as u32)).collect()),
    })?;
    let mut prelude = F16.to_owned();
    let mut decode = |dtype: i32| {
        if (16..=23).contains(&dtype) && !prelude.contains(&format!("fn decode_{dtype}")) {
            prelude += &crate::small::wgsl_decoder(dtype);
        }
    };
    let mut operands = vec![x, scale, &table];
    // Float types ignore the zero point, as the reference does, so it is not bound.
    let target = match q {
        Quantize::Quantize { output_dtype, .. } => zero.map_or(*output_dtype, |z| z.dtype),
        _ => x.dtype,
    };
    let ignored = match q {
        Quantize::Quantize { .. } => (17..=20).contains(&target) || target == 23,
        _ => (17..=20).contains(&target),
    };
    let zero_type = zero.map(|z| z.dtype);
    let zero = zero.filter(|_| !ignored);
    let zero_value = match zero {
        Some(z) => {
            decode(z.dtype);
            operands.push(z);
            as_float(z.dtype, "a3[j]")?
        }
        None => "0.".to_owned(),
    };
    let (body, dtype) = match q {
        Quantize::Dequantize { output_dtype, .. } => {
            if !matches!(x.dtype, 2..=6 | 17..=23) || zero_type.is_some_and(|z| z != x.dtype) {
                return Err(Error::Unsupported("GPU DequantizeLinear input type".into()));
            }
            decode(x.dtype);
            let to = if *output_dtype == 0 {
                scale.dtype
            } else {
                *output_dtype
            };
            let y = format!("({}-{zero_value})*a1[j]", as_float(x.dtype, "a0[i]")?);
            let y = match to {
                1 => y,
                10 => format!("to_f16({y})"),
                _ => {
                    return Err(Error::Unsupported(
                        "GPU DequantizeLinear output type".into(),
                    ));
                }
            };
            (format!("let j=bitcast<u32>(a2[i]);dst[i]={y};"), to)
        }
        Quantize::Quantize { saturate, .. } => {
            if !matches!(x.dtype, 1 | 10) || x.dtype != scale.dtype {
                return Err(Error::Unsupported("GPU QuantizeLinear input type".into()));
            }
            let to = if target == 0 { 2 } else { target };
            // `divide` corrects the WGSL quotient, whose error rounding would amplify.
            let quotient = if x.dtype == 10 {
                "let q=to_f16(divide(a0[i],a1[j]));"
            } else {
                "let q=divide(a0[i],a1[j]);"
            };
            let store = match to {
                17..=20 | 23 => {
                    decode(to);
                    prelude += &crate::small::wgsl_encoder(to, *saturate || to == 23);
                    format!("dst[i]=encode_{to}(q);")
                }
                _ => {
                    let (low, high, word) = match to {
                        2 => (0., 255., "u32(v)"),
                        3 => (-128., 127., "i32(v)"),
                        4 => (0., 65535., "u32(v)"),
                        5 => (-32768., 32767., "i32(v)"),
                        21 => (0., 15., "u32(v)"),
                        22 => (-8., 7., "bitcast<u32>(i32(v))&15u"),
                        _ => {
                            return Err(Error::Unsupported(
                                "GPU QuantizeLinear output type".into(),
                            ));
                        }
                    };
                    format!(
                        "let r=clamp(round(q),-2147483648.,2147483520.);
                        let v=clamp(r+{zero_value},{low:?},{high:?});dst[i]={word};"
                    )
                }
            };
            (format!("let j=bitcast<u32>(a2[i]);{quotient}{store}"), to)
        }
        _ => unreachable!(),
    };
    let value = gpu.dispatch_prelude(&operands, x.shape.clone(), &prelude, &body, dtype)?;
    Ok(value.with_dtype(dtype))
}

/// Dropout without a random mask copies its input, and Pad copies elements with each
/// axis index folded by the padding mode. Parameters must be known while encoding.
fn misc(gpu: &Gpu, op: &Misc, args: &[Option<&Value>], outputs: usize) -> Result<Vec<Value>> {
    let x = args[0].ok_or_else(|| Error::Invalid("operator input is missing".into()))?;
    let host = |i: usize| -> Result<Option<&Tensor>> {
        args.get(i)
            .copied()
            .flatten()
            .map(|v| {
                v.known.as_deref().or(v.small.as_deref()).ok_or_else(|| {
                    Error::Unsupported("GPU operator parameters must be known on the host".into())
                })
            })
            .transpose()
    };
    match op {
        Misc::Dropout { ratio, legacy } => {
            let training = !*legacy
                && host(2)?.is_some_and(|t| matches!(&t.data, Data::Bool(v) if v == &[true]));
            let ratio = match host(1)? {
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
                out.push(gpu.constant(&Tensor {
                    shape: x.shape.clone(),
                    data: Data::Bool(vec![true; x.shape.iter().product()]),
                })?);
            }
            Ok(out)
        }
        Misc::Pad { mode, pads, value } => {
            let rank = x.shape.len();
            let integers = |t: &Tensor| match t.data.cast(7) {
                Ok(Data::I64(v)) => Ok(v),
                _ => Err(Error::Invalid("Pad amounts must be integers".into())),
            };
            let pads = match (pads, host(1)?) {
                (_, Some(p)) => integers(p)?,
                (Some(p), None) => p.clone(),
                (None, None) => return Err(Error::Invalid("Pad needs pads".into())),
            };
            let axes = match host(3)? {
                Some(a) => integers(a)?
                    .iter()
                    .map(|&d| crate::reduce::axis(d, rank))
                    .collect::<Result<Vec<_>>>()?,
                None => (0..rank).collect(),
            };
            if pads.len() != 2 * axes.len() {
                return Err(Error::Invalid("Pad amounts length".into()));
            }
            let mut begin = vec![0i64; rank];
            let mut shape = x.shape.clone();
            for (j, &d) in axes.iter().enumerate() {
                begin[d] = pads[j];
                let n = x.shape[d] as i64 + pads[j] + pads[axes.len() + j];
                shape[d] = usize::try_from(n)
                    .map_err(|_| Error::Invalid("Pad removes too much".into()))?;
            }
            if *mode != PadMode::Constant && x.shape.contains(&0) {
                return Err(Error::Unsupported("GPU Pad of an empty axis".into()));
            }
            let fill = match args.get(2).copied().flatten() {
                Some(v) if v.dtype == x.dtype && v.shape.iter().product::<usize>() == 1 => {
                    v.clone()
                }
                Some(_) => return Err(Error::Invalid("Pad constant".into())),
                None => gpu.constant(&Tensor {
                    shape: vec![],
                    data: Data::F32(vec![*value]).cast(i64::from(x.dtype))?,
                })?,
            };
            // Fold each output coordinate onto the input; `inside` tracks constant fills.
            let mut body = String::from("var at=0u;var inside=true;");
            for d in 0..rank {
                let (n, step) = (
                    x.shape[d] as i64,
                    shape[d + 1..].iter().product::<usize>().max(1),
                );
                let src = format!("(i32(i/{step}u%{}u)-({}i))", shape[d].max(1), begin[d]);
                let folded = match mode {
                    PadMode::Constant => {
                        body += &format!("{{let s={src};if s<0i||s>={n}i {{inside=false;}}");
                        "s".to_owned()
                    }
                    PadMode::Edge => {
                        body += &format!("{{let s=clamp({src},0i,{}i);", n - 1);
                        "s".to_owned()
                    }
                    // Remainders use unsigned operands, offset by a multiple of the
                    // period that keeps them positive; signed `%` misbehaved here.
                    PadMode::Wrap => {
                        let lift = n * (begin[d].abs() / n + 2);
                        body += &format!("{{let s=i32(u32({src}+{lift}i)%{n}u);");
                        "s".to_owned()
                    }
                    PadMode::Reflect if n == 1 => {
                        body += "{let s=0i;";
                        "s".to_owned()
                    }
                    PadMode::Reflect => {
                        let period = 2 * (n - 1);
                        let lift = period * (begin[d].abs() / period + 2);
                        body += &format!(
                            "{{let r=i32(u32({src}+{lift}i)%{period}u);let s=select({period}i-r,r,r<{n}i);"
                        );
                        "s".to_owned()
                    }
                };
                let stride = x.shape[d + 1..].iter().product::<usize>();
                body += &format!("at+=u32(max({folded},0i))*{stride}u;}}");
            }
            body += "dst[i]=select(a1[0],a0[at],inside);";
            Ok(vec![gpu.dispatch_copy(
                &[x, &fill],
                shape,
                &body,
                x.dtype,
            )?])
        }
        _ => Err(Error::Unsupported(format!("GPU {op:?}"))),
    }
}

fn scalar(gpu: &Gpu, x: f32) -> Result<Value> {
    gpu.constant(&Tensor {
        shape: vec![],
        data: Data::F32(vec![x]),
    })
}

/// The same storage seen with another shape.
fn reshaped(v: &Value, shape: Vec<usize>) -> Value {
    let mut out = v.clone();
    out.shape = shape;
    out.known = None;
    out
}

/// Reshape a 3-D (batch, sequence, hidden) input straight to four axes, as the ONNX 1.18
/// definition does (see `attention.rs`).
fn heads(v: &Value, heads: Option<usize>) -> Result<Value> {
    match (v.shape.as_slice(), heads) {
        ([_, _, _, _], _) => Ok(v.clone()),
        (&[b, s, hidden], Some(h)) if h > 0 && hidden % h == 0 => {
            Ok(reshaped(v, vec![b, h, s, hidden / h]))
        }
        _ => Err(Error::Invalid("Attention input rank or head count".into())),
    }
}

fn attention(
    gpu: &Gpu,
    a: &Attention,
    args: &[Option<&Value>],
    outputs: usize,
) -> Result<Vec<Value>> {
    let input = |i: usize| {
        args.get(i)
            .copied()
            .flatten()
            .ok_or_else(|| Error::Invalid(format!("Attention input {i} is missing")))
    };
    let arg = |i: usize| args.get(i).copied().flatten();
    if args.iter().flatten().any(|v| v.dtype != 1 && v.dtype != 9) {
        return Err(Error::Unsupported("GPU Attention requires float32".into()));
    }
    let three_d = input(0)?.shape.len() == 3;
    let q = heads(input(0)?, a.q_heads)?;
    let mut k = heads(input(1)?, a.kv_heads)?;
    let mut v = heads(input(2)?, a.kv_heads)?;
    if let Some(past) = arg(4) {
        k = execute(gpu, &Op::Concat(2), &[past, &k], None)?;
    }
    if let Some(past) = arg(5) {
        v = execute(gpu, &Op::Concat(2), &[past, &v], None)?;
    }
    let (present_key, present_value) = (k.clone(), v.clone());
    let [batch, q_heads, q_len, width] = q.shape[..] else {
        return Err(Error::Invalid("Attention query rank".into()));
    };
    let [_, kv_heads, kv_len, _] = k.shape[..] else {
        return Err(Error::Invalid("Attention key rank".into()));
    };
    if kv_heads == 0 || q_heads % kv_heads != 0 || v.shape[1] != kv_heads {
        return Err(Error::Invalid("Attention head counts".into()));
    }
    if q_heads != kv_heads {
        // The reference tiles whole blocks of key and value heads.
        let repeats = gpu.constant(&Tensor {
            shape: vec![4],
            data: Data::I64(vec![1, (q_heads / kv_heads) as i64, 1, 1]),
        })?;
        k = execute(gpu, &Op::Tile, &[&k, &repeats], None)?;
        v = execute(gpu, &Op::Tile, &[&v, &repeats], None)?;
    }
    let root = a.scale.unwrap_or(1. / (width as f64).sqrt()).sqrt() as f32;
    let root = scalar(gpu, root)?;
    let mul = Op::Binary(Binary::Mul);
    let qs = execute(gpu, &mul, &[&q, &root], None)?;
    let ks = execute(gpu, &mul, &[&k, &root], None)?;
    let kt = execute(
        gpu,
        &Op::Transpose {
            perm: Some(vec![0, 1, 3, 2]),
        },
        &[&ks],
        None,
    )?;
    let raw = execute(gpu, &Op::MatMul, &[&qs, &kt], None)?;
    let bias = match arg(3) {
        Some(mask) if mask.dtype == 9 => {
            let (zero, excluded) = (scalar(gpu, 0.)?, scalar(gpu, f32::NEG_INFINITY)?);
            Some(execute(gpu, &Op::Where, &[mask, &zero, &excluded], None)?)
        }
        Some(mask) => Some(mask.clone()),
        None if a.causal => {
            let values = (0..q_len * kv_len)
                .map(|p| {
                    if p % kv_len > p / kv_len {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
                .collect();
            Some(gpu.constant(&Tensor {
                shape: vec![q_len, kv_len],
                data: Data::F32(values),
            })?)
        }
        None => None,
    };
    if a.causal && arg(3).is_some() {
        return Err(Error::Invalid(
            "Attention takes a mask or is_causal, not both".into(),
        ));
    }
    let biased = match &bias {
        Some(b) => execute(gpu, &Op::Binary(Binary::Add), &[&raw, b], None)?,
        None => raw.clone(),
    };
    let capped = if a.softcap != 0. {
        let inverse = scalar(gpu, (1. / a.softcap) as f32)?;
        let cap = scalar(gpu, a.softcap as f32)?;
        let t = execute(gpu, &mul, &[&biased, &inverse], None)?;
        let t = execute(gpu, &Op::Unary(Unary::Tanh, 0., 0.), &[&t], None)?;
        execute(gpu, &mul, &[&t, &cap], None)?
    } else {
        biased.clone()
    };
    let softmax = Op::Softmax {
        axis: -1,
        log: false,
        flatten: false,
    };
    let weights = execute(gpu, &softmax, &[&capped], None)?;
    let mut y = execute(gpu, &Op::MatMul, &[&weights, &v], None)?;
    if three_d {
        let merged = execute(
            gpu,
            &Op::Transpose {
                perm: Some(vec![0, 2, 1, 3]),
            },
            &[&y],
            None,
        )?;
        let hidden = merged.shape[2] * merged.shape[3];
        y = reshaped(&merged, vec![batch, q_len, hidden]);
    }
    let mut results = vec![y, present_key, present_value];
    if outputs > 3 {
        results.push(match a.qk_output {
            0 => raw,
            1 => biased,
            2 if a.softcap != 0. => capped,
            2 => raw,
            3 => weights,
            m => return Err(Error::Invalid(format!("qk_matmul_output_mode {m}"))),
        });
    }
    results.truncate(outputs);
    Ok(results)
}

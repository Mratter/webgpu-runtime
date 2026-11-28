//! WebGPU versions of operators from `extended.rs`. Attention composes the existing
//! kernels; the other families report as unsupported.
use super::{Gpu, Value};
use crate::{
    Error, Result,
    attention::Attention,
    extended::Extended,
    ir::{Binary, Op, Unary},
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

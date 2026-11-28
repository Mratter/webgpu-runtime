//! Attention (opset 23): scaled dot-product attention with grouped key and value heads,
//! a key and value cache, boolean or additive masks, causal masking, soft capping and the
//! optional QK output, following the ONNX reference implementation in f64.
use crate::{
    Error, Result,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, broadcast_strides, offset},
};

#[derive(Debug, Clone)]
pub struct Attention {
    pub(crate) causal: bool,
    pub(crate) q_heads: Option<usize>,
    pub(crate) kv_heads: Option<usize>,
    /// Which intermediate the fourth output holds: 0 raw scores, 1 with the mask, 2 after
    /// soft capping, 3 after softmax.
    pub(crate) qk_output: i64,
    pub(crate) scale: Option<f64>,
    pub(crate) softcap: f64,
}

pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<Attention>> {
    if n.op != "Attention" || version < 23 {
        return Ok(None);
    }
    check_attributes(
        n,
        &[
            "is_causal",
            "kv_num_heads",
            "q_num_heads",
            "qk_matmul_output_mode",
            "scale",
            "softcap",
            "softmax_precision",
        ],
    )?;
    let heads = |name: &str| -> Result<Option<usize>> {
        attr(n, name, 2)?
            .map(|a| usize::try_from(a.i).map_err(|_| Error::Invalid(format!("Attention {name}"))))
            .transpose()
    };
    Ok(Some(Attention {
        causal: attr(n, "is_causal", 2)?.is_some_and(|a| a.i != 0),
        q_heads: heads("q_num_heads")?,
        kv_heads: heads("kv_num_heads")?,
        qk_output: attr(n, "qk_matmul_output_mode", 2)?.map_or(0, |a| a.i),
        scale: attr(n, "scale", 1)?.map(|a| f64::from(a.f)),
        softcap: f64::from(attr(n, "softcap", 1)?.map_or(0., |a| a.f)),
    }))
}

/// A 4-D tensor of doubles in (batch, heads, sequence, width) order.
struct Heads {
    shape: [usize; 4],
    values: Vec<f64>,
}

impl Heads {
    fn at(&self, b: usize, h: usize, s: usize, w: usize) -> f64 {
        let [_, heads, seq, width] = self.shape;
        self.values[((b * heads + h) * seq + s) * width + w]
    }

    /// Read a 4-D input, or reshape a 3-D (batch, sequence, hidden) input. The function
    /// body that defines Attention in ONNX 1.18 reshapes straight to (batch, heads,
    /// sequence, width) without moving the heads axis, and its fixtures follow it, so the
    /// elements keep their memory order. (Later ONNX releases transpose instead.)
    fn read(t: &Tensor, heads: Option<usize>) -> Result<Self> {
        let Data::F64(values) = t.data.cast(11)? else {
            unreachable!()
        };
        match (t.shape.as_slice(), heads) {
            ([b, h, s, w], _) => Ok(Self {
                shape: [*b, *h, *s, *w],
                values,
            }),
            ([b, s, hidden], Some(h)) if h > 0 && hidden % h == 0 => Ok(Self {
                shape: [*b, h, *s, hidden / h],
                values,
            }),
            _ => Err(Error::Invalid("Attention input rank or head count".into())),
        }
    }

    /// Append `next` along the sequence axis.
    fn concat(self, next: Self) -> Result<Self> {
        let [b, h, s0, w] = self.shape;
        let [b1, h1, s1, w1] = next.shape;
        if (b, h, w) != (b1, h1, w1) {
            return Err(Error::Invalid("Attention cache shape".into()));
        }
        let mut values = Vec::with_capacity(self.values.len() + next.values.len());
        for bh in 0..b * h {
            values.extend_from_slice(&self.values[bh * s0 * w..(bh + 1) * s0 * w]);
            values.extend_from_slice(&next.values[bh * s1 * w..(bh + 1) * s1 * w]);
        }
        Ok(Self {
            shape: [b, h, s0 + s1, w],
            values,
        })
    }

    fn tensor(self, dtype: i32) -> Result<Tensor> {
        Ok(Tensor {
            shape: self.shape.to_vec(),
            data: Data::F64(self.values).cast(i64::from(dtype))?,
        })
    }
}

impl Attention {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        ((3, 6), (1, 4))
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>], outputs: usize) -> Result<Vec<Tensor>> {
        let input = |i| required(args, i, "Attention");
        let (q_in, k_in, v_in) = (input(0)?, input(1)?, input(2)?);
        let dtype = q_in.data.dtype();
        if !matches!(dtype, 1 | 10 | 11) {
            return Err(Error::Unsupported(format!("Attention type {dtype}")));
        }
        let three_d = q_in.shape.len() == 3;
        let q = Heads::read(q_in, self.q_heads)?;
        let mut k = Heads::read(k_in, self.kv_heads)?;
        let mut v = Heads::read(v_in, self.kv_heads)?;
        if let Some(past) = optional(args, 4) {
            k = Heads::read(past, None)?.concat(k)?;
        }
        if let Some(past) = optional(args, 5) {
            v = Heads::read(past, None)?.concat(v)?;
        }
        let [batch, q_heads, q_len, width] = q.shape;
        let [kb, kv_heads, kv_len, kw] = k.shape;
        let [vb, vh, vl, v_width] = v.shape;
        if kb != batch || vb != batch || kw != width || vh != kv_heads || vl != kv_len {
            return Err(Error::Invalid(
                "Attention query, key and value shapes".into(),
            ));
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            return Err(Error::Invalid("Attention head counts".into()));
        }
        // Both operands take the square root of the scale before the product.
        let scale = self.scale.unwrap_or(1. / (width as f64).sqrt()).sqrt();
        let scores_shape = [batch, q_heads, q_len, kv_len];
        let mask = optional(args, 3)
            .map(|m| -> Result<(Vec<f64>, Vec<usize>)> {
                let values = match &m.data {
                    // A false entry excludes the position.
                    Data::Bool(v) => v
                        .iter()
                        .map(|&keep| if keep { 0. } else { f64::NEG_INFINITY })
                        .collect(),
                    _ => match m.data.cast(11)? {
                        Data::F64(v) => v,
                        _ => unreachable!(),
                    },
                };
                Ok((values, broadcast_strides(&m.shape, &scores_shape)?))
            })
            .transpose()?;
        if self.causal && mask.is_some() {
            return Err(Error::Invalid(
                "Attention takes a mask or is_causal, not both".into(),
            ));
        }
        let n = batch * q_heads * q_len * kv_len;
        let mut raw = Vec::with_capacity(n);
        let mut biased = Vec::with_capacity(n);
        let mut capped = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(batch * q_heads * q_len * v_width);
        for b in 0..batch {
            for h in 0..q_heads {
                // The reference tiles the key and value heads, so query head h reads
                // key head h modulo the number of key heads.
                let kh = h % kv_heads;
                for i in 0..q_len {
                    let start = raw.len();
                    for j in 0..kv_len {
                        let dot: f64 = (0..width)
                            .map(|w| q.at(b, h, i, w) * scale * (k.at(b, kh, j, w) * scale))
                            .sum();
                        let bias = match &mask {
                            Some((values, strides)) => {
                                let flat = ((b * q_heads + h) * q_len + i) * kv_len + j;
                                values[offset(flat, &scores_shape, strides)]
                            }
                            // Causal masking aligns the upper left corners of the square.
                            None if self.causal && j > i => f64::NEG_INFINITY,
                            None => 0.,
                        };
                        raw.push(dot);
                        biased.push(dot + bias);
                        let x = dot + bias;
                        capped.push(if self.softcap != 0. {
                            self.softcap * (x / self.softcap).tanh()
                        } else {
                            x
                        });
                    }
                    let row = &capped[start..];
                    let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = row.iter().map(|&x| (x - peak).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    weights.extend(exps.iter().map(|e| e / total));
                    for w in 0..v_width {
                        y.push(
                            (0..kv_len)
                                .map(|j| weights[start + j] * v.at(b, kh, j, w))
                                .sum(),
                        );
                    }
                }
            }
        }
        let mut out = Heads {
            shape: [batch, q_heads, q_len, v_width],
            values: y,
        };
        if three_d {
            // Merge the heads back into the last axis: (batch, sequence, heads * width).
            let mut merged = vec![0.; out.values.len()];
            for (idx, &value) in out.values.iter().enumerate() {
                let (bi, hi, si, wi) = (
                    idx / (q_heads * q_len * v_width),
                    idx / (q_len * v_width) % q_heads,
                    idx / v_width % q_len,
                    idx % v_width,
                );
                merged[(bi * q_len + si) * q_heads * v_width + hi * v_width + wi] = value;
            }
            out.values = merged;
        }
        let mut results = vec![Tensor {
            shape: if three_d {
                vec![batch, q_len, q_heads * v_width]
            } else {
                out.shape.to_vec()
            },
            data: Data::F64(out.values).cast(i64::from(dtype))?,
        }];
        if outputs > 1 {
            results.push(k.tensor(dtype)?);
        }
        if outputs > 2 {
            results.push(v.tensor(dtype)?);
        }
        if outputs > 3 {
            let chosen = match self.qk_output {
                0 => raw,
                1 => biased,
                2 if self.softcap != 0. => capped,
                2 => raw,
                3 => weights,
                m => return Err(Error::Invalid(format!("qk_matmul_output_mode {m}"))),
            };
            results.push(
                Heads {
                    shape: scores_shape,
                    values: chosen,
                }
                .tensor(dtype)?,
            );
        }
        Ok(results)
    }
}

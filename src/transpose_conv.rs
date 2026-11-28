//! ConvTranspose on the CPU, with the padding and output shape rules of the reference.
use crate::{
    Error, Result,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Clone)]
pub struct ConvTranspose {
    auto_pad: Option<bool>,
    dilations: Option<Vec<usize>>,
    group: usize,
    output_padding: Option<Vec<usize>>,
    output_shape: Option<Vec<usize>>,
    pads: Option<Vec<usize>>,
    strides: Option<Vec<usize>>,
}

pub(crate) fn lower(n: &Node) -> Result<Option<ConvTranspose>> {
    if n.op != "ConvTranspose" {
        return Ok(None);
    }
    check_attributes(
        n,
        &[
            "auto_pad",
            "dilations",
            "group",
            "kernel_shape",
            "output_padding",
            "output_shape",
            "pads",
            "strides",
        ],
    )?;
    let list = |name: &str| -> Result<Option<Vec<usize>>> {
        attr(n, name, 7)?
            .map(|a| {
                a.ints
                    .iter()
                    .map(|&v| {
                        usize::try_from(v)
                            .map_err(|_| Error::Invalid(format!("ConvTranspose {name}")))
                    })
                    .collect()
            })
            .transpose()
    };
    Ok(Some(ConvTranspose {
        // Some(true) is SAME_UPPER and Some(false) SAME_LOWER.
        auto_pad: match attr(n, "auto_pad", 3)?.map_or(&b"NOTSET"[..], |a| &a.s) {
            b"NOTSET" | b"VALID" => None,
            b"SAME_UPPER" => Some(true),
            b"SAME_LOWER" => Some(false),
            _ => return Err(Error::Invalid("ConvTranspose auto_pad".into())),
        },
        dilations: list("dilations")?,
        group: usize::try_from(attr(n, "group", 2)?.map_or(1, |a| a.i))
            .map_err(|_| Error::Invalid("ConvTranspose group".into()))?,
        output_padding: list("output_padding")?,
        output_shape: list("output_shape")?,
        pads: list("pads")?,
        strides: list("strides")?,
    }))
}

impl ConvTranspose {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        ((2, 3), (1, 1))
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "ConvTranspose")?;
        let w = required(args, 1, "ConvTranspose")?;
        let ([batch, channels, spatial @ ..], [wc, per_group, kernel @ ..]) =
            (x.shape.as_slice(), w.shape.as_slice())
        else {
            return Err(Error::Invalid("ConvTranspose rank".into()));
        };
        let rank = spatial.len();
        let g = self.group;
        if wc != channels || g == 0 || channels % g != 0 || kernel.len() != rank {
            return Err(Error::Invalid("ConvTranspose channels".into()));
        }
        let ones = vec![1; rank];
        let strides = self.strides.clone().unwrap_or_else(|| ones.clone());
        let dilations = self.dilations.clone().unwrap_or(ones);
        let extra = self.output_padding.clone().unwrap_or_else(|| vec![0; rank]);
        let span = |d: usize| (kernel[d] - 1) * dilations[d] + 1;
        let natural = |d: usize| strides[d] * (spatial[d] - 1) + extra[d] + span(d);
        let (begin, out): (Vec<i64>, Vec<usize>) = match (&self.pads, self.auto_pad) {
            (None, Some(upper)) => {
                let out = self
                    .output_shape
                    .clone()
                    .unwrap_or_else(|| (0..rank).map(|d| spatial[d] * strides[d]).collect());
                let begin = (0..rank)
                    .map(|d| {
                        let total = natural(d) as i64 - out[d] as i64;
                        if upper {
                            total.div_euclid(2)
                        } else {
                            total - total.div_euclid(2)
                        }
                    })
                    .collect();
                (begin, out)
            }
            (pads, _) => {
                let pads = pads.clone().unwrap_or_else(|| vec![0; 2 * rank]);
                let out = match &self.output_shape {
                    Some(s) => s.clone(),
                    None => (0..rank)
                        .map(|d| {
                            (natural(d) as i64 - pads[d] as i64 - pads[rank + d] as i64).max(0)
                                as usize
                        })
                        .collect(),
                };
                ((0..rank).map(|d| pads[d] as i64).collect(), out)
            }
        };
        if out.len() != rank {
            return Err(Error::Invalid("ConvTranspose output_shape rank".into()));
        }
        let (Data::F64(xs), Data::F64(ws)) = (x.data.cast(11)?, w.data.cast(11)?) else {
            unreachable!()
        };
        let filters = per_group * g;
        let mut shape = vec![*batch, filters];
        shape.extend(&out);
        let plane = volume(&out)?;
        let mut y = vec![0f64; batch * filters * plane];
        if let Some(b) = optional(args, 2) {
            let Data::F64(bias) = b.data.cast(11)? else {
                unreachable!()
            };
            for (i, v) in y.iter_mut().enumerate() {
                *v = bias[i / plane % filters];
            }
        }
        let inputs = volume(spatial)?;
        let taps = volume(kernel)?;
        let per = channels / g;
        for n in 0..*batch {
            for c in 0..*channels {
                let group = c / per;
                for i in 0..inputs {
                    let v = xs[(n * channels + c) * inputs + i];
                    for t in 0..taps {
                        // Each input element adds its weighted kernel at stride offsets.
                        let (mut at, mut ok, mut ri, mut rt) = (0usize, true, i, t);
                        let mut position = vec![0; rank];
                        for d in (0..rank).rev() {
                            let (id, kd) = (ri % spatial[d], rt % kernel[d]);
                            ri /= spatial[d];
                            rt /= kernel[d];
                            let o = (id * strides[d] + kd * dilations[d]) as i64 - begin[d];
                            if o < 0 || o >= out[d] as i64 {
                                ok = false;
                            }
                            position[d] = o.max(0) as usize;
                        }
                        if !ok {
                            continue;
                        }
                        for (d, &p) in position.iter().enumerate() {
                            at = at * out[d] + p;
                        }
                        for m in 0..*per_group {
                            let f = group * per_group + m;
                            y[(n * filters + f) * plane + at] +=
                                v * ws[(c * per_group + m) * taps + t];
                        }
                    }
                }
            }
        }
        Ok(vec![Tensor {
            shape,
            data: Data::F64(y).cast(i64::from(x.data.dtype()))?,
        }])
    }
}

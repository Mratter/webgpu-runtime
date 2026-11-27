use crate::{
    Error, Result,
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Default)]
pub enum Padding {
    #[default]
    Explicit,
    Valid,
    SameUpper,
    SameLower,
}

#[derive(Debug)]
pub struct Conv {
    pub kernel: Option<Vec<usize>>,
    pub strides: Option<Vec<usize>>,
    pub dilations: Option<Vec<usize>>,
    pub pads: Option<Vec<usize>>,
    pub groups: usize,
    pub padding: Padding,
}

impl Conv {
    pub fn load(n: &Node) -> Result<Self> {
        let dims = |name: &str| -> Result<Option<Vec<usize>>> {
            attr(n, name, 7)?
                .map(|a| {
                    a.ints
                        .iter()
                        .map(|&v| {
                            usize::try_from(v)
                                .map_err(|_| Error::Invalid(format!("negative Conv {name}")))
                        })
                        .collect()
                })
                .transpose()
        };
        let padding = match attr(n, "auto_pad", 3)?
            .map(|a| a.s.as_slice())
            .unwrap_or(b"NOTSET")
        {
            b"NOTSET" => Padding::Explicit,
            b"VALID" => Padding::Valid,
            b"SAME_UPPER" => Padding::SameUpper,
            b"SAME_LOWER" => Padding::SameLower,
            _ => return Err(Error::Invalid("invalid Conv auto_pad".into())),
        };
        let pads = dims("pads")?;
        if pads.is_some() && !matches!(padding, Padding::Explicit) {
            return Err(Error::Invalid("Conv has both pads and auto_pad".into()));
        }
        let groups = usize::try_from(attr(n, "group", 2)?.map_or(1, |a| a.i))
            .map_err(|_| Error::Invalid("invalid Conv group".into()))?;
        Ok(Self {
            kernel: dims("kernel_shape")?,
            strides: dims("strides")?,
            dilations: dims("dilations")?,
            pads,
            groups,
            padding,
        })
    }

    pub fn run(&self, args: &[&Tensor]) -> Result<Tensor> {
        let (input, weight) = (args[0], args[1]);
        let (Data::F32(x), Data::F32(w)) = (&input.data, &weight.data) else {
            return Err(Error::Unsupported("non-float Conv".into()));
        };
        let ([batch, channels, spatial @ ..], [filters, per_group, kernel @ ..]) =
            (input.shape.as_slice(), weight.shape.as_slice())
        else {
            return Err(Error::Invalid("Conv input rank".into()));
        };
        let rank = spatial.len();
        if rank == 0
            || rank != kernel.len()
            || kernel.contains(&0)
            || self.kernel.as_deref().is_some_and(|k| k != kernel)
        {
            return Err(Error::Invalid("Conv kernel shape".into()));
        }
        if self.groups == 0
            || per_group.checked_mul(self.groups) != Some(*channels)
            || filters % self.groups != 0
        {
            return Err(Error::Invalid("Conv channel groups".into()));
        }
        let bias = match args.get(2) {
            Some(Tensor {
                data: Data::F32(v),
                shape,
            }) if shape.as_slice() == [*filters] => Some(v),
            None => None,
            _ => return Err(Error::Invalid("Conv bias type or shape".into())),
        };
        let strides = self.strides.clone().unwrap_or_else(|| vec![1; rank]);
        let dilations = self.dilations.clone().unwrap_or_else(|| vec![1; rank]);
        let pads = self.pads.clone().unwrap_or_else(|| vec![0; 2 * rank]);
        if strides.len() != rank
            || dilations.len() != rank
            || pads.len() != 2 * rank
            || strides.contains(&0)
            || dilations.contains(&0)
        {
            return Err(Error::Invalid("Conv stride, dilation or padding".into()));
        }
        let mut shape = vec![*batch, *filters];
        let mut starts = Vec::new();
        for d in 0..rank {
            // Wide arithmetic keeps extreme padding and dilation from wrapping a dimension.
            let (input, stride) = (spatial[d] as u128, strides[d] as u128);
            let window = (kernel[d] - 1) as u128 * dilations[d] as u128 + 1;
            let (out, pad) = match self.padding {
                Padding::SameUpper | Padding::SameLower => {
                    let out = input.div_ceil(stride);
                    let total = (out.saturating_sub(1) * stride + window).saturating_sub(input);
                    (
                        out,
                        if matches!(self.padding, Padding::SameLower) {
                            total.div_ceil(2)
                        } else {
                            total / 2
                        },
                    )
                }
                Padding::Valid | Padding::Explicit => {
                    let padded = input + pads[d] as u128 + pads[d + rank] as u128;
                    (
                        if padded < window {
                            0
                        } else {
                            (padded - window) / stride + 1
                        },
                        pads[d] as u128,
                    )
                }
            };
            shape.push(
                usize::try_from(out)
                    .map_err(|_| Error::Invalid("Conv output dimension overflow".into()))?,
            );
            starts.push(pad);
        }
        let output_size = volume(&shape)?;
        let mut out = Vec::with_capacity(output_size);
        if output_size > 0 {
            let plane = volume(spatial)?;
            let window = volume(kernel)?;
            for n in 0..*batch {
                for f in 0..*filters {
                    let group = f / (filters / self.groups);
                    for pos in 0..volume(&shape[2..])? {
                        let mut sum = bias.map_or(0.0, |v| f64::from(v[f]));
                        for tap in 0..window {
                            let (mut p, mut t) = (pos, tap);
                            let (mut source, mut step) = (0, 1);
                            let mut inside = true;
                            for d in (0..rank).rev() {
                                let coord = (p % shape[d + 2]) as u128 * strides[d] as u128
                                    + (t % kernel[d]) as u128 * dilations[d] as u128;
                                if coord < starts[d] || coord - starts[d] >= spatial[d] as u128 {
                                    inside = false;
                                    break;
                                }
                                source += (coord - starts[d]) as usize * step;
                                step *= spatial[d];
                                p /= shape[d + 2];
                                t /= kernel[d];
                            }
                            if inside {
                                for c in 0..*per_group {
                                    let i = (n * channels + group * per_group + c) * plane + source;
                                    let j = (f * per_group + c) * window + tap;
                                    sum += f64::from(x[i]) * f64::from(w[j]);
                                }
                            }
                        }
                        out.push(sum as f32);
                    }
                }
            }
        }
        Ok(Tensor {
            shape,
            data: Data::F32(out),
        })
    }
}

#[test]
fn grouped_dilated_conv_with_bias() {
    let conv = Conv {
        kernel: None,
        strides: None,
        dilations: Some(vec![2]),
        pads: None,
        groups: 2,
        padding: Padding::Valid,
    };
    let x = Tensor {
        shape: vec![1, 2, 3],
        data: Data::F32(vec![1., 2., 4., 3., 4., 5.]),
    };
    let w = Tensor {
        shape: vec![2, 1, 2],
        data: Data::F32(vec![2., 3., 4., 5.]),
    };
    let b = Tensor {
        shape: vec![2],
        data: Data::F32(vec![1., 2.]),
    };
    assert_eq!(
        conv.run(&[&x, &w, &b]).unwrap(),
        Tensor {
            shape: vec![1, 2, 1],
            data: Data::F32(vec![15., 39.])
        }
    );
}

use crate::{
    Error, Result,
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, volume},
};

#[derive(Clone, Debug, Default)]
pub enum Padding {
    #[default]
    Explicit,
    Valid,
    SameUpper,
    SameLower,
}

#[derive(Clone, Debug)]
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

    pub(crate) fn window(&self, spatial: &[usize], kernel: &[usize], ceil: bool) -> Result<Window> {
        let rank = spatial.len();
        if rank == 0 || rank != kernel.len() || kernel.contains(&0) {
            return Err(Error::Invalid("invalid window shape".into()));
        }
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
        let mut shape = Vec::with_capacity(rank);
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
                        if ceil {
                            let extent =
                                (padded as i128 - window as i128).div_euclid(stride as i128);
                            let rem = (padded as i128 - window as i128).rem_euclid(stride as i128);
                            let count = (extent + i128::from(rem != 0) + 1).max(0) as u128;
                            count.min((input + pads[d] as u128).div_ceil(stride))
                        } else if padded < window {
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
        Ok(Window {
            shape,
            starts,
            strides,
            dilations,
        })
    }

    pub fn backward(&self, args: &[&Tensor], wrt: usize) -> Result<Tensor> {
        let [x, w, dy] = args else {
            return Err(Error::Invalid("Conv gradient arity".into()));
        };
        let (Data::F32(xv), Data::F32(wv), Data::F32(gy)) = (&x.data, &w.data, &dy.data) else {
            return Err(Error::Unsupported("Conv gradient dtype".into()));
        };
        let [batch, channels, spatial @ ..] = x.shape.as_slice() else {
            return Err(Error::Invalid("Conv gradient rank".into()));
        };
        let [filters, per, kernel @ ..] = w.shape.as_slice() else {
            return Err(Error::Invalid("Conv weight rank".into()));
        };
        let window = self.window(spatial, kernel, false)?;
        let out = volume(&window.shape)?;
        let plane = volume(spatial)?;
        let taps = volume(kernel)?;
        if dy.shape != [[*batch, *filters].as_slice(), &window.shape].concat()
            || self.groups == 0
            || per.checked_mul(self.groups) != Some(*channels)
            || filters % self.groups != 0
        {
            return Err(Error::Invalid("Conv gradient shapes".into()));
        }
        let shape = if wrt == 0 {
            x.shape.clone()
        } else {
            w.shape.clone()
        };
        let mut grad = vec![0f64; volume(&shape)?];
        for (i, &g) in gy.iter().enumerate() {
            let f = i / out % filters;
            let n = i / out / filters;
            let group = f / (filters / self.groups);
            for tap in 0..taps {
                if let Some((source, _)) = window.source(spatial, kernel, i % out, tap) {
                    for c in 0..*per {
                        let ix = (n * channels + group * per + c) * plane + source;
                        let iw = (f * per + c) * taps + tap;
                        if wrt == 0 {
                            grad[ix] += g as f64 * wv[iw] as f64
                        } else {
                            grad[iw] += g as f64 * xv[ix] as f64
                        }
                    }
                }
            }
        }
        Ok(Tensor {
            shape,
            data: Data::F32(grad.into_iter().map(|v| v as f32).collect()),
        })
    }
    pub fn run(&self, args: &[&Tensor]) -> Result<Tensor> {
        let (input, weight) = (args[0], args[1]);
        // Doubles let the integer convolutions reuse this loop exactly.
        let (x, w) = match (&input.data, &weight.data) {
            (Data::F32(_), Data::F32(_)) | (Data::F64(_), Data::F64(_)) => {
                (input.data.floats()?, weight.data.floats()?)
            }
            _ => return Err(Error::Unsupported("non-float Conv".into())),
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
            Some(b) if b.shape.as_slice() == [*filters] && b.data.dtype() == input.data.dtype() => {
                Some(b.data.floats()?)
            }
            None => None,
            _ => return Err(Error::Invalid("Conv bias type or shape".into())),
        };
        let window_spec = self.window(spatial, kernel, false)?;
        let mut shape = vec![*batch, *filters];
        shape.extend(&window_spec.shape);
        let output_size = volume(&shape)?;
        let mut out = Vec::with_capacity(output_size);
        if output_size > 0 {
            let plane = volume(spatial)?;
            let window = volume(kernel)?;
            for n in 0..*batch {
                for f in 0..*filters {
                    let group = f / (filters / self.groups);
                    for pos in 0..volume(&shape[2..])? {
                        let mut sum = bias.as_ref().map_or(0.0, |v| v.get(f));
                        for tap in 0..window {
                            if let Some((source, _)) = window_spec.source(spatial, kernel, pos, tap)
                            {
                                for c in 0..*per_group {
                                    let i = (n * channels + group * per_group + c) * plane + source;
                                    let j = (f * per_group + c) * window + tap;
                                    sum += x.get(i) * w.get(j);
                                }
                            }
                        }
                        out.push(sum);
                    }
                }
            }
        }
        Ok(Tensor {
            shape,
            data: x.pack(out),
        })
    }
}

pub(crate) struct Window {
    pub shape: Vec<usize>,
    pub(crate) starts: Vec<u128>,
    pub(crate) strides: Vec<usize>,
    pub(crate) dilations: Vec<usize>,
}

impl Window {
    /// Ceil mode can extend the last window beyond the explicitly padded input.
    pub fn padded_taps(
        &self,
        spatial: &[usize],
        kernel: &[usize],
        pads: Option<&[usize]>,
        mut pos: usize,
    ) -> usize {
        let mut count = 1;
        for d in (0..spatial.len()).rev() {
            let start = (pos % self.shape[d]) as u128 * self.strides[d] as u128;
            pos /= self.shape[d];
            let extent = spatial[d] as u128
                + self.starts[d]
                + pads.map_or(0, |v| v[d + spatial.len()]) as u128;
            count *= (extent
                .saturating_sub(start)
                .div_ceil(self.dilations[d] as u128))
            .min(kernel[d] as u128) as usize;
        }
        count
    }
    pub fn source(
        &self,
        spatial: &[usize],
        kernel: &[usize],
        pos: usize,
        tap: usize,
    ) -> Option<(usize, usize)> {
        let rank = spatial.len();
        let (mut p, mut t) = (pos, tap);
        let (mut source, mut step) = (0, 1);
        let mut column = 0;
        for d in (0..rank).rev() {
            let coord = (p % self.shape[d]) as u128 * self.strides[d] as u128
                + (t % kernel[d]) as u128 * self.dilations[d] as u128;
            if coord < self.starts[d] || coord - self.starts[d] >= spatial[d] as u128 {
                return None;
            }
            source += (coord - self.starts[d]) as usize * step;
            step *= spatial[d];
            column = column * spatial[d] + (coord - self.starts[d]) as usize;
            p /= self.shape[d];
            t /= kernel[d];
        }
        Some((source, column))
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

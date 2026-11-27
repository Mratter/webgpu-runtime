use crate::{
    Error, Result,
    reduce::axis,
    tensor::{Data, Tensor, broadcast_strides, offset, volume},
};

fn floats(t: &Tensor) -> Result<&[f32]> {
    if let Data::F32(v) = &t.data {
        Ok(v)
    } else {
        Err(Error::Unsupported("non-float normalization".into()))
    }
}

pub fn layer(
    args: &[&Tensor],
    index: i64,
    epsilon: f32,
    rms: bool,
    outputs: usize,
) -> Result<Vec<Tensor>> {
    let t = args[0];
    let x = floats(t)?;
    let scale = floats(args[1])?;
    let scale_strides = broadcast_strides(&args[1].shape, &t.shape)?;
    let bias = args
        .get(2)
        .map(|b| Ok((floats(b)?, broadcast_strides(&b.shape, &t.shape)?)))
        .transpose()?;
    let d = axis(index, t.shape.len())?;
    let (rows, width) = (volume(&t.shape[..d])?, volume(&t.shape[d..])?);
    let mut means = Vec::new();
    let mut inverse = Vec::new();
    let mut y = Vec::with_capacity(x.len());
    for r in 0..rows {
        let start = r * width;
        let row = &x[start..start + width];
        let mean = if rms {
            0.0
        } else {
            (row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64) as f32
        };
        let variance = (row
            .iter()
            .map(|&v| f64::from((v - mean) * (v - mean)))
            .sum::<f64>()
            / width as f64) as f32;
        let inv = 1.0 / (variance + epsilon).sqrt();
        if outputs >= 2 {
            means.push(mean);
        }
        if outputs >= 3 {
            inverse.push(inv);
        }
        for (j, &value) in row.iter().enumerate() {
            let i = start + j;
            let normalized = (value - mean) * inv;
            let shifted = bias
                .as_ref()
                .map_or(0.0, |(v, strides): &(&[f32], Vec<usize>)| {
                    v[offset(i, &t.shape, strides)]
                });
            y.push(normalized * scale[offset(i, &t.shape, &scale_strides)] + shifted);
        }
    }
    let mut out = vec![Tensor {
        shape: t.shape.clone(),
        data: Data::F32(y),
    }];
    let mut shape = t.shape.clone();
    shape[d..].fill(1);
    if outputs >= 2 {
        out.push(Tensor {
            shape: shape.clone(),
            data: Data::F32(means),
        });
    }
    if outputs >= 3 {
        out.push(Tensor {
            shape,
            data: Data::F32(inverse),
        });
    }
    Ok(out)
}

pub fn batch(args: &[&Tensor], epsilon: f32, momentum: f32, train: bool) -> Result<Vec<Tensor>> {
    let t = args[0];
    let x = floats(t)?;
    if t.shape.is_empty() {
        return Err(Error::Invalid(
            "BatchNormalization requires a batch axis".into(),
        ));
    }
    let channels = t.shape.get(1).copied().unwrap_or(1);
    let inner = volume(t.shape.get(2..).unwrap_or(&[]))?;
    let count = t.shape[0]
        .checked_mul(inner)
        .ok_or_else(|| Error::Invalid("batch size overflow".into()))?;
    if args[1..].iter().any(|p| p.shape != [channels]) {
        return Err(Error::Invalid("BatchNormalization parameter shape".into()));
    }
    let (scale, bias, mean, var) = (
        floats(args[1])?,
        floats(args[2])?,
        floats(args[3])?,
        floats(args[4])?,
    );
    let channel = |i: usize| (i / inner) % channels;
    let mut m = mean.to_vec();
    let mut v = var.to_vec();
    if train {
        let mut sums = vec![0.0f64; channels];
        for (i, &value) in x.iter().enumerate() {
            sums[channel(i)] += f64::from(value);
        }
        for (c, &sum) in sums.iter().enumerate() {
            m[c] = (sum / count as f64) as f32;
        }
        sums.fill(0.0);
        for (i, &value) in x.iter().enumerate() {
            let c = channel(i);
            sums[c] += f64::from(value - m[c]).powi(2);
        }
        for (c, &sum) in sums.iter().enumerate() {
            v[c] = (sum / count as f64) as f32;
        }
    }
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let c = channel(i);
            (value - m[c]) / (v[c] + epsilon).sqrt() * scale[c] + bias[c]
        })
        .collect();
    let mut outputs = vec![Tensor {
        shape: t.shape.clone(),
        data: Data::F32(y),
    }];
    if train {
        for (old, new) in [(mean, m), (var, v)] {
            let updated = old
                .iter()
                .zip(new)
                .map(|(&a, b)| momentum * a + (1.0 - momentum) * b)
                .collect();
            outputs.push(Tensor {
                shape: vec![channels],
                data: Data::F32(updated),
            });
        }
    }
    Ok(outputs)
}

#[test]
fn layer_optional_statistics_have_reduced_shape() {
    let x = Tensor {
        shape: vec![1, 2],
        data: Data::F32(vec![2., 4.]),
    };
    let scale = Tensor {
        shape: vec![],
        data: Data::F32(vec![1.]),
    };
    let y = layer(&[&x, &scale], -1, 0.0, false, 3).unwrap();
    assert_eq!(y[0].data, Data::F32(vec![-1., 1.]));
    assert_eq!(
        y[1],
        Tensor {
            shape: vec![1, 1],
            data: Data::F32(vec![3.])
        }
    );
    assert_eq!(y[2].data, Data::F32(vec![1.]));
}

pub fn instance(args: &[&Tensor], eps: f32) -> Result<Tensor> {
    let t = args[0];
    let x = floats(t)?;
    let [_, c, spatial @ ..] = t.shape.as_slice() else {
        return Err(Error::Invalid("InstanceNormalization rank".into()));
    };
    if spatial.is_empty() || args[1].shape != [*c] || args[2].shape != [*c] {
        return Err(Error::Invalid("InstanceNormalization shape".into()));
    }
    let (s, b) = (floats(args[1])?, floats(args[2])?);
    let width = volume(spatial)?;
    let mut y = Vec::with_capacity(x.len());
    for (j, row) in x.chunks(width.max(1)).enumerate() {
        let mean = row.iter().map(|&x| x as f64).sum::<f64>() / width as f64;
        let var = row.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / width as f64;
        let factor = s[j % c] as f64 / (var + eps as f64).sqrt();
        y.extend(
            row.iter()
                .map(|&x| ((x as f64 - mean) * factor + b[j % c] as f64) as f32),
        );
    }
    Ok(Tensor {
        shape: t.shape.clone(),
        data: Data::F32(y),
    })
}

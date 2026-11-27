use crate::{
    Error, Result,
    conv::Conv,
    tensor::{Data, Tensor, volume},
};

pub(crate) fn pool(
    x: &Tensor,
    spec: &Conv,
    max: bool,
    global: bool,
    ceil: bool,
    include_pad: bool,
    columns: bool,
    indices: bool,
) -> Result<Vec<Tensor>> {
    let [n, c, spatial @ ..] = x.shape.as_slice() else {
        return Err(Error::Invalid("pool rank".into()));
    };
    let kernel = if global {
        spatial
    } else {
        spec.kernel
            .as_deref()
            .ok_or_else(|| Error::Invalid("missing pooling kernel".into()))?
    };
    let window = spec.window(spatial, kernel, ceil)?;
    let shape = [[*n, *c].as_slice(), &window.shape].concat();
    let size = volume(&shape)?;
    let output_plane = volume(&window.shape)?;
    let input_plane = volume(spatial)?;
    let taps = volume(kernel)?;
    let mut values = Vec::with_capacity(size);
    let mut locations = Vec::new();
    let data = match &x.data {
        Data::F32(v) => v,
        _ => return Err(Error::Unsupported("pool input type".into())),
    };
    for i in 0..size {
        let base = i / output_plane * input_plane;
        let mut best = f32::NEG_INFINITY;
        let mut index = 0;
        let mut sum = 0.0;
        let mut count = 0;
        for tap in 0..taps {
            if let Some((offset, column)) = window.source(spatial, kernel, i % output_plane, tap) {
                let v = data[base + offset];
                if count == 0 || v > best {
                    best = v;
                    index = base + if columns { column } else { offset };
                }
                sum += f64::from(v);
                count += 1;
            }
        }
        values.push(if max {
            best
        } else {
            let divisor = if include_pad
                && ceil
                && matches!(
                    spec.padding,
                    crate::conv::Padding::Explicit | crate::conv::Padding::Valid
                ) {
                window.padded_taps(spatial, kernel, spec.pads.as_deref(), i % output_plane)
            } else if include_pad {
                taps
            } else {
                count
            };
            (sum / divisor as f64) as f32
        });
        if indices {
            locations.push(index as i64);
        }
    }
    let mut out = vec![Tensor {
        shape: shape.clone(),
        data: Data::F32(values),
    }];
    if indices {
        out.push(Tensor {
            shape,
            data: Data::I64(locations),
        });
    }
    Ok(out)
}

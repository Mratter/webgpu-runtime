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
    let data = x.data.floats()?;
    for i in 0..size {
        let base = i / output_plane * input_plane;
        let mut best = f64::NEG_INFINITY;
        let mut index = 0;
        let mut sum = 0.0;
        let mut count = 0;
        for tap in 0..taps {
            if let Some((offset, column)) = window.source(spatial, kernel, i % output_plane, tap) {
                let v = data.get(base + offset);
                if count == 0 || v > best {
                    best = v;
                    index = base + if columns { column } else { offset };
                }
                sum += v;
                count += 1;
            }
        }
        values.push(if max {
            best
        } else {
            let divisor = divisor(
                spec,
                &window,
                spatial,
                kernel,
                i % output_plane,
                ceil,
                include_pad,
                count,
            )?;
            sum / divisor as f64
        });
        if indices {
            locations.push(index as i64);
        }
    }
    let mut out = vec![Tensor {
        shape: shape.clone(),
        data: data.pack(values),
    }];
    if indices {
        out.push(Tensor {
            shape,
            data: Data::I64(locations),
        });
    }
    Ok(out)
}

fn divisor(
    spec: &Conv,
    window: &crate::conv::Window,
    spatial: &[usize],
    kernel: &[usize],
    pos: usize,
    ceil: bool,
    pad: bool,
    valid: usize,
) -> Result<usize> {
    if !pad {
        return Ok(valid);
    }
    if ceil
        && matches!(
            spec.padding,
            crate::conv::Padding::Explicit | crate::conv::Padding::Valid
        )
    {
        Ok(window.padded_taps(spatial, kernel, spec.pads.as_deref(), pos))
    } else {
        volume(kernel)
    }
}

pub(crate) struct PoolAdjoint {
    pub starts: Vec<u32>,
    pub positions: Vec<u32>,
    pub fractions: Vec<f32>,
}

impl PoolAdjoint {
    pub fn new(
        spec: &Conv,
        spatial: &[usize],
        global: bool,
        ceil: bool,
        pad: bool,
    ) -> Result<Self> {
        let kernel = if global {
            spatial
        } else {
            spec.kernel
                .as_deref()
                .ok_or_else(|| Error::Invalid("pool kernel".into()))?
        };
        let window = spec.window(spatial, kernel, ceil)?;
        let input = volume(spatial)?;
        let output = volume(&window.shape)?;
        if input >= u32::MAX as usize || output >= u32::MAX as usize {
            return Err(Error::Unsupported("pool adjoint index range".into()));
        }
        let mut edges = vec![Vec::new(); input];
        let mut fractions = Vec::with_capacity(output);
        let taps = volume(kernel)?;
        for pos in 0..output {
            let mut count = 0;
            for tap in 0..taps {
                if let Some((src, _)) = window.source(spatial, kernel, pos, tap) {
                    edges[src].push(pos as u32);
                    count += 1;
                }
            }
            fractions
                .push(1. / divisor(spec, &window, spatial, kernel, pos, ceil, pad, count)? as f32);
        }
        let mut starts = vec![0];
        let mut positions = Vec::new();
        for row in edges {
            positions.extend(row);
            starts.push(
                u32::try_from(positions.len())
                    .map_err(|_| Error::Unsupported("pool adjoint edge count".into()))?,
            );
        }
        Ok(Self {
            starts,
            positions,
            fractions,
        })
    }
}

pub(crate) fn backward(
    x: &Tensor,
    g: &Tensor,
    spec: &Conv,
    max: bool,
    global: bool,
    ceil: bool,
    pad: bool,
) -> Result<Tensor> {
    let [_, _, spatial @ ..] = x.shape.as_slice() else {
        return Err(Error::Invalid("pool adjoint rank".into()));
    };
    let plan = PoolAdjoint::new(spec, spatial, global, ceil, pad)?;
    let winner = if max {
        let out = pool(x, spec, true, global, ceil, pad, false, true)?
            .pop()
            .unwrap();
        let Data::I64(ids) = out.data else {
            unreachable!()
        };
        Some(ids)
    } else {
        None
    };
    let Data::F32(dy) = &g.data else {
        return Err(Error::Unsupported("pool gradient dtype".into()));
    };
    let width = volume(spatial)?;
    let out = plan.fractions.len();
    let mut dx = vec![0.; volume(&x.shape)?];
    for (i, v) in dx.iter_mut().enumerate() {
        let p = i % width;
        let base = i / width * out;
        for &j in &plan.positions[plan.starts[p] as usize..plan.starts[p + 1] as usize] {
            let j = j as usize;
            if let Some(ids) = &winner {
                if ids[base + j] == i as i64 {
                    *v += dy[base + j];
                }
            } else {
                *v += dy[base + j] * plan.fractions[j];
            }
        }
    }
    Ok(Tensor {
        shape: x.shape.clone(),
        data: Data::F32(dx),
    })
}

#[test]
fn pooling_preserves_double_precision_and_half_indices() {
    let spec = Conv {
        kernel: Some(vec![2]),
        ..Conv::load(&crate::onnx::Node::default()).unwrap()
    };
    let x = Tensor {
        shape: vec![1, 1, 2],
        data: Data::F64(vec![1., 1. + 1e-10]),
    };
    let outputs = pool(&x, &spec, false, false, false, false, false, false).unwrap();
    let Data::F64(v) = &outputs[0].data else {
        panic!("pool dtype")
    };
    assert!((v[0] - 1. - 5e-11).abs() < 1e-15);
    let values = vec![half::f16::from_f32(-2.), half::f16::ONE];
    let x = Tensor {
        shape: vec![1, 1, 2],
        data: Data::F16(values),
    };
    let outputs = pool(&x, &spec, true, false, false, false, false, true).unwrap();
    assert_eq!(outputs[0].data, Data::F16(vec![half::f16::ONE]));
    assert_eq!(outputs[1].data, Data::I64(vec![1]));
}

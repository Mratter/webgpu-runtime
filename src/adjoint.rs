use crate::{
    Error, Result,
    ir::Op,
    tensor::{Data, Tensor, volume},
};

/// Apply a layout operator to source offsets and group output positions by their source.
/// Each GPU invocation can sum one group without floating-point atomics.
pub(crate) fn reverse_indices(
    op: &Op,
    shape: &[usize],
    metadata: &[&Tensor],
    grad_shape: &[usize],
) -> Result<(Vec<u32>, Vec<u32>)> {
    let size = volume(shape)?;
    let count = volume(grad_shape)?;
    if size >= u32::MAX as usize || count >= u32::MAX as usize {
        return Err(Error::Unsupported("gradient index range".into()));
    }
    let grid = Tensor {
        shape: shape.to_vec(),
        data: Data::I64((0..size as i64).collect()),
    };
    let mut args = vec![&grid];
    args.extend_from_slice(metadata);
    let map = crate::cpu::evaluate(op, &args)?;
    if map.shape != grad_shape {
        return Err(Error::Invalid("index adjoint shape".into()));
    }
    let Data::I64(ids) = map.data else {
        return Err(Error::Invalid("index adjoint layout".into()));
    };
    let mut starts = vec![0u32; size + 1];
    for &i in &ids {
        starts[i as usize + 1] += 1;
    }
    for i in 0..size {
        starts[i + 1] += starts[i];
    }
    let mut cursor = starts[..size].to_vec();
    let mut positions = vec![0; count];
    for (j, i) in ids.into_iter().enumerate() {
        let at = &mut cursor[i as usize];
        positions[*at as usize] = j as u32;
        *at += 1;
    }
    Ok((starts, positions))
}

pub(crate) fn index_gradient(op: &Op, shape: &[usize], args: &[&Tensor]) -> Result<Tensor> {
    let g = args[0];
    let Data::F32(v) = &g.data else {
        return Err(Error::Unsupported("gradient dtype".into()));
    };
    let (starts, positions) = reverse_indices(op, shape, &args[1..], &g.shape)?;
    let dx = starts
        .windows(2)
        .map(|w| {
            positions[w[0] as usize..w[1] as usize]
                .iter()
                .map(|&i| v[i as usize])
                .sum()
        })
        .collect();
    Ok(Tensor {
        shape: shape.to_vec(),
        data: Data::F32(dx),
    })
}

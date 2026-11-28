use crate::{
    Error, Result,
    reduce::axis,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
};

/// Axes for Squeeze and Unsqueeze. The reference accepts a scalar for one axis.
pub fn axes_vector(t: &Tensor) -> Result<&[i64]> {
    match &t.data {
        Data::I64(v) if t.shape.is_empty() => Ok(v),
        _ => int_vector(t),
    }
}

pub fn int_vector(t: &Tensor) -> Result<&[i64]> {
    if let Data::I64(v) = &t.data
        && t.shape.len() == 1
    {
        return Ok(v);
    }
    Err(Error::Invalid("expected an int64 vector".into()))
}

pub fn slice_shape(shape: &[usize], start: i64, end: i64) -> Tensor {
    let rank = shape.len() as i64;
    let clamp = |i: i64| {
        if i < 0 {
            (rank + i).max(0) as usize
        } else {
            i.min(rank) as usize
        }
    };
    let (start, end) = (clamp(start), clamp(end));
    let dims = shape[start..end.max(start)]
        .iter()
        .map(|&n| n as i64)
        .collect::<Vec<_>>();
    Tensor {
        shape: vec![dims.len()],
        data: Data::I64(dims),
    }
}

pub fn reshape(old: &[usize], requested: &[i64], allow_zero: bool) -> Result<Vec<usize>> {
    let mut infer = None;
    let mut out = Vec::with_capacity(requested.len());
    for (d, &dim) in requested.iter().enumerate() {
        out.push(match dim {
            -1 if infer.is_none() => {
                infer = Some(d);
                1
            }
            0 if !allow_zero => *old
                .get(d)
                .ok_or_else(|| Error::Invalid("reshape zero outside input rank".into()))?,
            n => usize::try_from(n)
                .map_err(|_| Error::Invalid("invalid reshape dimension".into()))?,
        });
    }
    let size = volume(old)?;
    let known = volume(&out)?;
    if let Some(d) = infer {
        if known == 0 || !size.is_multiple_of(known) {
            return Err(Error::Invalid(
                "ambiguous or nonintegral inferred dimension".into(),
            ));
        }
        out[d] = size / known;
    } else if known != size {
        return Err(Error::Invalid("reshape changes element count".into()));
    }
    Ok(out)
}

pub fn squeeze(shape: &[usize], axes: Option<&[i64]>, insert: bool) -> Result<Vec<usize>> {
    if axes.is_none() && !insert {
        return Ok(shape.iter().copied().filter(|&n| n != 1).collect());
    }
    let axes = axes.ok_or_else(|| Error::Invalid("unsqueeze needs axes".into()))?;
    let rank = shape.len() + if insert { axes.len() } else { 0 };
    let mut mask = vec![false; rank];
    for &a in axes {
        let i = axis(a, rank)?;
        if mask[i] || (!insert && shape[i] != 1) {
            return Err(Error::Invalid(
                "duplicate axis or non-singleton squeeze".into(),
            ));
        }
        mask[i] = true;
    }
    let mut out = Vec::new();
    if insert {
        let mut dims = shape.iter();
        for flag in mask {
            out.push(if flag { 1 } else { *dims.next().unwrap() });
        }
    } else {
        out.extend(
            shape
                .iter()
                .zip(mask)
                .filter_map(|(&n, flag)| (!flag).then_some(n)),
        );
    }
    Ok(out)
}

fn reindex(t: &Tensor, shape: Vec<usize>, strides: &[usize]) -> Result<Tensor> {
    let indices = (0..volume(&shape)?).map(|i| offset(i, &shape, strides));
    let data = t.data.select(indices);
    Ok(Tensor { shape, data })
}

pub fn transpose(t: &Tensor, perm: Option<&[i64]>) -> Result<Tensor> {
    let (shape, strides) = transpose_layout(&t.shape, perm)?;
    reindex(t, shape, &strides)
}

pub(crate) fn transpose_layout(
    input: &[usize],
    perm: Option<&[i64]>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let rank = input.len();
    let reverse;
    let perm = if let Some(p) = perm {
        p
    } else {
        reverse = (0..rank as i64).rev().collect::<Vec<_>>();
        &reverse
    };
    if perm.len() != rank {
        return Err(Error::Invalid("transpose permutation length".into()));
    }
    let source = broadcast_strides(input, input)?;
    let mut used = vec![false; rank];
    let mut shape = Vec::new();
    let mut strides = Vec::new();
    for &d in perm {
        let i = usize::try_from(d)
            .ok()
            .filter(|&i| i < rank)
            .ok_or_else(|| Error::Invalid("invalid permutation".into()))?;
        if used[i] {
            return Err(Error::Invalid("repeated permutation axis".into()));
        }
        used[i] = true;
        shape.push(input[i]);
        strides.push(source[i]);
    }
    Ok((shape, strides))
}

pub fn concat(args: &[&Tensor], index: i64) -> Result<Tensor> {
    let first = args[0];
    let axis = axis(index, first.shape.len())?;
    let mut shape = first.shape.clone();
    shape[axis] = 0;
    for t in args {
        if t.data.dtype() != first.data.dtype()
            || t.shape.len() != shape.len()
            || t.shape[..axis] != shape[..axis]
            || t.shape[axis + 1..] != shape[axis + 1..]
        {
            return Err(Error::Invalid(
                "Concat requires matching types and non-axis dimensions".into(),
            ));
        }
        shape[axis] = shape[axis]
            .checked_add(t.shape[axis])
            .ok_or_else(|| Error::Invalid("Concat axis overflow".into()))?;
    }
    let mut data = first.data.select(std::iter::empty());
    if volume(&shape)? > 0 {
        let inner = volume(&shape[axis + 1..])?;
        for i in 0..volume(&shape[..axis])? {
            for t in args {
                let width = t.shape[axis] * inner;
                data.extend_slice(&t.data, i * width..(i + 1) * width)?;
            }
        }
    }
    Ok(Tensor { shape, data })
}

pub fn gather(t: &Tensor, indices: &Tensor, index: i64, elements: bool) -> Result<Tensor> {
    let d = axis(index, t.shape.len())?;
    let values = match &indices.data {
        Data::I32(v) => v.iter().map(|&i| i64::from(i)).collect(),
        Data::I64(v) => v.clone(),
        _ => {
            return Err(Error::Invalid(
                "Gather indices must be int32 or int64".into(),
            ));
        }
    };
    let indices_flat = values
        .into_iter()
        .map(|i| axis(i, t.shape[d]))
        .collect::<Result<Vec<_>>>()?;
    if elements {
        if t.shape.len() != indices.shape.len()
            || t.shape
                .iter()
                .zip(&indices.shape)
                .enumerate()
                .any(|(i, (a, b))| i != d && b > a)
        {
            return Err(Error::Invalid("GatherElements indices shape".into()));
        }
        let mut strides = broadcast_strides(&t.shape, &t.shape)?;
        let step = strides[d];
        strides[d] = 0;
        let mapped = indices_flat
            .iter()
            .enumerate()
            .map(|(i, &index)| offset(i, &indices.shape, &strides) + index * step);
        return Ok(Tensor {
            shape: indices.shape.clone(),
            data: t.data.select(mapped),
        });
    }
    let mut shape = t.shape[..d].to_vec();
    shape.extend(&indices.shape);
    shape.extend(&t.shape[d + 1..]);
    let inner = volume(&t.shape[d + 1..])?;
    let mapped = (0..volume(&shape)?).map(|i| {
        let slot = i / inner;
        (slot / indices_flat.len() * t.shape[d] + indices_flat[slot % indices_flat.len()]) * inner
            + i % inner
    });
    Ok(Tensor {
        shape,
        data: t.data.select(mapped),
    })
}

pub fn expand(t: &Tensor, target: &Tensor) -> Result<Tensor> {
    let requested = int_vector(target)?
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| Error::Invalid("negative expand dimension".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let shape = broadcast(&t.shape, &requested)?;
    let strides = broadcast_strides(&t.shape, &shape)?;
    reindex(t, shape, &strides)
}

#[test]
fn reshape_infers_and_rejects_ambiguous_zero() {
    assert_eq!(reshape(&[3, 2], &[0, -1], false).unwrap(), [3, 2]);
    assert!(reshape(&[0, 2], &[0, -1], true).is_err());
    assert!(reshape(&[3], &[2, -1], false).is_err());
    assert_eq!(
        squeeze(&[2, 3], Some(&[-1, 0]), true).unwrap(),
        [1, 2, 3, 1]
    );
}

pub(crate) fn resize_shape(input: &[usize], sizes: &[i64]) -> Result<Vec<usize>> {
    if input.len() != sizes.len() {
        return Err(Error::Invalid("Resize sizes rank".into()));
    }
    input
        .iter()
        .zip(sizes)
        .map(|(&d, &s)| {
            usize::try_from(s)
                .ok()
                .filter(|&n| n == 0 || d > 0)
                .ok_or_else(|| Error::Invalid("Resize dimension".into()))
        })
        .collect()
}

pub(crate) fn resize_nearest(x: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    let shape = resize_shape(&x.shape, sizes)?;
    let strides = broadcast_strides(&x.shape, &x.shape)?;
    let map = (0..volume(&shape)?).map(|mut i| {
        let mut at = 0;
        for d in (0..shape.len()).rev() {
            let coord = ((i % shape[d]) as u128 * x.shape[d] as u128 / shape[d] as u128) as usize;
            at += coord * strides[d];
            i /= shape[d];
        }
        at
    });
    Ok(Tensor {
        data: x.data.select(map),
        shape,
    })
}

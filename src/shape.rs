use crate::{
    Error, Result,
    reduce::axis,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
};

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
    let rank = t.shape.len();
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
    let source = broadcast_strides(&t.shape, &t.shape)?;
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
        shape.push(t.shape[i]);
        strides.push(source[i]);
    }
    reindex(t, shape, &strides)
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

use crate::{
    Error, Result,
    reduce::axis,
    shape::int_vector,
    tensor::{Data, Tensor, volume},
};

// ONNX function expansions also pass one-element vectors as scalar arguments.
fn scalar_argument(shape: &[usize]) -> bool {
    matches!(shape, [] | [1])
}

pub fn trilu(t: &Tensor, k: Option<&Tensor>, upper: bool) -> Result<Tensor> {
    let [.., rows, cols] = t.shape.as_slice() else {
        return Err(Error::Invalid("Trilu requires rank >= 2".into()));
    };
    let k = match k {
        None => 0,
        Some(Tensor {
            shape,
            data: Data::I64(v),
        }) if scalar_argument(shape) => v[0],
        _ => {
            return Err(Error::Invalid(
                "Trilu diagonal must be an int64 scalar".into(),
            ));
        }
    };
    let mask = |i: usize| {
        let diag = (i % cols) as i128 - (i / cols % rows) as i128;
        if upper {
            diag >= i128::from(k)
        } else {
            diag <= i128::from(k)
        }
    };
    fn masked<T: Clone + Default>(values: &[T], mask: impl Fn(usize) -> bool) -> Vec<T> {
        values
            .iter()
            .enumerate()
            .map(|(i, x)| if mask(i) { x.clone() } else { T::default() })
            .collect()
    }
    let data = match &t.data {
        Data::F32(v) => Data::F32(masked(v, mask)),
        Data::F16(v) => Data::F16(masked(v, mask)),
        Data::F64(v) => Data::F64(masked(v, mask)),
        Data::I64(v) => Data::I64(masked(v, mask)),
        Data::I32(v) => Data::I32(masked(v, mask)),
        Data::U8(v) => Data::U8(masked(v, mask)),
        Data::I8(v) => Data::I8(masked(v, mask)),
        Data::U16(v) => Data::U16(masked(v, mask)),
        Data::I16(v) => Data::I16(masked(v, mask)),
        Data::U32(v) => Data::U32(masked(v, mask)),
        Data::U64(v) => Data::U64(masked(v, mask)),
        Data::Strings(v) => Data::Strings(masked(v, mask)),
        Data::Small(k, v) => Data::Small(*k, masked(v, mask)),
        Data::Bool(v) => Data::Bool(masked(v, mask)),
    };
    Ok(Tensor {
        shape: t.shape.clone(),
        data,
    })
}

pub(crate) fn split_lengths(
    width: usize,
    lengths: Option<&[i64]>,
    outputs: usize,
    allow_tail: bool,
) -> Result<Vec<usize>> {
    if outputs == 0 {
        return Err(Error::Invalid("no Split outputs".into()));
    }
    let lengths = if let Some(lengths) = lengths {
        if lengths.len() != outputs {
            return Err(Error::Invalid("Split length count".into()));
        }
        lengths
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| Error::Invalid("negative split size".into())))
            .collect::<Result<Vec<_>>>()?
    } else {
        if !allow_tail && !width.is_multiple_of(outputs) {
            return Err(Error::Invalid("uneven equal split".into()));
        }
        let chunk = width.div_ceil(outputs);
        let last = chunk
            .checked_mul(outputs - 1)
            .and_then(|prefix| width.checked_sub(prefix))
            .ok_or_else(|| Error::Invalid("too many Split chunks".into()))?;
        let mut sizes = vec![chunk; outputs];
        sizes[outputs - 1] = last;
        sizes
    };
    if lengths
        .iter()
        .try_fold(0usize, |prev, &n| prev.checked_add(n))
        != Some(width)
    {
        return Err(Error::Invalid(
            "Split lengths do not sum to dimension".into(),
        ));
    }
    Ok(lengths)
}

pub fn split(
    t: &Tensor,
    axis_index: i64,
    lengths: Option<&[i64]>,
    outputs: usize,
    allow_tail: bool,
) -> Result<Vec<Tensor>> {
    let d = axis(axis_index, t.shape.len())?;
    let width = t.shape[d];
    let lengths = split_lengths(width, lengths, outputs, allow_tail)?;
    let inner = volume(&t.shape[d + 1..])?;
    let mut start = 0;
    let mut out = Vec::new();
    for n in lengths {
        let mut shape = t.shape.clone();
        shape[d] = n;
        let size = volume(&shape)?;
        let map = (0..size).map(|i| {
            let pos = i / inner;
            (pos / n * width + start + pos % n) * inner + i % inner
        });
        out.push(Tensor {
            data: t.data.select(map),
            shape,
        });
        start += n;
    }
    Ok(out)
}

pub fn tile(t: &Tensor, repeats: &Tensor) -> Result<Tensor> {
    let repeats = int_vector(repeats)?;
    if repeats.len() != t.shape.len() {
        return Err(Error::Invalid("Tile repeats rank".into()));
    }
    let shape = t
        .shape
        .iter()
        .zip(repeats)
        .map(|(&n, &r)| {
            usize::try_from(r)
                .ok()
                .and_then(|r| n.checked_mul(r))
                .ok_or_else(|| Error::Invalid("Tile dimension overflow or negative repeat".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let map = (0..volume(&shape)?).map(|mut i| {
        let (mut at, mut stride) = (0, 1);
        for d in (0..shape.len()).rev() {
            at += (i % shape[d] % t.shape[d]) * stride;
            stride *= t.shape[d];
            i /= shape[d];
        }
        at
    });
    let data = t.data.select(map);
    Ok(Tensor { shape, data })
}

pub fn arg_extreme(t: &Tensor, index: i64, keep: bool, last: bool, max: bool) -> Result<Tensor> {
    let d = axis(index, t.shape.len())?;
    let width = t.shape[d];
    if width == 0 {
        return Err(Error::Invalid("arg reduction over empty axis".into()));
    }
    let step = volume(&t.shape[d + 1..])?;
    let mut shape = t.shape.clone();
    if keep {
        shape[d] = 1;
    } else {
        shape.remove(d);
    }
    fn best<T: PartialOrd>(
        data: &[T],
        base: usize,
        width: usize,
        step: usize,
        last: bool,
        max: bool,
    ) -> i64 {
        let mut best = 0;
        for i in 1..width {
            let a = &data[base + i * step];
            let b = &data[base + best * step];
            if (max && a > b) || (!max && a < b) || (last && a == b) {
                best = i;
            }
        }
        best as i64
    }
    let out = (0..volume(&shape)?)
        .map(|i| {
            let base = i / step * width * step + i % step;
            match &t.data {
                Data::F32(v) => best(v, base, width, step, last, max),
                Data::F16(v) => best(v, base, width, step, last, max),
                Data::F64(v) => best(v, base, width, step, last, max),
                Data::I64(v) => best(v, base, width, step, last, max),
                Data::I32(v) => best(v, base, width, step, last, max),
                Data::U8(v) => best(v, base, width, step, last, max),
                Data::I8(v) => best(v, base, width, step, last, max),
                Data::U16(v) => best(v, base, width, step, last, max),
                Data::I16(v) => best(v, base, width, step, last, max),
                Data::U32(v) => best(v, base, width, step, last, max),
                Data::U64(v) => best(v, base, width, step, last, max),
                Data::Strings(v) => best(v, base, width, step, last, max),
                Data::Small(k, v) => best(
                    &v.iter()
                        .map(|&x| crate::small::decode(*k, x))
                        .collect::<Vec<_>>(),
                    base,
                    width,
                    step,
                    last,
                    max,
                ),
                Data::Bool(v) => best(v, base, width, step, last, max),
            }
        })
        .collect();
    Ok(Tensor {
        shape,
        data: Data::I64(out),
    })
}

fn integer_range(start: i64, end: i64, delta: i64) -> Result<impl ExactSizeIterator<Item = i64>> {
    if delta == 0 {
        return Err(Error::Invalid("Range step is zero".into()));
    }
    let delta = i128::from(delta);
    let distance = (i128::from(end) - i128::from(start)) * delta.signum();
    let count = (distance.max(0) + delta.abs() - 1) / delta.abs();
    let count =
        usize::try_from(count).map_err(|_| Error::Invalid("Range length overflow".into()))?;
    if count > isize::MAX as usize / size_of::<i64>() {
        return Err(Error::Invalid("Range allocation overflow".into()));
    }
    Ok((0..count).map(move |i| (i128::from(start) + i as i128 * delta) as i64))
}

pub(crate) fn range_length(args: &[&Tensor]) -> Result<usize> {
    if args.iter().any(|t| !scalar_argument(&t.shape)) {
        return Err(Error::Invalid(
            "Range requires a scalar or singleton vector per input".into(),
        ));
    }
    match (&args[0].data, &args[1].data, &args[2].data) {
        (Data::I64(a), Data::I64(b), Data::I64(s)) => Ok(integer_range(a[0], b[0], s[0])?.len()),
        (Data::I32(a), Data::I32(b), Data::I32(s)) => {
            Ok(integer_range(a[0].into(), b[0].into(), s[0].into())?.len())
        }
        (Data::F32(a), Data::F32(b), Data::F32(s)) => {
            let (a, b, s) = (f64::from(a[0]), f64::from(b[0]), f64::from(s[0]));
            if !a.is_finite() || !b.is_finite() || !s.is_finite() || s == 0.0 {
                return Err(Error::Invalid(
                    "Range requires finite bounds and nonzero step".into(),
                ));
            }
            let count = ((b - a) / s).ceil().max(0.0);
            if count >= (isize::MAX as usize / size_of::<f32>()) as f64 {
                return Err(Error::Invalid("Range allocation overflow".into()));
            }
            Ok(count as usize)
        }
        _ => Err(Error::Unsupported("Range input types".into())),
    }
}
pub fn range(args: &[&Tensor]) -> Result<Tensor> {
    let count = range_length(args)?;
    let (shape, data) = match (&args[0].data, &args[1].data, &args[2].data) {
        (Data::I64(a), Data::I64(b), Data::I64(s)) => {
            let v = integer_range(a[0], b[0], s[0])?;
            (vec![v.len()], Data::I64(v.collect()))
        }
        (Data::I32(a), Data::I32(b), Data::I32(s)) => {
            let v = integer_range(a[0].into(), b[0].into(), s[0].into())?;
            (vec![v.len()], Data::I32(v.map(|i| i as i32).collect()))
        }
        (Data::F32(a), Data::F32(_), Data::F32(s)) => {
            let (a, s) = (f64::from(a[0]), f64::from(s[0]));

            (
                vec![count],
                Data::F32((0..count).map(|i| (a + i as f64 * s) as f32).collect()),
            )
        }
        _ => return Err(Error::Unsupported("Range input types".into())),
    };
    Ok(Tensor { shape, data })
}

#[test]
fn range_accepts_scalar_and_singleton_vector_arguments() {
    let start = Tensor {
        shape: vec![1],
        data: Data::I64(vec![1]),
    };
    let end = Tensor {
        shape: vec![],
        data: Data::I64(vec![4]),
    };
    let y = range(&[&start, &end, &start]).unwrap();
    assert_eq!(
        y,
        Tensor {
            shape: vec![3],
            data: Data::I64(vec![1, 2, 3])
        }
    );
    let wrong = Tensor {
        shape: vec![2],
        data: Data::I64(vec![1, 2]),
    };
    assert!(range(&[&wrong, &end, &start]).is_err());
}

#[test]
fn integer_range_handles_reversed_and_extreme_bounds() {
    assert_eq!(
        integer_range(i64::MAX, i64::MIN, i64::MIN)
            .unwrap()
            .collect::<Vec<_>>(),
        [i64::MAX, -1]
    );
    assert_eq!(integer_range(3, 0, 1).unwrap().len(), 0);
    assert!(integer_range(0, 1, 0).is_err());
}

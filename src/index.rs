use crate::{
    Error, Result,
    reduce::axis,
    shape::int_vector,
    tensor::{Data, Tensor, volume},
};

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
                Data::I64(v) => best(v, base, width, step, last, max),
                Data::I32(v) => best(v, base, width, step, last, max),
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

pub fn range(args: &[&Tensor]) -> Result<Tensor> {
    // ONNX function expansions also pass one-element vectors as scalar arguments.
    if args.iter().any(|t| !matches!(t.shape.as_slice(), [] | [1])) {
        return Err(Error::Invalid(
            "Range requires a scalar or singleton vector per input".into(),
        ));
    }
    let (shape, data) = match (&args[0].data, &args[1].data, &args[2].data) {
        (Data::I64(a), Data::I64(b), Data::I64(s)) => {
            let v = integer_range(a[0], b[0], s[0])?;
            (vec![v.len()], Data::I64(v.collect()))
        }
        (Data::I32(a), Data::I32(b), Data::I32(s)) => {
            let v = integer_range(a[0].into(), b[0].into(), s[0].into())?;
            (vec![v.len()], Data::I32(v.map(|i| i as i32).collect()))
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
            let count = count as usize;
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

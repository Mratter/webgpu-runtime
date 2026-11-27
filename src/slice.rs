use crate::{
    Error, Result,
    reduce::axis,
    tensor::{Data, Tensor, volume},
};

pub(crate) fn indices(t: &Tensor) -> Result<Vec<i64>> {
    if t.shape.len() != 1 {
        return Err(Error::Invalid("Slice parameter must be a vector".into()));
    }
    match &t.data {
        Data::I32(v) => Ok(v.iter().map(|&i| i64::from(i)).collect()),
        Data::I64(v) => Ok(v.clone()),
        _ => Err(Error::Invalid(
            "Slice indices must be int32 or int64".into(),
        )),
    }
}

pub fn slice(args: &[&Tensor], has_axes: bool, has_steps: bool) -> Result<Tensor> {
    let t = args[0];
    let starts = indices(args[1])?;
    let ends = indices(args[2])?;
    let axes = if has_axes {
        indices(args[3])?
    } else {
        (0..starts.len() as i64).collect()
    };
    let steps = if has_steps {
        indices(args[3 + usize::from(has_axes)])?
    } else {
        vec![1; starts.len()]
    };
    let (shape, first, step) = layout(&t.shape, &starts, &ends, &axes, &steps)?;
    let mapped = (0..volume(&shape)?).map(|mut flat| {
        let (mut source, mut stride) = (0, 1);
        for d in (0..shape.len()).rev() {
            let coord = first[d] + (flat % shape[d]) as i128 * step[d];
            source += coord as usize * stride;
            flat /= shape[d];
            stride *= t.shape[d];
        }
        source
    });
    let data = t.data.select(mapped);
    Ok(Tensor { shape, data })
}

pub(crate) fn layout(
    input: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<(Vec<usize>, Vec<i128>, Vec<i128>)> {
    if [ends.len(), axes.len(), steps.len()]
        .iter()
        .any(|&n| n != starts.len())
    {
        return Err(Error::Invalid("Slice parameter lengths differ".into()));
    }
    let mut seen = vec![false; input.len()];
    let mut first = vec![0i128; input.len()];
    let mut step = vec![1i128; input.len()];
    let mut shape = input.to_vec();
    for i in 0..starts.len() {
        let d = axis(axes[i], shape.len())?;
        if seen[d] || steps[i] == 0 {
            return Err(Error::Invalid("Slice axis repeated or step zero".into()));
        }
        seen[d] = true;
        let n = input[d] as i128;
        if n == 0 {
            continue;
        }
        let adjust = |i: i64| {
            if i < 0 {
                n + i128::from(i)
            } else {
                i128::from(i)
            }
        };
        let stride = i128::from(steps[i]);
        let (start, end) = if stride > 0 {
            (adjust(starts[i]).clamp(0, n), adjust(ends[i]).clamp(0, n))
        } else {
            (
                adjust(starts[i]).clamp(0, n - 1),
                adjust(ends[i]).clamp(-1, n - 1),
            )
        };
        let distance = if stride > 0 { end - start } else { start - end };
        shape[d] = ((distance.max(0) + stride.abs() - 1) / stride.abs()) as usize;
        first[d] = start;
        step[d] = stride;
    }
    Ok((shape, first, step))
}

#[test]
fn reverse_slice_with_omitted_axes_and_extreme_bounds() {
    let x = Tensor {
        shape: vec![5],
        data: Data::I32(vec![0, 1, 2, 3, 4]),
    };
    let param = |n| Tensor {
        shape: vec![1],
        data: Data::I64(vec![n]),
    };
    let y = slice(
        &[&x, &param(i64::MAX), &param(i64::MIN), &param(-2)],
        false,
        true,
    )
    .unwrap();
    assert_eq!(
        y,
        Tensor {
            shape: vec![3],
            data: Data::I32(vec![4, 2, 0])
        }
    );
}

use crate::{
    Error, Result,
    tensor::{Tensor, offset, volume},
};

#[derive(Debug, Clone, Copy)]
pub enum Reduction {
    Sum,
    Mean,
    Prod,
    Max,
    Min,
    L1,
    L2,
    SumSquare,
    LogSum,
    LogSumExp,
}

pub fn axis(index: i64, rank: usize) -> Result<usize> {
    let signed_rank = rank as i64;
    if index < -signed_rank || index >= signed_rank {
        return Err(Error::Invalid(format!("axis {index} outside rank {rank}")));
    }
    Ok(if index < 0 {
        (index + signed_rank) as usize
    } else {
        index as usize
    })
}

pub fn cumsum(input: &Tensor, dim: &Tensor, exclusive: bool, reverse: bool) -> Result<Tensor> {
    use crate::tensor::Data;
    let axis_index = match &dim.data {
        Data::I64(v) if dim.shape.is_empty() => v[0],
        Data::I32(v) if dim.shape.is_empty() => i64::from(v[0]),
        _ => {
            return Err(Error::Invalid(
                "CumSum axis must be an integer scalar".into(),
            ));
        }
    };
    let d = axis(axis_index, input.shape.len())?;
    let width = input.shape[d];
    let inner = volume(&input.shape[d + 1..])?;
    let outer = volume(&input.shape[..d])?;
    fn scan<T: Copy + Default>(
        values: &[T],
        dims: [usize; 3],
        exclusive: bool,
        reverse: bool,
        add: impl Fn(T, T) -> T,
    ) -> Vec<T> {
        let [outer, width, inner] = dims;
        let mut out = values.to_vec();
        for row in 0..outer {
            for col in 0..inner {
                let mut sum = T::default();
                for k in 0..width {
                    let j = (row * width + if reverse { width - 1 - k } else { k }) * inner + col;
                    let next = add(sum, values[j]);
                    out[j] = if exclusive { sum } else { next };
                    sum = next;
                }
            }
        }
        out
    }
    let dims = [outer, width, inner];
    let data = match &input.data {
        Data::I32(v) => Data::I32(scan(v, dims, exclusive, reverse, i32::wrapping_add)),
        Data::I64(v) => Data::I64(scan(v, dims, exclusive, reverse, i64::wrapping_add)),
        Data::F32(v) => Data::F32(scan(v, dims, exclusive, reverse, |x, y| x + y)),
        Data::F64(v) => Data::F64(scan(v, dims, exclusive, reverse, |x, y| x + y)),
        _ => return Err(Error::Unsupported("CumSum input type".into())),
    };
    Ok(Tensor {
        shape: input.shape.clone(),
        data,
    })
}

pub fn reduce(
    input: &Tensor,
    axes: &[i64],
    keep: bool,
    noop: bool,
    op: Reduction,
) -> Result<Tensor> {
    let rank = input.shape.len();
    let mut mask = vec![axes.is_empty() && !noop; rank];
    for &index in axes {
        let d = axis(index, rank)?;
        if mask[d] {
            return Err(Error::Invalid("duplicate reduction axis".into()));
        }
        mask[d] = true;
    }
    let shape: Vec<_> = input
        .shape
        .iter()
        .zip(&mask)
        .filter_map(
            |(&n, &reduce)| {
                if reduce { keep.then_some(1) } else { Some(n) }
            },
        )
        .collect();
    let mut strides = vec![0; rank];
    let size = volume(&shape)?;
    if size == 0 {
        if !matches!(op, Reduction::Min | Reduction::Max) {
            input.data.floats()?;
        }
        return Ok(Tensor {
            shape,
            data: input.data.select(std::iter::empty()),
        });
    }
    let mut stride = 1;
    for d in (0..rank).rev() {
        if !mask[d] {
            strides[d] = stride;
            stride *= input.shape[d];
        }
    }
    use crate::tensor::Data;
    macro_rules! extremes {
        ($values:expr, $variant:ident, $min:expr, $max:expr) => {{
            let mut out = vec![
                if matches!(op, Reduction::Min) {
                    $max
                } else {
                    $min
                };
                size
            ];
            for (i, &x) in $values.iter().enumerate() {
                let v = &mut out[offset(i, &input.shape, &strides)];
                *v = if matches!(op, Reduction::Min) {
                    (*v).min(x)
                } else {
                    (*v).max(x)
                };
            }
            return Ok(Tensor {
                shape,
                data: Data::$variant(out),
            });
        }};
    }
    if matches!(op, Reduction::Min | Reduction::Max) {
        match &input.data {
            Data::Bool(v) => extremes!(v, Bool, false, true),
            Data::I32(v) => extremes!(v, I32, i32::MIN, i32::MAX),
            Data::I64(v) => extremes!(v, I64, i64::MIN, i64::MAX),
            _ => (),
        }
    }
    let data = input.data.floats()?;
    // Accumulate in f64 on the reference backend, including the denominator for Mean.
    let initial = match op {
        Reduction::Prod => 1.0,
        Reduction::Min => f64::INFINITY,
        Reduction::Max | Reduction::LogSumExp => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut values = vec![initial; size];
    for i in 0..data.len() {
        let acc = &mut values[offset(i, &input.shape, &strides)];
        let x = data.get(i);
        *acc = match op {
            Reduction::Max if !x.is_nan() && !acc.is_nan() => acc.max(x),
            Reduction::Min if !x.is_nan() && !acc.is_nan() => acc.min(x),
            Reduction::Min | Reduction::Max => f64::NAN,
            Reduction::LogSumExp if x.is_nan() || acc.is_nan() => f64::NAN,
            Reduction::LogSumExp if *acc == f64::NEG_INFINITY => x,
            Reduction::LogSumExp if x == f64::NEG_INFINITY || *acc == f64::INFINITY => *acc,
            Reduction::LogSumExp if x == f64::INFINITY => x,
            Reduction::LogSumExp => acc.max(x) + (-(*acc - x).abs()).exp().ln_1p(),
            Reduction::Prod => *acc * x,
            Reduction::L1 => *acc + x.abs(),
            Reduction::SumSquare | Reduction::L2 => *acc + x * x,
            _ => *acc + x,
        };
    }
    let count = data.len() / size;
    let out = values
        .into_iter()
        .map(|x| match op {
            Reduction::L2 => x.sqrt(),
            Reduction::LogSum => x.ln(),
            Reduction::Mean => x / (count as f64),
            _ => x,
        })
        .collect();
    Ok(Tensor {
        shape,
        data: data.pack(out),
    })
}

pub fn softmax(a: &Tensor, index: i64, log: bool, flatten: bool) -> Result<Tensor> {
    let v = a.data.floats()?;
    let d = axis(index, a.shape.len())?;
    if v.len() == 0 {
        return Ok(a.clone());
    }
    let (width, step) = if flatten {
        (volume(&a.shape[d..])?, 1)
    } else {
        (a.shape[d], volume(&a.shape[d + 1..])?)
    };
    let mut out = vec![0.0; v.len()];
    for base in (0..v.len()).step_by(width * step) {
        for inner in 0..step {
            let row = (0..width).map(|j| base + inner + j * step);
            let max = row
                .clone()
                .map(|i| v.get(i))
                .fold(f64::NEG_INFINITY, f64::max);
            let shifted = |i: usize| v.get(i) - max;
            let sum: f64 = row.clone().map(|i| shifted(i).exp()).sum();
            let log_sum = sum.ln();
            for i in row {
                out[i] = if log {
                    shifted(i) - log_sum
                } else {
                    shifted(i).exp() / sum
                };
            }
        }
    }
    Ok(Tensor {
        shape: a.shape.clone(),
        data: v.pack(out),
    })
}

#[test]
fn composite_noop_still_squares_each_value() {
    use crate::tensor::Data;
    let a = Tensor {
        shape: vec![2],
        data: Data::F32(vec![2.0, -3.0]),
    };
    assert_eq!(
        reduce(&a, &[], false, true, Reduction::SumSquare)
            .unwrap()
            .data,
        Data::F32(vec![4.0, 9.0])
    );
    assert!(reduce(&a, &[0, -1], false, false, Reduction::Sum).is_err());
}

#[test]
fn double_softmax_and_half_reduction_keep_the_input_dtype() {
    use crate::tensor::Data;
    let a = Tensor {
        shape: vec![2],
        data: Data::F64(vec![1., 1. + 1e-10]),
    };
    let Data::F64(v) = softmax(&a, -1, false, false).unwrap().data else {
        panic!("Softmax dtype")
    };
    assert!((v[1] - 0.5 - 2.5e-11).abs() < 1e-14);
    let h = Tensor {
        shape: vec![2],
        data: Data::F16(vec![half::f16::ONE; 2]),
    };
    assert_eq!(
        reduce(&h, &[], false, false, Reduction::Sum).unwrap().data,
        Data::F16(vec![half::f16::from_f32(2.)])
    );
}

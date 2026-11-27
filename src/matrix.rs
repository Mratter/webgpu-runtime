use crate::{
    Error, Result,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
};

fn floats(t: &Tensor) -> Result<&[f32]> {
    match &t.data {
        Data::F32(v) => Ok(v),
        _ => Err(Error::Unsupported("non-float matrix product".into())),
    }
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (left, right) = (floats(a)?, floats(b)?);
    let (m, k, ab) = match a.shape.as_slice() {
        [batch @ .., m, k] => (*m, *k, batch),
        [k] => (1, *k, &[][..]),
        [] => return Err(Error::Invalid("scalar MatMul input".into())),
    };
    let (other, n, bb) = match b.shape.as_slice() {
        [batch @ .., k, n] => (*k, *n, batch),
        [k] => (*k, 1, &[][..]),
        [] => return Err(Error::Invalid("scalar MatMul input".into())),
    };
    if k != other {
        return Err(Error::Invalid(
            "MatMul contraction dimension mismatch".into(),
        ));
    }
    let batch = broadcast(ab, bb)?;
    let mut shape = batch.clone();
    if a.shape.len() > 1 {
        shape.push(m);
    }
    if b.shape.len() > 1 {
        shape.push(n);
    }
    let size = volume(&shape)?;
    let mut out = Vec::with_capacity(size);
    if size > 0 {
        let sa = broadcast_strides(ab, &batch)?;
        let sb = broadcast_strides(bb, &batch)?;
        for i in 0..volume(&batch)? {
            let a0 = offset(i, &batch, &sa) * m * k;
            let b0 = offset(i, &batch, &sb) * k * n;
            for row in 0..m {
                for col in 0..n {
                    let sum: f64 = (0..k)
                        .map(|p| {
                            f64::from(left[a0 + row * k + p]) * f64::from(right[b0 + p * n + col])
                        })
                        .sum();
                    out.push(sum as f32);
                }
            }
        }
    }
    Ok(Tensor {
        shape,
        data: Data::F32(out),
    })
}

pub fn gemm(
    args: &[&Tensor],
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Result<Tensor> {
    let (a, b) = (args[0], args[1]);
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::Invalid("Gemm requires two matrices".into()));
    }
    let (at, bt);
    let a = if trans_a {
        at = crate::shape::transpose(a, None)?;
        &at
    } else {
        a
    };
    let b = if trans_b {
        bt = crate::shape::transpose(b, None)?;
        &bt
    } else {
        b
    };
    let mut product = matmul(a, b)?;
    let Data::F32(out) = &mut product.data else {
        unreachable!()
    };
    if let Some(c) = args.get(2) {
        let bias = floats(c)?;
        let strides = broadcast_strides(&c.shape, &product.shape)?;
        for (i, value) in out.iter_mut().enumerate() {
            *value = alpha * *value + beta * bias[offset(i, &product.shape, &strides)];
        }
    } else {
        for value in out {
            *value *= alpha;
        }
    }
    Ok(product)
}

#[test]
fn vector_promotion_and_empty_contraction() {
    let a = Tensor {
        shape: vec![2],
        data: Data::F32(vec![2.0, 3.0]),
    };
    assert_eq!(
        matmul(&a, &a).unwrap(),
        Tensor {
            shape: vec![],
            data: Data::F32(vec![13.0])
        }
    );
    let a = Tensor {
        shape: vec![3, 0],
        data: Data::F32(vec![]),
    };
    let b = Tensor {
        shape: vec![0, 2],
        data: Data::F32(vec![]),
    };
    assert_eq!(
        matmul(&a, &b).unwrap(),
        Tensor {
            shape: vec![3, 2],
            data: Data::F32(vec![0.0; 6])
        }
    );
}

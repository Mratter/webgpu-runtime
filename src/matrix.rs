use crate::{
    Error, Result,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
};

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (shape, data) = match (&a.data, &b.data) {
        (Data::F32(x), Data::F32(y)) => {
            let (s, v) = matmul_values(x, y, &a.shape, &b.shape, |z| z as f32)?;
            (s, Data::F32(v))
        }
        (Data::F64(x), Data::F64(y)) => {
            let (s, v) = matmul_values(x, y, &a.shape, &b.shape, |z| z)?;
            (s, Data::F64(v))
        }
        (Data::F16(x), Data::F16(y)) => {
            let (s, v) = matmul_values(x, y, &a.shape, &b.shape, half::f16::from_f64)?;
            (s, Data::F16(v))
        }
        _ => return Err(Error::Unsupported("matrix product input types".into())),
    };
    Ok(Tensor { shape, data })
}

fn matmul_values<T: Copy + Into<f64>>(
    left: &[T],
    right: &[T],
    a: &[usize],
    b: &[usize],
    pack: impl Fn(f64) -> T,
) -> Result<(Vec<usize>, Vec<T>)> {
    let (m, k, ab) = match a {
        [batch @ .., m, k] => (*m, *k, batch),
        [k] => (1, *k, &[][..]),
        [] => return Err(Error::Invalid("scalar MatMul input".into())),
    };
    let (other, n, bb) = match b {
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
    if a.len() > 1 {
        shape.push(m);
    }
    if b.len() > 1 {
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
                        .map(|p| left[a0 + row * k + p].into() * right[b0 + p * n + col].into())
                        .sum();
                    out.push(pack(sum));
                }
            }
        }
    }
    Ok((shape, out))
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
    let bias = args.get(2).copied();
    let strides = bias
        .map(|c| broadcast_strides(&c.shape, &product.shape))
        .transpose()?;
    macro_rules! scale {
        ($values:expr, $variant:ident, $pack:expr) => {{
            let extra = match bias.map(|c| &c.data) {
                Some(Data::$variant(v)) => Some(v),
                None => None,
                _ => return Err(Error::Invalid("Gemm bias type".into())),
            };
            for (i, v) in $values.iter_mut().enumerate() {
                let mut n = f64::from(*v) * f64::from(alpha);
                if let (Some(c), Some(s)) = (extra, &strides) {
                    n += f64::from(c[offset(i, &product.shape, s)]) * f64::from(beta);
                }
                *v = ($pack)(n);
            }
        }};
    }
    match &mut product.data {
        Data::F32(v) => scale!(v, F32, |n| n as f32),
        Data::F16(v) => scale!(v, F16, half::f16::from_f64),
        Data::F64(v) => scale!(v, F64, |n| n),
        _ => unreachable!(),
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

#[test]
fn double_precision_survives_cancellation() {
    let a = Tensor {
        shape: vec![1, 2],
        data: Data::F64(vec![1.0 + 1e-10, -1.0]),
    };
    let b = Tensor {
        shape: vec![2, 1],
        data: Data::F64(vec![1., 1.]),
    };
    let result = gemm(&[&a, &b], false, false, 2., 1.).unwrap();
    let Data::F64(v) = result.data else {
        panic!("Gemm dtype")
    };
    assert!((v[0] - 2e-10).abs() < 1e-16);
}

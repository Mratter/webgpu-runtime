use crate::{
    Error, Result,
    ir::{Logical, Op, Program},
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
};

impl Program {
    pub fn run(&self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let mut values = self.initializers.clone();
        values.extend(self.inputs.iter().cloned().zip(inputs));
        for n in &self.instructions {
            let args = n.inputs.iter().map(|key| &values[key]).collect::<Vec<_>>();
            let value = evaluate(&n.op, &args)?;
            values.insert(n.output.clone(), value);
        }
        Ok(self
            .outputs
            .iter()
            .map(|name| values[name].clone())
            .collect())
    }
}

fn evaluate(op: &Op, args: &[&Tensor]) -> Result<Tensor> {
    if let Op::Constant(t) = op {
        return Ok(t.clone());
    }
    let a = args[0];
    if let Op::Reduce {
        kind,
        axes,
        keep,
        noop,
        ..
    } = op
    {
        let axes = match args.get(1) {
            None => axes,
            Some(Tensor {
                data: Data::I64(v),
                shape,
            }) if shape.len() == 1 => v,
            _ => {
                return Err(Error::Invalid(
                    "reduction axes must be an int64 vector".into(),
                ));
            }
        };
        return crate::reduce::reduce(a, axes, *keep, *noop, *kind);
    }
    if let Op::Softmax { axis, log, flatten } = op {
        return crate::reduce::softmax(a, *axis, *log, *flatten);
    }
    if matches!(op, Op::Identity) {
        return Ok(a.clone());
    }
    if args.len() == 1 {
        let data = match (op, &a.data) {
            (Op::Unary(f, alpha, beta), Data::F32(v)) => {
                Data::F32(v.iter().map(|&x| f.apply(x, *alpha, *beta)).collect())
            }
            (Op::IsNaN, Data::F32(v)) => Data::Bool(v.iter().map(|x| x.is_nan()).collect()),
            (Op::Not, Data::Bool(v)) => Data::Bool(v.iter().map(|x| !x).collect()),
            _ => return Err(Error::Unsupported(format!("input dtype for {op:?}"))),
        };
        return Ok(Tensor {
            shape: a.shape.clone(),
            data,
        });
    }
    let b = args[1];
    let shape = broadcast(&a.shape, &b.shape)?;
    let sa = broadcast_strides(&a.shape, &shape)?;
    let sb = broadcast_strides(&b.shape, &shape)?;
    let pairs = (0..volume(&shape)?).map(|i| (offset(i, &shape, &sa), offset(i, &shape, &sb)));
    let data = match (op, &a.data, &b.data) {
        (Op::Binary(f), Data::F32(a), Data::F32(b)) => {
            Data::F32(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Compare(f), Data::F32(a), Data::F32(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Compare(f), Data::I64(a), Data::I64(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Compare(f), Data::I32(a), Data::I32(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Compare(f), Data::Bool(a), Data::Bool(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Logical(f), Data::Bool(a), Data::Bool(b)) => Data::Bool(
            pairs
                .map(|(i, j)| match f {
                    Logical::And => a[i] && b[j],
                    Logical::Or => a[i] || b[j],
                    Logical::Xor => a[i] ^ b[j],
                })
                .collect(),
        ),
        _ => return Err(Error::Unsupported(format!("input dtypes for {op:?}"))),
    };
    Ok(Tensor { shape, data })
}

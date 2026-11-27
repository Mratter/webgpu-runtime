use crate::{
    Error, Result,
    reduce::softmax,
    tensor::{Data, Tensor, volume},
};

#[derive(Debug, Clone)]
pub enum Aggregation {
    None,
    Sum,
    Mean,
}

pub(crate) fn checked_labels(t: &Tensor, classes: usize, ignore: Option<i64>) -> Result<Tensor> {
    let ids = match &t.data {
        Data::I64(v) => v.clone(),
        Data::I32(v) => v.iter().map(|&v| i64::from(v)).collect(),
        _ => return Err(Error::Invalid("classification label type".into())),
    };
    validate_labels(&ids, classes, ignore)?;
    Ok(Tensor {
        shape: t.shape.clone(),
        data: Data::I64(ids),
    })
}

pub(crate) fn validate_labels(ids: &[i64], classes: usize, ignore: Option<i64>) -> Result<()> {
    if ids
        .iter()
        .any(|&id| Some(id) != ignore && usize::try_from(id).map_or(true, |i| i >= classes))
    {
        Err(Error::Invalid("class label out of bounds".into()))
    } else {
        Ok(())
    }
}
pub fn classification_loss(
    args: &[&Tensor],
    aggregate: &Aggregation,
    ignore: Option<i64>,
    from_logits: bool,
    outputs: usize,
) -> Result<Vec<Tensor>> {
    let (scores, target) = (args[0], args[1]);
    let [n, classes, spatial @ ..] = scores.shape.as_slice() else {
        return Err(Error::Invalid(
            "classification scores require batch and class axes".into(),
        ));
    };
    if target.shape.first() != Some(n) || target.shape[1..] != *spatial {
        return Err(Error::Invalid("classification target shape".into()));
    }
    let log_prob = if from_logits {
        Some(softmax(scores, 1, true, false)?)
    } else {
        None
    };
    let Data::F32(probs) = &log_prob.as_ref().unwrap_or(scores).data else {
        return Err(Error::Unsupported("non-float classification loss".into()));
    };
    let weight = match args.get(2) {
        Some(Tensor {
            data: Data::F32(v),
            shape,
        }) if shape.as_slice() == [*classes] => Some(v),
        None => None,
        _ => return Err(Error::Invalid("class weight type or shape".into())),
    };
    let inner = volume(spatial)?;
    let mut loss = Vec::with_capacity(volume(&target.shape)?);
    let mut denominator = 0.0;
    for i in 0..volume(&target.shape)? {
        let label = match &target.data {
            Data::I32(v) => i64::from(v[i]),
            Data::I64(v) => v[i],
            _ => return Err(Error::Invalid("classification label type".into())),
        };
        if Some(label) == ignore {
            loss.push(0.0);
            continue;
        }
        let c = usize::try_from(label)
            .ok()
            .filter(|c| c < classes)
            .ok_or_else(|| Error::Invalid("class label out of bounds".into()))?;
        let w = weight.map_or(1.0, |v| v[c]);
        denominator += f64::from(w);
        let index = (i / inner * classes + c) * inner + i % inner;
        loss.push(-probs[index] * w);
    }
    let y = match aggregate {
        Aggregation::None => Tensor {
            shape: target.shape.clone(),
            data: Data::F32(loss),
        },
        Aggregation::Sum | Aggregation::Mean => {
            let sum = loss.into_iter().map(f64::from).sum::<f64>();
            let value = if matches!(aggregate, Aggregation::Mean) {
                sum / denominator
            } else {
                sum
            };
            Tensor {
                shape: vec![],
                data: Data::F32(vec![value as f32]),
            }
        }
    };
    let mut result = vec![y];
    if outputs == 2 {
        result.push(log_prob.expect("only softmax loss has a second output"));
    }
    Ok(result)
}

#[test]
fn ignored_out_of_range_label_contributes_no_weight() {
    let x = Tensor {
        shape: vec![2, 2],
        data: Data::F32(vec![-2., -1., -4., -8.]),
    };
    let y = Tensor {
        shape: vec![2],
        data: Data::I64(vec![1, -100]),
    };
    let w = Tensor {
        shape: vec![2],
        data: Data::F32(vec![7., 3.]),
    };
    let out = classification_loss(&[&x, &y, &w], &Aggregation::Mean, Some(-100), false, 1).unwrap();
    assert_eq!(out[0].data, Data::F32(vec![1.]));
}

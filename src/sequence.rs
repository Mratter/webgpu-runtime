//! Sequence and optional operators on the CPU interpreter.
use crate::{
    Error, Result,
    extended::check_attributes,
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor},
    value::Value,
};

#[derive(Debug, Clone)]
pub enum Sequence {
    Empty,
    Construct,
    Insert,
    At,
    Erase,
    Length,
    Concat { axis: i64, new_axis: bool },
    Split { axis: i64, keep_dims: bool },
    Optional,
    HasElement,
    GetElement,
}

pub(crate) fn lower(n: &Node) -> Result<Option<Sequence>> {
    let known: &[&str] = match n.op.as_str() {
        "SequenceEmpty" => &["dtype"],
        "ConcatFromSequence" => &["axis", "new_axis"],
        "SplitToSequence" => &["axis", "keepdims"],
        "Optional" => &["type"],
        "SequenceConstruct" | "SequenceInsert" | "SequenceAt" | "SequenceErase"
        | "SequenceLength" | "OptionalHasElement" | "OptionalGetElement" => &[],
        _ => return Ok(None),
    };
    check_attributes(n, known)?;
    let int = |name: &str, default: i64| -> Result<i64> {
        Ok(attr(n, name, 2)?.map_or(default, |a| a.i))
    };
    Ok(Some(match n.op.as_str() {
        "SequenceEmpty" => Sequence::Empty,
        "SequenceConstruct" => Sequence::Construct,
        "SequenceInsert" => Sequence::Insert,
        "SequenceAt" => Sequence::At,
        "SequenceErase" => Sequence::Erase,
        "SequenceLength" => Sequence::Length,
        "ConcatFromSequence" => Sequence::Concat {
            axis: attr(n, "axis", 2)?
                .ok_or_else(|| Error::Invalid("ConcatFromSequence needs axis".into()))?
                .i,
            new_axis: int("new_axis", 0)? != 0,
        },
        "SplitToSequence" => Sequence::Split {
            axis: int("axis", 0)?,
            keep_dims: int("keepdims", 1)? != 0,
        },
        "Optional" => Sequence::Optional,
        "OptionalHasElement" => Sequence::HasElement,
        _ => Sequence::GetElement,
    }))
}

/// A position argument in [-n, n] (or [-n, n) when `end` is false), as an index.
fn position(t: Option<&Value>, n: usize, end: bool) -> Result<Option<usize>> {
    let Some(t) = t else { return Ok(None) };
    let p = match t.tensor()?.data.cast(7)? {
        Data::I64(v) if v.len() == 1 => v[0],
        _ => {
            return Err(Error::Invalid(
                "sequence position must be one integer".into(),
            ));
        }
    };
    let n = n as i64;
    let p = if p < 0 { p + n } else { p };
    if p < 0 || p > n || (!end && p == n) {
        return Err(Error::Invalid("sequence position out of range".into()));
    }
    Ok(Some(p as usize))
}

fn scalar(data: Data) -> Value {
    Value::Tensor(Tensor {
        shape: vec![],
        data,
    })
}

impl Sequence {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        let inputs = match self {
            Self::Empty => (0, 0),
            Self::Construct => (1, usize::MAX),
            Self::Insert => (2, 3),
            Self::At => (2, 2),
            Self::Erase | Self::Split { .. } => (1, 2),
            Self::Length | Self::Concat { .. } | Self::GetElement => (1, 1),
            Self::Optional | Self::HasElement => (0, 1),
        };
        (inputs, (1, 1))
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Value>]) -> Result<Vec<Value>> {
        let arg = |i: usize| args.get(i).copied().flatten();
        let input = |i: usize| arg(i).ok_or_else(|| Error::Invalid(format!("{self:?} input {i}")));
        Ok(vec![match self {
            Self::Empty => Value::Sequence(vec![]),
            Self::Construct => Value::Sequence(
                args.iter()
                    .map(|v| {
                        Ok(v.ok_or_else(|| Error::Invalid("SequenceConstruct".into()))?
                            .tensor()?
                            .clone())
                    })
                    .collect::<Result<_>>()?,
            ),
            Self::Insert => {
                let mut s = input(0)?.sequence()?.to_vec();
                let at = position(arg(2), s.len(), true)?.unwrap_or(s.len());
                s.insert(at, input(1)?.tensor()?.clone());
                Value::Sequence(s)
            }
            Self::At => {
                let s = input(0)?.sequence()?;
                let at = position(arg(1), s.len(), false)?.unwrap();
                Value::Tensor(s[at].clone())
            }
            Self::Erase => {
                let mut s = input(0)?.sequence()?.to_vec();
                if s.is_empty() {
                    return Err(Error::Invalid("SequenceErase on an empty sequence".into()));
                }
                let at = position(arg(1), s.len(), false)?.unwrap_or(s.len() - 1);
                s.remove(at);
                Value::Sequence(s)
            }
            Self::Length => scalar(Data::I64(vec![input(0)?.sequence()?.len() as i64])),
            Self::Concat { axis, new_axis } => {
                let s = input(0)?.sequence()?;
                if s.is_empty() {
                    return Err(Error::Invalid(
                        "ConcatFromSequence of an empty sequence".into(),
                    ));
                }
                if *new_axis {
                    let rank = s[0].shape.len() + 1;
                    Value::Tensor(crate::control::stack(s, crate::reduce::axis(*axis, rank)?)?)
                } else {
                    Value::Tensor(crate::shape::concat(&s.iter().collect::<Vec<_>>(), *axis)?)
                }
            }
            Self::Split { axis, keep_dims } => {
                let t = input(0)?.tensor()?;
                let d = crate::reduce::axis(*axis, t.shape.len())?;
                let length = t.shape[d];
                let (sizes, squeeze) = match arg(1) {
                    None => (vec![1; length], !keep_dims),
                    Some(split) => {
                        let split = split.tensor()?;
                        let values = match split.data.cast(7)? {
                            Data::I64(v) => v,
                            _ => unreachable!(),
                        };
                        let sizes = if split.shape.is_empty() {
                            // A scalar gives equal parts, the last one possibly shorter.
                            let n = usize::try_from(values[0])
                                .ok()
                                .filter(|&n| n > 0)
                                .ok_or_else(|| Error::Invalid("SplitToSequence size".into()))?;
                            (0..length.div_ceil(n))
                                .map(|i| n.min(length - i * n))
                                .collect()
                        } else {
                            values
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v)
                                        .map_err(|_| Error::Invalid("split size".into()))
                                })
                                .collect::<Result<Vec<_>>>()?
                        };
                        (sizes, false)
                    }
                };
                let i64s: Vec<i64> = sizes.iter().map(|&n| n as i64).collect();
                let parts = crate::index::split(t, d as i64, Some(&i64s), sizes.len(), false)?;
                Value::Sequence(
                    parts
                        .into_iter()
                        .map(|mut p| {
                            if squeeze {
                                p.shape.remove(d);
                            }
                            p
                        })
                        .collect(),
                )
            }
            Self::Optional => Value::Optional(arg(0).cloned().map(Box::new)),
            Self::HasElement => scalar(Data::Bool(vec![match arg(0) {
                None | Some(Value::Optional(None)) => false,
                Some(_) => true,
            }])),
            Self::GetElement => match input(0)? {
                Value::Optional(Some(v)) => (**v).clone(),
                Value::Optional(None) => {
                    return Err(Error::Invalid(
                        "OptionalGetElement of an empty optional".into(),
                    ));
                }
                other => other.clone(),
            },
        }])
    }
}

//! Infer concrete shapes from input dimensions and small integer shape expressions.
use crate::{
    Error, Result,
    ir::{Op, Program, Shapes},
    loss::Aggregation,
    reduce::axis,
    shape::{int_vector, reshape, squeeze, transpose_layout},
    tensor::{Data, Tensor, broadcast, volume},
};
use std::collections::HashMap;

pub(crate) fn output_shapes(
    op: &Op,
    s: &[&[usize]],
    values: &[Option<&Tensor>],
    outputs: usize,
) -> Result<Option<Vec<Vec<usize>>>> {
    macro_rules! vector {
        ($j:expr) => {{
            let Some(t) = values.get($j).copied().flatten() else {
                return Ok(None);
            };
            int_vector(t)?
        }};
    }
    let a = s.first().copied().unwrap_or(&[]);
    let invalid = |msg: &str| Error::Invalid(msg.to_owned());
    let dims = |v: &[i64]| {
        v.iter()
            .map(|&n| usize::try_from(n).map_err(|_| invalid("negative dimension")))
            .collect::<Result<Vec<_>>>()
    };
    let shape = match op {
        Op::Constant(t) => t.shape.clone(),
        Op::ClassLabels { .. }
        | Op::Unary(..)
        | Op::Softmax { .. }
        | Op::Not
        | Op::BitwiseNot
        | Op::IsNaN
        | Op::Identity
        | Op::Cast(_)
        | Op::CastUnclamped(_)
        | Op::CastLike
        | Op::Clip { .. }
        | Op::Trilu { .. }
        | Op::CumSum { .. }
        | Op::InstanceNorm(_) => a.to_vec(),
        Op::Binary(_)
        | Op::Compare(_)
        | Op::Logical(_)
        | Op::BitShift(_)
        | Op::Bitwise(_)
        | Op::Variadic { .. }
        | Op::Where => {
            let mut v = a.to_vec();
            for b in &s[1..] {
                v = broadcast(&v, b)?;
            }
            v
        }
        Op::MatMul => {
            let b = s[1];
            if a.is_empty() || b.is_empty() {
                return Err(invalid("MatMul scalar"));
            }
            let k = if b.len() == 1 { b[0] } else { b[b.len() - 2] };
            if a[a.len() - 1] != k {
                return Err(invalid("MatMul contraction dimension"));
            }
            let mut v = broadcast(
                &a[..a.len().saturating_sub(2)],
                &b[..b.len().saturating_sub(2)],
            )?;
            if a.len() > 1 {
                v.push(a[a.len() - 2]);
            }
            if b.len() > 1 {
                v.push(b[b.len() - 1]);
            }
            v
        }
        Op::Gemm {
            trans_a, trans_b, ..
        } => {
            let b = s[1];
            if a.len() != 2 || b.len() != 2 {
                return Err(invalid("Gemm rank"));
            }
            if a[usize::from(!*trans_a)] != b[usize::from(*trans_b)] {
                return Err(invalid("Gemm contraction dimension"));
            }
            vec![a[usize::from(*trans_a)], b[usize::from(!*trans_b)]]
        }
        Op::Conv(w) => {
            let [batch, _, spatial @ ..] = a else {
                return Err(invalid("Conv input rank"));
            };
            let [filters, _, kernel @ ..] = s[1] else {
                return Err(invalid("Conv weight rank"));
            };
            let mut v = vec![*batch, *filters];
            v.extend(w.window(spatial, kernel, false)?.shape);
            v
        }
        Op::Pool {
            window,
            global,
            ceil,
            ..
        } => {
            let [n, c, spatial @ ..] = a else {
                return Err(invalid("pool rank"));
            };
            let kernel = if *global {
                spatial
            } else {
                window
                    .kernel
                    .as_deref()
                    .ok_or_else(|| invalid("pool kernel"))?
            };
            let mut v = vec![*n, *c];
            v.extend(window.window(spatial, kernel, *ceil)?.shape);
            return Ok(Some(vec![v; outputs]));
        }
        Op::Shape { start, end } => crate::shape::slice_shape(a, *start, *end).shape,
        Op::Size => vec![],
        Op::ConstantOfShape(_) => dims(vector!(0))?,
        Op::Reshape { allow_zero } => reshape(a, vector!(1), *allow_zero)?,
        Op::Expand => broadcast(a, &dims(vector!(1))?)?,
        Op::ResizeNearest => crate::shape::resize_shape(a, vector!(1))?,
        Op::Squeeze { axes, insert, .. } => squeeze(
            a,
            if s.len() > 1 {
                Some(vector!(1))
            } else {
                axes.as_deref()
            },
            *insert,
        )?,
        Op::Flatten { axis: d } => {
            let d = if *d == a.len() as i64 {
                a.len()
            } else {
                axis(*d, a.len())?
            };
            vec![volume(&a[..d])?, volume(&a[d..])?]
        }
        Op::Transpose { perm } => transpose_layout(a, perm.as_deref())?.0,
        Op::Tile => {
            let reps = dims(vector!(1))?;
            if reps.len() != a.len() {
                return Err(invalid("Tile rank"));
            }
            a.iter()
                .zip(reps)
                .map(|(&d, r)| d.checked_mul(r).ok_or_else(|| invalid("Tile overflow")))
                .collect::<Result<_>>()?
        }
        Op::Gather { axis: d, elements } => {
            let d = axis(*d, a.len())?;
            if *elements {
                s[1].to_vec()
            } else {
                [&a[..d], s[1], &a[d + 1..]].concat()
            }
        }
        Op::Concat(d) => {
            let d = axis(*d, a.len())?;
            let mut v = a.to_vec();
            for b in &s[1..] {
                if b.len() != a.len() || b[..d] != a[..d] || b[d + 1..] != a[d + 1..] {
                    return Err(invalid("Concat dimensions"));
                }
                v[d] = v[d]
                    .checked_add(b[d])
                    .ok_or_else(|| invalid("Concat overflow"))?;
            }
            v
        }
        Op::Split {
            axis: d,
            lengths,
            allow_tail,
        } => {
            let d = axis(*d, a.len())?;
            let lengths = if s.len() > 1 {
                Some(vector!(1))
            } else {
                lengths.as_deref()
            };
            let v = crate::index::split_lengths(a[d], lengths, outputs, *allow_tail)?
                .into_iter()
                .map(|n| {
                    let mut sh = a.to_vec();
                    sh[d] = n;
                    sh
                })
                .collect();
            return Ok(Some(v));
        }
        Op::Reduce {
            axes, keep, noop, ..
        } => {
            let axes = if s.len() > 1 {
                vector!(1)
            } else {
                axes.as_slice()
            };
            let mut mask = vec![axes.is_empty() && !noop; a.len()];
            for &d in axes {
                let i = axis(d, a.len())?;
                if mask[i] {
                    return Err(invalid("duplicate reduction axis"));
                }
                mask[i] = true;
            }
            a.iter()
                .zip(mask)
                .filter_map(|(&d, r)| if r { keep.then_some(1) } else { Some(d) })
                .collect()
        }
        Op::ArgExtreme { axis: d, keep, .. } => {
            let i = axis(*d, a.len())?;
            let mut v = a.to_vec();
            if *keep {
                v[i] = 1
            } else {
                v.remove(i);
            }
            v
        }
        Op::Slice {
            has_axes,
            has_steps,
        } => {
            let Some(params) = values[1..].iter().copied().collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };
            let starts = crate::slice::indices(params[0])?;
            let ends = crate::slice::indices(params[1])?;
            let axes = if *has_axes {
                crate::slice::indices(params[2])?
            } else {
                (0..starts.len() as i64).collect()
            };
            let steps = if *has_steps {
                crate::slice::indices(params[2 + usize::from(*has_axes)])?
            } else {
                vec![1; starts.len()]
            };
            crate::slice::layout(a, &starts, &ends, &axes, &steps)?.0
        }
        Op::LayerNorm { axis: d, .. } => {
            let i = axis(*d, a.len())?;
            let mut stats = a.to_vec();
            stats[i..].fill(1);
            let mut v = vec![stats; outputs];
            v[0] = a.to_vec();
            return Ok(Some(v));
        }
        Op::BatchNorm { .. } => {
            let mut v = vec![s[1].to_vec(); outputs];
            v[0] = a.to_vec();
            return Ok(Some(v));
        }
        Op::Loss { aggregate, .. } => {
            let mut v = vec![a.to_vec(); outputs];
            v[0] = if matches!(aggregate, Aggregation::None) {
                s[1].to_vec()
            } else {
                vec![]
            };
            return Ok(Some(v));
        }
        Op::Range => {
            let Some(ts) = values.iter().copied().collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };
            vec![crate::index::range_length(&ts)?]
        }
        _ => return Ok(None),
    };
    Ok(Some(vec![shape]))
}

impl Program {
    pub fn infer_shapes(&self, inputs: &[Tensor]) -> Result<Option<Shapes>> {
        self.validate_inputs(inputs)?;
        let supplied: HashMap<_, _> = self.inputs.iter().zip(inputs).collect();
        let mut shapes: Shapes = self
            .initializers
            .iter()
            .chain(self.inputs.iter().zip(inputs))
            .map(|(k, t)| (k.clone(), t.shape.clone()))
            .collect();
        let mut small = HashMap::new();
        for n in &self.instructions {
            if matches!(n.op, Op::Extended(_)) {
                return Ok(None);
            }
            let s: Vec<_> = n.inputs.iter().map(|key| shapes[key].as_slice()).collect();
            let values: Vec<_> = n
                .inputs
                .iter()
                .map(|key| {
                    self.initializers
                        .get(key)
                        .or_else(|| supplied.get(key).copied())
                        .or_else(|| small.get(key))
                })
                .collect();
            let Some(out) = output_shapes(&n.op, &s, &values, n.outputs.len())? else {
                return Ok(None);
            };
            let known = match &n.op {
                Op::Shape { start, end } => Some(crate::shape::slice_shape(s[0], *start, *end)),
                Op::Constant(t)
                    if matches!(t.data, Data::I32(_) | Data::I64(_))
                        && volume(&t.shape)? <= 256 =>
                {
                    Some(t.clone())
                }
                _ if out.len() == 1
                    && volume(&out[0])? <= 256
                    && !values.is_empty()
                    && values.iter().all(|v| {
                        v.is_some_and(|t| {
                            matches!(t.data, Data::I32(_) | Data::I64(_))
                                && volume(&t.shape).is_ok_and(|n| n <= 256)
                        })
                    }) =>
                {
                    let refs: Vec<_> = values.into_iter().flatten().collect();
                    crate::cpu::evaluate(&n.op, &refs).ok()
                }
                _ => None,
            };
            if let Some(t) = known {
                small.insert(n.outputs[0].clone(), t);
            }
            shapes.extend(n.outputs.iter().cloned().zip(out));
        }
        Ok(Some(shapes))
    }
}

#[test]
fn propagates_integer_shape_expressions_and_split_outputs() {
    use crate::ir::Instruction;
    let inst = |op: Op, ins: &[&str], outs: &[&str]| Instruction {
        op,
        inputs: ins.iter().map(|s| s.to_string()).collect(),
        outputs: outs.iter().map(|s| s.to_string()).collect(),
    };
    let x = Tensor {
        shape: vec![2, 4],
        data: Data::F32((0..8).map(|i| i as f32).collect()),
    };
    let p = Program {
        inputs: vec!["x".into()],
        outputs: vec!["l".into(), "r".into()],
        initializers: HashMap::new(),
        declarations: vec![],
        input_types: vec![],
        gradient_shapes: Shapes::new(),
        instructions: vec![
            inst(
                Op::Shape {
                    start: 0,
                    end: i64::MAX,
                },
                &["x"],
                &["dims"],
            ),
            inst(Op::Reshape { allow_zero: false }, &["x", "dims"], &["y"]),
            inst(
                Op::Split {
                    axis: 1,
                    lengths: Some(vec![1, 3]),
                    allow_tail: false,
                },
                &["y"],
                &["l", "r"],
            ),
        ],
    };
    let predicted = p.infer_shapes(std::slice::from_ref(&x)).unwrap().unwrap();
    let outputs = p.run(vec![x]).unwrap();
    assert_eq!(predicted["dims"], [2]);
    for (tensor, name) in outputs.iter().zip(&p.outputs) {
        assert_eq!(tensor.shape, predicted[name]);
    }
}

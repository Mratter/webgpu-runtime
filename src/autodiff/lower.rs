use super::*;
use crate::loss::Aggregation;

/// Expand composite training operators into differentiable primitives, including auxiliary outputs.
pub(super) fn lower(program: &mut Program, shapes: &mut Shapes, prefix: &str) -> Result<()> {
    let mut replacements = HashMap::new();
    let mut constants = HashMap::new();
    for (index, n) in program.instructions.iter().enumerate() {
        let mut e = Emit {
            prefix: format!("{prefix}lower{index}_"),
            instructions: vec![],
        };
        let input = &n.inputs;
        let outputs = match &n.op {
            Op::BatchNorm { epsilon, .. } | Op::InstanceNorm(epsilon) => {
                let x = &input[0];
                let shape = &shapes[x];
                if shape.len() < 2 {
                    return Err(Error::Unsupported("normalization gradient rank".into()));
                }
                let mut channels = vec![1; shape.len()];
                channels[1] = shape[1];
                let scale = e.reshape(&input[1], &channels);
                let bias = e.reshape(&input[2], &channels);
                let instance = matches!(n.op, Op::InstanceNorm(_));
                let train = matches!(n.op, Op::BatchNorm { train: true, .. });
                let axes = (0..shape.len())
                    .filter(|&d| d > 1 || (train && d == 0))
                    .map(|d| d as i64)
                    .collect::<Vec<_>>();
                let mean = |e: &mut Emit, x: &str| {
                    e.node(
                        Op::Reduce {
                            kind: Reduction::Mean,
                            axes: axes.clone(),
                            keep: true,
                            noop: true,
                            input_axes: false,
                        },
                        &[x],
                    )
                };
                let m = if instance || train {
                    mean(&mut e, x)
                } else {
                    e.reshape(&input[3], &channels)
                };
                let center = e.binary(Binary::Sub, x, &m);
                let var = if instance || train {
                    let sq = e.binary(Binary::Mul, &center, &center);
                    mean(&mut e, &sq)
                } else {
                    e.reshape(&input[4], &channels)
                };
                let eps = e.scalar(*epsilon);
                let ve = e.binary(Binary::Add, &var, &eps);
                let root = e.unary(Unary::Sqrt, &ve);
                let norm = e.binary(Binary::Div, &center, &root);
                let scaled = e.binary(Binary::Mul, &norm, &scale);
                let mut out = vec![e.binary(Binary::Add, &scaled, &bias)];
                if let Op::BatchNorm {
                    train: true,
                    momentum,
                    ..
                } = n.op
                {
                    for (old, new) in [(&input[3], m), (&input[4], var)] {
                        let v = e.reshape(&new, &[shape[1]]);
                        let a = e.scale(old, momentum);
                        let b = e.scale(&v, 1. - momentum);
                        out.push(e.binary(Binary::Add, &a, &b));
                    }
                }
                out
            }
            Op::LayerNorm {
                axis: d,
                epsilon,
                rms: false,
            } if n.outputs.len() > 1 => {
                let x = &input[0];
                let rank = shapes[x].len();
                let d = axis(*d, rank)?;
                let axes = (d..rank).map(|d| d as i64).collect::<Vec<_>>();
                let avg = |e: &mut Emit, v: &str| {
                    e.node(
                        Op::Reduce {
                            kind: Reduction::Mean,
                            axes: axes.clone(),
                            keep: true,
                            noop: false,
                            input_axes: false,
                        },
                        &[v],
                    )
                };
                let m = avg(&mut e, x);
                let center = e.binary(Binary::Sub, x, &m);
                let sq = e.binary(Binary::Mul, &center, &center);
                let var = avg(&mut e, &sq);
                let eps = e.scalar(*epsilon);
                let ve = e.binary(Binary::Add, &var, &eps);
                let root = e.unary(Unary::Sqrt, &ve);
                let inv = e.unary(Unary::Reciprocal, &root);
                let norm = e.binary(Binary::Mul, &center, &inv);
                let mut y = e.binary(Binary::Mul, &norm, &input[1]);
                if let Some(bias) = input.get(2) {
                    y = e.binary(Binary::Add, &y, bias);
                }
                vec![y, m, inv]
            }
            Op::Loss {
                aggregate,
                ignore,
                from_logits,
            } => {
                let x = &input[0];
                let labels = &input[1];
                let shape = &shapes[x];
                let rank = shape.len();
                if rank < 2 {
                    return Err(Error::Invalid("loss rank".into()));
                }
                let classes = shape[1];
                let mut channel_shape = vec![1; rank];
                channel_shape[1] = classes;
                let grid = e.tensor(Tensor {
                    shape: channel_shape.clone(),
                    data: Data::I64((0..classes as i64).collect()),
                });
                let mut expanded = shapes[labels].clone();
                expanded.insert(1, 1);
                if shapes[labels].is_empty()
                    || shape[0] != shapes[labels][0]
                    || shape[2..] != shapes[labels][1..]
                    || input.get(2).is_some_and(|w| shapes[w] != [classes])
                {
                    return Err(Error::Invalid(
                        "classification labels or weights shape".into(),
                    ));
                }
                let validated = e.node(
                    Op::ClassLabels {
                        classes,
                        ignore: *ignore,
                    },
                    &[labels],
                );
                let indices = e.reshape(&validated, &expanded);
                let mut matched = e.node(Op::Compare(Compare::Equal), &[&indices, &grid]);
                if let Some(skip) = ignore {
                    let skip = e.tensor(Tensor {
                        shape: vec![],
                        data: Data::I64(vec![*skip]),
                    });
                    let ignored = e.node(Op::Compare(Compare::Equal), &[&indices, &skip]);
                    let no = e.tensor(Tensor {
                        shape: vec![],
                        data: Data::Bool(vec![false]),
                    });
                    matched = e.node(Op::Where, &[&ignored, &no, &matched]);
                }
                let logp = if *from_logits {
                    e.node(
                        Op::Softmax {
                            axis: 1,
                            log: true,
                            flatten: false,
                        },
                        &[x],
                    )
                } else {
                    x.clone()
                };
                let zero = e.scalar(0.);
                let selected = e.node(Op::Where, &[&matched, &logp, &zero]);
                let mut weights = e.node(Op::Cast(1), &[&matched]);
                if let Some(w) = input.get(2) {
                    let w = e.reshape(w, &channel_shape);
                    weights = e.binary(Binary::Mul, &weights, &w);
                }
                let product = e.binary(Binary::Mul, &selected, &weights);
                let neg = e.unary(Unary::Neg, &product);
                let sum = |e: &mut Emit, v: &str, axes: Vec<i64>| {
                    e.node(
                        Op::Reduce {
                            kind: Reduction::Sum,
                            axes,
                            keep: false,
                            noop: false,
                            input_axes: false,
                        },
                        &[v],
                    )
                };
                let loss = match aggregate {
                    Aggregation::None => sum(&mut e, &neg, vec![1]),
                    Aggregation::Sum => sum(&mut e, &neg, vec![]),
                    Aggregation::Mean => {
                        let top = sum(&mut e, &neg, vec![]);
                        let denom = sum(&mut e, &weights, vec![]);
                        e.binary(Binary::Div, &top, &denom)
                    }
                };
                vec![loss, logp]
            }
            _ => continue,
        };
        for (source, target) in outputs.into_iter().zip(&n.outputs) {
            e.instructions.push(Instruction {
                op: Op::Identity,
                inputs: vec![source],
                outputs: vec![target.clone()],
            });
        }
        for inst in &e.instructions {
            let s = inst
                .inputs
                .iter()
                .map(|name| shapes[name].as_slice())
                .collect::<Vec<_>>();
            let v = inst
                .inputs
                .iter()
                .map(|name| {
                    constants
                        .get(name)
                        .or_else(|| program.initializers.get(name))
                })
                .collect::<Vec<_>>();
            let inferred = crate::infer_shape::output_shapes(&inst.op, &s, &v, 1)?
                .ok_or_else(|| Error::Invalid("shape of lowered gradient instruction".into()))?;
            shapes.insert(inst.outputs[0].clone(), inferred[0].clone());
            if let Op::Constant(t) = &inst.op {
                constants.insert(inst.outputs[0].clone(), t.clone());
            }
        }
        replacements.insert(index, e.instructions);
    }
    if !replacements.is_empty() {
        let old = std::mem::take(&mut program.instructions);
        for (i, n) in old.into_iter().enumerate() {
            if let Some(part) = replacements.remove(&i) {
                program.instructions.extend(part)
            } else {
                program.instructions.push(n)
            }
        }
    }
    Ok(())
}

use crate::{
    Error, Result,
    control::Scope,
    extended::Extended,
    ir::{Binary, Logical, Op, Program, Unary},
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset, volume},
    value::Value,
};

impl Program {
    pub(crate) fn validate_inputs(&self, inputs: &[Tensor]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        for tensor in inputs {
            tensor.validate()?;
        }
        let values = self
            .initializers
            .iter()
            .chain(self.inputs.iter().zip(inputs))
            .map(|(name, t)| (name, (t.data.dtype(), t.shape.as_slice())))
            .collect();
        self.validate_metadata(&values)
    }

    /// Check the kind of every input value, then the types and shapes of the tensors.
    fn validate_values(&self, inputs: &[Value]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let mut tensors = std::collections::HashMap::new();
        for (name, t) in &self.initializers {
            tensors.insert(name, (t.data.dtype(), t.shape.as_slice()));
        }
        for (name, value) in self.inputs.iter().zip(inputs) {
            let declared = self.declarations.iter().find(|d| &d.name == name);
            if declared
                .and_then(|d| d.ty.as_ref())
                .is_some_and(|ty| !value.matches(ty))
            {
                return Err(Error::Invalid(format!(
                    "{name} has the wrong kind of value"
                )));
            }
            match value {
                Value::Tensor(t) => {
                    t.validate()?;
                    tensors.insert(name, (t.data.dtype(), t.shape.as_slice()));
                }
                Value::Sequence(s) => s.iter().try_for_each(Tensor::validate)?,
                Value::Optional(_) => (),
            }
        }
        self.validate_metadata(&tensors)
    }

    pub(crate) fn validate_metadata(
        &self,
        values: &std::collections::HashMap<&String, (i32, &[usize])>,
    ) -> Result<()> {
        let mut symbols = std::collections::HashMap::new();
        for declaration in &self.declarations {
            // Sequences and optionals were checked by kind.
            let Some(spec) = declaration.ty.as_ref().and_then(|ty| ty.tensor.as_ref()) else {
                continue;
            };
            let &(dtype, dims) = values
                .get(&declaration.name)
                .ok_or_else(|| Error::Invalid(format!("missing input {}", declaration.name)))?;
            if spec.dtype != dtype {
                return Err(Error::Invalid(format!(
                    "{} expects tensor type {}",
                    declaration.name, spec.dtype
                )));
            }
            if let Some(shape) = &spec.shape {
                if shape.dims.len() != dims.len() {
                    return Err(Error::Invalid(format!(
                        "{} input rank mismatch",
                        declaration.name
                    )));
                }
                for (axis, (dim, &actual)) in shape.dims.iter().zip(dims).enumerate() {
                    let fixed_mismatch =
                        dim.fixed.is_some_and(|n| usize::try_from(n) != Ok(actual));
                    let symbol_mismatch = dim
                        .symbol
                        .as_ref()
                        .filter(|s| !s.is_empty())
                        .is_some_and(|s| {
                            symbols
                                .insert(s, actual)
                                .is_some_and(|previous| previous != actual)
                        });
                    if fixed_mismatch || symbol_mismatch {
                        return Err(Error::Invalid(format!(
                            "{} dimension {axis} mismatch",
                            declaration.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn run(&self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        self.run_traced(inputs, None)
    }

    /// Run a graph whose inputs or outputs may be sequences or optionals.
    pub fn run_values(&self, inputs: Vec<Value>) -> Result<Vec<Value>> {
        self.validate_values(&inputs)?;
        self.execute(inputs, None, None)
    }

    pub fn trace_shapes(&self, inputs: Vec<Tensor>) -> Result<crate::ir::Shapes> {
        if let Some(shapes) = self.infer_shapes(&inputs)? {
            return Ok(shapes);
        }
        let mut shapes = Default::default();
        self.run_traced(inputs, Some(&mut shapes))?;
        Ok(shapes)
    }

    fn run_traced(
        &self,
        inputs: Vec<Tensor>,
        trace: Option<&mut crate::ir::Shapes>,
    ) -> Result<Vec<Tensor>> {
        self.validate_inputs(&inputs)?;
        let inputs = inputs.into_iter().map(Value::Tensor).collect();
        self.execute(inputs, None, trace)?
            .into_iter()
            .map(Value::into_tensor)
            .collect()
    }

    /// Interpret the graph. A subgraph passes the scope of the graph that runs it.
    pub(crate) fn execute(
        &self,
        inputs: Vec<Value>,
        outer: Option<&Scope>,
        mut trace: Option<&mut crate::ir::Shapes>,
    ) -> Result<Vec<Value>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let mut scope = Scope {
            values: std::collections::HashMap::new(),
            outer,
        };
        for (name, t) in &self.initializers {
            scope.values.insert(name.clone(), Value::Tensor(t.clone()));
        }
        scope.values.extend(self.inputs.iter().cloned().zip(inputs));
        for (name, v) in &scope.values {
            if let Value::Tensor(t) = v {
                self.observe_shape(name, &t.shape, &mut trace)?;
            }
        }
        for n in &self.instructions {
            let outputs = match &n.op {
                Op::Extended(Extended::Control(c)) => c.run(&scope, &n.inputs)?,
                Op::Extended(op) => {
                    let args = n
                        .inputs
                        .iter()
                        .map(|key| (!key.is_empty()).then(|| scope.get(key)).transpose())
                        .collect::<Result<Vec<_>>>()?;
                    crate::extended::evaluate(op, &args, n.outputs.len())?
                }
                // Identity also passes sequences and optionals through.
                Op::Identity => vec![scope.get(&n.inputs[0])?.clone()],
                _ => {
                    let args = n
                        .inputs
                        .iter()
                        .map(|key| scope.get(key)?.tensor())
                        .collect::<Result<Vec<_>>>()?;
                    tensor_instruction(n, &args)?
                        .into_iter()
                        .map(Value::Tensor)
                        .collect()
                }
            };
            for (name, value) in n.outputs.iter().zip(outputs) {
                if !name.is_empty() {
                    if let Value::Tensor(t) = &value {
                        self.observe_shape(name, &t.shape, &mut trace)?;
                    }
                    scope.values.insert(name.clone(), value);
                }
            }
        }
        self.outputs
            .iter()
            .map(|name| scope.get(name).cloned())
            .collect()
    }
}

/// Run one instruction whose operands and results are all tensors.
fn tensor_instruction(n: &crate::ir::Instruction, args: &[&Tensor]) -> Result<Vec<Tensor>> {
    Ok(match n.op {
        Op::Pool {
            ref window,
            max,
            global,
            ceil,
            include_pad,
            columns,
        } => crate::pool::pool(
            args[0],
            window,
            max,
            global,
            ceil,
            include_pad,
            columns,
            n.outputs.len() == 2,
        )?,
        Op::Split {
            axis,
            ref lengths,
            allow_tail,
        } => {
            let sizes = if let Some(t) = args.get(1) {
                Some(crate::shape::int_vector(t)?)
            } else {
                lengths.as_deref()
            };
            crate::index::split(args[0], axis, sizes, n.outputs.len(), allow_tail)?
        }
        Op::Loss {
            ref aggregate,
            ignore,
            from_logits,
        } => {
            crate::loss::classification_loss(args, aggregate, ignore, from_logits, n.outputs.len())?
        }
        Op::LayerNorm { axis, epsilon, rms } => {
            crate::normalize::layer(args, axis, epsilon, rms, n.outputs.len())?
        }
        Op::BatchNorm {
            epsilon,
            momentum,
            train,
        } => crate::normalize::batch(args, epsilon, momentum, train)?,
        _ => vec![evaluate(&n.op, args)?],
    })
}

#[test]
fn input_contract_is_checked_before_execution() {
    use crate::onnx::*;
    let dim = Dimension {
        symbol: Some("N".into()),
        ..Default::default()
    };
    let input = Value {
        name: "X".into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 1,
                shape: Some(Shape {
                    dims: vec![dim.clone(), dim],
                }),
            }),
            ..Default::default()
        }),
    };
    let graph = Graph {
        inputs: vec![input.clone()],
        outputs: vec![input],
        ..Default::default()
    };
    let model = Model {
        graph: Some(graph),
        ..Default::default()
    };
    let p = Program::load(&model).unwrap();
    let x = Tensor {
        shape: vec![2, 2],
        data: Data::F32(vec![1.0; 4]),
    };
    assert_eq!(p.run(vec![x.clone()]).unwrap(), [x]);
    for bad in [
        Tensor {
            shape: vec![1, 2],
            data: Data::F32(vec![1.0; 2]),
        },
        Tensor {
            shape: vec![2, 2],
            data: Data::I32(vec![1; 4]),
        },
        Tensor {
            shape: vec![2, 2],
            data: Data::F32(vec![]),
        },
    ] {
        assert!(p.run(vec![bad]).is_err());
    }
}

fn select_where(condition: &Tensor, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
    let Data::Bool(flags) = &condition.data else {
        return Err(Error::Invalid("Where requires a boolean condition".into()));
    };
    let shape = broadcast(&broadcast(&condition.shape, &yes.shape)?, &no.shape)?;
    let sc = broadcast_strides(&condition.shape, &shape)?;
    let sy = broadcast_strides(&yes.shape, &shape)?;
    let sn = broadcast_strides(&no.shape, &shape)?;
    let choices = (0..volume(&shape)?).map(|i| {
        let take_yes = flags[offset(i, &shape, &sc)];
        (
            take_yes,
            offset(i, &shape, if take_yes { &sy } else { &sn }),
        )
    });
    fn choose<T: Clone>(
        choices: impl Iterator<Item = (bool, usize)>,
        yes: &[T],
        no: &[T],
    ) -> Vec<T> {
        choices
            .map(|(take_yes, i)| {
                if take_yes {
                    yes[i].clone()
                } else {
                    no[i].clone()
                }
            })
            .collect()
    }
    let data = match (&yes.data, &no.data) {
        (Data::F32(a), Data::F32(b)) => Data::F32(choose(choices, a, b)),
        (Data::F64(a), Data::F64(b)) => Data::F64(choose(choices, a, b)),
        (Data::F16(a), Data::F16(b)) => Data::F16(choose(choices, a, b)),
        (Data::U8(a), Data::U8(b)) => Data::U8(choose(choices, a, b)),
        (Data::I8(a), Data::I8(b)) => Data::I8(choose(choices, a, b)),
        (Data::U16(a), Data::U16(b)) => Data::U16(choose(choices, a, b)),
        (Data::I16(a), Data::I16(b)) => Data::I16(choose(choices, a, b)),
        (Data::U32(a), Data::U32(b)) => Data::U32(choose(choices, a, b)),
        (Data::U64(a), Data::U64(b)) => Data::U64(choose(choices, a, b)),
        (Data::Small(k, a), Data::Small(l, b)) if k == l => Data::Small(*k, choose(choices, a, b)),
        (Data::Strings(a), Data::Strings(b)) => Data::Strings(choose(choices, a, b)),
        (Data::I32(a), Data::I32(b)) => Data::I32(choose(choices, a, b)),
        (Data::I64(a), Data::I64(b)) => Data::I64(choose(choices, a, b)),
        (Data::Bool(a), Data::Bool(b)) => Data::Bool(choose(choices, a, b)),
        _ => return Err(Error::Invalid("Where branch types differ".into())),
    };
    Ok(Tensor { shape, data })
}

pub(crate) fn evaluate(op: &Op, args: &[&Tensor]) -> Result<Tensor> {
    if let Op::Constant(t) = op {
        return Ok(t.clone());
    }
    let a = args[0];
    let with_shape = |shape| Tensor {
        shape,
        data: a.data.clone(),
    };
    match op {
        Op::Clip {
            min_attr,
            max_attr,
            has_min,
        } => {
            if args[1..]
                .iter()
                .any(|b| !b.shape.is_empty() || b.data.dtype() != a.data.dtype())
            {
                return Err(Error::Invalid(
                    "Clip bounds must be matching scalar tensors".into(),
                ));
            }
            let bounds = match a.data {
                Data::F32(_) => (Data::F32(vec![*min_attr]), Data::F32(vec![*max_attr])),
                Data::I32(_) => (Data::I32(vec![i32::MIN]), Data::I32(vec![i32::MAX])),
                Data::I64(_) => (Data::I64(vec![i64::MIN]), Data::I64(vec![i64::MAX])),
                Data::I16(_) => (Data::I16(vec![i16::MIN]), Data::I16(vec![i16::MAX])),
                Data::I8(_) => (Data::I8(vec![i8::MIN]), Data::I8(vec![i8::MAX])),
                Data::U64(_) => (Data::U64(vec![0]), Data::U64(vec![u64::MAX])),
                Data::U32(_) => (Data::U32(vec![0]), Data::U32(vec![u32::MAX])),
                Data::U16(_) => (Data::U16(vec![0]), Data::U16(vec![u16::MAX])),
                Data::U8(_) => (Data::U8(vec![0]), Data::U8(vec![u8::MAX])),
                Data::F64(_) => (
                    Data::F64(vec![if *min_attr == f32::MIN {
                        f64::MIN
                    } else {
                        f64::from(*min_attr)
                    }]),
                    Data::F64(vec![if *max_attr == f32::MAX {
                        f64::MAX
                    } else {
                        f64::from(*max_attr)
                    }]),
                ),
                Data::F16(_) => (
                    Data::F16(vec![half::f16::from_f32(*min_attr)]),
                    Data::F16(vec![half::f16::from_f32(*max_attr)]),
                ),
                _ => return Err(Error::Unsupported("Clip data type".into())),
            };
            let low = Tensor {
                shape: vec![],
                data: bounds.0,
            };
            let high = Tensor {
                shape: vec![],
                data: bounds.1,
            };
            let lower = if *has_min { args[1] } else { &low };
            let upper = args
                .get(1 + usize::from(*has_min))
                .copied()
                .unwrap_or(&high);
            let y = elementwise(&Op::Binary(Binary::Max), a, lower)?;
            return elementwise(&Op::Binary(Binary::Min), &y, upper);
        }
        Op::ClassLabels { classes, ignore } => {
            return crate::loss::checked_labels(a, *classes, *ignore);
        }
        Op::PoolGradient {
            window,
            max,
            global,
            ceil,
            pad,
        } => return crate::pool::backward(a, args[1], window, *max, *global, *ceil, *pad),
        Op::IndexGradient(op, shape) => return crate::adjoint::index_gradient(op, shape, args),
        Op::Trilu { upper } => return crate::index::trilu(a, args.get(1).copied(), *upper),
        Op::Tile => return crate::index::tile(a, args[1]),
        Op::Range => return crate::index::range(args),
        Op::CumSum { exclusive, reverse } => {
            return crate::reduce::cumsum(a, args[1], *exclusive, *reverse);
        }
        Op::ArgExtreme {
            axis,
            keep,
            last,
            max,
        } => return crate::index::arg_extreme(a, *axis, *keep, *last, *max),
        Op::Variadic { binary, mean } => {
            let mut result = a.clone();
            for next in &args[1..] {
                result = elementwise(&Op::Binary(*binary), &result, next)?;
            }
            if *mean {
                let Data::F32(v) = &mut result.data else {
                    return Err(Error::Unsupported("non-float Mean".into()));
                };
                for value in v {
                    *value /= args.len() as f32;
                }
            }
            return Ok(result);
        }
        Op::Where => return select_where(a, args[1], args[2]),
        Op::Slice {
            has_axes,
            has_steps,
        } => return crate::slice::slice(args, *has_axes, *has_steps),
        Op::ConstantOfShape(fill) => {
            let shape = crate::shape::int_vector(a)?
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| Error::Invalid("invalid fill shape".into()))
                })
                .collect::<Result<Vec<_>>>()?;
            let data = fill.data.select(std::iter::repeat_n(0, volume(&shape)?));
            return Ok(Tensor { shape, data });
        }
        Op::CastUnclamped(to) => {
            return Ok(Tensor {
                shape: a.shape.clone(),
                data: a
                    .data
                    .cast_policy(to.unwrap_or_else(|| i64::from(args[1].data.dtype())), false)?,
            });
        }
        Op::Cast(to) => {
            return Ok(Tensor {
                shape: a.shape.clone(),
                data: a.data.cast(*to)?,
            });
        }
        Op::CastLike => {
            return Ok(Tensor {
                shape: a.shape.clone(),
                data: a.data.cast(i64::from(args[1].data.dtype()))?,
            });
        }
        Op::Concat(axis) => return crate::shape::concat(args, *axis),
        Op::Gather { axis, elements } => return crate::shape::gather(a, args[1], *axis, *elements),
        Op::ResizeNearest => {
            return crate::shape::resize_nearest(a, crate::shape::int_vector(args[1])?);
        }
        Op::InstanceNorm(eps) => return crate::normalize::instance(args, *eps),
        Op::ConvGradient(conv, wrt) => return conv.backward(args, *wrt),
        Op::Conv(conv) => return conv.run(args),
        Op::MatMul => return crate::matrix::matmul(a, args[1]),
        Op::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
        } => return crate::matrix::gemm(args, *trans_a, *trans_b, *alpha, *beta),
        Op::Shape { start, end } => return Ok(crate::shape::slice_shape(&a.shape, *start, *end)),
        Op::Size => {
            return Ok(Tensor {
                shape: vec![],
                data: Data::I64(vec![volume(&a.shape)? as i64]),
            });
        }
        Op::Reshape { allow_zero } => {
            return Ok(with_shape(crate::shape::reshape(
                &a.shape,
                crate::shape::int_vector(args[1])?,
                *allow_zero,
            )?));
        }
        Op::Squeeze { axes, insert, .. } => {
            let axes = if let Some(t) = args.get(1) {
                Some(crate::shape::axes_vector(t)?)
            } else {
                axes.as_deref()
            };
            return Ok(with_shape(crate::shape::squeeze(&a.shape, axes, *insert)?));
        }
        Op::Flatten { axis } => {
            let split = if *axis == a.shape.len() as i64 {
                a.shape.len()
            } else {
                crate::reduce::axis(*axis, a.shape.len())?
            };
            return Ok(with_shape(vec![
                volume(&a.shape[..split])?,
                volume(&a.shape[split..])?,
            ]));
        }
        Op::Transpose { perm } => return crate::shape::transpose(a, perm.as_deref()),
        Op::Expand => return crate::shape::expand(a, args[1]),
        _ => (),
    }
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
            (Op::Unary(f, alpha, beta), Data::F64(v)) => Data::F64(
                v.iter()
                    .map(|&x| f.apply64(x, (*alpha).into(), (*beta).into()))
                    .collect(),
            ),
            (Op::Unary(f, alpha, beta), Data::F16(v)) => Data::F16(
                v.iter()
                    .map(|x| half::f16::from_f32(f.apply(x.to_f32(), *alpha, *beta)))
                    .collect(),
            ),
            (Op::IsNaN, Data::F64(v)) => Data::Bool(v.iter().map(|x| x.is_nan()).collect()),
            (Op::IsNaN, Data::F16(v)) => Data::Bool(v.iter().map(|x| x.is_nan()).collect()),
            (Op::IsNaN, Data::F32(v)) => Data::Bool(v.iter().map(|x| x.is_nan()).collect()),
            (Op::Not, Data::Bool(v)) => Data::Bool(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::U8(v)) => Data::U8(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::I8(v)) => Data::I8(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::U16(v)) => Data::U16(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::I16(v)) => Data::I16(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::U32(v)) => Data::U32(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::U64(v)) => Data::U64(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::I32(v)) => Data::I32(v.iter().map(|x| !x).collect()),
            (Op::BitwiseNot, Data::I64(v)) => Data::I64(v.iter().map(|x| !x).collect()),
            (Op::Unary(Unary::Neg, ..), Data::I32(v)) => {
                Data::I32(v.iter().map(|x| x.wrapping_neg()).collect())
            }
            (Op::Unary(Unary::Neg, ..), Data::I64(v)) => {
                Data::I64(v.iter().map(|x| x.wrapping_neg()).collect())
            }
            (Op::Unary(Unary::Abs, ..), Data::I32(v)) => {
                Data::I32(v.iter().map(|x| x.wrapping_abs()).collect())
            }
            (Op::Unary(Unary::Abs, ..), Data::I64(v)) => {
                Data::I64(v.iter().map(|x| x.wrapping_abs()).collect())
            }
            (Op::Unary(Unary::Sign, ..), Data::I32(v)) => {
                Data::I32(v.iter().map(|x| x.signum()).collect())
            }
            (Op::Unary(Unary::Sign, ..), Data::I64(v)) => {
                Data::I64(v.iter().map(|x| x.signum()).collect())
            }
            _ => return Err(Error::Unsupported(format!("input dtype for {op:?}"))),
        };
        return Ok(Tensor {
            shape: a.shape.clone(),
            data,
        });
    }
    elementwise(op, a, args[1])
}

fn elementwise(op: &Op, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let shape = broadcast(&a.shape, &b.shape)?;
    if matches!(op, Op::Binary(Binary::PRelu)) && shape != a.shape {
        return Err(Error::Invalid("PRelu slope cannot expand input".into()));
    }
    let sa = broadcast_strides(&a.shape, &shape)?;
    let sb = broadcast_strides(&b.shape, &shape)?;
    let integer = |d: &Data| d.floats().is_err();
    if matches!(op, Op::Binary(Binary::Pow))
        && (a.data.dtype() != b.data.dtype() || integer(&a.data))
    {
        // Pow keeps the base type. As in the reference, the power is a double that
        // converts back, truncating for integer bases.
        let (Data::F64(x), Data::F64(y)) = (a.data.cast(11)?, b.data.cast(11)?) else {
            unreachable!()
        };
        let values = (0..volume(&shape)?)
            .map(|i| x[offset(i, &shape, &sa)].powf(y[offset(i, &shape, &sb)]))
            .collect();
        return Ok(Tensor {
            shape,
            data: Data::F64(values).cast(i64::from(a.data.dtype()))?,
        });
    }
    let pairs = (0..volume(&shape)?).map(|i| (offset(i, &shape, &sa), offset(i, &shape, &sb)));
    let data = match (op, &a.data, &b.data) {
        (_, Data::U8(a), Data::U8(b)) => match op {
            Op::Binary(f) => Data::U8(
                pairs
                    .map(|(i, j)| f.unsigned(a[i] as u64, b[j] as u64).map(|x| x as u8))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::U8(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::U8(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= u8::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (_, Data::I8(a), Data::I8(b)) => match op {
            Op::Binary(f) => Data::I8(
                pairs
                    .map(|(i, j)| f.integer(a[i] as i64, b[j] as i64).map(|x| x as i8))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::I8(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::I8(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= i8::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (_, Data::U16(a), Data::U16(b)) => match op {
            Op::Binary(f) => Data::U16(
                pairs
                    .map(|(i, j)| f.unsigned(a[i] as u64, b[j] as u64).map(|x| x as u16))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::U16(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::U16(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= u16::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (_, Data::I16(a), Data::I16(b)) => match op {
            Op::Binary(f) => Data::I16(
                pairs
                    .map(|(i, j)| f.integer(a[i] as i64, b[j] as i64).map(|x| x as i16))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::I16(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::I16(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= i16::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (_, Data::U32(a), Data::U32(b)) => match op {
            Op::Binary(f) => Data::U32(
                pairs
                    .map(|(i, j)| f.unsigned(a[i] as u64, b[j] as u64).map(|x| x as u32))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::U32(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::U32(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= u32::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (_, Data::U64(a), Data::U64(b)) => match op {
            Op::Binary(f) => Data::U64(
                pairs
                    .map(|(i, j)| f.unsigned(a[i] as u64, b[j] as u64).map(|x| x as u64))
                    .collect::<Result<_>>()?,
            ),
            Op::Bitwise(f) => Data::U64(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect()),
            Op::BitShift(left) => Data::U64(
                pairs
                    .map(|(i, j)| {
                        if b[j] as u64 >= u64::BITS as u64 {
                            0
                        } else if *left {
                            a[i] << b[j]
                        } else {
                            a[i] >> b[j]
                        }
                    })
                    .collect(),
            ),
            Op::Compare(f) => Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect()),
            _ => return Err(Error::Unsupported(format!("integer {op:?}"))),
        },
        (Op::Compare(f), Data::Strings(a), Data::Strings(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(&a[i], &b[j])).collect())
        }
        (Op::Bitwise(f), Data::I32(a), Data::I32(b)) => {
            Data::I32(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect())
        }
        (Op::Bitwise(f), Data::I64(a), Data::I64(b)) => {
            Data::I64(pairs.map(|(i, j)| f.bits(a[i], b[j])).collect())
        }
        (Op::Binary(Binary::Mod { fmod: false }), Data::F32(_), _) => {
            return Err(Error::Invalid("floating Mod requires fmod=1".into()));
        }
        (Op::Binary(f), Data::I64(a), Data::I64(b)) => Data::I64(
            pairs
                .map(|(i, j)| f.integer(a[i], b[j]))
                .collect::<Result<_>>()?,
        ),
        (Op::Binary(f), Data::I32(a), Data::I32(b)) => Data::I32(
            pairs
                .map(|(i, j)| {
                    f.integer(i64::from(a[i]), i64::from(b[j]))
                        .map(|v| v as i32)
                })
                .collect::<Result<_>>()?,
        ),
        (Op::Binary(f), Data::F64(a), Data::F64(b)) => {
            Data::F64(pairs.map(|(i, j)| f.apply64(a[i], b[j])).collect())
        }
        (Op::Compare(f), Data::F64(a), Data::F64(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
        (Op::Binary(f), Data::F16(a), Data::F16(b)) => Data::F16(
            pairs
                .map(|(i, j)| half::f16::from_f32(f.apply(a[i].to_f32(), b[j].to_f32())))
                .collect(),
        ),
        (Op::Compare(f), Data::F16(a), Data::F16(b)) => {
            Data::Bool(pairs.map(|(i, j)| f.apply(a[i], b[j])).collect())
        }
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

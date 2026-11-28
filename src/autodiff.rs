//! Reverse-mode differentiation appends ordinary IR instructions to a fixed-shape forward graph.
use crate::{
    Error, Result,
    ir::{Binary, Compare, Instruction, Op, Program, Shapes, Unary},
    reduce::{Reduction, axis},
    tensor::{Data, Tensor, broadcast, volume},
};
use std::collections::{HashMap, HashSet};

mod lower;

struct Emit {
    prefix: String,
    instructions: Vec<Instruction>,
}
impl Emit {
    fn node(&mut self, op: Op, args: &[&str]) -> String {
        let name = format!("{}{}", self.prefix, self.instructions.len());
        self.instructions.push(Instruction {
            op,
            inputs: args.iter().map(|s| s.to_string()).collect(),
            outputs: vec![name.clone()],
        });
        name
    }
    fn tensor(&mut self, t: Tensor) -> String {
        self.node(Op::Constant(t), &[])
    }
    fn scalar(&mut self, x: f32) -> String {
        self.tensor(Tensor {
            shape: vec![],
            data: Data::F32(vec![x]),
        })
    }
    fn dims(&mut self, shape: &[usize]) -> String {
        self.tensor(Tensor {
            shape: vec![shape.len()],
            data: Data::I64(shape.iter().map(|&x| x as i64).collect()),
        })
    }
    fn unary(&mut self, op: Unary, x: &str) -> String {
        self.node(Op::Unary(op, 0., 0.), &[x])
    }
    fn binary(&mut self, op: Binary, a: &str, b: &str) -> String {
        self.node(Op::Binary(op), &[a, b])
    }
    fn scale(&mut self, a: &str, v: f32) -> String {
        let k = self.scalar(v);
        self.binary(Binary::Mul, a, &k)
    }
    fn reshape(&mut self, x: &str, shape: &[usize]) -> String {
        let dim = self.dims(shape);
        self.node(Op::Reshape { allow_zero: true }, &[x, &dim])
    }
    fn sum(&mut self, x: &str, axes: Vec<i64>) -> String {
        self.node(
            Op::Reduce {
                kind: Reduction::Sum,
                axes,
                keep: true,
                noop: false,
                input_axes: false,
            },
            &[x],
        )
    }
    fn unbroadcast(&mut self, x: &str, from: &[usize], to: &[usize]) -> Result<String> {
        if from == to {
            return Ok(x.into());
        }
        if from.len() < to.len() || broadcast(to, from)? != from {
            return Err(Error::Invalid("invalid adjoint broadcast".into()));
        }
        let lead = from.len() - to.len();
        let axes = (0..from.len())
            .filter(|&j| j < lead || to[j - lead] != from[j])
            .map(|j| j as i64)
            .collect::<Vec<_>>();
        let grad = if axes.is_empty() {
            x.into()
        } else {
            self.sum(x, axes)
        };
        Ok(self.reshape(&grad, to))
    }
    fn swap_last(&mut self, x: &str, rank: usize) -> String {
        let mut perm: Vec<_> = (0..rank as i64).collect();
        perm.swap(rank - 1, rank - 2);
        self.node(Op::Transpose { perm: Some(perm) }, &[x])
    }
    fn select(&mut self, cmp: Compare, a: &str, b: &str, yes: &str, no: &str) -> String {
        let pred = self.node(Op::Compare(cmp), &[a, b]);
        self.node(Op::Where, &[&pred, yes, no])
    }

    fn matmul_vjp(
        &mut self,
        a: &str,
        b: &str,
        da: &[usize],
        db: &[usize],
        g: &str,
        want_a: bool,
    ) -> Result<String> {
        if da.is_empty() || db.is_empty() {
            return Err(Error::Invalid("matmul gradient rank".into()));
        }
        let mut sa = da.to_vec();
        let mut sb = db.to_vec();
        let left = if da.len() == 1 {
            sa.insert(0, 1);
            self.reshape(a, &sa)
        } else {
            a.into()
        };
        let right = if db.len() == 1 {
            sb.push(1);
            self.reshape(b, &sb)
        } else {
            b.into()
        };
        let mut batch = broadcast(&sa[..sa.len() - 2], &sb[..sb.len() - 2])?;
        let (m, k, n) = (sa[sa.len() - 2], sa[sa.len() - 1], sb[sb.len() - 1]);
        let promoted = if da.len() == 1 || db.len() == 1 {
            self.reshape(g, &[batch.as_slice(), &[m, n]].concat())
        } else {
            g.into()
        };
        if want_a {
            let bt = self.swap_last(&right, sb.len());
            let raw = self.node(Op::MatMul, &[&promoted, &bt]);
            batch.extend([m, k]);
            let dx = self.unbroadcast(&raw, &batch, &sa)?;
            Ok(if sa != da { self.reshape(&dx, da) } else { dx })
        } else {
            let at = self.swap_last(&left, sa.len());
            let raw = self.node(Op::MatMul, &[&at, &promoted]);
            batch.extend([k, n]);
            let dx = self.unbroadcast(&raw, &batch, &sb)?;
            Ok(if sb != db { self.reshape(&dx, db) } else { dx })
        }
    }
}

fn differentiable_input(op: &Op, j: usize) -> bool {
    match op {
        Op::Shape { .. }
        | Op::Size
        | Op::ArgExtreme { .. }
        | Op::Compare(_)
        | Op::Logical(_)
        | Op::Bitwise(_)
        | Op::BitwiseNot
        | Op::Not
        | Op::IsNaN
        | Op::ConstantOfShape(_)
        | Op::Range
        | Op::ClassLabels { .. }
        | Op::Constant(_) => false,
        Op::Cast(to) => *to == 1,
        Op::Gather { .. }
        | Op::Slice { .. }
        | Op::ResizeNearest
        | Op::Expand
        | Op::Squeeze { .. }
        | Op::Split { .. }
        | Op::Reshape { .. }
        | Op::Tile
        | Op::Trilu { .. }
        | Op::CumSum { .. }
        | Op::CastLike
        | Op::Reduce { .. } => j == 0,
        Op::Where => j != 0,
        _ => true,
    }
}

/// Differentiate the sum of the selected output. Training uses a scalar loss.
impl Program {
    pub fn differentiate(
        &mut self,
        mut shapes: Shapes,
        output: &str,
        parameters: &[String],
    ) -> Result<()> {
        if !self.gradient_shapes.is_empty() {
            return Err(Error::Invalid("graph already differentiated".into()));
        }
        if !self.outputs.iter().any(|n| n == output) {
            return Err(Error::Invalid("unknown differentiation output".into()));
        }
        let mut prefix = "__gradient_".to_string();
        while shapes.keys().any(|k| k.starts_with(&prefix)) {
            prefix.push('_')
        }
        let mut active = HashSet::new();
        for p in parameters {
            if !self.inputs.contains(p) && !self.initializers.contains_key(p) {
                return Err(Error::Invalid(format!("unknown parameter {p}")));
            }
            if !active.insert(p.as_str()) {
                return Err(Error::Invalid("duplicate parameter".into()));
            }
        }
        if self
            .inputs
            .iter()
            .chain(self.initializers.keys())
            .chain(self.instructions.iter().flat_map(|n| &n.outputs))
            .any(|name| !name.is_empty() && !shapes.contains_key(name))
        {
            return Err(Error::Invalid("incomplete forward shape map".into()));
        }
        let mut replacements = lower::replacements(self, &mut shapes, &prefix)?;
        let forward: Vec<_> = self
            .instructions
            .iter()
            .enumerate()
            .flat_map(|(i, n)| {
                replacements
                    .get(&i)
                    .map(Vec::as_slice)
                    .unwrap_or_else(|| std::slice::from_ref(n))
            })
            .collect();
        for n in &forward {
            if n.inputs
                .iter()
                .enumerate()
                .any(|(j, k)| differentiable_input(&n.op, j) && active.contains(k.as_str()))
            {
                active.extend(n.outputs.iter().map(String::as_str));
            }
        }
        let mut e = Emit {
            prefix,
            instructions: vec![],
        };
        let shape = |name: &str| {
            shapes
                .get(name)
                .map(Vec::as_slice)
                .ok_or_else(|| Error::Invalid(format!("missing forward shape for {name}")))
        };
        let seed = e.tensor(Tensor {
            shape: shape(output)?.to_vec(),
            data: Data::F32(vec![1.; volume(shape(output)?)?]),
        });
        let mut grads = HashMap::from([(output.to_string(), seed)]);
        for n in forward.iter().rev() {
            if !n.outputs.iter().any(|o| grads.contains_key(o)) {
                continue;
            }
            if !n
                .inputs
                .iter()
                .enumerate()
                .any(|(j, k)| differentiable_input(&n.op, j) && active.contains(k.as_str()))
            {
                continue;
            }
            if let Op::Split { axis, .. } = &n.op {
                let input = &n.inputs[0];
                if active.contains(input.as_str()) {
                    let mut parts = Vec::new();
                    for name in &n.outputs {
                        let part = if let Some(v) = grads.get(name) {
                            v.clone()
                        } else {
                            let dims = shape(name)?;
                            e.tensor(Tensor {
                                shape: dims.to_vec(),
                                data: Data::F32(vec![0.; volume(dims)?]),
                            })
                        };
                        parts.push(part);
                    }
                    let v = e.node(
                        Op::Concat(*axis),
                        &parts.iter().map(String::as_str).collect::<Vec<_>>(),
                    );
                    let dx = if let Some(prev) = grads.get(input) {
                        e.binary(Binary::Add, prev, &v)
                    } else {
                        v
                    };
                    grads.insert(input.clone(), dx);
                }
                continue;
            }
            if n.outputs.len() != 1
                && !(matches!(n.op, Op::Pool { .. })
                    && n.outputs[1..].iter().all(|o| !grads.contains_key(o)))
            {
                return Err(Error::Unsupported(format!(
                    "multi-output gradient {:?}",
                    n.op
                )));
            }
            let y = &n.outputs[0];
            let g = grads[y].clone();
            let sy = shape(y)?;
            for (j, x) in n.inputs.iter().enumerate() {
                if !differentiable_input(&n.op, j) || !active.contains(x.as_str()) {
                    continue;
                }
                let sx = shape(x)?;
                let dx = match &n.op {
                    Op::Identity => g.clone(),
                    Op::CumSum { exclusive, reverse } if j == 0 => e.node(
                        Op::CumSum {
                            exclusive: *exclusive,
                            reverse: !*reverse,
                        },
                        &[&g, &n.inputs[1]],
                    ),
                    Op::Reshape { .. } | Op::Flatten { .. } | Op::Squeeze { .. } if j == 0 => {
                        e.reshape(&g, sx)
                    }
                    Op::Slice { .. } | Op::Gather { .. } | Op::ResizeNearest if j == 0 => {
                        let mut inputs = vec![g.as_str()];
                        inputs.extend(n.inputs[1..].iter().map(String::as_str));
                        e.node(
                            Op::IndexGradient(Box::new(n.op.clone()), sx.to_vec()),
                            &inputs,
                        )
                    }
                    Op::Trilu { .. } if j == 0 => {
                        let mut inputs = vec![g.as_str()];
                        inputs.extend(n.inputs[1..].iter().map(String::as_str));
                        e.node(n.op.clone(), &inputs)
                    }
                    Op::Clip {
                        min_attr,
                        max_attr,
                        has_min,
                    } => {
                        let min = if *has_min {
                            n.inputs[1].clone()
                        } else {
                            e.scalar(*min_attr)
                        };
                        let max = n
                            .inputs
                            .get(1 + usize::from(*has_min))
                            .cloned()
                            .unwrap_or_else(|| e.scalar(*max_attr));
                        let input = &n.inputs[0];
                        let zero = e.scalar(0.);
                        let masked = if j == 0 {
                            let low = e.select(Compare::GreaterOrEqual, input, &min, &g, &zero);
                            e.select(Compare::LessOrEqual, input, &max, &low, &zero)
                        } else if j == 1 && *has_min {
                            let low = e.select(Compare::Less, input, &min, &g, &zero);
                            e.select(Compare::LessOrEqual, &min, &max, &low, &zero)
                        } else {
                            let val = e.binary(Binary::Max, input, &min);
                            e.select(Compare::Greater, &val, &max, &g, &zero)
                        };
                        e.unbroadcast(&masked, sy, sx)?
                    }
                    Op::Cast(1) | Op::CastLike if j == 0 => g.clone(),
                    Op::Expand if j == 0 => e.unbroadcast(&g, sy, sx)?,
                    Op::Transpose { perm } => {
                        let rank = sx.len();
                        let mut inv = (0..rank as i64).rev().collect::<Vec<_>>();
                        if let Some(p) = perm {
                            for (i, &d) in p.iter().enumerate() {
                                inv[d as usize] = i as i64
                            }
                        }
                        e.node(Op::Transpose { perm: Some(inv) }, &[&g])
                    }
                    Op::Binary(f) => {
                        let a = &n.inputs[0];
                        let b = &n.inputs[1];
                        let grad = match f {
                            Binary::Add => g.clone(),
                            Binary::Sub if j == 0 => g.clone(),
                            Binary::Sub => e.unary(Unary::Neg, &g),
                            Binary::Mul => e.binary(Binary::Mul, &g, &n.inputs[1 - j]),
                            Binary::Div if j == 0 => e.binary(Binary::Div, &g, b),
                            Binary::Div => {
                                let gy = e.binary(Binary::Mul, &g, y);
                                let v = e.binary(Binary::Div, &gy, b);
                                e.unary(Unary::Neg, &v)
                            }
                            Binary::Pow if j == 0 => {
                                let one = e.scalar(1.);
                                let exp = e.binary(Binary::Sub, b, &one);
                                let z = e.binary(Binary::Pow, a, &exp);
                                let v = e.binary(Binary::Mul, b, &z);
                                e.binary(Binary::Mul, &g, &v)
                            }
                            Binary::Pow => {
                                let log = e.unary(Unary::Log, a);
                                let v = e.binary(Binary::Mul, y, &log);
                                e.binary(Binary::Mul, &g, &v)
                            }
                            Binary::PRelu => {
                                let zero = e.scalar(0.);
                                let one = e.scalar(1.);
                                let slope = if j == 0 {
                                    e.select(Compare::Greater, a, &zero, &one, b)
                                } else {
                                    e.select(Compare::Greater, a, &zero, &zero, a)
                                };
                                e.binary(Binary::Mul, &g, &slope)
                            }
                            Binary::Mod { fmod: true } => {
                                if j == 0 {
                                    g.clone()
                                } else {
                                    let quotient = e.binary(Binary::Div, a, b);
                                    let mag = e.unary(Unary::Abs, &quotient);
                                    let whole = e.unary(Unary::Floor, &mag);
                                    let sign = e.unary(Unary::Sign, &quotient);
                                    let q = e.binary(Binary::Mul, &sign, &whole);
                                    let v = e.binary(Binary::Mul, &q, &g);
                                    e.unary(Unary::Neg, &v)
                                }
                            }
                            _ => return Err(Error::Unsupported(format!("gradient of {f:?}"))),
                        };
                        e.unbroadcast(&grad, sy, sx)?
                    }
                    Op::Unary(f, alpha, beta) => {
                        let slope = match f {
                            Unary::Neg => e.scalar(-1.),
                            Unary::Exp => y.clone(),
                            Unary::Log => e.unary(Unary::Reciprocal, x),
                            Unary::Sin => e.unary(Unary::Cos, x),
                            Unary::Cos => {
                                let s = e.unary(Unary::Sin, x);
                                e.unary(Unary::Neg, &s)
                            }
                            Unary::Abs => e.unary(Unary::Sign, x),
                            Unary::Sqrt => {
                                let half = e.scalar(0.5);
                                e.binary(Binary::Div, &half, y)
                            }
                            Unary::Sigmoid => {
                                let one = e.scalar(1.);
                                let v = e.binary(Binary::Sub, &one, y);
                                e.binary(Binary::Mul, y, &v)
                            }
                            Unary::Tanh => {
                                let one = e.scalar(1.);
                                let v = e.binary(Binary::Mul, y, y);
                                e.binary(Binary::Sub, &one, &v)
                            }
                            Unary::Softplus => e.unary(Unary::Sigmoid, x),
                            Unary::Relu => e.unary(Unary::Sign, y),
                            Unary::Reciprocal => {
                                let sq = e.binary(Binary::Mul, y, y);
                                e.unary(Unary::Neg, &sq)
                            }
                            Unary::Erf => {
                                let sq = e.binary(Binary::Mul, x, x);
                                let neg = e.unary(Unary::Neg, &sq);
                                let ex = e.unary(Unary::Exp, &neg);
                                e.scale(&ex, 2. / std::f32::consts::PI.sqrt())
                            }
                            Unary::Ceil | Unary::Floor | Unary::Round | Unary::Sign => e.scalar(0.),
                            Unary::Sinh => e.unary(Unary::Cosh, x),
                            Unary::Cosh => e.unary(Unary::Sinh, x),
                            Unary::Tan => {
                                let sq = e.binary(Binary::Mul, y, y);
                                let one = e.scalar(1.);
                                e.binary(Binary::Add, &one, &sq)
                            }
                            Unary::Acos
                            | Unary::Asin
                            | Unary::Asinh
                            | Unary::Acosh
                            | Unary::Atan
                            | Unary::Atanh => {
                                let one = e.scalar(1.);
                                let sq = e.binary(Binary::Mul, x, x);
                                let v = match f {
                                    Unary::Acosh => e.binary(Binary::Sub, &sq, &one),
                                    Unary::Acos | Unary::Asin | Unary::Atanh => {
                                        e.binary(Binary::Sub, &one, &sq)
                                    }
                                    _ => e.binary(Binary::Add, &one, &sq),
                                };
                                let denom = if matches!(f, Unary::Atan | Unary::Atanh) {
                                    v
                                } else {
                                    e.unary(Unary::Sqrt, &v)
                                };
                                let slope = e.unary(Unary::Reciprocal, &denom);
                                if matches!(f, Unary::Acos) {
                                    e.unary(Unary::Neg, &slope)
                                } else {
                                    slope
                                }
                            }
                            Unary::Softsign => {
                                let abs = e.unary(Unary::Abs, x);
                                let one = e.scalar(1.);
                                let denom = e.binary(Binary::Add, &one, &abs);
                                let sq = e.binary(Binary::Mul, &denom, &denom);
                                e.unary(Unary::Reciprocal, &sq)
                            }
                            Unary::Elu | Unary::LeakyRelu | Unary::Selu => {
                                let zero = e.scalar(0.);
                                let one = e.scalar(1.);
                                let negative = if matches!(f, Unary::LeakyRelu) {
                                    e.scalar(*alpha)
                                } else {
                                    let ex = e.unary(Unary::Exp, x);
                                    e.scale(&ex, *alpha)
                                };
                                let slope = e.select(Compare::Greater, x, &zero, &one, &negative);
                                if matches!(f, Unary::Selu) {
                                    e.scale(&slope, *beta)
                                } else {
                                    slope
                                }
                            }
                            Unary::ThresholdedRelu => {
                                let a = e.scalar(*alpha);
                                let one = e.scalar(1.);
                                let zero = e.scalar(0.);
                                e.select(Compare::Greater, x, &a, &one, &zero)
                            }
                            Unary::HardSigmoid => {
                                let one = e.scalar(1.);
                                let zero = e.scalar(0.);
                                let a = e.scalar(*alpha);
                                let inner = e.select(Compare::Less, y, &one, &a, &zero);
                                e.select(Compare::Greater, y, &zero, &inner, &zero)
                            }
                            Unary::HardSwish => {
                                let lo = e.scalar(-3.);
                                let hi = e.scalar(3.);
                                let one = e.scalar(1.);
                                let zero = e.scalar(0.);
                                let half = e.scalar(0.5);
                                let scaled = e.scale(x, 1. / 3.);
                                let linear = e.binary(Binary::Add, &scaled, &half);
                                let inner = e.select(Compare::Less, x, &hi, &linear, &one);
                                e.select(Compare::Greater, x, &lo, &inner, &zero)
                            }
                        };
                        e.binary(Binary::Mul, &g, &slope)
                    }
                    Op::Pool {
                        window,
                        max,
                        global,
                        ceil,
                        include_pad,
                        ..
                    } => e.node(
                        Op::PoolGradient {
                            window: window.clone(),
                            max: *max,
                            global: *global,
                            ceil: *ceil,
                            pad: *include_pad,
                        },
                        &[x, &g],
                    ),
                    Op::Conv(spec) => {
                        if j == 2 {
                            let axes = (0..sy.len())
                                .filter(|&d| d != 1)
                                .map(|d| d as i64)
                                .collect();
                            let sum = e.sum(&g, axes);
                            e.reshape(&sum, sx)
                        } else {
                            e.node(
                                Op::ConvGradient(spec.clone(), j),
                                &[&n.inputs[0], &n.inputs[1], &g],
                            )
                        }
                    }
                    Op::LayerNorm {
                        axis: d,
                        epsilon,
                        rms,
                    } => {
                        let input = &n.inputs[0];
                        let src = shape(input)?;
                        let d = axis(*d, src.len())?;
                        let axes = (d..src.len()).map(|i| i as i64).collect::<Vec<_>>();
                        let mean = |e: &mut Emit, v: &str| {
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
                        let center = if *rms {
                            input.clone()
                        } else {
                            let m = mean(&mut e, input);
                            e.binary(Binary::Sub, input, &m)
                        };
                        let square = e.binary(Binary::Mul, &center, &center);
                        let var = mean(&mut e, &square);
                        let eps = e.scalar(*epsilon);
                        let denom = e.binary(Binary::Add, &var, &eps);
                        let root = e.unary(Unary::Sqrt, &denom);
                        let norm = e.binary(Binary::Div, &center, &root);
                        if j == 0 {
                            let gy = e.binary(Binary::Mul, &g, &n.inputs[1]);
                            let v = e.binary(Binary::Mul, &gy, &norm);
                            let mv = mean(&mut e, &v);
                            let proj = e.binary(Binary::Mul, &norm, &mv);
                            let mut dz = e.binary(Binary::Sub, &gy, &proj);
                            if !rms {
                                let mg = mean(&mut e, &gy);
                                dz = e.binary(Binary::Sub, &dz, &mg)
                            }
                            e.binary(Binary::Div, &dz, &root)
                        } else if j == 1 {
                            let v = e.binary(Binary::Mul, &g, &norm);
                            e.unbroadcast(&v, src, sx)?
                        } else {
                            e.unbroadcast(&g, src, sx)?
                        }
                    }
                    Op::Gemm {
                        trans_a,
                        trans_b,
                        alpha,
                        beta,
                    } => {
                        if j == 2 {
                            let bg = e.scale(&g, *beta);
                            e.unbroadcast(&bg, sy, sx)?
                        } else {
                            let a = &n.inputs[0];
                            let b = &n.inputs[1];
                            let mut sa = shape(a)?.to_vec();
                            let mut sb = shape(b)?.to_vec();
                            let left = if *trans_a {
                                sa.swap(0, 1);
                                e.swap_last(a, 2)
                            } else {
                                a.clone()
                            };
                            let right = if *trans_b {
                                sb.swap(0, 1);
                                e.swap_last(b, 2)
                            } else {
                                b.clone()
                            };
                            let raw = e.matmul_vjp(&left, &right, &sa, &sb, &g, j == 0)?;
                            let grad = if (j == 0 && *trans_a) || (j == 1 && *trans_b) {
                                e.swap_last(&raw, 2)
                            } else {
                                raw
                            };
                            e.scale(&grad, *alpha)
                        }
                    }
                    Op::Where if j > 0 => {
                        let z = e.scalar(0.);
                        let (a, b) = if j == 1 { (&g, &z) } else { (&z, &g) };
                        let v = e.node(Op::Where, &[&n.inputs[0], a, b]);
                        e.unbroadcast(&v, sy, sx)?
                    }
                    Op::Variadic {
                        binary: Binary::Add,
                        mean,
                    } => {
                        let v = if *mean {
                            e.scale(&g, 1. / n.inputs.len() as f32)
                        } else {
                            g.clone()
                        };
                        e.unbroadcast(&v, sy, sx)?
                    }
                    Op::Variadic {
                        binary: Binary::Max | Binary::Min,
                        ..
                    } => {
                        let mut hits = Vec::new();
                        for arg in &n.inputs {
                            let matched = e.node(Op::Compare(Compare::Equal), &[arg, y]);
                            hits.push(e.node(Op::Cast(1), &[&matched]));
                        }
                        let mut count = hits[0].clone();
                        for hit in &hits[1..] {
                            count = e.binary(Binary::Add, &count, hit);
                        }
                        let weight = e.binary(Binary::Div, &hits[j], &count);
                        let v = e.binary(Binary::Mul, &g, &weight);
                        e.unbroadcast(&v, sy, sx)?
                    }
                    Op::Concat(d) => {
                        let d = axis(*d, sy.len())?;
                        let mut start = 0;
                        for prev in &n.inputs[..j] {
                            start += shape(prev)?[d];
                        }
                        let a = e.dims(&[start]);
                        let b = e.dims(&[start + sx[d]]);
                        let ax = e.dims(&[d]);
                        e.node(
                            Op::Slice {
                                has_axes: true,
                                has_steps: false,
                            },
                            &[&g, &a, &b, &ax],
                        )
                    }
                    Op::Tile if j == 0 => {
                        let mut interleave = Vec::new();
                        for (&a, &b) in sx.iter().zip(sy) {
                            interleave.extend([if a == 0 { 0 } else { b / a }, a]);
                        }
                        let v = e.reshape(&g, &interleave);
                        let axes = (0..interleave.len() as i64).step_by(2).collect();
                        let summed = e.sum(&v, axes);
                        e.reshape(&summed, sx)
                    }
                    Op::MatMul => e.matmul_vjp(
                        &n.inputs[0],
                        &n.inputs[1],
                        shape(&n.inputs[0])?,
                        shape(&n.inputs[1])?,
                        &g,
                        j == 0,
                    )?,
                    Op::Reduce {
                        kind,
                        axes,
                        keep,
                        noop,
                        ..
                    } if j == 0 => {
                        let axes = if let Some(name) = n.inputs.get(1) {
                            let t = self.initializers.get(name).ok_or_else(|| {
                                Error::Unsupported(
                                    "gradient requires constant reduction axes".into(),
                                )
                            })?;
                            crate::shape::int_vector(t)?.to_vec()
                        } else {
                            axes.clone()
                        };
                        let mut dims = sx.to_vec();
                        let mut count = 1usize;
                        let axes = if axes.is_empty() && !noop {
                            (0..sx.len() as i64).collect()
                        } else {
                            axes.clone()
                        };
                        for &d in &axes {
                            let d = axis(d, sx.len())?;
                            count *= sx[d];
                            dims[d] = 1;
                        }
                        let gy = if *keep {
                            g.clone()
                        } else {
                            e.reshape(&g, &dims)
                        };
                        let sizes = e.dims(sx);
                        let expanded = e.node(Op::Expand, &[&gy, &sizes]);
                        match kind {
                            Reduction::Sum => expanded,
                            Reduction::Mean => e.scale(&expanded, 1. / count as f32),
                            Reduction::SumSquare => {
                                let v = e.binary(Binary::Mul, &expanded, x);
                                e.scale(&v, 2.)
                            }
                            Reduction::L1 => {
                                let sign = e.unary(Unary::Sign, x);
                                e.binary(Binary::Mul, &expanded, &sign)
                            }
                            Reduction::L2
                            | Reduction::LogSum
                            | Reduction::LogSumExp
                            | Reduction::Max
                            | Reduction::Min
                            | Reduction::Prod => {
                                let yr = if *keep {
                                    y.clone()
                                } else {
                                    e.reshape(y, &dims)
                                };
                                let zero = e.scalar(0.);
                                let slope = match kind {
                                    Reduction::L2 => {
                                        let ratio = e.binary(Binary::Div, x, &yr);
                                        e.select(Compare::Equal, &yr, &zero, &zero, &ratio)
                                    }
                                    Reduction::LogSum => {
                                        let neg = e.unary(Unary::Neg, &yr);
                                        e.unary(Unary::Exp, &neg)
                                    }
                                    Reduction::LogSumExp => {
                                        let shift = e.binary(Binary::Sub, x, &yr);
                                        e.unary(Unary::Exp, &shift)
                                    }
                                    Reduction::Max | Reduction::Min => {
                                        let hits = e.node(Op::Compare(Compare::Equal), &[x, &yr]);
                                        let weights = e.node(Op::Cast(1), &[&hits]);
                                        let ties = if axes.is_empty() {
                                            weights.clone()
                                        } else {
                                            e.sum(&weights, axes.clone())
                                        };
                                        e.binary(Binary::Div, &weights, &ties)
                                    }
                                    Reduction::Prod => {
                                        let one = e.scalar(1.);
                                        let nz = e.select(Compare::Equal, x, &zero, &one, x);
                                        let prod = e.node(
                                            Op::Reduce {
                                                kind: Reduction::Prod,
                                                axes: axes.clone(),
                                                keep: true,
                                                noop: *noop,
                                                input_axes: false,
                                            },
                                            &[&nz],
                                        );
                                        let hits = e.node(Op::Compare(Compare::Equal), &[x, &zero]);
                                        let w = e.node(Op::Cast(1), &[&hits]);
                                        let zeros = if axes.is_empty() {
                                            w.clone()
                                        } else {
                                            e.sum(&w, axes.clone())
                                        };
                                        let singles =
                                            e.select(Compare::Equal, &zeros, &one, &prod, &zero);
                                        let at_zero = e.node(Op::Where, &[&hits, &singles, &zero]);
                                        let dense = e.binary(Binary::Div, &yr, &nz);
                                        e.select(Compare::Equal, &zeros, &zero, &dense, &at_zero)
                                    }
                                    _ => unreachable!(),
                                };
                                e.binary(Binary::Mul, &expanded, &slope)
                            }
                        }
                    }
                    Op::Softmax {
                        axis: d,
                        log,
                        flatten,
                    } => {
                        let d = axis(*d, sx.len())?;
                        let axes = if *flatten {
                            (d..sx.len()).map(|j| j as i64).collect()
                        } else {
                            vec![d as i64]
                        };
                        if *log {
                            let sum = e.sum(&g, axes);
                            let prob = e.unary(Unary::Exp, y);
                            let weighted = e.binary(Binary::Mul, &sum, &prob);
                            e.binary(Binary::Sub, &g, &weighted)
                        } else {
                            let v = e.binary(Binary::Mul, &g, y);
                            let sum = e.sum(&v, axes);
                            let z = e.binary(Binary::Sub, &g, &sum);
                            e.binary(Binary::Mul, y, &z)
                        }
                    }
                    _ => {
                        return Err(Error::Unsupported(format!(
                            "gradient of {:?} input {j}",
                            n.op
                        )));
                    }
                };
                let next = if let Some(previous) = grads.get(x) {
                    e.binary(Binary::Add, previous, &dx)
                } else {
                    dx
                };
                grads.insert(x.clone(), next);
            }
        }
        let mut outputs = vec![output.to_owned()];
        for p in parameters {
            let grad = if let Some(k) = grads.get(p) {
                k.clone()
            } else {
                e.tensor(Tensor {
                    shape: shape(p)?.to_vec(),
                    data: Data::F32(vec![0.; volume(shape(p)?)?]),
                })
            };
            outputs.push(grad);
        }
        // Commit only after all gradient rules and shapes have been checked.
        if !replacements.is_empty() {
            for (i, n) in std::mem::take(&mut self.instructions)
                .into_iter()
                .enumerate()
            {
                if let Some(part) = replacements.remove(&i) {
                    self.instructions.extend(part)
                } else {
                    self.instructions.push(n)
                }
            }
        }
        self.outputs = outputs;
        self.instructions.extend(e.instructions);
        self.gradient_shapes = shapes;
        Ok(())
    }
}

#[test]
fn failed_specialization_preserves_the_forward_graph() {
    let tensor = |v: f32| Tensor {
        shape: vec![1],
        data: Data::F32(vec![v]),
    };
    let input = vec![
        Tensor {
            shape: vec![1, 1, 2],
            data: Data::F32(vec![1., 2.]),
        },
        Tensor {
            shape: vec![2],
            data: Data::F32(vec![3., 4.]),
        },
    ];
    let mut p = Program {
        inputs: vec!["x".into(), "vector".into()],
        outputs: vec!["y".into()],
        declarations: vec![],
        input_types: vec![],
        gradient_shapes: Shapes::new(),
        initializers: HashMap::from([("w".into(), tensor(1.)), ("b".into(), tensor(0.))]),
        instructions: vec![
            Instruction {
                op: Op::InstanceNorm(1e-5),
                inputs: vec!["x".into(), "w".into(), "b".into()],
                outputs: vec!["norm".into()],
            },
            Instruction {
                op: Op::MatMul,
                inputs: vec!["norm".into(), "vector".into()],
                outputs: vec!["y".into()],
            },
        ],
    };
    let expected = p.run(input.clone()).unwrap();
    let mut shapes = p.trace_shapes(input.clone()).unwrap();
    shapes.insert("vector".into(), vec![]);
    assert!(p.differentiate(shapes, "y", &["x".into()]).is_err());
    assert!(matches!(
        &p.instructions[..],
        [
            Instruction {
                op: Op::InstanceNorm(_),
                ..
            },
            _
        ]
    ));
    assert_eq!(p.run(input).unwrap(), expected);
}

//! Reverse-mode differentiation appends ordinary IR instructions to a fixed-shape forward graph.
use crate::{
    Error, Result,
    ir::{Binary, Instruction, Op, Program, Shapes, Unary},
    reduce::{Reduction, axis},
    tensor::{Data, Tensor, broadcast, volume},
};
use std::collections::{HashMap, HashSet};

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

/// Differentiate the sum of the selected output. Training uses a scalar loss.
impl Program {
    pub fn differentiate(
        &mut self,
        shapes: Shapes,
        output: &str,
        parameters: &[String],
    ) -> Result<()> {
        if !self.gradient_shapes.is_empty() {
            return Err(Error::Invalid("graph already differentiated".into()));
        }
        if !self.outputs.iter().any(|n| n == output) {
            return Err(Error::Invalid("unknown differentiation output".into()));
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
        for n in &self.instructions {
            if n.inputs.iter().any(|k| active.contains(k.as_str())) {
                active.extend(n.outputs.iter().map(String::as_str));
            }
        }
        let mut prefix = "__gradient_".to_string();
        while shapes.keys().any(|k| k.starts_with(&prefix)) {
            prefix.push('_')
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
        for n in self.instructions.iter().rev() {
            if !n.outputs.iter().any(|o| grads.contains_key(o)) {
                continue;
            }
            if !n.inputs.iter().any(|k| active.contains(k.as_str())) {
                continue;
            }
            if n.outputs.len() != 1 {
                return Err(Error::Unsupported(format!(
                    "multi-output gradient {:?}",
                    n.op
                )));
            }
            let y = &n.outputs[0];
            let g = grads[y].clone();
            let sy = shape(y)?;
            for (j, x) in n.inputs.iter().enumerate() {
                if !active.contains(x.as_str()) {
                    continue;
                }
                let sx = shape(x)?;
                let dx = match &n.op {
                    Op::Identity => g.clone(),
                    Op::Reshape { .. } | Op::Flatten { .. } | Op::Squeeze { .. } if j == 0 => {
                        e.reshape(&g, sx)
                    }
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
                            _ => return Err(Error::Unsupported(format!("gradient of {f:?}"))),
                        };
                        e.unbroadcast(&grad, sy, sx)?
                    }
                    Op::Unary(f, _, _) => {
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
                            _ => return Err(Error::Unsupported(format!("gradient of {f:?}"))),
                        };
                        e.binary(Binary::Mul, &g, &slope)
                    }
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
                        for d in axes {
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
                            _ => {
                                return Err(Error::Unsupported(format!(
                                    "gradient of reduction {kind:?}"
                                )));
                            }
                        }
                    }
                    Op::Softmax {
                        axis: d,
                        log,
                        flatten: false,
                    } => {
                        if *log {
                            let sum = e.sum(&g, vec![*d]);
                            let prob = e.unary(Unary::Exp, y);
                            let weighted = e.binary(Binary::Mul, &sum, &prob);
                            e.binary(Binary::Sub, &g, &weighted)
                        } else {
                            let v = e.binary(Binary::Mul, &g, y);
                            let sum = e.sum(&v, vec![*d]);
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
        self.outputs = outputs;
        self.instructions.extend(e.instructions);
        self.gradient_shapes = shapes;
        Ok(())
    }
}

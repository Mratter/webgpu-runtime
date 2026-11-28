use crate::reduce::Reduction;
use crate::{
    Error, Result,
    onnx::{Attribute, Model, Node, Opset},
    tensor::Tensor,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub enum Unary {
    Abs,
    Acos,
    Acosh,
    Asin,
    Asinh,
    Atan,
    Atanh,
    Ceil,
    Cos,
    Cosh,
    Exp,
    Erf,
    Floor,
    Log,
    Neg,
    Reciprocal,
    Relu,
    Round,
    Sign,
    Sin,
    Sinh,
    Sqrt,
    Tan,
    Tanh,
    Sigmoid,
    Softplus,
    Softsign,
    Elu,
    LeakyRelu,
    HardSigmoid,
    HardSwish,
    ThresholdedRelu,
    Selu,
}
macro_rules! unary_float {
    ($name:ident, $ty:ty) => {
        pub fn $name(self, x: $ty, alpha: $ty, beta: $ty) -> $ty {
            match self {
                Self::Abs => x.abs(),
                Self::Acos => x.acos(),
                Self::Acosh => x.acosh(),
                Self::Asin => x.asin(),
                Self::Asinh => x.asinh(),
                Self::Atan => x.atan(),
                Self::Atanh => x.atanh(),
                Self::Ceil => x.ceil(),
                Self::Cos => x.cos(),
                Self::Cosh => x.cosh(),
                Self::Erf => libm::erf(x as f64) as $ty,
                Self::Exp => x.exp(),
                Self::Floor => x.floor(),
                Self::Log => x.ln(),
                Self::Neg => -x,
                Self::Reciprocal => 1.0 / x,
                Self::Relu => {
                    if x < 0.0 {
                        0.0
                    } else {
                        x
                    }
                }
                Self::Round => x.round_ties_even(),
                Self::Sign => {
                    if x == 0.0 {
                        x
                    } else if x.is_nan() {
                        <$ty>::NAN
                    } else {
                        x.signum()
                    }
                }
                Self::Sin => x.sin(),
                Self::Sinh => x.sinh(),
                Self::Sqrt => x.sqrt(),
                Self::Tan => x.tan(),
                Self::Tanh => x.tanh(),
                Self::Sigmoid => {
                    if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        x.exp() / (1.0 + x.exp())
                    }
                }
                Self::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
                Self::Softsign => x / (1.0 + x.abs()),
                Self::Elu => {
                    if x < 0.0 {
                        alpha * x.exp_m1()
                    } else {
                        x
                    }
                }
                Self::LeakyRelu => {
                    if x < 0.0 {
                        alpha * x
                    } else {
                        x
                    }
                }
                Self::HardSigmoid => (alpha * x + beta).clamp(0.0, 1.0),
                Self::HardSwish => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
                Self::ThresholdedRelu => {
                    if x > alpha {
                        x
                    } else {
                        0.0
                    }
                }
                Self::Selu => beta * if x > 0.0 { x } else { alpha * x.exp_m1() },
            }
        }
    };
}
impl Unary {
    unary_float!(apply, f32);
    unary_float!(apply64, f64);
}
#[derive(Debug, Clone, Copy)]
pub enum Binary {
    Mod { fmod: bool },
    Max,
    Min,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    PRelu,
}
macro_rules! binary_float {
    ($name:ident, $ty:ty) => {
        pub fn $name(self, a: $ty, b: $ty) -> $ty {
            match self {
                Self::Max | Self::Min if a.is_nan() || b.is_nan() => <$ty>::NAN,
                Self::Max => a.max(b),
                Self::Min => a.min(b),
                Self::Mod { .. } => a % b,
                Self::Add => a + b,
                Self::Sub => a - b,
                Self::Mul => a * b,
                Self::Div => a / b,
                Self::Pow => a.powf(b),
                Self::PRelu => {
                    if a < 0.0 {
                        a * b
                    } else {
                        a
                    }
                }
            }
        }
    };
}
impl Binary {
    pub fn integer(self, a: i64, b: i64) -> Result<i64> {
        Ok(match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Div if b != 0 => a.wrapping_div(b),
            Self::Mod { fmod } if b != 0 => {
                let r = a.wrapping_rem(b);
                if fmod || r == 0 || (r < 0) == (b < 0) {
                    r
                } else {
                    r + b
                }
            }
            Self::Div | Self::Mod { .. } => {
                return Err(Error::Invalid("integer divisor is zero".into()));
            }
            Self::Max => a.max(b),
            Self::Min => a.min(b),
            _ => return Err(Error::Unsupported(format!("integer {self:?}"))),
        })
    }

    pub fn unsigned(self, a: u64, b: u64) -> Result<u64> {
        Ok(match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Max => a.max(b),
            Self::Min => a.min(b),
            Self::Div if b != 0 => a / b,
            Self::Mod { .. } if b != 0 => a % b,
            Self::Div | Self::Mod { .. } => {
                return Err(Error::Invalid("integer divisor is zero".into()));
            }
            _ => return Err(Error::Unsupported(format!("unsigned {self:?}"))),
        })
    }
    binary_float!(apply, f32);
    binary_float!(apply64, f64);
}
#[derive(Debug, Clone, Copy)]
pub enum Compare {
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}
impl Compare {
    pub fn apply<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Equal => a == b,
            Self::Less => a < b,
            Self::LessOrEqual => a <= b,
            Self::Greater => a > b,
            Self::GreaterOrEqual => a >= b,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub enum Logical {
    And,
    Or,
    Xor,
}
impl Logical {
    pub(crate) fn bits<T>(self, x: T, y: T) -> T
    where
        T: std::ops::BitAnd<Output = T>
            + std::ops::BitOr<Output = T>
            + std::ops::BitXor<Output = T>,
    {
        match self {
            Self::And => x & y,
            Self::Or => x | y,
            Self::Xor => x ^ y,
        }
    }
}
#[derive(Debug, Clone)]
pub enum Op {
    /// An operator that only the CPU backend implements; see `extended.rs`.
    Extended(crate::extended::Extended),
    Bitwise(Logical),
    BitShift(bool),
    BitwiseNot,
    Clip {
        min_attr: f32,
        max_attr: f32,
        has_min: bool,
    },
    Trilu {
        upper: bool,
    },
    Split {
        axis: i64,
        lengths: Option<Vec<i64>>,
        allow_tail: bool,
    },
    Tile,
    Range,
    CumSum {
        exclusive: bool,
        reverse: bool,
    },
    ArgExtreme {
        axis: i64,
        keep: bool,
        last: bool,
        max: bool,
    },
    Variadic {
        binary: Binary,
        mean: bool,
    },
    Loss {
        aggregate: crate::loss::Aggregation,
        ignore: Option<i64>,
        from_logits: bool,
    },
    LayerNorm {
        axis: i64,
        epsilon: f32,
        rms: bool,
    },
    BatchNorm {
        epsilon: f32,
        momentum: f32,
        train: bool,
    },
    Where,
    Slice {
        has_axes: bool,
        has_steps: bool,
    },
    ConstantOfShape(Tensor),
    Cast(i64),
    CastUnclamped(Option<i64>),
    CastLike,
    Concat(i64),
    Gather {
        axis: i64,
        elements: bool,
    },
    Pool {
        window: crate::conv::Conv,
        max: bool,
        global: bool,
        ceil: bool,
        include_pad: bool,
        columns: bool,
    },
    Conv(crate::conv::Conv),
    ConvGradient(crate::conv::Conv, usize),
    PoolGradient {
        window: crate::conv::Conv,
        max: bool,
        global: bool,
        ceil: bool,
        pad: bool,
    },
    IndexGradient(Box<Op>, Vec<usize>),
    ClassLabels {
        classes: usize,
        ignore: Option<i64>,
    },
    MatMul,
    InstanceNorm(f32),
    ResizeNearest,
    Gemm {
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    },
    Shape {
        start: i64,
        end: i64,
    },
    Size,
    Reshape {
        allow_zero: bool,
    },
    Flatten {
        axis: i64,
    },
    Expand,
    Squeeze {
        axes: Option<Vec<i64>>,
        insert: bool,
        input_axes: bool,
    },
    Transpose {
        perm: Option<Vec<i64>>,
    },
    Reduce {
        kind: Reduction,
        axes: Vec<i64>,
        keep: bool,
        noop: bool,
        input_axes: bool,
    },
    Softmax {
        axis: i64,
        log: bool,
        flatten: bool,
    },
    Constant(Tensor),
    Identity,
    Unary(Unary, f32, f32),
    Binary(Binary),
    Compare(Compare),
    Logical(Logical),
    Not,
    IsNaN,
}
#[derive(Debug)]
pub struct Instruction {
    pub op: Op,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}
pub type Shapes = HashMap<String, Vec<usize>>;

pub struct Program {
    pub(crate) gradient_shapes: Shapes,
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) declarations: Vec<crate::onnx::Value>,
    /// Declared types of the inputs, kept for subgraphs too.
    pub(crate) input_types: Vec<crate::onnx::Value>,
    pub(crate) initializers: HashMap<String, Tensor>,
    pub(crate) instructions: Vec<Instruction>,
}

pub(crate) fn attr<'a>(node: &'a Node, name: &str, kind: i32) -> Result<Option<&'a Attribute>> {
    let a = node.attrs.iter().find(|a| a.name == name);
    if a.is_some_and(|a| a.kind != kind) {
        return Err(Error::Invalid(format!("{} attribute {name} type", node.op)));
    }
    Ok(a)
}

fn constant(node: &Node) -> Result<Tensor> {
    use crate::tensor::Data;
    let [a] = node.attrs.as_slice() else {
        return Err(Error::Invalid("Constant needs one value attribute".into()));
    };
    let (shape, data) = match (a.name.as_str(), a.kind) {
        ("value", 4) => {
            return Tensor::decode(
                a.tensor
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing constant tensor".into()))?,
            );
        }
        ("value_int", 2) => (vec![], Data::I64(vec![a.i])),
        ("value_float", 1) => (vec![], Data::F32(vec![a.f])),
        ("value_ints", 7) => (vec![a.ints.len()], Data::I64(a.ints.clone())),
        ("value_floats", 6) => (vec![a.floats.len()], Data::F32(a.floats.clone())),
        _ => return Err(Error::Invalid("Constant attribute type".into())),
    };
    Ok(Tensor { shape, data })
}

impl Instruction {
    fn lower(n: &Node, version: i64, opsets: &[Opset]) -> Result<Self> {
        let extended = crate::extended::lower(n, version, opsets)?;
        if extended.is_none() && !n.domain.is_empty() && n.domain != "ai.onnx" {
            return Err(Error::Unsupported(n.operator()));
        }
        if let Some(op) = extended {
            // Omitted trailing inputs need no placeholder; inner ones keep their empty name.
            let mut inputs = n.inputs.clone();
            while inputs.last().is_some_and(String::is_empty) {
                inputs.pop();
            }
            let ((least, most), (fewest, outputs)) = crate::extended::arity(&op);
            if !(least..=most).contains(&inputs.len())
                || !(fewest..=outputs).contains(&n.outputs.len())
                || n.outputs.iter().all(String::is_empty)
            {
                return Err(Error::Invalid(format!("{} arity", n.op)));
            }
            return Ok(Self {
                op: Op::Extended(op),
                inputs,
                outputs: n.outputs.clone(),
            });
        }
        let (mut alpha, mut beta) = (0.0, 0.0);
        let attrs: &[&str] = match n.op.as_str() {
            "BitShift" => &["direction"],
            "Clip" if version < 11 => &["min", "max"],
            "Trilu" => &["upper"],
            "CumSum" if version >= 11 => &["exclusive", "reverse"],
            "Split" if version >= 18 => &["axis", "num_outputs"],
            "Split" if version >= 13 => &["axis"],
            "Split" => &["axis", "split"],
            "ArgMax" | "ArgMin" => &["axis", "keepdims", "select_last_index"],
            "Mod" => &["fmod"],
            "NegativeLogLikelihoodLoss" | "SoftmaxCrossEntropyLoss" => {
                &["reduction", "ignore_index"]
            }
            "LayerNormalization" | "RMSNormalization" => &["axis", "epsilon", "stash_type"],
            "BatchNormalization" if version >= 14 => &["epsilon", "momentum", "training_mode"],
            "BatchNormalization" if version >= 9 => &["epsilon", "momentum"],
            "ConstantOfShape" => &["value"],
            "Resize" => &[
                "mode",
                "coordinate_transformation_mode",
                "nearest_mode",
                "cubic_coeff_a",
            ],
            "InstanceNormalization" => &["epsilon"],
            "Cast" => &["to", "saturate"],
            "CastLike" => &["saturate"],
            "Concat" | "Gather" | "GatherElements" => &["axis"],
            "MaxPool" => &[
                "kernel_shape",
                "strides",
                "dilations",
                "pads",
                "auto_pad",
                "ceil_mode",
                "storage_order",
            ],
            "AveragePool" => &[
                "kernel_shape",
                "strides",
                "dilations",
                "pads",
                "auto_pad",
                "ceil_mode",
                "count_include_pad",
            ],
            "Conv" => &[
                "kernel_shape",
                "pads",
                "strides",
                "dilations",
                "group",
                "auto_pad",
            ],
            "Gemm" if version >= 7 => {
                alpha = 1.0;
                beta = 1.0;
                &["transA", "transB", "alpha", "beta"]
            }
            "Shape" if version >= 15 => &["start", "end"],
            "Reshape" if version >= 14 => &["allowzero"],
            "Squeeze" | "Unsqueeze" if version < 13 => &["axes"],
            "Transpose" => &["perm"],
            "Flatten" => &["axis"],
            s if s.starts_with("Reduce") => {
                if version >= if s == "ReduceSum" { 13 } else { 18 } {
                    &["keepdims", "noop_with_empty_axes"]
                } else {
                    &["keepdims", "axes"]
                }
            }
            "Softmax" | "LogSoftmax" => &["axis"],
            "Constant" => &[
                "value",
                "value_int",
                "value_ints",
                "value_float",
                "value_floats",
            ],
            "Elu" | "ThresholdedRelu" => {
                alpha = 1.0;
                &["alpha"]
            }
            "LeakyRelu" => {
                alpha = 0.01;
                &["alpha"]
            }
            "HardSigmoid" => {
                alpha = 0.2;
                beta = 0.5;
                &["alpha", "beta"]
            }
            "Selu" => {
                alpha = 1.6732632;
                beta = 1.050701;
                &["alpha", "gamma"]
            }
            _ => &[],
        };
        if let Some(a) = n.attrs.iter().find(|a| !attrs.contains(&a.name.as_str())) {
            return Err(Error::Unsupported(format!(
                "{} attribute {}",
                n.operator(),
                a.name
            )));
        }
        if let Some(a) = attr(n, "alpha", 1)? {
            alpha = a.f;
        }
        for name in ["beta", "gamma"] {
            if let Some(a) = attr(n, name, 1)? {
                beta = a.f;
            }
        }
        let op = match n.op.as_str() {
            "BitShift" => Op::BitShift(match attr(n, "direction", 3)?.map(|a| a.s.as_slice()) {
                Some(b"LEFT") => true,
                Some(b"RIGHT") => false,
                _ => return Err(Error::Invalid("BitShift direction".into())),
            }),
            "BitwiseAnd" if version >= 18 => Op::Bitwise(Logical::And),
            "BitwiseOr" if version >= 18 => Op::Bitwise(Logical::Or),
            "BitwiseXor" if version >= 18 => Op::Bitwise(Logical::Xor),
            "BitwiseNot" if version >= 18 => Op::BitwiseNot,
            "Clip" => Op::Clip {
                min_attr: attr(n, "min", 1)?.map_or(f32::MIN, |a| a.f),
                max_attr: attr(n, "max", 1)?.map_or(f32::MAX, |a| a.f),
                has_min: n.inputs.get(1).is_some_and(|s| !s.is_empty()),
            },
            "Trilu" => Op::Trilu {
                upper: attr(n, "upper", 2)?.is_none_or(|a| a.i != 0),
            },
            "Split" => {
                let count = attr(n, "num_outputs", 2)?.map(|a| a.i);
                let split_input = n.inputs.get(1).is_some_and(|s| !s.is_empty());
                if (version >= 18 && (split_input == count.is_some()))
                    || count.is_some_and(|v| usize::try_from(v) != Ok(n.outputs.len()))
                {
                    return Err(Error::Invalid("Split num_outputs or sizes input".into()));
                }
                Op::Split {
                    axis: attr(n, "axis", 2)?.map_or(0, |a| a.i),
                    lengths: attr(n, "split", 7)?.map(|a| a.ints.clone()),
                    allow_tail: count.is_some(),
                }
            }
            "Tile" => Op::Tile,
            "Range" => Op::Range,
            "CumSum" if version >= 11 => Op::CumSum {
                exclusive: attr(n, "exclusive", 2)?.is_some_and(|a| a.i != 0),
                reverse: attr(n, "reverse", 2)?.is_some_and(|a| a.i != 0),
            },
            "ArgMax" | "ArgMin" => Op::ArgExtreme {
                axis: attr(n, "axis", 2)?.map_or(0, |a| a.i),
                keep: attr(n, "keepdims", 2)?.is_none_or(|a| a.i != 0),
                last: attr(n, "select_last_index", 2)?.is_some_and(|a| a.i != 0),
                max: n.op == "ArgMax",
            },
            "Max" | "Min" | "Sum" | "Mean" if version >= 8 => {
                let binary = match n.op.as_str() {
                    "Max" => Binary::Max,
                    "Min" => Binary::Min,
                    _ => Binary::Add,
                };
                Op::Variadic {
                    binary,
                    mean: n.op == "Mean",
                }
            }
            "Mod" => Op::Binary(Binary::Mod {
                fmod: attr(n, "fmod", 2)?.is_some_and(|a| a.i != 0),
            }),
            "NegativeLogLikelihoodLoss" | "SoftmaxCrossEntropyLoss" => {
                use crate::loss::Aggregation;
                let aggregate = match attr(n, "reduction", 3)?
                    .map(|a| a.s.as_slice())
                    .unwrap_or(b"mean")
                {
                    b"mean" => Aggregation::Mean,
                    b"sum" => Aggregation::Sum,
                    b"none" => Aggregation::None,
                    _ => return Err(Error::Invalid("unknown loss reduction".into())),
                };
                Op::Loss {
                    aggregate,
                    ignore: attr(n, "ignore_index", 2)?.map(|a| a.i),
                    from_logits: n.op == "SoftmaxCrossEntropyLoss",
                }
            }
            "LayerNormalization" | "RMSNormalization" => {
                if attr(n, "stash_type", 2)?.is_some_and(|a| a.i != 1) {
                    return Err(Error::Unsupported(format!("{} non-float stash_type", n.op)));
                }
                Op::LayerNorm {
                    axis: attr(n, "axis", 2)?.map_or(-1, |a| a.i),
                    epsilon: attr(n, "epsilon", 1)?.map_or(1e-5, |a| a.f),
                    rms: n.op == "RMSNormalization",
                }
            }
            "BatchNormalization" if version >= 9 => {
                if version < 14 && n.outputs.len() > 1 {
                    return Err(Error::Unsupported(
                        "legacy BatchNormalization training outputs".into(),
                    ));
                }
                Op::BatchNorm {
                    epsilon: attr(n, "epsilon", 1)?.map_or(1e-5, |a| a.f),
                    momentum: attr(n, "momentum", 1)?.map_or(0.9, |a| a.f),
                    train: attr(n, "training_mode", 2)?.is_some_and(|a| a.i != 0),
                }
            }
            "Where" => Op::Where,
            "Slice" if version >= 10 => {
                if !(3..=5).contains(&n.inputs.len()) {
                    return Err(Error::Invalid("Slice input count".into()));
                }
                Op::Slice {
                    has_axes: n.inputs.get(3).is_some_and(|s| !s.is_empty()),
                    has_steps: n.inputs.get(4).is_some_and(|s| !s.is_empty()),
                }
            }
            "ConstantOfShape" => {
                let fill = if let Some(a) = attr(n, "value", 4)? {
                    let t = Tensor::decode(
                        a.tensor
                            .as_ref()
                            .ok_or_else(|| Error::Invalid("missing fill tensor".into()))?,
                    )?;
                    if t.shape != [1] {
                        return Err(Error::Invalid(
                            "ConstantOfShape value requires shape [1]".into(),
                        ));
                    }
                    t
                } else {
                    Tensor {
                        shape: vec![1],
                        data: crate::tensor::Data::F32(vec![0.0]),
                    }
                };
                Op::ConstantOfShape(fill)
            }
            "Cast" | "CastLike" if attr(n, "saturate", 2)?.is_some_and(|a| a.i == 0) => {
                Op::CastUnclamped(if n.op == "Cast" {
                    Some(
                        attr(n, "to", 2)?
                            .ok_or_else(|| Error::Invalid("Cast target".into()))?
                            .i,
                    )
                } else {
                    None
                })
            }
            "Cast" => Op::Cast(
                attr(n, "to", 2)?
                    .ok_or_else(|| Error::Invalid("missing Cast target".into()))?
                    .i,
            ),
            "CastLike" => Op::CastLike,
            "Concat" => Op::Concat(
                attr(n, "axis", 2)?
                    .ok_or_else(|| Error::Invalid("missing Concat axis".into()))?
                    .i,
            ),
            "Gather" | "GatherElements" => Op::Gather {
                axis: attr(n, "axis", 2)?.map_or(0, |a| a.i),
                elements: n.op == "GatherElements",
            },
            "GlobalMaxPool" | "GlobalAveragePool" | "MaxPool" | "AveragePool" => Op::Pool {
                window: crate::conv::Conv::load(n)?,
                max: n.op.contains("Max"),
                global: n.op.starts_with("Global"),
                ceil: attr(n, "ceil_mode", 2)?.is_some_and(|a| a.i == 1),
                include_pad: attr(n, "count_include_pad", 2)?.is_some_and(|a| a.i == 1),
                columns: attr(n, "storage_order", 2)?.is_some_and(|a| a.i == 1),
            },
            "InstanceNormalization" => {
                Op::InstanceNorm(attr(n, "epsilon", 1)?.map_or(1e-5, |a| a.f))
            }
            "Resize" => {
                let string = |name, default: &[u8]| -> Result<Vec<u8>> {
                    Ok(attr(n, name, 3)?.map_or(default, |a| &a.s).to_vec())
                };
                if version < 11
                    || string("mode", b"nearest")? != b"nearest"
                    || string("coordinate_transformation_mode", b"half_pixel")? != b"asymmetric"
                    || string("nearest_mode", b"round_prefer_floor")? != b"floor"
                    || n.inputs.len() != 4
                    || n.inputs[0].is_empty()
                    || !n.inputs[1].is_empty()
                    || !n.inputs[2].is_empty()
                    || n.inputs[3].is_empty()
                {
                    return Err(Error::Unsupported(
                        "Resize requires nearest, asymmetric, floor and sizes".into(),
                    ));
                }
                Op::ResizeNearest
            }
            "Conv" => Op::Conv(crate::conv::Conv::load(n)?),
            "MatMul" => Op::MatMul,
            "Gemm" if version >= 7 => Op::Gemm {
                trans_a: attr(n, "transA", 2)?.is_some_and(|a| a.i != 0),
                trans_b: attr(n, "transB", 2)?.is_some_and(|a| a.i != 0),
                alpha,
                beta,
            },
            "Shape" => Op::Shape {
                start: attr(n, "start", 2)?.map_or(0, |a| a.i),
                end: attr(n, "end", 2)?.map_or(i64::MAX, |a| a.i),
            },
            "Size" => Op::Size,
            "Expand" => Op::Expand,
            "Reshape" if version >= 5 => Op::Reshape {
                allow_zero: attr(n, "allowzero", 2)?.is_some_and(|a| a.i != 0),
            },
            "Flatten" => Op::Flatten {
                axis: attr(n, "axis", 2)?.map_or(1, |a| a.i),
            },
            "Squeeze" | "Unsqueeze" => Op::Squeeze {
                axes: attr(n, "axes", 7)?.map(|a| a.ints.clone()),
                insert: n.op == "Unsqueeze",
                input_axes: version >= 13,
            },
            "Transpose" => Op::Transpose {
                perm: attr(n, "perm", 7)?.map(|a| a.ints.clone()),
            },
            "Softmax" | "LogSoftmax" => Op::Softmax {
                axis: attr(n, "axis", 2)?.map_or(if version < 13 { 1 } else { -1 }, |a| a.i),
                log: n.op == "LogSoftmax",
                flatten: version < 13,
            },
            "ReduceSum" | "ReduceMean" | "ReduceProd" | "ReduceMax" | "ReduceMin" | "ReduceL1"
            | "ReduceL2" | "ReduceSumSquare" | "ReduceLogSum" | "ReduceLogSumExp" => {
                let kind = match n.op.as_str() {
                    "ReduceSum" => Reduction::Sum,
                    "ReduceMean" => Reduction::Mean,
                    "ReduceProd" => Reduction::Prod,
                    "ReduceMax" => Reduction::Max,
                    "ReduceMin" => Reduction::Min,
                    "ReduceL1" => Reduction::L1,
                    "ReduceL2" => Reduction::L2,
                    "ReduceSumSquare" => Reduction::SumSquare,
                    "ReduceLogSum" => Reduction::LogSum,
                    "ReduceLogSumExp" => Reduction::LogSumExp,
                    _ => unreachable!(),
                };
                Op::Reduce {
                    kind,
                    axes: attr(n, "axes", 7)?
                        .map(|a| a.ints.clone())
                        .unwrap_or_default(),
                    keep: attr(n, "keepdims", 2)?.is_none_or(|a| a.i != 0),
                    noop: attr(n, "noop_with_empty_axes", 2)?.is_some_and(|a| a.i != 0),
                    input_axes: version >= if n.op == "ReduceSum" { 13 } else { 18 },
                }
            }
            "Constant" => Op::Constant(constant(n)?),
            "Identity" => Op::Identity,
            "Not" => Op::Not,
            "IsNaN" => Op::IsNaN,
            "Abs" => Op::Unary(Unary::Abs, alpha, beta),
            "Acos" => Op::Unary(Unary::Acos, alpha, beta),
            "Acosh" => Op::Unary(Unary::Acosh, alpha, beta),
            "Asin" => Op::Unary(Unary::Asin, alpha, beta),
            "Asinh" => Op::Unary(Unary::Asinh, alpha, beta),
            "Atan" => Op::Unary(Unary::Atan, alpha, beta),
            "Atanh" => Op::Unary(Unary::Atanh, alpha, beta),
            "Ceil" => Op::Unary(Unary::Ceil, alpha, beta),
            "Cos" => Op::Unary(Unary::Cos, alpha, beta),
            "Cosh" => Op::Unary(Unary::Cosh, alpha, beta),
            "Erf" => Op::Unary(Unary::Erf, alpha, beta),
            "Exp" => Op::Unary(Unary::Exp, alpha, beta),
            "Floor" => Op::Unary(Unary::Floor, alpha, beta),
            "Log" => Op::Unary(Unary::Log, alpha, beta),
            "Neg" => Op::Unary(Unary::Neg, alpha, beta),
            "Reciprocal" => Op::Unary(Unary::Reciprocal, alpha, beta),
            "Relu" => Op::Unary(Unary::Relu, alpha, beta),
            "Round" => Op::Unary(Unary::Round, alpha, beta),
            "Sign" => Op::Unary(Unary::Sign, alpha, beta),
            "Sin" => Op::Unary(Unary::Sin, alpha, beta),
            "Sinh" => Op::Unary(Unary::Sinh, alpha, beta),
            "Sqrt" => Op::Unary(Unary::Sqrt, alpha, beta),
            "Tan" => Op::Unary(Unary::Tan, alpha, beta),
            "Tanh" => Op::Unary(Unary::Tanh, alpha, beta),
            "Sigmoid" => Op::Unary(Unary::Sigmoid, alpha, beta),
            "Softplus" => Op::Unary(Unary::Softplus, alpha, beta),
            "Softsign" => Op::Unary(Unary::Softsign, alpha, beta),
            "Elu" => Op::Unary(Unary::Elu, alpha, beta),
            "LeakyRelu" => Op::Unary(Unary::LeakyRelu, alpha, beta),
            "HardSigmoid" => Op::Unary(Unary::HardSigmoid, alpha, beta),
            "HardSwish" => Op::Unary(Unary::HardSwish, alpha, beta),
            "ThresholdedRelu" => Op::Unary(Unary::ThresholdedRelu, alpha, beta),
            "Selu" => Op::Unary(Unary::Selu, alpha, beta),
            "Add" => Op::Binary(Binary::Add),
            "Sub" => Op::Binary(Binary::Sub),
            "Mul" => Op::Binary(Binary::Mul),
            "Div" => Op::Binary(Binary::Div),
            "Pow" => Op::Binary(Binary::Pow),
            "PRelu" => Op::Binary(Binary::PRelu),
            "Equal" => Op::Compare(Compare::Equal),
            "Less" => Op::Compare(Compare::Less),
            "LessOrEqual" => Op::Compare(Compare::LessOrEqual),
            "Greater" => Op::Compare(Compare::Greater),
            "GreaterOrEqual" => Op::Compare(Compare::GreaterOrEqual),
            "And" => Op::Logical(Logical::And),
            "Or" => Op::Logical(Logical::Or),
            "Xor" => Op::Logical(Logical::Xor),
            _ => return Err(Error::Unsupported(n.operator())),
        };
        if version < 7 && matches!(op, Op::Binary(_) | Op::Compare(_) | Op::Logical(_)) {
            return Err(Error::Unsupported(format!(
                "{} legacy broadcasting at opset {version}",
                n.op
            )));
        }
        let mut inputs = n.inputs.clone();
        if matches!(op, Op::Clip { .. }) && version >= 11 {
            if inputs.len() > 3 || inputs.first().is_none_or(String::is_empty) {
                return Err(Error::Invalid("Clip input count".into()));
            }
            inputs.retain(|s| !s.is_empty());
        }
        if matches!(op, Op::Trilu { .. } | Op::Split { .. })
            && inputs.len() == 2
            && inputs[1].is_empty()
        {
            inputs.pop();
        }
        if matches!(op, Op::Slice { .. }) {
            if inputs.len() < 3 || inputs[..3].iter().any(String::is_empty) {
                return Err(Error::Invalid("missing Slice input".into()));
            }
            inputs.retain(|s| !s.is_empty());
        }
        if matches!(
            op,
            Op::Gemm { .. } | Op::Conv(_) | Op::LayerNorm { rms: false, .. } | Op::Loss { .. }
        ) && inputs.len() == 3
            && inputs[2].is_empty()
        {
            inputs.pop();
        }
        if matches!(
            op,
            Op::Reduce {
                input_axes: true,
                ..
            } | Op::Squeeze {
                insert: false,
                input_axes: true,
                ..
            }
        ) && inputs.len() == 2
            && inputs[1].is_empty()
        {
            inputs.pop();
        }
        if matches!(op, Op::ResizeNearest) {
            inputs.retain(|n| !n.is_empty());
        }
        let arity = match op {
            Op::InstanceNorm(_) => 3..=3,
            Op::ResizeNearest => 2..=2,
            Op::Clip { .. } if version >= 11 => 1..=3,
            Op::Trilu { .. } => 1..=2,
            Op::Split { .. } if version >= 13 => 1..=2,
            Op::Range => 3..=3,
            Op::Tile | Op::CumSum { .. } => 2..=2,
            Op::Variadic { .. } => 1..=usize::MAX,
            Op::Loss { .. } => 2..=3,
            Op::LayerNorm { rms: true, .. } => 2..=2,
            Op::LayerNorm { rms: false, .. } => 2..=3,
            Op::BatchNorm { .. } => 5..=5,
            Op::Where => 3..=3,
            Op::Slice { .. } => 3..=5,
            Op::CastLike | Op::CastUnclamped(None) | Op::Gather { .. } => 2..=2,
            Op::Concat(_) => 1..=usize::MAX,
            Op::MatMul => 2..=2,
            Op::Gemm { .. } | Op::Conv(_) => 2..=3,
            Op::Reshape { .. }
            | Op::Expand
            | Op::Squeeze {
                input_axes: true,
                insert: true,
                ..
            } => 2..=2,
            Op::Squeeze {
                input_axes: true,
                insert: false,
                ..
            } => 1..=2,
            Op::Constant(_) => 0..=0,
            Op::Binary(_) | Op::Compare(_) | Op::Logical(_) | Op::Bitwise(_) | Op::BitShift(_) => {
                2..=2
            }
            Op::Reduce {
                input_axes: true, ..
            } => 1..=2,
            _ => 1..=1,
        };
        let output_arity = match op {
            Op::Pool { max: true, .. } => 1..=2,
            Op::Split { .. } => 1..=usize::MAX,
            Op::Loss {
                from_logits: true, ..
            } => 1..=2,
            Op::LayerNorm { rms: false, .. } => 1..=3,
            Op::BatchNorm { train: true, .. } => 3..=3,
            _ => 1..=1,
        };
        if !arity.contains(&inputs.len())
            || !output_arity.contains(&n.outputs.len())
            || n.outputs[0].is_empty()
        {
            return Err(Error::Invalid(format!("{} arity", n.op)));
        }
        Ok(Self {
            op,
            inputs,
            outputs: n.outputs.clone(),
        })
    }
}

impl Program {
    pub(crate) fn observe_shape(
        &self,
        name: &str,
        shape: &[usize],
        trace: &mut Option<&mut Shapes>,
    ) -> Result<()> {
        if self.gradient_shapes.get(name).is_some_and(|s| s != shape) {
            return Err(Error::Invalid(format!("training shape changed at {name}")));
        }
        if let Some(table) = trace {
            table.insert(name.to_owned(), shape.to_vec());
        }
        Ok(())
    }
    pub fn input_names(&self) -> &[String] {
        &self.inputs
    }
    pub fn output_names(&self) -> &[String] {
        &self.outputs
    }
    pub fn load(model: &Model) -> Result<Self> {
        let graph = model
            .graph
            .as_ref()
            .ok_or_else(|| Error::Invalid("missing graph".into()))?;
        Self::load_graph(graph, &model.opsets, false)
    }

    /// Load the body of If, Loop, Scan or SequenceMap. A subgraph may read values of the
    /// enclosing graphs, so names it does not define are resolved when it runs, and its
    /// inputs need no declared types.
    pub(crate) fn load_subgraph(graph: &crate::onnx::Graph, opsets: &[Opset]) -> Result<Self> {
        Self::load_graph(graph, opsets, true)
    }

    fn load_graph(graph: &crate::onnx::Graph, opsets: &[Opset], subgraph: bool) -> Result<Self> {
        let mut instructions = Vec::new();
        for n in &graph.nodes {
            let version = opsets
                .iter()
                .find(|s| s.domain == n.domain)
                .ok_or_else(|| Error::Invalid(format!("missing opset for {}", n.operator())))?
                .version;
            instructions.push(Instruction::lower(n, version, opsets)?);
        }
        let mut initializers = HashMap::new();
        for p in &graph.initializers {
            if initializers
                .insert(p.name.clone(), Tensor::decode(p)?)
                .is_some()
            {
                return Err(Error::Invalid("duplicate initializer".into()));
            }
        }
        let typed = |v: &crate::onnx::Value| {
            v.ty.as_ref()
                .is_some_and(|t| t.tensor.is_some() || t.sequence.is_some() || t.optional.is_some())
        };
        if !subgraph && graph.inputs.iter().chain(&graph.outputs).any(|v| !typed(v)) {
            return Err(Error::Unsupported("graph value without a type".into()));
        }
        let inputs: Vec<_> = graph
            .inputs
            .iter()
            .filter(|v| !initializers.contains_key(&v.name))
            .map(|v| v.name.clone())
            .collect();
        let outputs: Vec<_> = graph.outputs.iter().map(|v| v.name.clone()).collect();
        let mut names: HashSet<_> = initializers.keys().chain(&inputs).collect();
        if names.len() != initializers.len() + inputs.len() {
            return Err(Error::Invalid("duplicate graph input".into()));
        }
        for n in &instructions {
            let omitted = |name: &String| name.is_empty() && matches!(n.op, Op::Extended(_));
            let defined = |name: &String| subgraph || names.contains(name);
            if n.inputs.iter().any(|name| !omitted(name) && !defined(name))
                || n.outputs
                    .iter()
                    .filter(|s| !s.is_empty())
                    .any(|s| !names.insert(s))
            {
                return Err(Error::Invalid(format!(
                    "invalid graph edges at {}",
                    n.outputs[0]
                )));
            }
        }
        if !subgraph && outputs.iter().any(|name| !names.contains(name)) {
            return Err(Error::Invalid("undefined graph output".into()));
        }
        Ok(Self {
            gradient_shapes: Default::default(),
            inputs,
            outputs,
            declarations: if subgraph {
                vec![]
            } else {
                graph.inputs.clone()
            },
            input_types: graph.inputs.clone(),
            initializers,
            instructions,
        })
    }

    /// The declared rank of input `i`, if its declaration gives a tensor shape.
    pub(crate) fn declared_rank(&self, i: usize) -> Option<usize> {
        let name = self.inputs.get(i)?;
        let value = self.input_types.iter().find(|v| &v.name == name)?;
        Some(
            value
                .ty
                .as_ref()?
                .tensor
                .as_ref()?
                .shape
                .as_ref()?
                .dims
                .len(),
        )
    }

    /// True when a graph input or output is a sequence or optional, which only the CPU
    /// interpreter supports.
    pub fn has_composite_values(&self) -> bool {
        self.declarations
            .iter()
            .any(|v| v.ty.as_ref().is_some_and(|t| t.tensor.is_none()))
    }
}

use crate::{Error, Result, onnx::{Attribute, Model, Node}, tensor::Tensor};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub enum Unary { Abs,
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
    Selu }
impl Unary {
    pub fn apply(self, x:f32, alpha:f32, beta:f32) -> f32 {
        match self { Self::Abs => x.abs(),
            Self::Acos => x.acos(),
            Self::Acosh => x.acosh(),
            Self::Asin => x.asin(),
            Self::Asinh => x.asinh(),
            Self::Atan => x.atan(),
            Self::Atanh => x.atanh(),
            Self::Ceil => x.ceil(),
            Self::Cos => x.cos(),
            Self::Cosh => x.cosh(),
            Self::Exp => x.exp(),
            Self::Floor => x.floor(),
            Self::Log => x.ln(),
            Self::Neg => -x,
            Self::Reciprocal => 1.0/x,
            Self::Relu => if x < 0.0 {0.0} else {x},
            Self::Round => x.round_ties_even(),
            Self::Sign => if x == 0.0 { x } else if x.is_nan() {f32::NAN} else { x.signum() },
            Self::Sin => x.sin(),
            Self::Sinh => x.sinh(),
            Self::Sqrt => x.sqrt(),
            Self::Tan => x.tan(),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => if x >= 0.0 {1.0 / (1.0 + (-x).exp())} else {x.exp() / (1.0 + x.exp())},
            Self::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            Self::Softsign => x / (1.0+x.abs()),
            Self::Elu => if x < 0.0 {alpha*x.exp_m1()} else {x},
            Self::LeakyRelu => if x < 0.0 {alpha*x} else {x},
            Self::HardSigmoid => (alpha*x+beta).clamp(0.0,1.0),
            Self::HardSwish => x*(x/6.0+0.5).clamp(0.0,1.0),
            Self::ThresholdedRelu => if x>alpha { x } else {0.0},
            Self::Selu => beta * if x>0.0 {x} else {alpha*x.exp_m1()}, }
    }
}
#[derive(Debug, Clone, Copy)]
pub enum Binary { Add,
    Sub,
    Mul,
    Div,
    Pow,
    PRelu }
impl Binary {
    pub fn apply(self, a:f32,b:f32) -> f32 { match self {Self::Add => a+b,
            Self::Sub => a-b,
            Self::Mul => a*b,
            Self::Div => a/b,
            Self::Pow => a.powf(b),
            Self::PRelu => if a<0.0 {a*b} else {a}, } }
}
#[derive(Debug, Clone, Copy)]
pub enum Compare {Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual}
impl Compare {
    pub fn apply<T: PartialOrd>(self, a:T,b:T) -> bool {match self {
        Self::Equal=>a==b, Self::Less=>a<b, Self::LessOrEqual=>a<=b, Self::Greater=>a>b, Self::GreaterOrEqual=>a>=b
    }}
}
#[derive(Debug, Clone, Copy)]
pub enum Logical {And,
    Or,
    Xor}
#[derive(Debug)]
pub enum Op {
    Constant(Tensor), Identity, Unary(Unary, f32, f32), Binary(Binary), Compare(Compare), Logical(Logical), Not, IsNaN,
}
#[derive(Debug)]
pub struct Instruction {pub op: Op, pub inputs: Vec<String>, pub output: String}
pub struct Program {
    pub inputs: Vec<String>, pub outputs: Vec<String>, pub initializers: HashMap<String,Tensor>, pub instructions: Vec<Instruction>
}

pub(crate) fn attr<'a>(node:&'a Node, name:&str, kind:i32) -> Result<Option<&'a Attribute>> {
    let a=node.attrs.iter().find(|a|a.name==name);
    if a.is_some_and(|a|a.kind!=kind) {return Err(Error::Invalid(format!("{} attribute {name} type",node.op)));}
    Ok(a)
}

impl Instruction {
    fn lower(n:&Node, version:i64)->Result<Self> {
        if !n.domain.is_empty() && n.domain!="ai.onnx" {return Err(Error::Unsupported(n.operator()));}
        let (mut alpha,mut beta)=(0.0,0.0);
        let attrs: &[&str] = match n.op.as_str() {
            "Constant"=>&["value"],
            "Elu"|"ThresholdedRelu"=>{alpha=1.0; &["alpha"]},
            "LeakyRelu"=>{alpha=0.01; &["alpha"]},
            "HardSigmoid"=>{alpha=0.2;beta=0.5; &["alpha","beta"]},
            "Selu"=>{alpha=1.6732632;beta=1.050701; &["alpha","gamma"]},
            _=>&[]
        };
        if let Some(a)=n.attrs.iter().find(|a|!attrs.contains(&a.name.as_str())) {
            return Err(Error::Unsupported(format!("{} attribute {}", n.operator(),a.name)));
        }
        if let Some(a)=attr(n,"alpha",1)? {alpha=a.f;}
        for name in ["beta","gamma"] {if let Some(a)=attr(n,name,1)? {beta=a.f;}}
        let op = match n.op.as_str() {
            "Constant"=> Op::Constant(Tensor::decode(attr(n,"value",4)?.and_then(|a|a.tensor.as_ref()).ok_or_else(||Error::Invalid("constant value missing".into()))?)?),
            "Identity"=>Op::Identity, "Not"=>Op::Not,"IsNaN"=>Op::IsNaN,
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
            _=>return Err(Error::Unsupported(n.operator())),
        };
        if version < 7 && matches!(op,Op::Binary(_) | Op::Compare(_) | Op::Logical(_)) {
            return Err(Error::Unsupported(format!("{} legacy broadcasting at opset {version}",n.op)));
        }
        let arity=match op {Op::Constant(_)=>0,Op::Binary(_) | Op::Compare(_) | Op::Logical(_)=>2,_=>1};
        if n.inputs.len()!=arity || n.outputs.len()!=1 || n.outputs[0].is_empty() {
            return Err(Error::Invalid(format!("{} arity",n.op)));
        }
        Ok(Self {op, inputs:n.inputs.clone(), output:n.outputs[0].clone()})
    }
}

impl Program {
    pub fn load(model:&Model) -> Result<Self> {
        let graph=model.graph.as_ref().ok_or_else(||Error::Invalid("missing graph".into()))?;
        let mut instructions=Vec::new();
        for n in &graph.nodes {
            let version=model.opsets.iter().find(|s|s.domain==n.domain).ok_or_else(||Error::Invalid(format!("missing opset for {}",n.operator())))?.version;
            instructions.push(Instruction::lower(n,version)?);
        }
        let mut initializers=HashMap::new();
        for p in &graph.initializers {
            if initializers.insert(p.name.clone(), Tensor::decode(p)?).is_some() {return Err(Error::Invalid("duplicate initializer".into()));}
        }
        if graph.inputs.iter().chain(&graph.outputs).any(|v|v.ty.as_ref().is_none_or(|t| t.tensor.is_none())) { return Err(Error::Unsupported("non-tensor graph value".into())); }
        let inputs:Vec<_>=graph.inputs.iter().filter(|v|!initializers.contains_key(&v.name)).map(|v|v.name.clone()).collect();
        let outputs:Vec<_>=graph.outputs.iter().map(|v|v.name.clone()).collect();
        let mut names:HashSet<_>=initializers.keys().chain(&inputs).collect();
        if names.len()!=initializers.len()+inputs.len() {return Err(Error::Invalid("duplicate graph input".into()));}
        for n in &instructions {
            if n.inputs.iter().any(|name|!names.contains(name)) || !names.insert(&n.output) {return Err(Error::Invalid(format!("invalid graph edges at {}",n.output)));}
        }
        if outputs.iter().any(|name|!names.contains(name)) {return Err(Error::Invalid("undefined graph output".into()));}
        Ok(Self {inputs, outputs, initializers, instructions})
    }
}

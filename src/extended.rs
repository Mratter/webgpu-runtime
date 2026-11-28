//! Operators that only the CPU reference backend implements. Each family lives in its
//! own module, which parses its attributes and evaluates it. They share one IR variant,
//! `Op::Extended`, so the WebGPU backend reports all of them as unsupported by default.
//!
//! These operators may take optional inputs in any position. ONNX marks an omitted input
//! with an empty name; the interpreter passes it to them as `None`.
use crate::{Error, Result, onnx::Node, tensor::Tensor};

#[derive(Debug, Clone)]
pub enum Extended {
    Quantize(crate::quantize::Quantize),
    Resize(crate::resize::Resize),
    Attention(crate::attention::Attention),
    Recurrent(crate::recurrent::Recurrent),
}

/// Lower a node if it belongs to one of the extended families.
pub(crate) fn lower(n: &Node, version: i64) -> Result<Option<Extended>> {
    if let Some(op) = crate::quantize::lower(n, version)? {
        return Ok(Some(Extended::Quantize(op)));
    }
    if let Some(op) = crate::resize::lower(n, version)? {
        return Ok(Some(Extended::Resize(op)));
    }
    if let Some(op) = crate::attention::lower(n, version)? {
        return Ok(Some(Extended::Attention(op)));
    }
    if let Some(op) = crate::recurrent::lower(n, version)? {
        return Ok(Some(Extended::Recurrent(op)));
    }
    Ok(None)
}

/// Inclusive bounds on the number of inputs and outputs, counting omitted ones.
pub(crate) fn arity(op: &Extended) -> ((usize, usize), (usize, usize)) {
    match op {
        Extended::Quantize(q) => q.arity(),
        Extended::Resize(r) => r.arity(),
        Extended::Attention(a) => a.arity(),
        Extended::Recurrent(r) => r.arity(),
    }
}

pub(crate) fn evaluate(
    op: &Extended,
    args: &[Option<&Tensor>],
    outputs: usize,
) -> Result<Vec<Tensor>> {
    match op {
        Extended::Quantize(q) => q.evaluate(args, outputs),
        Extended::Resize(r) => r.evaluate(args),
        Extended::Attention(a) => a.evaluate(args, outputs),
        Extended::Recurrent(r) => r.evaluate(args, outputs),
    }
}

/// Reject attributes that a lowering does not read, so that nothing is silently ignored.
pub(crate) fn check_attributes(n: &Node, known: &[&str]) -> Result<()> {
    match n.attrs.iter().find(|a| !known.contains(&a.name.as_str())) {
        Some(a) => Err(Error::Unsupported(format!(
            "{} attribute {}",
            n.operator(),
            a.name
        ))),
        None => Ok(()),
    }
}

/// A required input.
pub(crate) fn required<'a>(args: &[Option<&'a Tensor>], i: usize, op: &str) -> Result<&'a Tensor> {
    args.get(i)
        .copied()
        .flatten()
        .ok_or_else(|| Error::Invalid(format!("{op} input {i} is missing")))
}

/// An optional input.
pub(crate) fn optional<'a>(args: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    args.get(i).copied().flatten()
}

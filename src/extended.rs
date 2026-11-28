//! Operators that only the CPU reference backend implements. Each family lives in its
//! own module, which parses its attributes and evaluates it. They share one IR variant,
//! `Op::Extended`, so the WebGPU backend reports all of them as unsupported by default.
//!
//! These operators may take optional inputs in any position. ONNX marks an omitted input
//! with an empty name; the interpreter passes it to them as `None`.
use crate::{Error, Result, onnx::Node, onnx::Opset, tensor::Tensor, value::Value};

#[derive(Debug, Clone)]
pub enum Extended {
    Quantize(crate::quantize::Quantize),
    Resize(crate::resize::Resize),
    Attention(crate::attention::Attention),
    Recurrent(crate::recurrent::Recurrent),
    Sequence(crate::sequence::Sequence),
    Strings(crate::strings::Strings),
    Misc(crate::misc::Misc),
    More(crate::more::More),
    ConvTranspose(crate::transpose_conv::ConvTranspose),
    GridSample(crate::gridsample::GridSample),
    /// Control flow reads the enclosing scope, so the interpreter runs it directly.
    Control(crate::control::Control),
}

/// Lower a node if it belongs to one of the extended families.
pub(crate) fn lower(n: &Node, version: i64, opsets: &[Opset]) -> Result<Option<Extended>> {
    match n.domain.as_str() {
        "" | "ai.onnx" => (),
        "ai.onnx.ml" => return Ok(crate::strings::lower_ml(n)?.map(Extended::Strings)),
        _ => return Ok(None),
    }
    if let Some(op) = crate::strings::lower(n)? {
        return Ok(Some(Extended::Strings(op)));
    }
    if let Some(op) = crate::misc::lower(n, version)? {
        return Ok(Some(Extended::Misc(op)));
    }
    if let Some(op) = crate::more::lower(n, version)? {
        return Ok(Some(Extended::More(op)));
    }
    if let Some(op) = crate::transpose_conv::lower(n)? {
        return Ok(Some(Extended::ConvTranspose(op)));
    }
    if let Some(op) = crate::gridsample::lower(n)? {
        return Ok(Some(Extended::GridSample(op)));
    }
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
    if let Some(op) = crate::sequence::lower(n)? {
        return Ok(Some(Extended::Sequence(op)));
    }
    if let Some(op) = crate::control::lower(n, version, opsets)? {
        return Ok(Some(Extended::Control(op)));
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
        Extended::Sequence(s) => s.arity(),
        Extended::Strings(s) => s.arity(),
        Extended::Misc(m) => m.arity(),
        Extended::More(m) => m.arity(),
        Extended::ConvTranspose(c) => c.arity(),
        Extended::GridSample(g) => g.arity(),
        Extended::Control(c) => c.arity(),
    }
}

pub(crate) fn evaluate(
    op: &Extended,
    args: &[Option<&Value>],
    outputs: usize,
) -> Result<Vec<Value>> {
    if let Extended::Sequence(s) = op {
        return s.evaluate(args);
    }
    // The remaining families take and return tensors only.
    let tensors = args
        .iter()
        .map(|v| v.map(Value::tensor).transpose())
        .collect::<Result<Vec<Option<&Tensor>>>>()?;
    let results = match op {
        Extended::Quantize(q) => q.evaluate(&tensors, outputs),
        Extended::Resize(r) => r.evaluate(&tensors),
        Extended::Attention(a) => a.evaluate(&tensors, outputs),
        Extended::Recurrent(r) => r.evaluate(&tensors, outputs),
        Extended::Strings(s) => s.evaluate(&tensors),
        Extended::Misc(m) => m.evaluate(&tensors, outputs),
        Extended::More(m) => m.evaluate(&tensors),
        Extended::ConvTranspose(c) => c.evaluate(&tensors),
        Extended::GridSample(g) => g.evaluate(&tensors),
        Extended::Sequence(_) | Extended::Control(_) => unreachable!("handled above"),
    }?;
    Ok(results.into_iter().map(Value::Tensor).collect())
}

// Reject attributes that a lowering does not read, so that nothing is silently ignored.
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

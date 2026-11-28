//! Values that graphs pass besides tensors: sequences of tensors and optional values.
//! Only the CPU interpreter handles these; the WebGPU backend reports them unsupported.
use crate::{
    Error, Result,
    onnx::{OptionalProto, SequenceProto, ValueType},
    tensor::Tensor,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Tensor(Tensor),
    Sequence(Vec<Tensor>),
    /// An optional tensor or sequence; `None` is the empty optional.
    Optional(Option<Box<Value>>),
}

impl Value {
    pub fn tensor(&self) -> Result<&Tensor> {
        match self {
            Self::Tensor(t) => Ok(t),
            _ => Err(Error::Invalid("expected a tensor value".into())),
        }
    }

    pub fn into_tensor(self) -> Result<Tensor> {
        match self {
            Self::Tensor(t) => Ok(t),
            _ => Err(Error::Invalid("expected a tensor value".into())),
        }
    }

    pub fn sequence(&self) -> Result<&[Tensor]> {
        match self {
            Self::Sequence(s) => Ok(s),
            _ => Err(Error::Invalid("expected a sequence value".into())),
        }
    }

    pub fn decode_sequence(p: &SequenceProto) -> Result<Self> {
        if !p.sequences.is_empty() || !p.optionals.is_empty() {
            return Err(Error::Unsupported("nested sequences".into()));
        }
        Ok(Self::Sequence(
            p.tensors
                .iter()
                .map(Tensor::decode)
                .collect::<Result<_>>()?,
        ))
    }

    pub fn decode_optional(p: &OptionalProto) -> Result<Self> {
        let inner = match p.elem_type {
            0 => None,
            1 => Some(Self::Tensor(Tensor::decode(
                p.tensor
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("optional tensor value missing".into()))?,
            )?)),
            3 => Some(Self::decode_sequence(p.sequence.as_deref().ok_or_else(
                || Error::Invalid("optional sequence value missing".into()),
            )?)?),
            k => return Err(Error::Unsupported(format!("optional element type {k}"))),
        };
        Ok(Self::Optional(inner.map(Box::new)))
    }

    /// Whether this value has the kind a declaration names. Tensor details are checked
    /// separately, against the declared type and shape.
    pub fn matches(&self, ty: &ValueType) -> bool {
        match self {
            Self::Tensor(_) => ty.tensor.is_some(),
            Self::Sequence(_) => ty.sequence.is_some(),
            Self::Optional(_) => ty.optional.is_some(),
        }
    }
}

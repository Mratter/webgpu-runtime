mod adjoint;
mod attention;
mod autodiff;
mod control;
mod conv;
pub mod cpu;
mod extended;
mod gridsample;
mod index;
mod infer_shape;
pub mod ir;
mod loss;
pub mod matrix;
mod misc;
mod more;
mod normalize;
pub mod onnx;
mod pool;
mod quantize;
mod recurrent;
pub mod reduce;
mod resize;
mod sequence;
pub mod shape;
mod slice;
mod small;
mod strings;
pub mod tensor;
pub mod train;
mod transpose_conv;
pub mod value;

#[derive(Debug)]
pub enum Error {
    Unsupported(String),
    Invalid(String),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(s) | Self::Invalid(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub mod gpu;
mod wgsl;

#[cfg(target_arch = "wasm32")]
mod browser;

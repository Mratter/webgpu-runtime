use crate::{
    gpu::Gpu,
    ir::Program,
    onnx::{Model, TensorProto},
    tensor::Tensor,
};
use prost::Message;
use wasm_bindgen::prelude::*;

fn js_error(e: impl ToString) -> JsValue {
    js_sys::Error::new(&e.to_string()).into()
}

#[wasm_bindgen]
pub struct BrowserRuntime(Gpu);

#[wasm_bindgen]
impl BrowserRuntime {
    pub async fn open() -> Result<BrowserRuntime, JsValue> {
        Ok(Self(Gpu::new().await.map_err(js_error)?))
    }
    #[wasm_bindgen(getter)]
    pub fn adapter(&self) -> String {
        self.0.adapter.clone()
    }

    pub async fn run(&self, model: &[u8], inputs: js_sys::Array) -> Result<js_sys::Array, JsValue> {
        let model = Model::decode(model).map_err(js_error)?;
        let program = Program::load(&model).map_err(js_error)?;
        let tensors = inputs
            .iter()
            .map(|x| {
                let array = x
                    .dyn_into::<js_sys::Uint8Array>()
                    .map_err(|_| js_error("input must be Uint8Array"))?;
                let t = TensorProto::decode(&array.to_vec()[..]).map_err(js_error)?;
                Tensor::decode(&t).map_err(js_error)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = self.0.run(&program, tensors).await.map_err(js_error)?;
        Ok(outputs
            .iter()
            .map(|t| js_sys::Uint8Array::from(t.to_proto().encode_to_vec().as_slice()))
            .collect())
    }
}

#[wasm_bindgen]
pub fn preview(bytes: &[u8]) -> Result<String, JsValue> {
    let t = Tensor::decode(&TensorProto::decode(bytes).map_err(js_error)?).map_err(js_error)?;
    let crate::tensor::Data::F32(v) = t.data else {
        return Err(js_error("preview expects float32"));
    };
    Ok(serde_json::json!({"shape":t.shape,"float32":&v[..v.len().min(16)]}).to_string())
}

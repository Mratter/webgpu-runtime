use crate::{
    gpu::{DeviceTensors, Gpu, InferenceSession},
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
        let tensors = decode_inputs(inputs)?;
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

#[wasm_bindgen]
pub struct BrowserTensors(DeviceTensors);

#[wasm_bindgen]
impl BrowserTensors {
    #[wasm_bindgen(constructor)]
    pub fn new(runtime: &BrowserRuntime) -> Self {
        Self(DeviceTensors::new(&runtime.0))
    }
    pub fn upload(
        &mut self,
        runtime: &BrowserRuntime,
        name: &str,
        bytes: &[u8],
    ) -> Result<(), JsValue> {
        let input =
            Tensor::decode(&TensorProto::decode(bytes).map_err(js_error)?).map_err(js_error)?;
        self.0.upload(&runtime.0, name, &input).map_err(js_error)
    }
    pub fn bind(
        &mut self,
        name: &str,
        other: &BrowserTensors,
        source: &str,
    ) -> Result<(), JsValue> {
        self.0.bind(name, &other.0, source).map_err(js_error)
    }
    pub async fn read(&self, runtime: &BrowserRuntime, name: &str) -> Result<Vec<u8>, JsValue> {
        Ok(self
            .0
            .read(&runtime.0, name)
            .await
            .map_err(js_error)?
            .to_proto()
            .encode_to_vec())
    }
}

#[wasm_bindgen]
pub struct BrowserModel(InferenceSession);

#[wasm_bindgen]
impl BrowserModel {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], output: &str) -> Result<BrowserModel, JsValue> {
        let m = Model::decode(bytes).map_err(js_error)?;
        let mut p = Program::load(&m).map_err(js_error)?;
        if !output.is_empty() && !p.outputs.iter().any(|s| s == output) {
            return Err(js_error("unknown graph output"));
        }
        if !output.is_empty() {
            p.outputs = vec![output.into()];
        }
        Ok(Self(InferenceSession::new(p)))
    }
    #[wasm_bindgen(getter)]
    pub fn inputs(&self) -> js_sys::Array {
        self.0
            .program()
            .input_names()
            .iter()
            .map(|s| JsValue::from_str(s))
            .collect()
    }

    pub async fn predict_device(
        &mut self,
        runtime: &BrowserRuntime,
        feeds: &BrowserTensors,
    ) -> Result<BrowserTensors, JsValue> {
        Ok(BrowserTensors(
            self.0
                .run_device(&runtime.0, &feeds.0)
                .await
                .map_err(js_error)?,
        ))
    }

    /// Host-visible float outputs for comparisons with other browser runtimes.
    pub async fn predict_all(
        &mut self,
        runtime: &BrowserRuntime,
        inputs: js_sys::Array,
    ) -> Result<js_sys::Array, JsValue> {
        let ys = self
            .0
            .run(&runtime.0, decode_inputs(inputs)?)
            .await
            .map_err(js_error)?;
        let result = js_sys::Array::new();
        for t in ys {
            let crate::tensor::Data::F32(x) = t.data else {
                return Err(js_error("float32 outputs required"));
            };
            let item = js_sys::Array::new();
            let shape: js_sys::Array = t
                .shape
                .iter()
                .map(|d| JsValue::from_f64(*d as f64))
                .collect();
            item.push(&shape);
            item.push(&js_sys::Float32Array::from(x.as_slice()));
            result.push(&item);
        }
        Ok(result)
    }

    pub async fn predict(
        &mut self,
        runtime: &BrowserRuntime,
        inputs: js_sys::Array,
    ) -> Result<Vec<u8>, JsValue> {
        let tensors = decode_inputs(inputs)?;
        let y = self.0.run(&runtime.0, tensors).await.map_err(js_error)?;
        Ok(y[0].to_proto().encode_to_vec())
    }
}

#[wasm_bindgen]
pub fn float_tensor(shape: &[u32], data: Vec<f32>) -> Result<Vec<u8>, JsValue> {
    let t = Tensor {
        shape: shape.iter().map(|x| *x as usize).collect(),
        data: crate::tensor::Data::F32(data),
    };
    t.validate().map_err(js_error)?;
    Ok(t.to_proto().encode_to_vec())
}

#[wasm_bindgen]
pub fn integer_tensor(shape: &[u32], data: Vec<i32>) -> Result<Vec<u8>, JsValue> {
    let t = Tensor {
        shape: shape.iter().map(|x| *x as usize).collect(),
        data: crate::tensor::Data::I64(data.into_iter().map(i64::from).collect()),
    };
    t.validate().map_err(js_error)?;
    Ok(t.to_proto().encode_to_vec())
}

#[wasm_bindgen]
pub fn next_token(bytes: &[u8], limit: u32) -> Result<u32, JsValue> {
    let t = Tensor::decode(&TensorProto::decode(bytes).map_err(js_error)?).map_err(js_error)?;
    let crate::tensor::Data::F32(x) = t.data else {
        return Err(js_error("float32 logits required"));
    };
    let width = t
        .shape
        .last()
        .copied()
        .filter(|w| *w > 0 && *w <= x.len())
        .ok_or_else(|| js_error("empty logits"))?;
    let row = &x[x.len() - width..];
    let eligible = &row[..width.min(limit as usize)];
    if eligible.is_empty()
        || eligible.iter().any(|x| x.is_nan())
        || eligible.iter().all(|x| !x.is_finite())
    {
        return Err(js_error("invalid logits during decoding"));
    }
    let mut best = 0;
    for i in 1..width.min(limit as usize) {
        if row[i] > row[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

fn decode_inputs(inputs: js_sys::Array) -> Result<Vec<Tensor>, JsValue> {
    inputs
        .iter()
        .map(|x| {
            let array = x
                .dyn_into::<js_sys::Uint8Array>()
                .map_err(|_| js_error("input must be Uint8Array"))?;
            let t = TensorProto::decode(&array.to_vec()[..]).map_err(js_error)?;
            Tensor::decode(&t).map_err(js_error)
        })
        .collect()
}

#[wasm_bindgen]
pub struct BrowserTrainer(crate::train::Trainer);

#[wasm_bindgen]
impl BrowserTrainer {
    pub async fn open(
        runtime: &BrowserRuntime,
        bytes: &[u8],
        parameters: js_sys::Array,
        example: js_sys::Array,
        lr: f32,
    ) -> Result<BrowserTrainer, JsValue> {
        let p = Program::load(&Model::decode(bytes).map_err(js_error)?).map_err(js_error)?;
        let names = parameters
            .iter()
            .map(|v| {
                v.as_string()
                    .ok_or_else(|| js_error("parameter name required"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let opt = crate::train::Optimizer::AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.01,
        };
        Ok(Self(
            crate::train::Trainer::new(
                p,
                "loss",
                names,
                decode_inputs(example)?,
                opt,
                Some(&runtime.0),
            )
            .await
            .map_err(js_error)?,
        ))
    }
    pub async fn step(
        &mut self,
        runtime: &BrowserRuntime,
        batch: js_sys::Array,
    ) -> Result<f32, JsValue> {
        self.0
            .step(decode_inputs(batch)?, Some(&runtime.0))
            .await
            .map_err(js_error)
    }
}

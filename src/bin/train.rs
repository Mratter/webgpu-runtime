use prost::Message;
use serde::Deserialize;
use std::{error::Error, fs, path::Path};
use tensor_runtime::{
    gpu::Gpu,
    ir::Program,
    onnx::{Model, TensorProto},
    tensor::Tensor,
    train::{Optimizer, Trainer},
};

#[derive(Deserialize)]
struct Config {
    context: usize,
    batch_size: usize,
    parameters: Vec<String>,
    steps: usize,
    lr: f32,
    losses: Vec<f32>,
    atol: f32,
    rtol: f32,
}
fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new("data/tinylm");
    let cfg: Config = serde_json::from_slice(&fs::read(root.join("train.json"))?)?;
    let program = Program::load(&Model::decode(&fs::read(root.join("model.onnx"))?[..])?)?;
    let gpu = pollster::block_on(Gpu::new())?;
    let count = program.input_names().len();
    let batch = |step: usize| -> Result<Vec<Tensor>, Box<dyn Error>> {
        (0..count)
            .map(|i| {
                Ok(Tensor::decode(&TensorProto::decode(
                    &fs::read(root.join(format!("batch{step}/input_{i}.pb")))?[..],
                )?)?)
            })
            .collect()
    };
    let opt = Optimizer::AdamW {
        lr: cfg.lr,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        decay: 0.01,
    };
    let mut trainer = pollster::block_on(Trainer::new(
        program,
        "loss",
        cfg.parameters,
        batch(0)?,
        opt,
        Some(&gpu),
    ))?;
    let mut losses = Vec::new();
    let mut seconds = Vec::new();
    for step in 0..cfg.steps {
        let inputs = batch(step)?;
        let start = std::time::Instant::now();
        let loss = pollster::block_on(trainer.step(inputs, Some(&gpu)))?;
        seconds.push(start.elapsed().as_secs_f64());
        losses.push(loss);
        println!("step {step}: {loss}");
    }
    let passed = losses.len() == cfg.losses.len()
        && losses
            .iter()
            .zip(&cfg.losses)
            .all(|(a, b)| (a - b).abs() <= cfg.atol + cfg.rtol * b.abs());
    let report = serde_json::json!({"adapter":gpu.adapter,"optimizer_device":"WebGPU","seconds":seconds,
        "tokens_per_second":cfg.steps as f64 * (cfg.context*cfg.batch_size) as f64 / seconds.iter().sum::<f64>(),
        "losses":losses,"expected":cfg.losses,"atol":cfg.atol,"rtol":cfg.rtol,"passed":passed});
    fs::write(
        "results/tinylm-native.json",
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    if !passed {
        return Err("TinyLM loss curve differs".into());
    }
    Ok(())
}

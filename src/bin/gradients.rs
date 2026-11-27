use prost::Message;
use std::{error::Error, fs, path::Path};
use tensor_runtime::{
    gpu::Gpu,
    ir::Program,
    onnx::{Model, TensorProto},
    tensor::{Data, Tensor},
};

fn tensor(path: impl AsRef<Path>) -> Result<Tensor, Box<dyn Error>> {
    Ok(Tensor::decode(&TensorProto::decode(&fs::read(path)?[..])?)?)
}
fn check(dir: &Path, gpu: Option<&Gpu>) -> Result<(usize, f64), Box<dyn Error>> {
    let model = Model::decode(&fs::read(dir.join("model.onnx"))?[..])?;
    let mut p = Program::load(&model)?;
    let names = p.input_names().to_vec();
    let inputs = (0..names.len())
        .map(|j| tensor(dir.join(format!("input_{j}.pb"))))
        .collect::<Result<Vec<_>, _>>()?;
    let shapes = match gpu {
        Some(g) => pollster::block_on(g.trace_shapes(&p, inputs.clone()))?,
        None => p.trace_shapes(inputs.clone())?,
    };
    p.differentiate(shapes, "y", &names)?;
    let outputs = match gpu {
        Some(g) => pollster::block_on(g.run(&p, inputs))?,
        None => p.run(inputs)?,
    };
    if outputs.len() != names.len() + 1 {
        return Err("differentiated graph output count".into());
    }
    let expected = tensor(dir.join("value.pb"))?;
    let (Data::F32(a), Data::F32(b)) = (&outputs[0].data, &expected.data) else {
        return Err("forward dtype".into());
    };
    if outputs[0].shape != expected.shape
        || a.len() != b.len()
        || a.iter().zip(b).any(|(&x, &y)| {
            !((f64::from(x) - f64::from(y)).abs() <= 3e-5 + 1e-4 * f64::from(y).abs())
        })
    {
        return Err("differentiated forward output mismatch".into());
    }
    let mut count = 0;
    let mut worst = 0.0f64;
    for (j, x) in outputs.iter().skip(1).enumerate() {
        let expected = tensor(dir.join(format!("gradient_{j}.pb")))?;
        if x.shape != expected.shape {
            return Err("gradient shape mismatch".into());
        }
        let (Data::F32(a), Data::F32(b)) = (&x.data, &expected.data) else {
            return Err("gradient dtype".into());
        };
        for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
            let d = (a as f64 - b as f64).abs();
            worst = worst.max(d);
            if !(d <= 3e-5 + 1e-4 * (b as f64).abs()) {
                return Err(format!("gradient {j} element {k}: {a} expected {b}").into());
            }
        }
        count += 1;
    }
    Ok((count, worst))
}
fn main() -> Result<(), Box<dyn Error>> {
    let gpu = pollster::block_on(Gpu::new())?;
    #[derive(serde::Deserialize, serde::Serialize)]
    struct Fixtures {
        torch: String,
        numpy: String,
        seeds: Vec<u32>,
        kinds: Vec<String>,
    }
    let manifest: Fixtures = serde_json::from_slice(&fs::read("data/gradients/manifest.json")?)?;
    let mut cases = Vec::new();
    for kind in &manifest.kinds {
        if kind.is_empty() || !kind.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err("invalid fixture name".into());
        }
        for seed in &manifest.seeds {
            cases.push(format!("{kind}-{seed:02}"));
        }
    }
    cases.sort();
    if cases.windows(2).any(|w| w[0] == w[1]) {
        return Err("duplicate gradient case".into());
    }
    let mut results = Vec::new();
    let mut failed = 0;
    for case in cases {
        let dir = Path::new("data/gradients").join(&case);
        for (name, g) in [("cpu", None), ("webgpu", Some(&gpu))] {
            let mut record = serde_json::json!({"case":case,"backend":name});
            match check(&dir, g) {
                Ok((count, d)) => {
                    record["checked"] = count.into();
                    record["max_abs"] = d.into();
                    record["passed"] = true.into();
                }
                Err(e) => {
                    record["passed"] = false.into();
                    record["reason"] = e.to_string().into();
                    failed += 1;
                }
            }
            results.push(record);
        }
    }
    if results.is_empty() {
        return Err("no gradient fixtures".into());
    }
    let report = serde_json::json!({"adapter":gpu.adapter,"fixtures":manifest,"atol":3e-5,"rtol":1e-4,"passed":results.len()-failed,"failed":failed,"cases":results});
    fs::write(
        "results/gradients.json",
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!(
        "{} / {} gradient case/backend pairs passed",
        results.len() - failed,
        results.len()
    );
    if failed > 0 {
        return Err("gradient mismatch".into());
    }
    Ok(())
}

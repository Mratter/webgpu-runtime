use prost::Message;
use std::{env, fs, path::Path, time::Instant};
use tensor_runtime::{
    gpu::Gpu,
    ir::Program,
    onnx::{Model, TensorProto},
    tensor::Tensor,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 4 {
        return Err("usage: infer cpu|webgpu MODEL INPUT_DIRECTORY OUTPUT_DIRECTORY".into());
    }
    let program = Program::load(&Model::decode(&fs::read(&args[1])?[..])?)?;
    let inputs = (0..program.input_names().len())
        .map(|i| -> Result<_, Box<dyn std::error::Error>> {
            let bytes = fs::read(Path::new(&args[2]).join(format!("input_{i}.pb")))?;
            Ok(Tensor::decode(&TensorProto::decode(&bytes[..])?)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let gpu = match args[0].to_str() {
        Some("webgpu") => Some(pollster::block_on(Gpu::new())?),
        Some("cpu") => None,
        _ => return Err("unknown backend".into()),
    };
    let start = Instant::now();
    let outputs = match &gpu {
        Some(g) => pollster::block_on(g.run(&program, inputs))?,
        None => program.run(inputs)?,
    };
    let elapsed = start.elapsed().as_secs_f64();
    fs::create_dir_all(&args[3])?;
    for (i, t) in outputs.iter().enumerate() {
        fs::write(
            Path::new(&args[3]).join(format!("output_{i}.pb")),
            t.to_proto().encode_to_vec(),
        )?;
    }
    println!(
        "{}",
        serde_json::json!({"seconds":elapsed,"adapter":gpu.map(|g|g.adapter)})
    );
    Ok(())
}

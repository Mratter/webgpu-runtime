use prost::Message;
use std::{env, fs, path::Path, time::Instant};
use tensor_runtime::{
    gpu::{Gpu, InferenceSession, Passes},
    ir::Program,
    onnx::{Model, TensorProto},
    tensor::Tensor,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if !(4..=6).contains(&args.len()) {
        return Err(
            "usage: infer cpu|webgpu MODEL INPUT_DIRECTORY OUTPUT_DIRECTORY [TIMED_REPEATS [all|no-fusion|hold-buffers|profile]]".into(),
        );
    }
    let program = Program::load(&Model::decode(&fs::read(&args[1])?[..])?)?;
    let inputs = (0..program.input_names().len())
        .map(|i| -> Result<_, Box<dyn std::error::Error>> {
            let bytes = fs::read(Path::new(&args[2]).join(format!("input_{i}.pb")))?;
            Ok(Tensor::decode(&TensorProto::decode(&bytes[..])?)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let inferred = program.infer_shapes(&inputs)?;
    let gpu = match args[0].to_str() {
        Some("webgpu") => Some(pollster::block_on(Gpu::new())?),
        Some("cpu") => None,
        _ => return Err("unknown backend".into()),
    };
    let repeats = args
        .get(4)
        .map(|s| {
            s.to_str()
                .ok_or("invalid repeat count")?
                .parse::<usize>()
                .map_err(|_| "invalid repeat count")
        })
        .transpose()?;
    if repeats == Some(0) {
        return Err("repeat count must be positive".into());
    }
    let mut passes = Passes::default();
    if let Some(variant) = args.get(5) {
        if gpu.is_none() {
            return Err("pass variants require WebGPU".into());
        }
        match variant.to_str() {
            Some("all" | "profile") => (),
            Some("no-fusion") => passes.fuse = false,
            Some("hold-buffers") => passes.lifetimes = false,
            _ => return Err("unknown pass variant".into()),
        }
    }
    let mut session = InferenceSession::with_passes(program, passes);
    let mut samples = Vec::new();
    let mut outputs = Vec::new();
    let mut dispatches = 0;
    for i in 0..repeats.map_or(1, |n| n + 1) {
        let batch = inputs.clone();
        let before = gpu.as_ref().map_or(0, Gpu::dispatch_count);
        let start = Instant::now();
        outputs = match &gpu {
            Some(g) => pollster::block_on(session.run(g, batch))?,
            None => session.program().run(batch)?,
        };
        let seconds = start.elapsed().as_secs_f64();
        dispatches = gpu.as_ref().map_or(0, Gpu::dispatch_count) - before;
        if repeats.is_none() || i > 0 {
            samples.push(seconds);
        }
    }
    if let Some(shapes) = &inferred {
        for (name, t) in session.program().output_names().iter().zip(&outputs) {
            if shapes[name] != t.shape {
                return Err(format!("inferred shape of {name} differs from actual").into());
            }
        }
    }
    fs::create_dir_all(&args[3])?;
    for (i, t) in outputs.iter().enumerate() {
        fs::write(
            Path::new(&args[3]).join(format!("output_{i}.pb")),
            t.to_proto().encode_to_vec(),
        )?;
    }
    // Gather the logical peak separately so sampling does not affect timed calls.
    let profile = if args.get(5).and_then(|v| v.to_str()) == Some("profile") {
        let g = gpu.as_ref().unwrap();
        let before = g.dispatch_count();
        g.start_profile();
        pollster::block_on(session.run(g, inputs))?;
        Some(
            serde_json::json!({"dispatches":g.dispatch_count()-before,"serialized":g.finish_profile()}),
        )
    } else if args.get(5).is_some() {
        let g = gpu.as_ref().unwrap();
        let peak = pollster::block_on(session.peak_graph_bytes(g, inputs))?;
        Some(serde_json::json!({"dispatches":dispatches,"peak_graph_bytes":peak}))
    } else {
        None
    };
    println!(
        "{}",
        serde_json::json!({"shapes_inferred":inferred.is_some(),"seconds":samples[0],"samples_seconds":samples,"graph_profile":profile,"adapter":gpu.map(|g|g.adapter)})
    );
    Ok(())
}

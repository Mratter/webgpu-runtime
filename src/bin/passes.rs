//! Timed A/B with identical inputs, GPU, graph, and checked outputs.
use std::{error::Error, fs, time::Instant};
use tensor_runtime::{
    gpu::{Gpu, Passes},
    ir::Program,
    onnx::*,
    tensor::{Data, Tensor},
};

fn main() -> Result<(), Box<dyn Error>> {
    let value = |s: &str| Value {
        name: s.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 1,
                shape: None,
            }),
            ..Default::default()
        }),
    };
    let node = |op: &str, input: Vec<String>, out: String| Node {
        op: op.into(),
        inputs: input,
        outputs: vec![out],
        ..Default::default()
    };
    let mut nodes = vec![node(
        "Mul",
        vec!["bias".into(), "bias".into()],
        "square".into(),
    )];
    let mut name = String::from("x");
    for i in 0..12 {
        let add = format!("sum{i}");
        nodes.push(node("Add", vec![name, "square".into()], add.clone()));
        name = format!("activation{i}");
        nodes.push(node("Relu", vec![add], name.clone()));
    }
    let model = Model {
        graph: Some(Graph {
            nodes,
            inputs: vec![value("x")],
            outputs: vec![value(&name)],
            initializers: vec![TensorProto {
                name: "bias".into(),
                dtype: 1,
                floats: vec![0.25],
                ..Default::default()
            }],
        }),
        opsets: vec![Opset {
            domain: String::new(),
            version: 18,
        }],
    };
    let program = Program::load(&model)?;
    let x = Tensor {
        shape: vec![512, 512],
        data: Data::F32(
            (0..512 * 512)
                .map(|i| (i % 103) as f32 / 32.0 - 1.0)
                .collect(),
        ),
    };
    let expected = program.run(vec![x.clone()])?;
    let gpu = pollster::block_on(Gpu::new())?;
    let off = Passes {
        constants: false,
        lifetimes: false,
        fuse: false,
    };
    let variants = [
        ("baseline", off),
        (
            "fold_constants",
            Passes {
                constants: true,
                ..off
            },
        ),
        ("fuse_unary", Passes { fuse: true, ..off }),
        (
            "release_after_last_use",
            Passes {
                lifetimes: true,
                ..off
            },
        ),
        ("combined", Passes::default()),
    ];
    let mut samples = vec![Vec::new(); variants.len()];
    for iteration in 0..10 {
        for j in 0..variants.len() {
            let k = (j + iteration) % variants.len();
            let args = vec![x.clone()];
            let start = Instant::now();
            let actual = pollster::block_on(gpu.run_with_passes(&program, args, variants[k].1))?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if actual != expected {
                return Err(format!("{} changed the output", variants[k].0).into());
            }
            if iteration > 0 {
                samples[k].push(ms);
            }
        }
    }
    let mut records = Vec::new();
    for ((name, variant), ms) in variants.into_iter().zip(samples) {
        let mut sorted = ms.clone();
        sorted.sort_by(f64::total_cmp);
        let peak = pollster::block_on(gpu.peak_graph_bytes(&program, vec![x.clone()], variant))?;
        records.push(serde_json::json!({"variant":name,"peak_graph_buffer_bytes":peak,"milliseconds":ms,"median_ms":sorted[sorted.len()/2],"exact_cpu_match":true}));
    }
    let record = serde_json::json!({"adapter":gpu.adapter,"input_shape":x.shape,"nodes":model.graph.unwrap().nodes.len(),"warmup_per_variant":1,"results":records});
    fs::write(
        "results/compiler.json",
        serde_json::to_string_pretty(&record)? + "\n",
    )?;
    println!("{record}");
    Ok(())
}

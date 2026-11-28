use prost::Message;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
};
use tensor_runtime::{
    gpu::Gpu,
    ir::Program,
    onnx::{Model, OptionalProto, SequenceProto, TensorProto, Value},
    tensor::{Data, Tensor},
    value::Value as RuntimeValue,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug, Serialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
enum Outcome {
    Passed,
    Unsupported(String),
    Failed(String),
}

#[derive(Serialize)]
struct Case {
    name: String,
    operators: BTreeSet<String>,
    cpu: Outcome,
    webgpu: Outcome,
    dispatches: u64,
}

fn directories(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

const ATOL: f64 = 1e-6;
const RTOL: f64 = 1e-5;

fn close(actual: impl Into<f64>, expected: impl Into<f64>) -> bool {
    let (actual, expected) = (actual.into(), expected.into());
    actual == expected
        || (actual.is_nan() && expected.is_nan())
        || (actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= ATOL + RTOL * expected.abs())
}

fn compare(actual: &Tensor, expected: &Tensor) -> Result<()> {
    if actual.shape != expected.shape {
        return Err(format!("shape {:?}, expected {:?}", actual.shape, expected.shape).into());
    }
    match (&actual.data, &expected.data) {
        (Data::F64(a), Data::F64(b)) if a.len() == b.len() => {
            if let Some(i) = (0..a.len()).find(|&i| !close(a[i], b[i])) {
                return Err(format!("element {i}: {}, expected {}", a[i], b[i]).into());
            }
        }
        (Data::F16(a), Data::F16(b)) if a.len() == b.len() => {
            if let Some(i) = (0..a.len()).find(|&i| !close(a[i].to_f32(), b[i].to_f32())) {
                return Err(format!("element {i}: {}, expected {}", a[i], b[i]).into());
            }
        }
        (Data::F32(a), Data::F32(b)) if a.len() == b.len() => {
            if let Some(i) = (0..a.len()).find(|&i| !close(a[i], b[i])) {
                return Err(format!("element {i}: {}, expected {}", a[i], b[i]).into());
            }
        }
        (Data::Small(k, _), Data::Small(l, _)) if k == l => {
            let a = actual.small_values().unwrap();
            let b = expected.small_values().unwrap();
            if a.len() != b.len()
                || a.iter()
                    .zip(b)
                    .any(|(a, b)| *a != b && !(a.is_nan() && b.is_nan()))
            {
                return Err("low precision value mismatch".into());
            }
        }
        (a, b) if a == b => (),
        (a, b) if a.dtype() == b.dtype() => {
            // Report the first differing element of an exactly compared type.
            let n = actual.shape.iter().product::<usize>();
            let element = |d: &Data, i| d.select(std::iter::once(i));
            if let Some(i) = (0..n).find(|&i| element(a, i) != element(b, i)) {
                return Err(format!(
                    "element {i}: {:?}, expected {:?}",
                    element(a, i),
                    element(b, i)
                )
                .into());
            }
            return Err("length mismatch".into());
        }
        _ => return Err("data type, length or exact value mismatch".into()),
    }
    Ok(())
}

//// The ONNX v1.18.0 generator wrote bfloat16 fixtures as uint16 tensors holding the
/// bfloat16 bit patterns, because NumPy has no bfloat16. When the graph declares bfloat16
/// for that value, read the same 16 bits as bfloat16. No value changes.
fn tensor_fixture(bytes: &[u8], declared: Option<i32>) -> Result<Tensor> {
    let mut tensor = Tensor::decode(&TensorProto::decode(bytes)?)?;
    if declared == Some(BFLOAT16) {
        if let Data::U16(bits) = tensor.data {
            tensor.data = Data::Small(BFLOAT16, bits);
        }
    }
    Ok(tensor)
}

/// Read a fixture as the graph declares it: a tensor, a sequence or an optional.
fn fixture(set: &Path, prefix: &str, i: usize, declared: Option<&Value>) -> Result<RuntimeValue> {
    let bytes = fs::read(set.join(format!("{prefix}_{i}.pb")))?;
    let ty = declared.and_then(|v| v.ty.as_ref());
    if ty.is_some_and(|t| t.sequence.is_some()) {
        return Ok(RuntimeValue::decode_sequence(&SequenceProto::decode(
            &bytes[..],
        )?)?);
    }
    if ty.is_some_and(|t| t.optional.is_some()) {
        return Ok(RuntimeValue::decode_optional(&OptionalProto::decode(
            &bytes[..],
        )?)?);
    }
    let dtype = ty.and_then(|t| t.tensor.as_ref()).map(|t| t.dtype);
    Ok(RuntimeValue::Tensor(tensor_fixture(&bytes, dtype)?))
}

const BFLOAT16: i32 = 16;

fn declaration<'a>(values: &'a [Value], name: &str) -> Option<&'a Value> {
    values.iter().find(|v| v.name == name)
}

fn compare_values(actual: &RuntimeValue, expected: &RuntimeValue) -> Result<()> {
    match (actual, expected) {
        (RuntimeValue::Tensor(a), RuntimeValue::Tensor(b)) => compare(a, b),
        (RuntimeValue::Sequence(a), RuntimeValue::Sequence(b)) => {
            if a.len() != b.len() {
                return Err(format!("sequence length {}, expected {}", a.len(), b.len()).into());
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                compare(x, y).map_err(|e| format!("sequence element {i}: {e}"))?;
            }
            Ok(())
        }
        (RuntimeValue::Optional(None), RuntimeValue::Optional(None)) => Ok(()),
        (RuntimeValue::Optional(Some(a)), RuntimeValue::Optional(Some(b))) => compare_values(a, b),
        _ => Err("value kind mismatch".into()),
    }
}

fn evaluate(model: &Model, dir: &Path, gpu: Option<&Gpu>) -> Result<Outcome> {
    let program = Program::load(model)?;
    let graph = model.graph.as_ref().ok_or("missing graph")?;
    if gpu.is_some() && program.has_composite_values() {
        return Ok(Outcome::Unsupported(
            "GPU sequence and optional values".into(),
        ));
    }
    let sets = directories(dir)?;
    if sets.is_empty() || program.output_names().is_empty() {
        return Err("missing dataset or graph output".into());
    }
    for set in sets {
        let files = fs::read_dir(&set)?.collect::<std::io::Result<Vec<_>>>()?;
        if files.len() != program.input_names().len() + program.output_names().len() {
            return Err(format!("fixture count in {}", set.display()).into());
        }
        let inputs = (0..program.input_names().len())
            .map(|i| {
                let name = &program.input_names()[i];
                fixture(&set, "input", i, declaration(&graph.inputs, name))
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = if let Some(g) = gpu {
            let tensors = inputs
                .into_iter()
                .map(RuntimeValue::into_tensor)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            pollster::block_on(g.run(&program, tensors))?
                .into_iter()
                .map(RuntimeValue::Tensor)
                .collect()
        } else {
            program.run_values(inputs)?
        };
        if outputs.len() != program.output_names().len() {
            return Err("output count mismatch".into());
        }
        for (i, actual) in outputs.iter().enumerate() {
            let name = &program.output_names()[i];
            let expected = fixture(&set, "output", i, declaration(&graph.outputs, name))?;
            compare_values(actual, &expected).map_err(|err| {
                format!(
                    "{} output {i}: {err}",
                    set.file_name().unwrap().to_string_lossy()
                )
            })?;
        }
    }
    Ok(Outcome::Passed)
}

fn outcome(result: Result<Outcome>) -> Outcome {
    result.unwrap_or_else(|err| match err.downcast_ref::<tensor_runtime::Error>() {
        Some(tensor_runtime::Error::Unsupported(reason)) => Outcome::Unsupported(reason.clone()),
        _ => Outcome::Failed(err.to_string()),
    })
}

fn run_case(dir: &Path, gpu: Option<&Gpu>) -> Case {
    let mut operators = BTreeSet::new();
    let model = (|| -> Result<Model> {
        let model = Model::decode(&fs::read(dir.join("model.onnx"))?[..])?;
        let graph = model.graph.as_ref().ok_or("missing graph")?;
        operators.extend(graph.nodes.iter().map(|node| node.operator()));
        Ok(model)
    })();
    let run = |backend| match &model {
        Ok(m) => outcome(evaluate(m, dir, backend)),
        Err(e) => Outcome::Failed(e.to_string()),
    };
    let before = gpu.map_or(0, Gpu::dispatch_count);
    Case {
        name: dir.file_name().unwrap().to_string_lossy().into_owned(),
        operators,
        cpu: run(None),
        webgpu: gpu.map_or_else(
            || Outcome::Unsupported("adapter unavailable".into()),
            |g| run(Some(g)),
        ),
        dispatches: gpu.map_or(0, Gpu::dispatch_count) - before,
    }
}

#[derive(Default, Serialize)]
struct Counts {
    total: usize,
    passed: usize,
    unsupported: usize,
    failed: usize,
}

fn summarize(cases: &[Case], gpu: bool) -> Counts {
    let mut counts = Counts {
        total: cases.len(),
        ..Counts::default()
    };
    for case in cases {
        match if gpu { &case.webgpu } else { &case.cpu } {
            Outcome::Passed => counts.passed += 1,
            Outcome::Unsupported(_) => counts.unsupported += 1,
            Outcome::Failed(_) => counts.failed += 1,
        }
    }
    counts
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: conformance SUITE RESULTS".into());
    }
    let suite = Path::new(&args[0]);
    let results = Path::new(&args[1]);
    let gpu = pollster::block_on(Gpu::new())?;
    eprintln!("WebGPU adapter: {}", gpu.adapter);
    let cases: Vec<_> = directories(suite)?
        .iter()
        .map(|dir| run_case(dir, Some(&gpu)))
        .collect();
    if cases.is_empty() {
        return Err("empty node suite".into());
    }
    let cpu = summarize(&cases, false);
    let webgpu = summarize(&cases, true);
    let pin: serde_json::Value = serde_json::from_str(include_str!("../../scripts/onnx.json"))?;
    let limited = |gpu: bool| {
        let mut counts = BTreeMap::<String, usize>::new();
        for case in &cases {
            let status = if gpu { &case.webgpu } else { &case.cpu };
            if matches!(status, Outcome::Unsupported(_)) {
                for op in &case.operators {
                    *counts.entry(op.clone()).or_default() += 1;
                }
            }
        }
        counts
    };
    let table = format!(
        "| Backend | Passed | Total | Unsupported | Failed |\n|---|---:|---:|---:|---:|\n| CPU | {} | {} | {} | {} |\n| WebGPU | {} | {} | {} | {} |\n",
        cpu.passed,
        cpu.total,
        cpu.unsupported,
        cpu.failed,
        webgpu.passed,
        webgpu.total,
        webgpu.unsupported,
        webgpu.failed
    );
    let without_dispatch = cases
        .iter()
        .filter(|c| matches!(c.webgpu, Outcome::Passed) && c.dispatches == 0)
        .count();
    let report = serde_json::json!({"suite": pin, "cpu": cpu, "float_comparison":{"atol":ATOL,"rtol":RTOL,"equal_nan":true},
        "webgpu": webgpu,"webgpu_passes_without_dispatch":without_dispatch,"adapter":gpu.adapter,
        "operators_in_unsupported_cpu_cases": limited(false),"operators_in_unsupported_webgpu_cases": limited(true), "cases": cases});
    fs::create_dir_all(results)?;
    fs::write(
        results.join("conformance.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    fs::write(results.join("summary.md"), &table)?;
    print!("{table}");
    if cpu.failed + webgpu.failed > 0 {
        return Err("some conformance cases failed".into());
    }
    Ok(())
}

#[test]
fn floating_point_special_values() {
    assert!(close(f32::NAN, f32::NAN));
    assert!(close(f32::INFINITY, f32::INFINITY));
    assert!(!close(1.0, f32::INFINITY));
    assert!(!close(f32::NEG_INFINITY, f32::INFINITY));
    assert!(!close(1.0, f32::NAN));
    assert!(!close(0.05, 0.0));
}

#[test]
fn a_mismatch_in_the_last_dataset_and_output_fails_the_case() -> Result<()> {
    use tensor_runtime::onnx::{Graph, Node, Opset, TensorType, ValueType};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
    let case = root.join(format!(
        "conformance-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir_all(&case)?;
    let value = |name: &str| Value {
        name: name.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 7,
                shape: None,
            }),
            ..Default::default()
        }),
    };
    let graph = Graph {
        inputs: vec![value("x")],
        outputs: vec![value("x"), value("y")],
        nodes: vec![Node {
            op: "Identity".into(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            ..Default::default()
        }],
        ..Default::default()
    };
    let model = Model {
        graph: Some(graph),
        opsets: vec![Opset {
            domain: String::new(),
            version: 13,
        }],
    };
    fs::write(case.join("model.onnx"), model.encode_to_vec())?;
    let scalar = |n: i64| {
        TensorProto {
            dtype: 7,
            longs: vec![n],
            ..Default::default()
        }
        .encode_to_vec()
    };
    for i in 0..2 {
        let set = case.join(format!("test_data_set_{i}"));
        fs::create_dir(&set)?;
        for name in ["input_0.pb", "output_0.pb", "output_1.pb"] {
            fs::write(set.join(name), scalar(i))?;
        }
    }
    let before = run_case(&case, None);
    fs::write(case.join("test_data_set_1/output_1.pb"), scalar(42))?;
    let after = run_case(&case, None);
    fs::remove_dir_all(&case)?;
    assert!(matches!(before.cpu, Outcome::Passed));
    assert!(
        matches!(after.cpu,Outcome::Failed(reason) if reason.contains("test_data_set_1 output 1"))
    );
    Ok(())
}

#[test]
fn unsupported_cases_stay_in_the_denominator() {
    let cases = [
        Outcome::Passed,
        Outcome::Unsupported("dtype".into()),
        Outcome::Failed("shape".into()),
    ]
    .map(|cpu| Case {
        name: String::new(),
        operators: BTreeSet::new(),
        cpu,
        webgpu: Outcome::Passed,
        dispatches: 0,
    });
    let c = summarize(&cases, false);
    assert_eq!((c.total, c.passed, c.unsupported, c.failed), (3, 1, 1, 1));
}

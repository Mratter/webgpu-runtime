use prost::Message;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
};
use tensor_runtime::onnx::{Graph, Model};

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

fn evaluate(_model: &Model, _graph: &Graph, _dir: &Path) -> Result<Outcome> {
    Ok(Outcome::Unsupported("CPU interpreter pending".into()))
}

fn run_case(dir: &Path) -> Case {
    let mut operators = BTreeSet::new();
    let run = || -> Result<Outcome> {
        let model = Model::decode(&fs::read(dir.join("model.onnx"))?[..])?;
        let graph = model.graph.as_ref().ok_or("missing graph")?;
        operators.extend(graph.nodes.iter().map(|node| node.operator()));
        evaluate(&model, graph, dir)
    };
    let cpu = {
        let mut run = run;
        run().unwrap_or_else(|err| Outcome::Failed(err.to_string()))
    };
    Case {
        name: dir.file_name().unwrap().to_string_lossy().into_owned(),
        operators,
        cpu,
    }
}

#[derive(Default, Serialize)]
struct Counts {
    total: usize,
    passed: usize,
    unsupported: usize,
    failed: usize,
}

fn summarize(cases: &[Case]) -> Counts {
    let mut counts = Counts {
        total: cases.len(),
        ..Counts::default()
    };
    for case in cases {
        match case.cpu {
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
    let cases: Vec<_> = directories(suite)?
        .iter()
        .map(|dir| run_case(dir))
        .collect();
    if cases.is_empty() {
        return Err("empty node suite".into());
    }
    let cpu = summarize(&cases);
    let pin: serde_json::Value = serde_json::from_str(include_str!("../../scripts/onnx.json"))?;
    let mut limited = BTreeMap::<&str, usize>::new();
    for case in &cases {
        if matches!(case.cpu, Outcome::Unsupported(_)) {
            for op in &case.operators {
                *limited.entry(op).or_default() += 1;
            }
        }
    }

    let table = format!(
        "| Backend | Passed | Total | Unsupported | Failed |\n|---|---:|---:|---:|---:|\n| CPU | {} | {} | {} | {} |\n| WebGPU (unimplemented) | 0 | {} | {} | 0 |\n",
        cpu.passed, cpu.total, cpu.unsupported, cpu.failed, cpu.total, cpu.total
    );
    let report = serde_json::json!({"suite": pin, "cpu": cpu,
        "webgpu": {"state": "unimplemented", "passed": 0, "total": cpu.total, "unsupported": cpu.total, "failed": 0},
        "operators_in_unsupported_cpu_cases": limited, "cases": cases});
    fs::create_dir_all(results)?;
    fs::write(
        results.join("conformance.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    fs::write(results.join("summary.md"), &table)?;
    print!("{table}");
    if cpu.failed > 0 {
        return Err("some CPU cases failed".into());
    }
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
    });
    let c = summarize(&cases);
    assert_eq!((c.total, c.passed, c.unsupported, c.failed), (3, 1, 1, 1));
}

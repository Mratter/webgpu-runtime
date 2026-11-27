use tensor_runtime::{
    gpu::Gpu,
    ir::Program,
    onnx::{Graph, Model, Node, Opset, TensorType, Value, ValueType},
    tensor::{Data, Tensor},
};

#[test]
fn generated_graphs_agree_on_cpu_and_gpu() {
    let gpu = pollster::block_on(Gpu::new()).unwrap();
    let mut state = 29137u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    let value = |name: &str| Value {
        name: name.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 1,
                shape: None,
            }),
        }),
    };
    for case in 0..40 {
        let rows = (next() % 5 + 1) as usize;
        let cols = (next() % 13 + 1) as usize;
        let mut tensor = |shape: Vec<usize>| Tensor {
            data: Data::F32(
                (0..shape.iter().product())
                    .map(|_: usize| (next() >> 8) as f32 / (1 << 24) as f32 - 0.5)
                    .collect(),
            ),
            shape,
        };
        let inputs = vec![tensor(vec![rows, cols]), tensor(vec![cols])];
        let mut names = vec!["x".to_owned(), "bias".to_owned()];
        let mut nodes = vec![];
        for j in 0..6 {
            let lhs = if j == 0 { 0 } else { names.len() - 1 };
            let rhs = (next() as usize) % names.len();
            let (op, args) = match next() % 5 {
                0 => ("Relu", vec![names[lhs].clone()]),
                1 => ("Tanh", vec![names[lhs].clone()]),
                n => (
                    ["Add", "Sub", "Mul"][(n - 2) as usize],
                    vec![names[lhs].clone(), names[rhs].clone()],
                ),
            };
            let name = format!("v{j}");
            nodes.push(Node {
                op: op.into(),
                inputs: args,
                outputs: vec![name.clone()],
                ..Default::default()
            });
            names.push(name);
        }
        let model = Model {
            graph: Some(Graph {
                nodes,
                inputs: vec![value("x"), value("bias")],
                outputs: vec![value(names.last().unwrap())],
                ..Default::default()
            }),
            opsets: vec![Opset {
                domain: String::new(),
                version: 18,
            }],
        };
        let p = Program::load(&model).unwrap();
        let expected = p.run(inputs.clone()).unwrap();
        let actual = pollster::block_on(gpu.run(&p, inputs)).unwrap();
        assert_eq!(actual[0].shape, expected[0].shape, "graph {case}");
        let (Data::F32(a), Data::F32(b)) = (&actual[0].data, &expected[0].data) else {
            panic!("dtype")
        };
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= 1e-6 + 1e-5 * y.abs(),
                "graph {case}: {x} vs {y}"
            );
        }
    }
}

#[test]
fn resident_int32_outputs_survive_later_runs_and_bind_as_inputs() {
    use tensor_runtime::gpu::{DeviceTensors, InferenceSession};
    let decl = |s: &str| Value {
        name: s.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 6,
                shape: None,
            }),
        }),
    };
    let model = Model {
        graph: Some(Graph {
            inputs: vec![decl("x"), decl("y")],
            outputs: vec![decl("z")],
            nodes: vec![Node {
                op: "Add".into(),
                inputs: vec!["x".into(), "y".into()],
                outputs: vec!["z".into()],
                ..Default::default()
            }],
            ..Default::default()
        }),
        opsets: vec![Opset {
            domain: String::new(),
            version: 18,
        }],
    };
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap();
        let mut session = InferenceSession::new(Program::load(&model).unwrap());
        let scalar = |v| Tensor {
            shape: vec![],
            data: Data::I32(vec![v]),
        };
        let mut feeds = DeviceTensors::new(&gpu);
        feeds.upload(&gpu, "x", &scalar(16_777_216)).unwrap();
        feeds.upload(&gpu, "y", &scalar(1)).unwrap();
        let first = session.run_device(&gpu, &feeds).await.unwrap();
        feeds.bind("x", &first, "z").unwrap();
        let second = session.run_device(&gpu, &feeds).await.unwrap();
        assert_eq!(second.read(&gpu, "z").await.unwrap(), scalar(16_777_218));
        assert_eq!(first.read(&gpu, "z").await.unwrap(), scalar(16_777_217));
    });
}

#[test]
fn promoted_half_arithmetic_rounds_before_the_next_operator() {
    let decl = |name: &str, dtype| Value {
        name: name.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType { dtype, shape: None }),
        }),
    };
    let node = |op: &str, inputs: &[&str], output: &str| Node {
        op: op.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: vec![output.into()],
        ..Default::default()
    };
    let mut cast = node("Cast", &["difference"], "out");
    cast.attrs.push(tensor_runtime::onnx::Attribute {
        name: "to".into(),
        kind: 2,
        i: 1,
        ..Default::default()
    });
    let model = Model {
        graph: Some(Graph {
            inputs: vec![decl("x", 10), decl("y", 10)],
            outputs: vec![decl("out", 1)],
            nodes: vec![
                node("Add", &["x", "y"], "sum"),
                node("Sub", &["sum", "x"], "difference"),
                cast,
            ],
            ..Default::default()
        }),
        opsets: vec![Opset {
            domain: String::new(),
            version: 18,
        }],
    };
    let p = Program::load(&model).unwrap();
    let half = |v| Tensor {
        shape: vec![],
        data: Data::F16(vec![half::f16::from_f32(v)]),
    };
    let inputs = vec![half(2048.), half(1.)];
    let expected = p.run(inputs.clone()).unwrap();
    assert_eq!(expected[0].data, Data::F32(vec![0.]));
    let gpu = pollster::block_on(Gpu::new()).unwrap();
    assert_eq!(pollster::block_on(gpu.run(&p, inputs)).unwrap(), expected);
}

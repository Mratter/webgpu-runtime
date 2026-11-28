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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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

/// One-node graphs over 64-bit operands, including edge values, must give the CPU
/// backend's exact bits on the GPU.
#[test]
fn wide_integer_and_double_kernels_match_the_cpu_exactly() {
    use tensor_runtime::onnx::Attribute;
    let mut state = 77u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let n = 96;
    let mut ints: Vec<i64> = vec![0, 1, -1, i64::MIN, i64::MAX, 1 << 32, -(1 << 32), 7, -7];
    while ints.len() < n {
        let x = next() as i64;
        ints.push(x >> (next() % 64));
    }
    let mut divisors: Vec<i64> = ints.iter().map(|&x| if x == 0 { 3 } else { x }).collect();
    divisors.rotate_left(5);
    let mut doubles = vec![
        0.0,
        -0.0,
        1.0,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE,
        5e-324,
        -1e300,
        1e-310,
        3.0000000000000004,
        65520.0,
        65519.99,
        1.0 + f64::EPSILON / 2.0,
    ];
    while doubles.len() < n {
        let bits = next();
        let x = f64::from_bits(bits);
        doubles.push(if next() % 2 == 0 {
            x
        } else {
            (next() as i64 >> 40) as f64 / 1024.0
        });
    }
    let mut other = doubles.clone();
    other.rotate_left(3);
    let floats: Vec<f32> = doubles.iter().map(|&x| x as f32).collect();
    let tensor = |data: Data| Tensor {
        shape: vec![n],
        data,
    };
    let cases: Vec<(&str, Vec<Attribute>, Vec<Tensor>)> = {
        let attr = |name: &str, i: i64| Attribute {
            name: name.into(),
            kind: 2,
            i,
            ..Default::default()
        };
        let i64s = |v: &[i64]| tensor(Data::I64(v.to_vec()));
        let u64s = |v: &[i64]| tensor(Data::U64(v.iter().map(|&x| x as u64).collect()));
        let f64s = |v: &[f64]| tensor(Data::F64(v.to_vec()));
        let mut cases = vec![];
        for op in [
            "Add", "Sub", "Mul", "Div", "Max", "Min", "Equal", "Less", "Greater",
        ] {
            cases.push((op, vec![], vec![i64s(&ints), i64s(&divisors)]));
            cases.push((op, vec![], vec![u64s(&ints), u64s(&divisors)]));
        }
        for fmod in [0, 1] {
            cases.push((
                "Mod",
                vec![attr("fmod", fmod)],
                vec![i64s(&ints), i64s(&divisors)],
            ));
        }
        cases.push(("Mod", vec![], vec![u64s(&ints), u64s(&divisors)]));
        cases.push((
            "Mod",
            vec![attr("fmod", 1)],
            vec![f64s(&doubles), f64s(&other)],
        ));
        for op in ["Add", "Sub", "Max", "Min", "Equal", "Less", "LessOrEqual"] {
            cases.push((op, vec![], vec![f64s(&doubles), f64s(&other)]));
        }
        for op in ["Neg", "Abs"] {
            cases.push((op, vec![], vec![i64s(&ints)]));
            cases.push((op, vec![], vec![f64s(&doubles)]));
        }
        for to in [1, 10, 9, 6, 3, 13] {
            cases.push(("Cast", vec![attr("to", to)], vec![i64s(&ints)]));
        }
        for to in [1, 10, 9] {
            cases.push(("Cast", vec![attr("to", to)], vec![f64s(&doubles)]));
        }
        for to in [7, 13, 11] {
            cases.push((
                "Cast",
                vec![attr("to", to)],
                vec![tensor(Data::F32(floats.clone()))],
            ));
            let small: Vec<i32> = ints.iter().map(|&x| x as i32).collect();
            if to != 11 {
                cases.push(("Cast", vec![attr("to", to)], vec![tensor(Data::I32(small))]));
            }
        }
        cases
    };
    let gpu = pollster::block_on(Gpu::new()).unwrap();
    for (op, attrs, inputs) in cases {
        let decl = |name: &str, dtype| Value {
            name: name.into(),
            ty: Some(ValueType {
                tensor: Some(TensorType { dtype, shape: None }),
                ..Default::default()
            }),
        };
        let names = ["x", "y"];
        let model = Model {
            graph: Some(Graph {
                inputs: inputs
                    .iter()
                    .zip(names)
                    .map(|(t, name)| decl(name, t.data.dtype()))
                    .collect(),
                outputs: vec![decl("z", 0)],
                nodes: vec![Node {
                    op: op.into(),
                    inputs: names[..inputs.len()]
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                    outputs: vec!["z".into()],
                    attrs,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            opsets: vec![Opset {
                domain: String::new(),
                version: 18,
            }],
        };
        let p = Program::load(&model).unwrap();
        let expected = p.run(inputs.clone()).unwrap();
        let actual = pollster::block_on(gpu.run(&p, inputs.clone())).unwrap();
        let bits = |t: &Tensor| match &t.data {
            Data::F64(v) => v
                .iter()
                .map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() })
                .collect::<Vec<_>>(),
            Data::F32(v) => v
                .iter()
                .map(|x| {
                    if x.is_nan() {
                        u64::MAX
                    } else {
                        x.to_bits().into()
                    }
                })
                .collect(),
            Data::F16(v) => v
                .iter()
                .map(|x| {
                    if x.is_nan() {
                        u64::MAX
                    } else {
                        x.to_bits().into()
                    }
                })
                .collect(),
            _ => vec![],
        };
        let (a, b) = (&actual[0], &expected[0]);
        if bits(b).is_empty() {
            assert_eq!(a, b, "{op} on {:?}", inputs[0].data.dtype());
        } else {
            for (j, (x, y)) in bits(a).iter().zip(bits(b)).enumerate() {
                assert_eq!(*x, y, "{op} on {:?}, element {j}", inputs[0].data.dtype());
            }
        }
    }
}

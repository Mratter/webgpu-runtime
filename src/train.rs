use crate::{
    Error, Result,
    gpu::Gpu,
    ir::Program,
    tensor::{Data, Tensor},
};

#[derive(Clone, Copy)]
pub enum Optimizer {
    Sgd {
        lr: f32,
    },
    AdamW {
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
    },
}

pub struct Trainer {
    program: Program,
    parameters: Vec<String>,
    optimizer: Optimizer,
    moments: Vec<(Vec<f32>, Vec<f32>)>,
    resident: Option<crate::gpu::DeviceTraining>,
    step: u32,
}

impl Trainer {
    pub async fn new(
        mut program: Program,
        loss: &str,
        parameters: Vec<String>,
        example: Vec<Tensor>,
        optimizer: Optimizer,
        gpu: Option<&Gpu>,
    ) -> Result<Self> {
        match optimizer {
            Optimizer::Sgd { lr } if lr.is_finite() && lr >= 0. => (),
            Optimizer::AdamW {
                lr,
                beta1,
                beta2,
                epsilon,
                decay,
            } if lr.is_finite()
                && lr >= 0.
                && (0.0..1.).contains(&beta1)
                && (0.0..1.).contains(&beta2)
                && epsilon.is_finite()
                && epsilon > 0.
                && decay.is_finite()
                && decay >= 0. =>
            {
                ()
            }
            _ => return Err(Error::Invalid("optimizer hyperparameters".into())),
        }
        let mut moments = Vec::new();
        let mut unique = std::collections::HashSet::new();
        for p in &parameters {
            if !unique.insert(p) {
                return Err(Error::Invalid(format!("duplicate trainable parameter {p}")));
            }
            let Some(Tensor {
                data: Data::F32(w), ..
            }) = program.initializers.get(p)
            else {
                return Err(Error::Invalid(format!(
                    "trainable float32 initializer required: {p}"
                )));
            };
            if gpu.is_none() && matches!(optimizer, Optimizer::AdamW { .. }) {
                moments.push((vec![0.; w.len()], vec![0.; w.len()]))
            }
        }
        let shapes = match gpu {
            Some(g) => g.trace_shapes(&program, example).await?,
            None => program.trace_shapes(example)?,
        };
        if !shapes.get(loss).is_some_and(|s| s.is_empty()) {
            return Err(Error::Invalid("training requires scalar loss".into()));
        }
        program.differentiate(shapes, loss, &parameters)?;
        let resident = gpu
            .map(|g| crate::gpu::DeviceTraining::new(g, &program, &parameters, &moments, optimizer))
            .transpose()?;
        Ok(Self {
            program,
            parameters,
            moments,
            resident,
            optimizer,
            step: 0,
        })
    }
    pub async fn step(&mut self, batch: Vec<Tensor>, gpu: Option<&Gpu>) -> Result<f32> {
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("optimizer step overflow".into()))?;
        if let Some(state) = &self.resident
            && !gpu.is_some_and(|g| state.on(g))
        {
            self.moments = state.restore(&mut self.program, &self.parameters).await?;
            self.resident = None;
        }
        if let Some(gpu) = gpu {
            if self.resident.is_none() {
                self.resident = Some(crate::gpu::DeviceTraining::new(
                    gpu,
                    &self.program,
                    &self.parameters,
                    &self.moments,
                    self.optimizer,
                )?);
                self.moments.clear();
            }
            let loss = self
                .resident
                .as_mut()
                .unwrap()
                .step(&self.program, &self.parameters, batch, self.optimizer, step)
                .await?;
            self.step = step;
            return Ok(loss);
        }
        let outputs = self.program.run(batch)?;
        let Data::F32(loss) = &outputs[0].data else {
            return Err(Error::Invalid("loss dtype".into()));
        };
        if loss.len() != 1 || !loss[0].is_finite() {
            return Err(Error::Invalid("nonfinite or nonscalar loss".into()));
        }
        // Validate all gradients before changing any weight or optimizer moment.
        for (name, g) in self.parameters.iter().zip(&outputs[1..]) {
            if g.shape != self.program.initializers[name].shape
                || !matches!(&g.data,Data::F32(v) if v.iter().all(|x|x.is_finite()))
            {
                return Err(Error::Invalid(format!("invalid gradient for {name}")));
            }
        }
        self.step = step;
        for (j, (name, g)) in self.parameters.iter().zip(&outputs[1..]).enumerate() {
            let Data::F32(w) = &mut self.program.initializers.get_mut(name).unwrap().data else {
                unreachable!()
            };
            let Data::F32(grad) = &g.data else {
                unreachable!()
            };
            match self.optimizer {
                Optimizer::Sgd { lr } => {
                    for (w, &g) in w.iter_mut().zip(grad) {
                        *w -= lr * g;
                    }
                }
                Optimizer::AdamW {
                    lr,
                    beta1,
                    beta2,
                    epsilon,
                    decay,
                } => {
                    let (m, v) = &mut self.moments[j];
                    let c1 = 1. - beta1.powf(self.step as f32);
                    let c2 = 1. - beta2.powf(self.step as f32);
                    for i in 0..w.len() {
                        let g = grad[i];
                        m[i] = beta1 * m[i] + (1. - beta1) * g;
                        v[i] = beta2 * v[i] + (1. - beta2) * g * g;
                        w[i] = w[i] * (1. - lr * decay)
                            - lr * (m[i] / c1) / ((v[i] / c2).sqrt() + epsilon);
                    }
                }
            }
        }
        Ok(loss[0])
    }
}

#[test]
fn sgd_updates_shared_weight_once_and_rejects_a_nonfinite_step() {
    use crate::onnx::*;
    let graph = Graph {
        inputs: vec![Value {
            name: "x".into(),
            ty: Some(ValueType {
                tensor: Some(TensorType {
                    dtype: 1,
                    shape: None,
                }),
                ..Default::default()
            }),
        }],
        initializers: vec![TensorProto {
            name: "w".into(),
            dtype: 1,
            floats: vec![2.],
            ..Default::default()
        }],
        nodes: vec![
            Node {
                op: "Mul".into(),
                inputs: vec!["w".into(), "w".into()],
                outputs: vec!["sq".into()],
                ..Default::default()
            },
            Node {
                op: "Mul".into(),
                inputs: vec!["sq".into(), "x".into()],
                outputs: vec!["loss".into()],
                ..Default::default()
            },
        ],
        outputs: vec![Value {
            name: "loss".into(),
            ty: Some(ValueType {
                tensor: Some(TensorType {
                    dtype: 1,
                    shape: None,
                }),
                ..Default::default()
            }),
        }],
        ..Default::default()
    };
    let p = Program::load(&Model {
        graph: Some(graph),
        opsets: vec![Opset {
            version: 18,
            domain: String::new(),
        }],
    })
    .unwrap();
    let batch = |x| {
        vec![Tensor {
            shape: vec![],
            data: Data::F32(vec![x]),
        }]
    };
    let mut t = pollster::block_on(Trainer::new(
        p,
        "loss",
        vec!["w".into()],
        batch(1.),
        Optimizer::Sgd { lr: 0.125 },
        None,
    ))
    .unwrap();
    assert_eq!(pollster::block_on(t.step(batch(1.), None)).unwrap(), 4.);
    assert!(pollster::block_on(t.step(batch(f32::NAN), None)).is_err());
    assert_eq!(pollster::block_on(t.step(batch(1.), None)).unwrap(), 2.25);
}

#[test]
fn resident_adamw_rejects_an_infinite_gradient_and_migrates_both_moments() {
    use crate::onnx::*;
    let scalar = |name: &str| Value {
        name: name.into(),
        ty: Some(ValueType {
            tensor: Some(TensorType {
                dtype: 1,
                shape: None,
            }),
            ..Default::default()
        }),
    };
    let node = |op: &str, inputs: &[&str], out: &str| Node {
        op: op.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: vec![out.into()],
        ..Default::default()
    };
    let model = Model {
        graph: Some(Graph {
            inputs: vec![scalar("x")],
            outputs: vec![scalar("loss")],
            initializers: ["bias", "w"]
                .iter()
                .map(|n| TensorProto {
                    name: n.to_string(),
                    dtype: 1,
                    floats: vec![1.],
                    ..Default::default()
                })
                .collect(),
            nodes: vec![
                node("Add", &["x", "w"], "sum"),
                node("Sqrt", &["sum"], "root"),
                node("Add", &["bias", "root"], "loss"),
            ],
            ..Default::default()
        }),
        opsets: vec![Opset {
            domain: String::new(),
            version: 18,
        }],
    };
    let batch = |x| {
        vec![Tensor {
            shape: vec![],
            data: Data::F32(vec![x]),
        }]
    };
    let opt = Optimizer::AdamW {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        decay: 0.01,
    };
    let gpu = pollster::block_on(Gpu::new()).unwrap();
    let make = |device| {
        pollster::block_on(Trainer::new(
            Program::load(&model).unwrap(),
            "loss",
            vec!["bias".into(), "w".into()],
            batch(2.),
            opt,
            device,
        ))
        .unwrap()
    };
    let (mut cpu, mut moving) = (make(None), make(Some(&gpu)));
    // The loss is finite at sqrt(0), but its derivative is infinite.
    assert!(
        pollster::block_on(moving.step(batch(-1.), Some(&gpu)))
            .unwrap_err()
            .to_string()
            .contains("gradient")
    );
    for (i, device) in [Some(&gpu), Some(&gpu), None, Some(&gpu), None]
        .into_iter()
        .enumerate()
    {
        let x = 2. + i as f32;
        let expected = pollster::block_on(cpu.step(batch(x), None)).unwrap();
        let actual = pollster::block_on(moving.step(batch(x), device)).unwrap();
        assert!((actual - expected).abs() < 2e-6);
    }
}

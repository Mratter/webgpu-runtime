use crate::{
    Error, Result,
    ir::{Op, Program},
    tensor::{Data, Tensor, volume},
};
use std::{cell::RefCell, collections::HashMap};
use wgpu::util::DeviceExt;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: RefCell<HashMap<String, wgpu::ComputePipeline>>,
    pub adapter: String,
}

#[derive(Clone)]
pub(crate) struct Value {
    pub shape: Vec<usize>,
    buffer: Option<wgpu::Buffer>,
    integers: Option<Vec<i64>>,
}

impl Value {
    fn bytes(&self) -> Result<u64> {
        u64::try_from(volume(&self.shape)?)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Invalid("GPU buffer size overflow".into()))
    }
}

impl Gpu {
    pub async fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Invalid(format!("WebGPU adapter: {e}")))?;
        let limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Invalid(format!("WebGPU device: {e}")))?;
        let info = adapter.get_info();
        Ok(Self {
            device,
            queue,
            pipelines: Default::default(),
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        })
    }

    fn check_size(&self, bytes: u64) -> Result<()> {
        if bytes > self.device.limits().max_storage_buffer_binding_size as u64 {
            return Err(Error::Unsupported(format!(
                "GPU storage binding of {bytes} bytes"
            )));
        }
        Ok(())
    }

    fn upload(&self, t: &Tensor) -> Result<Value> {
        let mut value = Value {
            shape: t.shape.clone(),
            buffer: None,
            integers: None,
        };
        match &t.data {
            Data::F32(x) => {
                self.check_size(value.bytes()?)?;
                let bytes = if x.is_empty() {
                    &[0; 4]
                } else {
                    bytemuck::cast_slice(x)
                };
                value.buffer = Some(self.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytes,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    },
                ));
            }
            Data::I64(x) => value.integers = Some(x.clone()),
            other => {
                return Err(Error::Unsupported(format!(
                    "GPU tensor data type {}",
                    other.dtype()
                )));
            }
        }
        Ok(value)
    }

    pub(crate) fn dispatch(&self, args: &[&Value], shape: Vec<usize>, body: &str) -> Result<Value> {
        let mut out = Value {
            shape,
            buffer: None,
            integers: None,
        };
        if args.iter().any(|a| a.buffer.is_none()) {
            return Err(Error::Unsupported("GPU kernel requires float32".into()));
        }
        let size = out.bytes()?;
        self.check_size(size)?;
        let n = size / 4;
        let limit = self.device.limits().max_compute_workgroups_per_dimension as u64;
        let groups = n.div_ceil(64);
        let gx = groups.min(limit).max(1);
        let gy = groups.div_ceil(gx);
        if gy > limit {
            return Err(Error::Unsupported("GPU dispatch dimensions".into()));
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if n > 0 {
            let mut src = String::new();
            for j in 0..args.len() {
                src.push_str(&format!(
                    "@group(0) @binding({j}) var<storage,read> a{j}:array<f32>;\n"
                ));
            }
            src.push_str(&format!(
                "@group(0) @binding({}) var<storage,read_write> dst:array<f32>;
                @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {{
                let i=id.x+id.y*{}u; if i>={n}u {{return;}} {body} }}",
                args.len(),
                gx * 64
            ));
            let mut cache = self.pipelines.borrow_mut();
            let pipeline = cache.entry(src.clone()).or_insert_with(|| {
                let module = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: None,
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    });
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None,
                        layout: None,
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            });
            let entries = args
                .iter()
                .map(|x| x.buffer.as_ref().unwrap())
                .chain(std::iter::once(&buf))
                .enumerate()
                .map(|(j, b)| wgpu::BindGroupEntry {
                    binding: j as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx as u32, gy as u32, 1);
            }
            self.queue.submit([encoder.finish()]);
        }
        out.buffer = Some(buf);
        Ok(out)
    }

    async fn download(&self, v: &Value) -> Result<Tensor> {
        let data = if let Some(ints) = &v.integers {
            Data::I64(ints.clone())
        } else if v.bytes()? == 0 {
            Data::F32(vec![])
        } else {
            let size = v.bytes()?;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(v.buffer.as_ref().unwrap(), 0, &staging, 0, size);
            self.queue.submit([encoder.finish()]);
            let (tx, rx) = futures_channel::oneshot::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            #[cfg(not(target_arch = "wasm32"))]
            self.device
                .poll(wgpu::PollType::Wait)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            rx.await
                .map_err(|e| Error::Invalid(e.to_string()))?
                .map_err(|e| Error::Invalid(e.to_string()))?;
            let data = bytemuck::cast_slice(&staging.slice(..).get_mapped_range()).to_vec();
            staging.unmap();
            Data::F32(data)
        };
        Ok(Tensor {
            shape: v.shape.clone(),
            data,
        })
    }

    pub async fn run(&self, program: &Program, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        program.validate_inputs(&inputs)?;
        let mut values = HashMap::new();
        for (name, t) in program
            .initializers
            .iter()
            .chain(program.inputs.iter().zip(&inputs))
        {
            values.insert(name, self.upload(t)?);
        }
        for inst in &program.instructions {
            if inst.outputs.len() != 1 {
                return Err(Error::Unsupported(format!(
                    "GPU multi-output {:?}",
                    inst.op
                )));
            }
            let args: Vec<_> = inst.inputs.iter().map(|n| &values[n]).collect();
            let out = match &inst.op {
                Op::Constant(t) => self.upload(t)?,
                Op::Identity => args[0].clone(),
                Op::Flatten { axis } => {
                    let mut a = args[0].clone();
                    let d = if *axis == a.shape.len() as i64 {
                        a.shape.len()
                    } else {
                        crate::reduce::axis(*axis, a.shape.len())?
                    };
                    a.shape = vec![volume(&a.shape[..d])?, volume(&a.shape[d..])?];
                    a
                }
                Op::Reshape { allow_zero } => {
                    let mut a = args[0].clone();
                    let dims = args[1]
                        .integers
                        .as_deref()
                        .filter(|_| args[1].shape.len() == 1)
                        .ok_or_else(|| {
                            Error::Invalid("Reshape shape must be an int64 vector".into())
                        })?;
                    a.shape = crate::shape::reshape(&a.shape, dims, *allow_zero)?;
                    a
                }
                op => crate::wgsl::execute(self, op, &args)?,
            };
            values.insert(&inst.outputs[0], out);
        }
        let mut outputs = Vec::new();
        for name in &program.outputs {
            outputs.push(self.download(&values[name]).await?);
        }
        Ok(outputs)
    }
}

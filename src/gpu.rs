use crate::{
    Error, Result,
    ir::{Op, Program},
    tensor::{Data, Tensor, volume},
};
use std::{cell::RefCell, collections::HashMap, rc::Rc};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy)]
pub struct Passes {
    pub constants: bool,
    pub fuse: bool,
    pub lifetimes: bool,
}

impl Default for Passes {
    fn default() -> Self {
        Self {
            constants: true,
            fuse: true,
            lifetimes: true,
        }
    }
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: RefCell<HashMap<String, wgpu::ComputePipeline>>,
    scratch: Rc<RefCell<ScratchPool>>,
    encoder: RefCell<Option<wgpu::CommandEncoder>>,
    pub adapter: String,
    dispatched: std::cell::Cell<u64>,
}

/// An immutable inference graph and its device-local weights. Training uses a mutable Program.
pub struct InferenceSession {
    passes: Passes,
    program: Program,
    weights: Option<(wgpu::Device, HashMap<String, Value>)>,
}

impl InferenceSession {
    pub fn new(program: Program) -> Self {
        Self::with_passes(program, Passes::default())
    }

    pub fn with_passes(program: Program, passes: Passes) -> Self {
        Self {
            passes,
            program,
            weights: None,
        }
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    pub async fn run(&mut self, gpu: &Gpu, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        if inputs.len() != self.program.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let mut feeds = DeviceTensors::new(gpu);
        for (name, t) in self.program.inputs.iter().zip(inputs) {
            feeds.upload(gpu, name, &t)?;
        }
        let outputs = self.run_device(gpu, &feeds).await?;
        let mut tensors = Vec::new();
        for name in &self.program.outputs {
            tensors.push(outputs.read(gpu, name).await?);
        }
        Ok(tensors)
    }

    pub async fn run_device(&mut self, gpu: &Gpu, feeds: &DeviceTensors) -> Result<DeviceTensors> {
        feeds.check_device(gpu)?;
        if feeds.values.len() != self.program.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let inputs = self
            .program
            .inputs
            .iter()
            .map(|name| feeds.get(name).cloned())
            .collect::<Result<Vec<_>>>()?;
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            if !self
                .weights
                .as_ref()
                .is_some_and(|(device, _)| *device == gpu.device)
            {
                let mut weights = HashMap::new();
                for (name, tensor) in &self.program.initializers {
                    weights.insert(name.clone(), gpu.constant(tensor)?);
                }
                self.weights = Some((gpu.device.clone(), weights));
            }
            gpu.submit(
                &self.program,
                inputs,
                self.passes,
                None,
                None,
                self.weights.as_ref().map(|(_, w)| w),
            )
        })();
        if let Some(err) = gpu.device.pop_error_scope().await {
            self.weights = None;
            return Err(Error::Invalid(format!("WebGPU validation: {err}")));
        }
        Ok(DeviceTensors {
            device: gpu.device.clone(),
            values: self.program.outputs.iter().cloned().zip(result?).collect(),
        })
    }
}

/// Named tensors held on one WebGPU device. Binding an output shares its storage.
pub struct DeviceTensors {
    device: wgpu::Device,
    values: HashMap<String, Value>,
}
impl DeviceTensors {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            device: gpu.device.clone(),
            values: HashMap::new(),
        }
    }
    fn check_device(&self, gpu: &Gpu) -> Result<()> {
        if self.device != gpu.device {
            return Err(Error::Invalid("tensors belong to a different GPU".into()));
        }
        Ok(())
    }
    fn get(&self, name: &str) -> Result<&Value> {
        self.values
            .get(name)
            .ok_or_else(|| Error::Invalid(format!("missing device tensor {name}")))
    }
    pub fn upload(&mut self, gpu: &Gpu, name: &str, t: &Tensor) -> Result<()> {
        self.check_device(gpu)?;
        t.validate()?;
        self.values.insert(name.into(), gpu.upload(t)?);
        Ok(())
    }
    pub fn bind(&mut self, name: &str, other: &Self, source: &str) -> Result<()> {
        if self.device != other.device {
            return Err(Error::Invalid("cannot bind across devices".into()));
        }
        self.values.insert(name.into(), other.get(source)?.clone());
        Ok(())
    }
    pub async fn read(&self, gpu: &Gpu, name: &str) -> Result<Tensor> {
        self.check_device(gpu)?;
        gpu.download(self.get(name)?).await
    }
}

#[derive(Default)]
struct ScratchPool {
    free: HashMap<u64, Vec<wgpu::Buffer>>,
    bytes: u64,
}

struct Storage {
    raw: wgpu::Buffer,
    pool: Option<Rc<RefCell<ScratchPool>>>,
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            let mut pool = pool.borrow_mut();
            let size = self.raw.size();
            if pool.bytes + size <= 128 * 1024 * 1024 {
                pool.free.entry(size).or_default().push(self.raw.clone());
                pool.bytes += size;
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Value {
    pub dtype: i32,
    pub shape: Vec<usize>,
    buffer: Option<Rc<Storage>>,
    pub(crate) integers: Option<Vec<i64>>,
    known: Option<std::rc::Rc<Tensor>>,
}

impl Value {
    pub fn words(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            buffer: self.buffer.clone(),
            dtype: 1,
            integers: None,
            known: None,
        }
    }
    pub fn with_dtype(mut self, dtype: i32) -> Self {
        self.dtype = dtype;
        self
    }

    pub(crate) fn int_vector(&self) -> Result<&[i64]> {
        self.integers
            .as_deref()
            .filter(|_| self.shape.len() == 1)
            .ok_or_else(|| Error::Invalid("expected int64 vector".into()))
    }
    fn bytes(&self) -> Result<u64> {
        u64::try_from(volume(&self.shape)?)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Invalid("GPU buffer size overflow".into()))
    }
}

impl Gpu {
    pub fn dispatch_count(&self) -> u64 {
        self.dispatched.get()
    }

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
            dispatched: Default::default(),
            scratch: Default::default(),
            encoder: Default::default(),
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        })
    }

    fn constant(&self, t: &Tensor) -> Result<Value> {
        let mut value = self.upload(t)?;
        if volume(&t.shape)? <= 65536 || matches!(t.data, Data::Bool(_)) {
            value.known = Some(std::rc::Rc::new(t.clone()));
        }
        Ok(value)
    }

    fn fold(&self, op: &Op, args: &[&Value]) -> Result<Option<Value>> {
        if !matches!(
            op,
            Op::Concat(_)
                | Op::Gather { .. }
                | Op::Binary(_)
                | Op::Unary(..)
                | Op::Compare(_)
                | Op::Logical(_)
                | Op::Not
                | Op::Where
                | Op::Cast(_)
                | Op::Slice { .. }
                | Op::Range
                | Op::ConstantOfShape(_)
                | Op::Expand
                | Op::Reshape { .. }
                | Op::Squeeze { .. }
        ) {
            return Ok(None);
        }
        let Some(ts) = args
            .iter()
            .map(|a| a.known.as_deref())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        // A constant table can be large. Keep its data path on the device.
        if ts
            .iter()
            .any(|t| volume(&t.shape).unwrap_or(usize::MAX) > 65536)
        {
            return Ok(None);
        }
        let shapes = ts.iter().map(|t| t.shape.as_slice()).collect::<Vec<_>>();
        let values = ts.iter().copied().map(Some).collect::<Vec<_>>();
        let Some(outputs) = crate::infer_shape::output_shapes(op, &shapes, &values, 1)? else {
            return Ok(None);
        };
        if outputs
            .iter()
            .any(|s| volume(s).map_or(true, |n| n > 65536))
        {
            return Ok(None);
        }
        let t = match crate::cpu::evaluate(op, &ts) {
            Ok(t) => t,
            Err(Error::Unsupported(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(Some(self.constant(&t)?))
    }

    fn check_size(&self, bytes: u64) -> Result<()> {
        if bytes > self.device.limits().max_storage_buffer_binding_size as u64 {
            return Err(Error::Unsupported(format!(
                "GPU storage binding of {bytes} bytes"
            )));
        }
        Ok(())
    }

    pub(crate) fn upload(&self, t: &Tensor) -> Result<Value> {
        let mut value = Value {
            shape: t.shape.clone(),
            buffer: None,
            integers: None,
            known: None,
            dtype: t.data.dtype(),
        };
        let converted;
        let floats = match &t.data {
            Data::F32(x) => x,
            Data::F16(x) => {
                converted = x.iter().map(|v| v.to_f32()).collect();
                &converted
            }
            Data::I32(x) => {
                value.integers = Some(x.iter().copied().map(i64::from).collect());
                converted = x.iter().map(|&v| f32::from_bits(v as u32)).collect();
                &converted
            }
            Data::I64(x) => {
                value.integers = Some(x.clone());
                if !x.iter().all(|v| (-16777216..=16777216).contains(v)) {
                    return Ok(value);
                }
                converted = x.iter().map(|&v| v as f32).collect::<Vec<_>>();
                &converted
            }
            Data::Bool(x) => {
                converted = x.iter().map(|&v| u8::from(v) as f32).collect();
                &converted
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "GPU tensor data type {}",
                    other.dtype()
                )));
            }
        };
        self.check_size(value.bytes()?)?;
        let bytes = if floats.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(floats)
        };
        value.buffer = Some(Rc::new(Storage {
            pool: None,
            raw: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                }),
        }));
        Ok(value)
    }

    pub(crate) fn dispatch(&self, args: &[&Value], shape: Vec<usize>, body: &str) -> Result<Value> {
        self.dispatch_blocks(args, shape, body, 1)
    }

    /// Each invocation writes a fixed block of the output in full.
    pub(crate) fn dispatch_blocks(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        body: &str,
        block: u64,
    ) -> Result<Value> {
        if args.iter().any(|a| a.dtype != 1) {
            return Err(Error::Unsupported("GPU kernel requires float32".into()));
        }
        self.dispatch_typed(args, shape, body, block, 1)
    }

    pub(crate) fn dispatch_typed(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        body: &str,
        block: u64,
        dtype: i32,
    ) -> Result<Value> {
        let mut out = Value {
            dtype,
            shape,
            buffer: None,
            integers: None,
            known: None,
        };
        if args.iter().any(|v| v.buffer.is_none()) {
            return Err(Error::Unsupported("operand has no device storage".into()));
        }
        if args.len() >= self.device.limits().max_storage_buffers_per_shader_stage as usize {
            return Err(Error::Unsupported("GPU storage binding limit".into()));
        }
        let size = out.bytes()?;
        self.check_size(size)?;
        let n = size / 4 / block;
        let limit = self.device.limits().max_compute_workgroups_per_dimension as u64;
        let groups = n.div_ceil(64);
        let gx = groups.min(limit).max(1);
        let gy = groups.div_ceil(gx);
        if gy > limit {
            return Err(Error::Unsupported("GPU dispatch dimensions".into()));
        }
        let size = size.max(4);
        let recycled = self
            .scratch
            .borrow_mut()
            .free
            .get_mut(&size)
            .and_then(Vec::pop);
        let buf = if let Some(buffer) = recycled {
            self.scratch.borrow_mut().bytes -= size;
            buffer
        } else {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        if n > 0 {
            let mut src =
                String::from("fn from_bits(bits:u32)->f32 { return bitcast<f32>(bits); }\n");
            // WGSL constant expressions cannot represent infinities and NaNs.
            let body = body.replace("bitcast<f32>(", "from_bits(");
            for (j, arg) in args.iter().enumerate() {
                let word = if arg.dtype == 6 { "i32" } else { "f32" };
                src.push_str(&format!(
                    "@group(0) @binding({j}) var<storage,read> a{j}:array<{word}>;\n"
                ));
            }
            src.push_str(&format!(
                "@group(0) @binding({}) var<storage,read_write> dst:array<{}>;
                @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {{
                let i=id.x+id.y*{}u; if i>={n}u {{return;}} {body} }}",
                args.len(),
                if dtype == 6 { "i32" } else { "f32" },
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
                .map(|x| &x.buffer.as_ref().unwrap().raw)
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
            let mut batch = self.encoder.borrow_mut();
            let encoder = batch
                .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx as u32, gy as u32, 1);
            }
            self.dispatched.set(self.dispatched.get() + 1);
        }
        out.buffer = Some(Rc::new(Storage {
            raw: buf,
            pool: Some(self.scratch.clone()),
        }));
        Ok(out)
    }

    async fn download(&self, v: &Value) -> Result<Tensor> {
        let data = if v.buffer.is_none()
            && let Some(t) = &v.known
        {
            t.data.clone()
        } else if let Some(ints) = &v.integers {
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
            encoder.copy_buffer_to_buffer(&v.buffer.as_ref().unwrap().raw, 0, &staging, 0, size);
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
        let data = match (v.dtype, data) {
            (6, Data::I64(x)) => Data::I32(x.into_iter().map(|v| v as i32).collect()),
            (6, Data::F32(x)) => Data::I32(x.into_iter().map(|v| v.to_bits() as i32).collect()),
            (10, Data::F32(x)) => Data::F16(x.into_iter().map(half::f16::from_f32).collect()),
            (7, Data::F32(x)) => Data::I64(x.into_iter().map(|v| v as i64).collect()),
            (9, Data::F32(x)) => Data::Bool(x.into_iter().map(|v| v != 0.).collect()),
            (_, d) => d,
        };
        Ok(Tensor {
            shape: v.shape.clone(),
            data,
        })
    }

    pub async fn run(&self, program: &Program, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        self.run_with_passes(program, inputs, Passes::default())
            .await
    }

    pub async fn run_with_passes(
        &self,
        program: &Program,
        inputs: Vec<Tensor>,
        passes: Passes,
    ) -> Result<Vec<Tensor>> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self
            .execute(program, inputs, passes, None, None, None)
            .await;
        if let Some(err) = self.device.pop_error_scope().await {
            return Err(Error::Invalid(format!("WebGPU validation: {err}")));
        }
        result
    }

    pub async fn trace_shapes(
        &self,
        program: &Program,
        inputs: Vec<Tensor>,
    ) -> Result<crate::ir::Shapes> {
        if let Some(shapes) = program.infer_shapes(&inputs)? {
            return Ok(shapes);
        }
        let mut shapes = crate::ir::Shapes::new();
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self
            .execute(
                program,
                inputs,
                Passes {
                    fuse: false,
                    ..Default::default()
                },
                Some(&mut shapes),
                None,
                None,
            )
            .await;
        if let Some(err) = self.device.pop_error_scope().await {
            return Err(Error::Invalid(err.to_string()));
        }
        result?;
        Ok(shapes)
    }
    /// Peak bytes of distinct storage buffers named by the graph while encoding a run.
    pub async fn peak_graph_bytes(
        &self,
        program: &Program,
        inputs: Vec<Tensor>,
        passes: Passes,
    ) -> Result<u64> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut peak = 0;
        let result = self
            .execute(program, inputs, passes, None, Some(&mut peak), None)
            .await;
        if let Some(err) = self.device.pop_error_scope().await {
            return Err(Error::Invalid(err.to_string()));
        }
        result?;
        Ok(peak)
    }

    async fn execute(
        &self,
        program: &Program,
        inputs: Vec<Tensor>,
        passes: Passes,
        trace: Option<&mut crate::ir::Shapes>,
        peak: Option<&mut u64>,
        weights: Option<&HashMap<String, Value>>,
    ) -> Result<Vec<Tensor>> {
        if inputs.len() != program.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let inputs = inputs
            .iter()
            .map(|t| {
                t.validate()?;
                self.upload(t)
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = self.submit(program, inputs, passes, trace, peak, weights)?;
        let mut tensors = Vec::with_capacity(outputs.len());
        for output in &outputs {
            tensors.push(self.download(output).await?);
        }
        Ok(tensors)
    }

    fn submit(
        &self,
        program: &Program,
        inputs: Vec<Value>,
        passes: Passes,
        trace: Option<&mut crate::ir::Shapes>,
        peak: Option<&mut u64>,
        weights: Option<&HashMap<String, Value>>,
    ) -> Result<Vec<Value>> {
        // Submit or discard the encoder before any asynchronous readback.
        let encoded = self.encode(program, inputs, passes, trace, peak, weights);
        let encoder = self.encoder.take();
        let outputs = encoded?;
        if let Some(encoder) = encoder {
            self.queue.submit([encoder.finish()]);
        }
        Ok(outputs)
    }

    fn encode(
        &self,
        program: &Program,
        inputs: Vec<Value>,
        passes: Passes,
        mut trace: Option<&mut crate::ir::Shapes>,
        mut peak: Option<&mut u64>,
        weights: Option<&HashMap<String, Value>>,
    ) -> Result<Vec<Value>> {
        let mut values = HashMap::new();
        if let Some(weights) = weights {
            values.extend(weights.iter().map(|(name, v)| (name, v.clone())));
        } else {
            for (name, t) in &program.initializers {
                values.insert(name, self.constant(t)?);
            }
        }
        values.extend(program.inputs.iter().zip(inputs));
        program.validate_metadata(
            &values
                .iter()
                .map(|(&n, v)| (n, (v.dtype, v.shape.as_slice())))
                .collect(),
        )?;
        for (name, v) in &values {
            program.observe_shape(name, &v.shape, &mut trace)?;
        }
        let mut sample = |values: &HashMap<&String, Value>, extra: Option<&Value>| {
            if let Some(p) = peak.as_deref_mut() {
                let distinct: std::collections::HashSet<_> = values
                    .values()
                    .chain(extra)
                    .filter_map(|v| v.buffer.as_ref().map(|b| &b.raw))
                    .collect();
                *p = (*p).max(distinct.into_iter().map(wgpu::Buffer::size).sum::<u64>());
            }
        };
        sample(&values, None);
        // Graph outputs have one extra reader at download. Repeated inputs count separately.
        let mut uses = HashMap::new();
        for name in program
            .instructions
            .iter()
            .flat_map(|n| &n.inputs)
            .chain(&program.outputs)
        {
            *uses.entry(name).or_insert(0usize) += 1;
        }
        let mut instructions = program.instructions.iter().peekable();
        while let Some(inst) = instructions.next() {
            let multi = if let Op::Split {
                axis,
                lengths,
                allow_tail,
            } = &inst.op
            {
                let x = &values[&inst.inputs[0]];
                let d = crate::reduce::axis(*axis, x.shape.len())?;
                let split = if inst.inputs.len() == 2 {
                    Some(values[&inst.inputs[1]].int_vector()?)
                } else {
                    lengths.as_deref()
                };
                let widths = crate::index::split_lengths(
                    x.shape[d],
                    split,
                    inst.outputs.len(),
                    *allow_tail,
                )?;
                let inner = volume(&x.shape[d + 1..])?.max(1);
                let stride = x.shape[d] * inner;
                let mut start = 0;
                let mut outputs = Vec::new();
                for width in widths {
                    let mut shape = x.shape.clone();
                    shape[d] = width;
                    let chunk = (width * inner).max(1);
                    let out = self
                        .dispatch_typed(
                            &[x],
                            shape,
                            &format!("dst[i]=a0[i/{chunk}u*{stride}u+{start}u+i%{chunk}u];"),
                            1,
                            x.dtype,
                        )?
                        .with_dtype(x.dtype);
                    outputs.push(out);
                    start += width * inner;
                }
                Some(outputs)
            } else if let Op::Loss {
                aggregate,
                ignore,
                from_logits,
            } = &inst.op
            {
                let args = inst
                    .inputs
                    .iter()
                    .map(|name| &values[name])
                    .collect::<Vec<_>>();
                Some(crate::wgsl::classification(
                    self,
                    &args,
                    aggregate,
                    *ignore,
                    *from_logits,
                    inst.outputs.len(),
                )?)
            } else {
                None
            };
            if let Some(outputs) = multi {
                for (name, out) in inst.outputs.iter().zip(outputs) {
                    program.observe_shape(name, &out.shape, &mut trace)?;
                    values.insert(name, out);
                }
                sample(&values, None);
                if passes.lifetimes {
                    for name in &inst.inputs {
                        let left = uses.get_mut(name).unwrap();
                        *left -= 1;
                        if *left == 0 {
                            values.remove(name);
                        }
                    }
                }
                continue;
            }
            if inst.outputs.len() != 1 {
                return Err(Error::Unsupported(format!(
                    "GPU multi-output {:?}",
                    inst.op
                )));
            }
            let args: Vec<_> = inst.inputs.iter().map(|n| &values[n]).collect();
            let mut output_name = &inst.outputs[0];
            let folded = if passes.constants {
                self.fold(&inst.op, &args)?
            } else {
                None
            };
            let out = if let Some(value) = folded {
                value
            } else {
                match &inst.op {
                    Op::Constant(t) => self.constant(t)?,
                    Op::Identity => args[0].clone(),
                    Op::ClassLabels { classes, ignore } => {
                        let ids = args[0]
                            .integers
                            .as_deref()
                            .ok_or_else(|| Error::Unsupported("device-only class labels".into()))?;
                        crate::loss::validate_labels(ids, *classes, *ignore)?;
                        if args[0].dtype == 7 {
                            args[0].clone()
                        } else {
                            self.upload(&Tensor {
                                shape: args[0].shape.clone(),
                                data: Data::I64(ids.to_vec()),
                            })?
                        }
                    }
                    Op::Size => {
                        let size = i64::try_from(volume(&args[0].shape)?)
                            .map_err(|_| Error::Invalid("Size exceeds int64".into()))?;
                        self.constant(&Tensor {
                            shape: vec![],
                            data: Data::I64(vec![size]),
                        })?
                    }
                    Op::Shape { start, end } => {
                        self.constant(&crate::shape::slice_shape(&args[0].shape, *start, *end))?
                    }
                    Op::Squeeze { axes, insert, .. } => {
                        let axes = if args.len() > 1 {
                            Some(args[1].int_vector()?)
                        } else {
                            axes.as_deref()
                        };
                        let mut a = args[0].clone();
                        a.shape = crate::shape::squeeze(&a.shape, axes, *insert)?;
                        a.known = None;
                        a
                    }
                    Op::Flatten { axis } => {
                        let mut a = args[0].clone();
                        let d = if *axis == a.shape.len() as i64 {
                            a.shape.len()
                        } else {
                            crate::reduce::axis(*axis, a.shape.len())?
                        };
                        a.shape = vec![volume(&a.shape[..d])?, volume(&a.shape[d..])?];
                        a.known = None;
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
                        a.known = None;
                        a
                    }
                    op => {
                        let next = instructions.peek();
                        let fuse = args.iter().all(|a| a.dtype == 1)
                            && passes.fuse
                            && matches!(
                                op,
                                Op::Binary(_) | Op::BatchNorm { train: false, .. } | Op::Unary(..)
                            )
                            && !matches!(op, Op::Unary(crate::ir::Unary::Erf, ..))
                            && uses.get(output_name) == Some(&1)
                            && next.is_some_and(|n| {
                                n.inputs.len() == 1
                                    && &n.inputs[0] == output_name
                                    && matches!(n.op, Op::Unary(..))
                                    && !matches!(n.op, Op::Unary(crate::ir::Unary::Erf, ..))
                            });
                        let tail = if fuse {
                            let n = instructions.next().unwrap();
                            output_name = &n.outputs[0];
                            let Op::Unary(f, a, b) = n.op else {
                                unreachable!()
                            };
                            Some((f, a, b))
                        } else {
                            None
                        };
                        crate::wgsl::execute(self, op, &args, tail)?
                    }
                }
            };
            sample(&values, Some(&out));
            program.observe_shape(output_name, &out.shape, &mut trace)?;
            if output_name != &inst.outputs[0] {
                program.observe_shape(&inst.outputs[0], &out.shape, &mut trace)?;
            }
            if passes.lifetimes {
                for name in &inst.inputs {
                    let left = uses.get_mut(name).unwrap();
                    *left -= 1;
                    if *left == 0 {
                        values.remove(name);
                    }
                }
            }
            if !passes.lifetimes || uses.contains_key(output_name) {
                values.insert(output_name, out);
            }
        }
        Ok(program
            .outputs
            .iter()
            .map(|name| values[name].clone())
            .collect())
    }
}

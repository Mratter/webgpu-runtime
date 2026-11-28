use crate::{
    Error, Result,
    ir::{Op, Program},
    tensor::{Data, Tensor, volume},
};
use std::{cell::RefCell, collections::HashMap, rc::Rc};
use wgpu::util::DeviceExt;
mod extended;
mod fusion;
pub(crate) mod layout;
mod training;
pub(crate) mod typed;
mod wide;
pub(crate) use training::DeviceTraining;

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
    small_ints: RefCell<HashMap<(Vec<usize>, Vec<i64>), Value>>,
    pub adapter: String,
    dispatched: std::cell::Cell<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    profile: RefCell<Option<NativeProfile>>,
}

/// Instrumented replay fences each instruction. Durations include driver and fence overhead.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default, serde::Serialize)]
pub struct NativeProfile {
    operators: std::collections::BTreeMap<String, (u64, f64)>,
    upload_bytes: u64,
    dispatch_output_bytes: u64,
    allocated_scratch_bytes: u64,
    staging_bytes: u64,
    staging_maps: u64,
    readback_ms: f64,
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
        let ordered = self
            .program
            .outputs
            .iter()
            .map(|n| outputs.get(n))
            .collect::<Result<Vec<_>>>()?;
        gpu.download_many(&ordered).await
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
                if self.passes.constants {
                    for inst in &self.program.instructions {
                        let value = match &inst.op {
                            Op::Constant(t) => gpu.constant(t)?,
                            Op::Transpose { .. } if weights.contains_key(&inst.inputs[0]) => {
                                crate::wgsl::execute(
                                    gpu,
                                    &inst.op,
                                    &[&weights[&inst.inputs[0]]],
                                    None,
                                )?
                            }
                            _ => continue,
                        };
                        weights.insert(inst.outputs[0].clone(), value);
                    }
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
        if result.is_err() {
            self.weights = None;
            gpu.encoder.take();
        }
        if let Some(err) = gpu.device.pop_error_scope().await {
            self.weights = None;
            return Err(Error::Invalid(format!("WebGPU validation: {err}")));
        }
        Ok(DeviceTensors {
            device: gpu.device.clone(),
            values: self.program.outputs.iter().cloned().zip(result?).collect(),
        })
    }

    /// Repeat a warmed session with logical memory accounting outside the timer.
    pub async fn peak_graph_bytes(&self, gpu: &Gpu, inputs: Vec<Tensor>) -> Result<u64> {
        let weights = self
            .weights
            .as_ref()
            .filter(|(device, _)| *device == gpu.device)
            .ok_or_else(|| {
                Error::Invalid("profile needs a warmed session on this device".into())
            })?;
        let mut peak = 0;
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = gpu
            .execute(
                &self.program,
                inputs,
                self.passes,
                None,
                Some(&mut peak),
                Some(&weights.1),
            )
            .await;
        if let Some(err) = gpu.device.pop_error_scope().await {
            return Err(Error::Invalid(err.to_string()));
        }
        result?;
        Ok(peak)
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

/// How a kernel treats 64-bit operands, which `layout.rs` stores as two planes.
#[derive(Clone, Copy)]
enum Wide {
    /// The kernel has no 64-bit operands.
    None,
    /// The body only moves words, so it runs once per plane.
    Planes,
    /// The body reads and writes both planes itself.
    Explicit,
}

#[derive(Clone)]
pub(crate) struct Value {
    pub dtype: i32,
    pub shape: Vec<usize>,
    buffer: Option<Rc<Storage>>,
    pub(crate) integers: Option<Vec<i64>>,
    known: Option<std::rc::Rc<Tensor>>,
    /// The host copy of a small uploaded tensor, for operators such as Resize whose
    /// parameters shape the kernel. Unlike `known`, it does not enable constant folding.
    small: Option<std::rc::Rc<Tensor>>,
}

impl Value {
    pub fn words(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            buffer: self.buffer.clone(),
            dtype: 1,
            integers: None,
            known: None,
            small: None,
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
    fn elements(&self) -> usize {
        self.shape.iter().product()
    }
    fn bytes(&self) -> Result<u64> {
        let elements = volume(&self.shape)?;
        u64::try_from(layout::words(self.dtype, elements))
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Invalid("GPU buffer size overflow".into()))
    }
}

impl Gpu {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_profile(&self) {
        self.profile.replace(Some(NativeProfile::default()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finish_profile(&self) -> Option<NativeProfile> {
        self.profile.take()
    }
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
        Ok(Self::from_handles(
            device,
            queue,
            format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        ))
    }

    fn from_handles(device: wgpu::Device, queue: wgpu::Queue, adapter: String) -> Self {
        Self {
            device,
            queue,
            pipelines: Default::default(),
            small_ints: Default::default(),
            dispatched: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            profile: Default::default(),
            scratch: Default::default(),
            encoder: Default::default(),
            adapter,
        }
    }

    fn constant(&self, t: &Tensor) -> Result<Value> {
        // Shape programs often recompute the same short integer vectors each call.
        let key = match &t.data {
            Data::I64(v) if v.len() <= 16 => Some((t.shape.clone(), v.clone())),
            _ => None,
        };
        if let Some(value) = key
            .as_ref()
            .and_then(|k| self.small_ints.borrow().get(k).cloned())
        {
            return Ok(value);
        }
        let mut value = self.upload(t)?;
        if volume(&t.shape)? <= 65536 || matches!(t.data, Data::Bool(_)) {
            value.known = Some(std::rc::Rc::new(t.clone()));
        }
        if let Some(key) = key {
            let mut cache = self.small_ints.borrow_mut();
            if cache.len() >= 1024 {
                cache.clear();
            }
            cache.insert(key, value.clone());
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
            small: None,
            dtype: t.data.dtype(),
        };
        // Integer tensors keep a host copy for shape arguments, indices and divisor checks.
        value.integers = match &t.data {
            Data::I64(x) => Some(x.clone()),
            // Only the zero test for divisors reads these, so the bits suffice.
            Data::U64(x) => Some(x.iter().map(|&v| v as i64).collect()),
            Data::I32(_)
            | Data::I16(_)
            | Data::I8(_)
            | Data::U32(_)
            | Data::U16(_)
            | Data::U8(_) => match t.data.cast(7)? {
                Data::I64(x) => Some(x),
                _ => unreachable!(),
            },
            _ => None,
        };
        if t.shape.iter().product::<usize>() <= 64 {
            value.small = Some(std::rc::Rc::new(t.clone()));
        }
        let words = layout::encode(&t.data)?;
        self.check_size(value.bytes()?)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.profile.borrow_mut().as_mut() {
            p.upload_bytes += value.bytes()?;
        }
        let bytes = if words.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(&words)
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
        self.kernel(args, shape, "", body, dtype, block, None, Wide::None)
    }

    /// Like `dispatch_typed`, with WGSL helper functions declared before the kernel.
    pub(crate) fn dispatch_prelude(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        prelude: &str,
        body: &str,
        dtype: i32,
    ) -> Result<Value> {
        self.kernel(args, shape, prelude, body, dtype, 1, None, Wide::None)
    }

    /// A kernel whose body only moves elements: it loads, selects and stores words and
    /// does no arithmetic on them. It runs on each plane of a 64-bit result in turn.
    pub(crate) fn dispatch_copy(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        body: &str,
        dtype: i32,
    ) -> Result<Value> {
        self.kernel(args, shape, "", body, dtype, 1, None, Wide::Planes)
    }

    /// A kernel that reads both planes of its 64-bit operands and writes both planes of a
    /// 64-bit result itself, at the offsets that `layout::plane` gives.
    pub(crate) fn dispatch_wide(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        prelude: &str,
        body: &str,
        dtype: i32,
    ) -> Result<Value> {
        self.kernel(args, shape, prelude, body, dtype, 1, None, Wide::Explicit)
    }

    /// Each full 64-lane workgroup executes the same barriers, including edge tiles.
    pub(crate) fn tiled(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        body: &str,
        groups: u64,
    ) -> Result<Value> {
        if args.iter().any(|v| v.dtype != 1) {
            return Err(Error::Unsupported("tiled kernel requires float32".into()));
        }
        self.kernel(args, shape, "", body, 1, 1, Some(groups), Wide::None)
    }

    #[allow(clippy::too_many_arguments)]
    fn kernel(
        &self,
        args: &[&Value],
        shape: Vec<usize>,
        prelude: &str,
        body: &str,
        dtype: i32,
        block: u64,
        tiles: Option<u64>,
        wide: Wide,
    ) -> Result<Value> {
        let wide_args = args.iter().any(|v| layout::is_wide(v.dtype));
        let planes = match wide {
            Wide::None if wide_args || layout::is_wide(dtype) => {
                return Err(Error::Unsupported("GPU kernel for 64-bit operands".into()));
            }
            Wide::Planes if wide_args && !layout::is_wide(dtype) => {
                return Err(Error::Unsupported("GPU kernel for 64-bit operands".into()));
            }
            Wide::Planes if layout::is_wide(dtype) => 2,
            _ => 1,
        };
        let mut out = Value {
            dtype,
            shape,
            buffer: None,
            integers: None,
            known: None,
            small: None,
        };
        if args.iter().any(|v| v.buffer.is_none()) {
            return Err(Error::Unsupported("operand has no device storage".into()));
        }
        if args.len() >= self.device.limits().max_storage_buffers_per_shader_stage as usize {
            return Err(Error::Unsupported("GPU storage binding limit".into()));
        }
        let size = out.bytes()?;
        self.check_size(size)?;
        let n = out.elements() as u64 / block;
        let limit = self.device.limits().max_compute_workgroups_per_dimension as u64;
        let groups = tiles.unwrap_or_else(|| n.div_ceil(64));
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
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(p) = self.profile.borrow_mut().as_mut() {
                p.allocated_scratch_bytes += size;
            }
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        if n > 0 {
            // Drivers may assume x==x under fast math, so NaN tests read the bits. WGSL
            // division may be off by a few ulps; one fused residual step corrects it.
            let mut src = String::from(
                "fn from_bits(bits:u32)->f32 { return bitcast<f32>(bits); }
                fn is_nan(x:f32)->bool { return (bitcast<u32>(x)&0x7fffffffu)>0x7f800000u; }
                fn divide(x:f32,y:f32)->f32 {
                    let q=x/y; let c=q+fma(-q,y,x)/y;
                    return select(q,c,(bitcast<u32>(c)&0x7f800000u)!=0x7f800000u);
                }\n",
            );
            // WGSL constant expressions cannot represent infinities and NaNs.
            let body = body.replace("bitcast<f32>(", "from_bits(");
            src.push_str(&prelude.replace("bitcast<f32>(", "from_bits("));
            for (j, arg) in args.iter().enumerate() {
                let word = layout::wgsl_type(arg.dtype);
                src.push_str(&format!(
                    "@group(0) @binding({j}) var<storage,read> a{j}:array<{word}>;\n"
                ));
            }
            let guard = if let Some(tiles) = tiles {
                src.push_str(
                    "var<workgroup> lhs:array<f32,256>;var<workgroup> rhs:array<f32,256>;\n",
                );
                format!("let tile=gid.x+gid.y*{gx}u; if tile>={tiles}u {{return;}}")
            } else {
                format!("if i>={n}u {{return;}}")
            };
            src.push_str(&format!(
                "@group(0) @binding({}) var<storage,read_write> dst:array<{}>;
                @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {{
                let i=id.x+id.y*{}u; {guard} {body} }}",
                args.len(),
                layout::wgsl_type(dtype),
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
            // With two planes, bind plane `p` of every 64-bit buffer and run the body again.
            let binding = |buffer, dtype, elements, p: u64| {
                if planes == 1 || !layout::is_wide(dtype) {
                    return wgpu::Buffer::as_entire_binding(buffer);
                }
                let bytes = 4 * layout::plane(elements) as u64;
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: p * bytes,
                    size: std::num::NonZeroU64::new(bytes),
                })
            };
            let groups = (0..planes)
                .map(|p| {
                    let entries = args
                        .iter()
                        .map(|x| {
                            let raw = &x.buffer.as_ref().unwrap().raw;
                            binding(raw, x.dtype, x.elements(), p)
                        })
                        .chain(std::iter::once(binding(&buf, dtype, out.elements(), p)))
                        .enumerate()
                        .map(|(j, resource)| wgpu::BindGroupEntry {
                            binding: j as u32,
                            resource,
                        })
                        .collect::<Vec<_>>();
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    })
                })
                .collect::<Vec<_>>();
            let mut batch = self.encoder.borrow_mut();
            let encoder = batch
                .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                for bind in &groups {
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(gx as u32, gy as u32, 1);
                }
            }
            self.dispatched.set(self.dispatched.get() + planes);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(p) = self.profile.borrow_mut().as_mut() {
                p.dispatch_output_bytes += size;
            }
        }
        out.buffer = Some(Rc::new(Storage {
            raw: buf,
            pool: Some(self.scratch.clone()),
        }));
        Ok(out)
    }

    async fn download(&self, v: &Value) -> Result<Tensor> {
        Ok(self.download_many(&[v]).await?.pop().unwrap())
    }

    async fn download_many(&self, values: &[&Value]) -> Result<Vec<Tensor>> {
        let mut tensors = Vec::with_capacity(values.len());
        let mut remaining = values;
        while !remaining.is_empty() {
            let mut size = 0u64;
            let mut ranges = Vec::new();
            for v in remaining {
                let bytes = if v.integers.is_none() && v.buffer.is_some() {
                    v.bytes()?
                } else {
                    0
                };
                if size + bytes > self.device.limits().max_buffer_size {
                    break;
                }
                ranges.push(size as usize..(size + bytes) as usize);
                size += bytes;
            }
            if ranges.is_empty() {
                return Err(Error::Unsupported(
                    "readback exceeds device buffer limit".into(),
                ));
            }
            let (group, rest) = remaining.split_at(ranges.len());
            remaining = rest;
            #[cfg(not(target_arch = "wasm32"))]
            let start = std::time::Instant::now();
            let staging = if size > 0 {
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = self.device.create_command_encoder(&Default::default());
                for (v, range) in group.iter().zip(&ranges) {
                    if !range.is_empty() {
                        encoder.copy_buffer_to_buffer(
                            &v.buffer.as_ref().unwrap().raw,
                            0,
                            &buffer,
                            range.start as u64,
                            range.len() as u64,
                        );
                    }
                }
                self.queue.submit([encoder.finish()]);
                let (tx, rx) = futures_channel::oneshot::channel();
                buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                #[cfg(not(target_arch = "wasm32"))]
                self.device
                    .poll(wgpu::PollType::Wait)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
                rx.await
                    .map_err(|e| Error::Invalid(e.to_string()))?
                    .map_err(|e| Error::Invalid(e.to_string()))?;
                Some(buffer)
            } else {
                None
            };
            let mapped = staging.as_ref().map(|b| b.slice(..).get_mapped_range());
            for (v, range) in group.iter().zip(ranges) {
                let data = if v.buffer.is_none()
                    && let Some(t) = &v.known
                {
                    t.data.clone()
                } else if let Some(ints) = &v.integers {
                    Data::I64(ints.clone()).cast(i64::from(v.dtype))?
                } else if range.is_empty() {
                    layout::decode(v.dtype, &[], 0)
                } else {
                    layout::decode(
                        v.dtype,
                        bytemuck::cast_slice(&mapped.as_ref().unwrap()[range]),
                        v.elements(),
                    )
                };
                tensors.push(Tensor {
                    shape: v.shape.clone(),
                    data,
                });
            }
            drop(mapped);
            if let Some(b) = staging {
                b.unmap();
            }
            #[cfg(not(target_arch = "wasm32"))]
            if size > 0
                && let Some(p) = self.profile.borrow_mut().as_mut()
            {
                p.readback_ms += start.elapsed().as_secs_f64() * 1000.;
                p.staging_bytes += size;
                p.staging_maps += 1;
            }
        }
        Ok(tensors)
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
            if weights.is_some_and(|w| w.contains_key(&inst.outputs[0])) {
                continue;
            }
            if let Op::Extended(op) = &inst.op {
                let args = inst
                    .inputs
                    .iter()
                    .map(|name| {
                        if name.is_empty() {
                            return Ok(None);
                        }
                        values
                            .get(name)
                            .map(Some)
                            .ok_or_else(|| Error::Invalid(format!("undefined value {name}")))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let outputs = extended::run(self, op, &args, inst.outputs.len())?;
                for (name, out) in inst.outputs.iter().zip(outputs) {
                    if !name.is_empty() {
                        program.observe_shape(name, &out.shape, &mut trace)?;
                        values.insert(name, out);
                    }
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
            #[cfg(not(target_arch = "wasm32"))]
            let start = self
                .profile
                .borrow()
                .as_ref()
                .map(|_| std::time::Instant::now());
            if passes.fuse
                && program.gradient_shapes.is_empty()
                && let Some((out, nodes)) =
                    fusion::chain(self, inst, instructions.clone(), &values, &uses)?
            {
                for _ in 1..nodes.len() {
                    instructions.next();
                }
                sample(&values, Some(&out));
                #[cfg(not(target_arch = "wasm32"))]
                self.profile_op(&inst.op, start)?;
                for n in &nodes {
                    program.observe_shape(&n.outputs[0], &out.shape, &mut trace)?;
                    if passes.lifetimes {
                        for name in &n.inputs {
                            let count = uses.get_mut(name).unwrap();
                            *count -= 1;
                            if *count == 0 {
                                values.remove(name);
                            }
                        }
                    }
                }
                values.insert(&nodes.last().unwrap().outputs[0], out);
                continue;
            }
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
                    let out = self.dispatch_copy(
                        &[x],
                        shape,
                        &format!("dst[i]=a0[i/{chunk}u*{stride}u+{start}u+i%{chunk}u];"),
                        x.dtype,
                    )?;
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
            } else if let Op::LayerNorm { axis, epsilon, rms } = &inst.op {
                let args = inst
                    .inputs
                    .iter()
                    .map(|name| &values[name])
                    .collect::<Vec<_>>();
                Some(crate::wgsl::layer_norm(
                    self,
                    &args,
                    *axis,
                    *epsilon,
                    *rms,
                    inst.outputs.len(),
                )?)
            } else {
                None
            };
            if let Some(outputs) = multi {
                #[cfg(not(target_arch = "wasm32"))]
                self.profile_op(&inst.op, start)?;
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
            #[cfg(not(target_arch = "wasm32"))]
            self.profile_op(&inst.op, start)?;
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

    #[cfg(not(target_arch = "wasm32"))]
    fn profile_op(&self, op: &Op, start: Option<std::time::Instant>) -> Result<()> {
        if let Some(start) = start {
            if let Some(encoder) = self.encoder.take() {
                self.queue.submit([encoder.finish()]);
                self.device
                    .poll(wgpu::PollType::Wait)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let desc = match op {
                Op::Constant(_) => "Constant".into(),
                _ => format!("{op:?}"),
            };
            let name = desc.split(['{', '(']).next().unwrap().trim().to_owned();
            let mut profile = self.profile.borrow_mut();
            let row = profile.as_mut().unwrap().operators.entry(name).or_default();
            row.0 += 1;
            row.1 += ms;
        }
        Ok(())
    }
}

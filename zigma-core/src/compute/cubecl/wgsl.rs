//! Restricted Zigma IR -> WGSL compiler. Naga is the final type/control-flow
//! validator. The legacy handwritten PTX/SPIR-V emitters are not executable.
use super::ir::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("kernel {kernel}: {message}")]
    Invalid { kernel: String, message: String },
    #[error("custom WGPU execution: {0}")]
    Execution(String),
}
pub type Result<T> = std::result::Result<T, CompileError>;
#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    source: String,
    hash: String,
    workgroup_size: [u32; 3],
    inputs: usize,
    outputs: usize,
    input_alignments: Vec<usize>,
    output_alignments: Vec<usize>,
    shared_bytes: usize,
}

struct Emitter<'a> {
    ir: &'a KernelIR,
    source: String,
    locals: BTreeMap<usize, (ElemType, VectorWidth)>,
    defined: HashSet<usize>,
    bindings: BTreeMap<usize, &'a KernelArg>,
    in_branch: usize,
    has_divergent_return: bool,
}
impl Emitter<'_> {
    fn error(&self, message: impl Into<String>) -> CompileError {
        CompileError::Invalid {
            kernel: self.ir.name.clone(),
            message: message.into(),
        }
    }
    fn scalar_ty(&self, t: ElemType) -> Result<&'static str> {
        match t {
            ElemType::F32 => Ok("f32"),
            ElemType::U32 => Ok("u32"),
            ElemType::Bool => Ok("bool"),
            _ => Err(self.error(format!("unsupported scalar type {t}"))),
        }
    }
    fn wgsl_ty(&self, t: ElemType, w: VectorWidth) -> Result<String> {
        match w {
            VectorWidth::Scalar => Ok(self.scalar_ty(t)?.to_string()),
            VectorWidth::Vec4 => match t {
                ElemType::F32 => Ok("vec4<f32>".to_string()),
                ElemType::U32 => Ok("vec4<u32>".to_string()),
                _ => Err(self.error(format!("unsupported vec4 element type {t}"))),
            },
            _ => Err(self.error(format!("unsupported vector width {w}"))),
        }
    }
    fn dest(&mut self, v: &Variable) -> Result<String> {
        if !matches!(v.vector_width, VectorWidth::Scalar | VectorWidth::Vec4)
            || !matches!(v.kind, VariableKind::LocalRegister { .. })
        {
            return Err(self.error("destination must be a scalar or vec4 local"));
        }
        self.wgsl_ty(v.elem_type, v.vector_width)?;
        if let Some(old) = self.locals.insert(v.id.0, (v.elem_type, v.vector_width)) {
            if old != (v.elem_type, v.vector_width) {
                return Err(self.error("variable changes type or vector width"));
            }
        }
        self.defined.insert(v.id.0);
        Ok(format!("v{}", v.id.0))
    }
    fn value(&self, v: &Variable) -> Result<String> {
        if !matches!(v.vector_width, VectorWidth::Scalar | VectorWidth::Vec4) {
            return Err(self.error("unsupported vector width"));
        }
        let ty_str = self.wgsl_ty(v.elem_type, v.vector_width)?;
        match &v.kind {
            VariableKind::Constant(LiteralValue::F32(x))
                if x.is_finite() && v.elem_type == ElemType::F32 =>
            {
                if v.vector_width == VectorWidth::Vec4 {
                    Ok(format!("{ty_str}({x:?}f)"))
                } else {
                    Ok(format!("{x:?}f"))
                }
            }
            VariableKind::Constant(LiteralValue::U32(x)) if v.elem_type == ElemType::U32 => {
                if v.vector_width == VectorWidth::Vec4 {
                    Ok(format!("{ty_str}({x}u)"))
                } else {
                    Ok(format!("{x}u"))
                }
            }
            VariableKind::Constant(LiteralValue::Bool(x))
                if v.elem_type == ElemType::Bool && v.vector_width == VectorWidth::Scalar =>
            {
                Ok(x.to_string())
            }
            VariableKind::LocalRegister { .. }
                if self.defined.contains(&v.id.0)
                    && self.locals.get(&v.id.0) == Some(&(v.elem_type, v.vector_width)) =>
            {
                Ok(format!("v{}", v.id.0))
            }
            VariableKind::Builtin(b)
                if v.elem_type == ElemType::U32 && v.vector_width == VectorWidth::Scalar =>
            {
                match b {
                    BuiltinVariable::GlobalInvocationId(a) => Ok(format!("gid.{a}")),
                    BuiltinVariable::LocalInvocationId(a) => Ok(format!("lid.{a}")),
                    BuiltinVariable::WorkgroupId(a) => Ok(format!("wid.{a}")),
                    BuiltinVariable::NumWorkgroups(a) => Ok(format!("nwg.{a}")),
                    _ => Err(self.error("subgroup operations are not supported")),
                }
            }
            _ => Err(self.error(format!("undefined or invalid value {}", v.id.0))),
        }
    }
    fn buffer(&self, id: VariableId, write: bool) -> Result<&KernelArg> {
        let b = self
            .bindings
            .get(&id.0)
            .ok_or_else(|| self.error("unknown buffer"))?;
        if write && !b.is_output {
            return Err(self.error("write to read-only input"));
        }
        Ok(b)
    }
    fn shared(&self, id: VariableId) -> Result<ElemType> {
        self.ir
            .shared_allocations
            .iter()
            .find(|(i, _, _)| *i == id)
            .map(|(_, _, t)| *t)
            .ok_or_else(|| self.error("unknown shared allocation"))
    }
    fn scope(&mut self, scope: &Scope, depth: usize) -> Result<()> {
        if depth > 64 {
            return Err(self.error("scope nesting exceeds 64"));
        }
        for (index, inst) in scope.instructions.iter().enumerate() {
            self.instruction(inst, depth)
                .map_err(|e| self.error(format!("operation {index} at depth {depth}: {e}")))?;
        }
        Ok(())
    }
    fn instruction(&mut self, inst: &Instruction, depth: usize) -> Result<()> {
        match inst {
            Instruction::Assign { dest, src } => {
                if dest.elem_type != src.elem_type || dest.vector_width != src.vector_width {
                    return Err(self.error("mismatched assign types"));
                }
                let x = self.value(src)?;
                let d = self.dest(dest)?;
                writeln!(self.source, "{d} = {x};").unwrap();
            }
            Instruction::LoadGlobal {
                dest,
                tensor_id,
                offset,
            } => {
                let b = self.buffer(*tensor_id, false)?;
                if dest.elem_type != b.elem_type
                    || dest.vector_width != b.vector_width
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid load types"));
                }
                let x = self.value(offset)?;
                let d = self.dest(dest)?;
                writeln!(self.source, "{d} = b{}[{x}];", tensor_id.0).unwrap();
            }
            Instruction::StoreGlobal {
                tensor_id,
                offset,
                value,
            } => {
                let b = self.buffer(*tensor_id, true)?;
                if value.elem_type != b.elem_type
                    || value.vector_width != b.vector_width
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid store types"));
                }
                let x = self.value(offset)?;
                let v = self.value(value)?;
                writeln!(self.source, "b{}[{x}] = {v};", tensor_id.0).unwrap();
            }
            Instruction::LoadShared {
                dest,
                shared_id,
                offset,
            } => {
                if dest.elem_type != self.shared(*shared_id)?
                    || dest.vector_width != VectorWidth::Scalar
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid shared load"));
                }
                let x = self.value(offset)?;
                let d = self.dest(dest)?;
                writeln!(self.source, "{d} = s{}[{x}];", shared_id.0).unwrap();
            }
            Instruction::StoreShared {
                shared_id,
                offset,
                value,
            } => {
                if value.elem_type != self.shared(*shared_id)?
                    || value.vector_width != VectorWidth::Scalar
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid shared store"));
                }
                let x = self.value(offset)?;
                let v = self.value(value)?;
                writeln!(self.source, "s{}[{x}] = {v};", shared_id.0).unwrap();
            }
            Instruction::BinaryOp { op, dest, lhs, rhs } => {
                if lhs.elem_type != rhs.elem_type || lhs.vector_width != rhs.vector_width {
                    return Err(self.error("mixed operand types"));
                }
                let is_cmp = matches!(
                    op,
                    BinaryOperator::Equal
                        | BinaryOperator::NotEqual
                        | BinaryOperator::LessThan
                        | BinaryOperator::LessEqual
                        | BinaryOperator::GreaterThan
                        | BinaryOperator::GreaterEqual
                );
                if is_cmp {
                    if lhs.vector_width != VectorWidth::Scalar
                        || dest.elem_type != ElemType::Bool
                        || dest.vector_width != VectorWidth::Scalar
                    {
                        return Err(self.error("invalid comparison operand or destination type"));
                    }
                } else if dest.elem_type != lhs.elem_type || dest.vector_width != lhs.vector_width {
                    return Err(self.error("binary op destination type mismatch"));
                }
                let a = self.value(lhs)?;
                let b = self.value(rhs)?;
                let d = self.dest(dest)?;
                writeln!(self.source, "{d} = ({a} {op} {b});").unwrap();
            }
            Instruction::UnaryOp { op, dest, src } => {
                if dest.elem_type != src.elem_type || dest.vector_width != src.vector_width {
                    return Err(self.error("unary op type mismatch"));
                }
                let x = self.value(src)?;
                let d = self.dest(dest)?;
                let expression = match op {
                    UnaryOperator::Neg => format!("(-{x})"),
                    UnaryOperator::Rsqrt => format!("inverseSqrt({x})"),
                    _ => format!("{op}({x})"),
                };
                writeln!(self.source, "{d} = {expression};").unwrap();
            }
            Instruction::Fma { dest, a, b, c } => {
                if a.elem_type != b.elem_type
                    || b.elem_type != c.elem_type
                    || dest.elem_type != a.elem_type
                    || a.vector_width != b.vector_width
                    || b.vector_width != c.vector_width
                    || dest.vector_width != a.vector_width
                {
                    return Err(self.error("fma operand type or vector width mismatch"));
                }
                let a = self.value(a)?;
                let b = self.value(b)?;
                let c = self.value(c)?;
                let d = self.dest(dest)?;
                writeln!(self.source, "{d} = fma({a},{b},{c});").unwrap();
            }
            Instruction::Branch {
                condition,
                then_scope,
                else_scope,
            } => {
                let c = self.value(condition)?;
                let before = self.defined.clone();
                writeln!(self.source, "if ({c}) {{").unwrap();
                self.in_branch += 1;
                self.scope(then_scope, depth + 1)?;
                self.defined = before.clone();
                if let Some(s) = else_scope {
                    self.source.push_str("} else {\n");
                    self.scope(s, depth + 1)?;
                }
                self.in_branch -= 1;
                self.source.push_str("}\n");
                self.defined = before;
            }
            Instruction::Loop {
                iter_var,
                start,
                end,
                step,
                body,
            } => {
                if *step != 1 || iter_var.elem_type != ElemType::U32 {
                    return Err(self.error("only unit-stride U32 loops are supported"));
                }
                let a = self.value(start)?;
                let b = self.value(end)?;
                let before = self.defined.clone();
                let i = self.dest(iter_var)?;
                writeln!(self.source, "for ({i} = {a}; {i} < {b}; {i} += {step}u) {{").unwrap();
                self.scope(body, depth + 1)?;
                self.source.push_str("}\n");
                self.defined = before;
            }
            Instruction::Barrier(BarrierKind::WorkgroupSync)
                if self.in_branch == 0 && !self.has_divergent_return =>
            {
                self.source.push_str("workgroupBarrier();\n")
            }
            Instruction::Return if depth == 0 => self.source.push_str("return;\n"),
            Instruction::Return if self.in_branch > 0 => {
                self.has_divergent_return = true;
                self.source.push_str("return;\n")
            }
            _ => return Err(self.error("unsupported operation")),
        }
        Ok(())
    }
}

pub fn compile(ir: &KernelIR) -> Result<CompiledWgsl> {
    let mut e = Emitter {
        ir,
        source: String::new(),
        locals: BTreeMap::new(),
        defined: HashSet::new(),
        bindings: BTreeMap::new(),
        in_branch: 0,
        has_divergent_return: false,
    };
    if ir.local_workgroup_size.contains(&0) {
        return Err(e.error("zero workgroup dimension"));
    }
    let mut header = String::new();
    let mut seen = HashSet::new();
    let mut input_alignments = Vec::with_capacity(ir.inputs.len());
    let mut output_alignments = Vec::with_capacity(ir.outputs.len());
    for (i, b) in ir.inputs.iter().chain(&ir.outputs).enumerate() {
        if b.binding != i as u32
            || !seen.insert(b.id.0)
            || !matches!(b.vector_width, VectorWidth::Scalar | VectorWidth::Vec4)
            || b.elem_type == ElemType::Bool
            || b.is_output != (i >= ir.inputs.len())
        {
            return Err(e.error("invalid binding layout"));
        }
        let align = if b.vector_width == VectorWidth::Vec4 {
            16
        } else {
            4
        };
        if b.is_output {
            output_alignments.push(align);
        } else {
            input_alignments.push(align);
        }
        let ty = e.wgsl_ty(b.elem_type, b.vector_width)?;
        writeln!(
            header,
            "@group(0) @binding({i}) var<storage, {}> b{}: array<{ty}>;",
            if b.is_output { "read_write" } else { "read" },
            b.id.0
        )
        .unwrap();
        e.bindings.insert(b.id.0, b);
    }
    let mut shared_bytes = 0;
    for (id, n, t) in &ir.shared_allocations {
        if *n == 0 || !seen.insert(id.0) {
            return Err(e.error("invalid shared allocation"));
        }
        let ty = e.scalar_ty(*t)?;
        shared_bytes = usize::checked_add(
            shared_bytes,
            n.checked_mul(t.size_bytes())
                .ok_or_else(|| e.error("shared size overflow"))?,
        )
        .ok_or_else(|| e.error("shared size overflow"))?;
        writeln!(header, "var<workgroup> s{}: array<{ty},{n}>;", id.0).unwrap();
    }
    e.scope(&ir.body, 0)?;
    let [x, y, z] = ir.local_workgroup_size;
    writeln!(header,"@compute @workgroup_size({x},{y},{z}) fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(local_invocation_id) lid:vec3<u32>, @builtin(workgroup_id) wid:vec3<u32>, @builtin(num_workgroups) nwg:vec3<u32>) {{").unwrap();
    for (id, &(t, w)) in &e.locals {
        if seen.contains(id) {
            return Err(e.error("local aliases a buffer"));
        }
        writeln!(header, "var v{id}: {};", e.wgsl_ty(t, w)?).unwrap();
    }
    header.push_str(&e.source);
    header.push_str("}\n");
    let module = naga::front::wgsl::parse_str(&header)
        .map_err(|err| e.error(err.emit_to_string(&header)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|err| e.error(err.to_string()))?;
    let hash = format!("{:x}", Sha256::digest(format!("zigma-wgsl-v1:{header}")));
    Ok(CompiledWgsl {
        source: header,
        hash,
        workgroup_size: ir.local_workgroup_size,
        inputs: ir.inputs.len(),
        outputs: ir.outputs.len(),
        input_alignments,
        output_alignments,
        shared_bytes,
    })
}

/// Returned only after synchronization and successful output readback.
#[derive(Debug)]
pub struct Execution {
    pub outputs: Vec<Vec<u8>>,
    pub kernel_hash: String,
    pub elapsed: std::time::Duration,
}
impl CompiledWgsl {
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn hash(&self) -> &str {
        &self.hash
    }
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
    pub fn input_count(&self) -> usize {
        self.inputs
    }
    pub fn output_count(&self) -> usize {
        self.outputs
    }
    pub fn shared_bytes(&self) -> usize {
        self.shared_bytes
    }

    /// Validates that workgroup geometry, shared memory, and storage binding counts
    /// fit within the target `wgpu::Device` limits before shader/pipeline creation.
    pub fn validate_limits(&self, limits: &wgpu::Limits) -> Result<()> {
        if self.workgroup_size.contains(&0) {
            return Err(CompileError::Execution(
                "workgroup size contains zero".into(),
            ));
        }
        if self.workgroup_size[0] > limits.max_compute_workgroup_size_x
            || self.workgroup_size[1] > limits.max_compute_workgroup_size_y
            || self.workgroup_size[2] > limits.max_compute_workgroup_size_z
        {
            return Err(CompileError::Execution(format!(
                "workgroup size {:?} exceeds adapter per-axis limits ({}, {}, {})",
                self.workgroup_size,
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z
            )));
        }
        let invocations = u64::from(self.workgroup_size[0])
            * u64::from(self.workgroup_size[1])
            * u64::from(self.workgroup_size[2]);
        if invocations > u64::from(limits.max_compute_invocations_per_workgroup) {
            return Err(CompileError::Execution(format!(
                "workgroup size {:?} ({invocations} invocations) exceeds adapter max_compute_invocations_per_workgroup ({})",
                self.workgroup_size,
                limits.max_compute_invocations_per_workgroup
            )));
        }
        if self.shared_bytes > limits.max_compute_workgroup_storage_size as usize {
            return Err(CompileError::Execution(format!(
                "kernel shared memory {} bytes exceeds adapter max_compute_workgroup_storage_size ({})",
                self.shared_bytes,
                limits.max_compute_workgroup_storage_size
            )));
        }
        if self.inputs + self.outputs > limits.max_storage_buffers_per_shader_stage as usize {
            return Err(CompileError::Execution(format!(
                "kernel storage bindings {} exceed adapter max_storage_buffers_per_shader_stage ({})",
                self.inputs + self.outputs,
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        Ok(())
    }
    pub async fn execute(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[Vec<u8>],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let slices: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        self.execute_slices(engine, &slices, output_elements, grid)
            .await
    }

    pub async fn execute_slices(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[&[u8]],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        self.execute_slices_cached(engine, inputs, &[], output_elements, grid)
            .await
    }

    pub async fn execute_slices_cached(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[&[u8]],
        cacheable_inputs: &[bool],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let fail = |s: &str| CompileError::Execution(s.into());
        let cache_key = format!(
            "{}:{}:{}",
            self.hash, engine.adapter_info.name, engine.adapter_info.backend
        );
        let cached = engine
            .custom_pipelines
            .lock()
            .map_err(|_| fail("pipeline cache poisoned"))?
            .get(&cache_key)
            .cloned();
        let pipeline = if let Some(p) = cached {
            p
        } else {
            self.validate_limits(&engine.device.limits())?;
            let errors = engine
                .device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = engine
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Zigma generated WGSL"),
                    source: wgpu::ShaderSource::Wgsl(self.source.clone().into()),
                });
            let pipeline = std::sync::Arc::new(engine.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("Zigma custom kernel"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            if let Some(err) = errors.pop().await {
                return Err(CompileError::Execution(err.to_string()));
            }
            engine
                .custom_pipelines
                .lock()
                .map_err(|_| fail("pipeline cache poisoned"))?
                .insert(cache_key, pipeline.clone());
            pipeline
        };
        self.execute_slices_with_pipeline(
            engine,
            &pipeline,
            inputs,
            cacheable_inputs,
            output_elements,
            grid,
        )
        .await
    }

    pub async fn execute_slices_with_pipeline(
        &self,
        engine: &crate::compute::WgpuEngine,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&[u8]],
        cacheable_inputs: &[bool],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let fail = |s: &str| CompileError::Execution(s.into());
        let limits = engine.device.limits();
        self.validate_limits(&limits)?;
        if inputs.len() != self.inputs
            || output_elements.len() != self.outputs
            || grid.contains(&0)
            || grid
                .iter()
                .any(|&n| n > limits.max_compute_workgroups_per_dimension)
        {
            return Err(fail("invalid binding count or workgroup grid dimensions"));
        }
        let output_sizes: Vec<_> = output_elements
            .iter()
            .map(|&n| n.checked_mul(4).ok_or_else(|| fail("buffer size overflow")))
            .collect::<Result<_>>()?;
        if inputs
            .iter()
            .zip(&self.input_alignments)
            .map(|(s, &align)| (s.len(), align))
            .chain(
                output_sizes
                    .iter()
                    .copied()
                    .zip(self.output_alignments.iter().copied()),
            )
            .any(|(n, align)| {
                n == 0 || n % align != 0 || n as u64 > limits.max_storage_buffer_binding_size
            })
        {
            return Err(fail("invalid buffer size or vector alignment"));
        }
        let started = std::time::Instant::now();
        let mut buffers: Vec<std::sync::Arc<wgpu::Buffer>> = inputs
            .iter()
            .enumerate()
            .map(|(idx, data)| {
                let cacheable = cacheable_inputs.get(idx).copied().unwrap_or(false);
                engine.get_or_upload_storage_bytes(data, cacheable)
            })
            .collect();
        for &n in &output_sizes {
            buffers.push(std::sync::Arc::new(engine.device.create_buffer(
                &wgpu::BufferDescriptor {
                    label: Some("custom output"),
                    size: n as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )));
        }
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = engine.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = engine.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("custom dispatch"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
        }
        let stages: Vec<_> = output_sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let staging = engine.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("custom readback"),
                    size: n as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&buffers[self.inputs + i], 0, &staging, 0, n as u64);
                staging
            })
            .collect();
        engine.queue.submit(Some(encoder.finish()));
        let mut outputs = Vec::new();
        for staging in stages {
            let (tx, rx) = tokio::sync::oneshot::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            engine
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| CompileError::Execution(e.to_string()))?;
            rx.await
                .map_err(|e| CompileError::Execution(e.to_string()))?
                .map_err(|e| CompileError::Execution(e.to_string()))?;
            {
                let data = staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| CompileError::Execution(format!("{e:?}")))?;
                outputs.push(data.to_vec());
            }
            staging.unmap();
        }
        Ok(Execution {
            outputs,
            kernel_hash: self.hash.clone(),
            elapsed: started.elapsed(),
        })
    }
}

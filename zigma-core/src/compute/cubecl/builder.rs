use super::ir::*;
use std::collections::HashMap;

/// Dynamic runtime builder for constructing CubeCL Intermediate Representation.
///
/// Implements Step 2 of CubeCL's architecture: instead of static expansion,
/// this builder executes dynamically at runtime to assemble instructions,
/// register variable scopes, configure workgroup layouts, and ingest comptime values.
#[derive(Debug)]
pub struct KernelBuilder {
    pub name: String,
    next_var_id: usize,
    inputs: Vec<KernelArg>,
    outputs: Vec<KernelArg>,
    shared_mem: Vec<(VariableId, String, usize, ElemType)>,
    local_size: [u32; 3],
    scopes: Vec<Scope>,
    comptime_metadata: HashMap<String, String>,
}

impl KernelBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            next_var_id: 0,
            inputs: Vec::new(),
            outputs: Vec::new(),
            shared_mem: Vec::new(),
            local_size: [16, 16, 1],
            scopes: vec![Scope::new()],
            comptime_metadata: HashMap::new(),
        }
    }

    pub fn set_kernel_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    pub fn set_local_size(&mut self, x: u32, y: u32, z: u32) {
        self.local_size = [x, y, z];
    }

    pub fn register_comptime(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.comptime_metadata.insert(key.into(), value.into());
    }

    fn alloc_var_id(&mut self) -> VariableId {
        let id = VariableId(self.next_var_id);
        self.next_var_id += 1;
        id
    }

    fn current_scope(&mut self) -> &mut Scope {
        self.scopes
            .last_mut()
            .expect("Scope stack must never be empty")
    }

    pub fn push_instruction(&mut self, inst: Instruction) {
        self.current_scope().push(inst);
    }

    /// Register a global tensor input argument.
    pub fn input_tensor(
        &mut self,
        name: &str,
        elem_type: ElemType,
        vector_width: VectorWidth,
    ) -> Variable {
        let id = self.alloc_var_id();
        let binding = self.inputs.len() as u32;
        let arg = KernelArg {
            id,
            name: name.to_string(),
            elem_type,
            vector_width,
            is_output: false,
            binding,
        };
        self.inputs.push(arg);
        Variable {
            id,
            elem_type,
            vector_width,
            kind: VariableKind::GlobalInput {
                binding,
                name: name.to_string(),
            },
        }
    }

    /// Register a global tensor output argument.
    pub fn output_tensor(
        &mut self,
        name: &str,
        elem_type: ElemType,
        vector_width: VectorWidth,
    ) -> Variable {
        let id = self.alloc_var_id();
        let binding = (self.inputs.len() + self.outputs.len()) as u32;
        let arg = KernelArg {
            id,
            name: name.to_string(),
            elem_type,
            vector_width,
            is_output: true,
            binding,
        };
        self.outputs.push(arg);
        Variable {
            id,
            elem_type,
            vector_width,
            kind: VariableKind::GlobalOutput {
                binding,
                name: name.to_string(),
            },
        }
    }

    /// Allocate on-chip shared memory buffer (CUDA shared memory / Vulkan Workgroup storage).
    pub fn shared_memory(
        &mut self,
        name: &str,
        elem_type: ElemType,
        size_elements: usize,
    ) -> Variable {
        let id = self.alloc_var_id();
        self.shared_mem
            .push((id, name.to_string(), size_elements, elem_type));
        Variable {
            id,
            elem_type,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::SharedMemory {
                name: name.to_string(),
                size_elements,
            },
        }
    }

    /// Fetch a hardware execution builtin coordinate.
    pub fn builtin(&mut self, builtin: BuiltinVariable) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type: ElemType::U32,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::Builtin(builtin),
        }
    }

    /// Create an integer constant literal.
    pub fn constant_u32(&mut self, val: u32) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type: ElemType::U32,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::Constant(LiteralValue::U32(val)),
        }
    }

    pub fn constant_i32(&mut self, val: i32) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type: ElemType::I32,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::Constant(LiteralValue::I32(val)),
        }
    }

    pub fn constant_f32(&mut self, val: f32) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type: ElemType::F32,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::Constant(LiteralValue::F32(val)),
        }
    }

    pub fn constant_bool(&mut self, val: bool) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type: ElemType::Bool,
            vector_width: VectorWidth::Scalar,
            kind: VariableKind::Constant(LiteralValue::Bool(val)),
        }
    }

    /// Allocate a local register variable.
    pub fn local_variable(&mut self, elem_type: ElemType, vector_width: VectorWidth) -> Variable {
        let id = self.alloc_var_id();
        Variable {
            id,
            elem_type,
            vector_width,
            kind: VariableKind::LocalRegister { id: id.0 },
        }
    }

    /// Assign src to dest.
    pub fn assign(&mut self, dest: &Variable, src: &Variable) {
        self.push_instruction(Instruction::Assign {
            dest: dest.clone(),
            src: src.clone(),
        });
    }

    /// Load from global memory.
    pub fn load_global(&mut self, tensor: &Variable, offset: &Variable) -> Variable {
        let dest = self.local_variable(tensor.elem_type, tensor.vector_width);
        self.push_instruction(Instruction::LoadGlobal {
            dest: dest.clone(),
            tensor_id: tensor.id,
            offset: offset.clone(),
        });
        dest
    }

    /// Store to global memory.
    pub fn store_global(&mut self, tensor: &Variable, offset: &Variable, value: &Variable) {
        self.push_instruction(Instruction::StoreGlobal {
            tensor_id: tensor.id,
            offset: offset.clone(),
            value: value.clone(),
        });
    }

    /// Load from shared memory.
    pub fn load_shared(&mut self, shared: &Variable, offset: &Variable) -> Variable {
        let dest = self.local_variable(shared.elem_type, shared.vector_width);
        self.push_instruction(Instruction::LoadShared {
            dest: dest.clone(),
            shared_id: shared.id,
            offset: offset.clone(),
        });
        dest
    }

    /// Store to shared memory.
    pub fn store_shared(&mut self, shared: &Variable, offset: &Variable, value: &Variable) {
        self.push_instruction(Instruction::StoreShared {
            shared_id: shared.id,
            offset: offset.clone(),
            value: value.clone(),
        });
    }

    /// Generic binary operation.
    pub fn binary_op(&mut self, op: BinaryOperator, lhs: &Variable, rhs: &Variable) -> Variable {
        let elem_type = if matches!(
            op,
            BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::LessThan
                | BinaryOperator::LessEqual
                | BinaryOperator::GreaterThan
                | BinaryOperator::GreaterEqual
        ) {
            ElemType::Bool
        } else {
            lhs.elem_type
        };
        let dest = self.local_variable(elem_type, lhs.vector_width);
        self.push_instruction(Instruction::BinaryOp {
            op,
            dest: dest.clone(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
        });
        dest
    }

    pub fn add(&mut self, lhs: &Variable, rhs: &Variable) -> Variable {
        self.binary_op(BinaryOperator::Add, lhs, rhs)
    }

    pub fn sub(&mut self, lhs: &Variable, rhs: &Variable) -> Variable {
        self.binary_op(BinaryOperator::Sub, lhs, rhs)
    }

    pub fn mul(&mut self, lhs: &Variable, rhs: &Variable) -> Variable {
        self.binary_op(BinaryOperator::Mul, lhs, rhs)
    }

    pub fn div(&mut self, lhs: &Variable, rhs: &Variable) -> Variable {
        self.binary_op(BinaryOperator::Div, lhs, rhs)
    }

    /// Fused Multiply-Add: dest = a * b + c
    pub fn fma(&mut self, a: &Variable, b: &Variable, c: &Variable) -> Variable {
        let dest = self.local_variable(a.elem_type, a.vector_width);
        self.push_instruction(Instruction::Fma {
            dest: dest.clone(),
            a: a.clone(),
            b: b.clone(),
            c: c.clone(),
        });
        dest
    }

    /// Unary math operation.
    pub fn unary_op(&mut self, op: UnaryOperator, src: &Variable) -> Variable {
        let dest = self.local_variable(src.elem_type, src.vector_width);
        self.push_instruction(Instruction::UnaryOp {
            op,
            dest: dest.clone(),
            src: src.clone(),
        });
        dest
    }

    /// Workgroup/Shared memory barrier.
    pub fn barrier(&mut self, kind: BarrierKind) {
        self.push_instruction(Instruction::Barrier(kind));
    }

    pub fn sync_workgroup(&mut self) {
        self.barrier(BarrierKind::WorkgroupSync);
    }

    /// Enter a new nested scope block.
    pub fn enter_scope(&mut self) {
        self.scopes.push(Scope::new());
    }

    /// Exit the current nested scope block and return it.
    pub fn exit_scope(&mut self) -> Scope {
        assert!(self.scopes.len() > 1, "Cannot exit the root kernel scope");
        self.scopes.pop().expect("Failed to pop scope")
    }

    /// Construct a conditional branch block.
    pub fn branch(
        &mut self,
        condition: &Variable,
        then_fn: impl FnOnce(&mut Self),
        else_fn: Option<impl FnOnce(&mut Self)>,
    ) {
        self.enter_scope();
        then_fn(self);
        let then_scope = self.exit_scope();

        let else_scope = else_fn.map(|f| {
            self.enter_scope();
            f(self);
            self.exit_scope()
        });

        self.push_instruction(Instruction::Branch {
            condition: condition.clone(),
            then_scope,
            else_scope,
        });
    }

    /// Construct a loop with explicit range and step.
    pub fn loop_range(
        &mut self,
        iter_var: &Variable,
        start: &Variable,
        end: &Variable,
        step: usize,
        body_fn: impl FnOnce(&mut Self),
    ) {
        self.enter_scope();
        body_fn(self);
        let body = self.exit_scope();

        self.push_instruction(Instruction::Loop {
            iter_var: iter_var.clone(),
            start: start.clone(),
            end: end.clone(),
            step,
            body,
        });
    }

    /// Finalize and build the dynamic KernelIR.
    pub fn build(mut self) -> KernelIR {
        assert_eq!(
            self.scopes.len(),
            1,
            "All scopes must be closed prior to build"
        );
        let root_scope = self.scopes.pop().unwrap_or_default();

        let mut shared_memory_bytes = 0;
        for (_, _, count, elem) in &self.shared_mem {
            shared_memory_bytes += count * elem.size_bytes();
        }

        KernelIR {
            shared_allocations: self
                .shared_mem
                .iter()
                .map(|(id, _, n, t)| (*id, *n, *t))
                .collect(),
            name: self.name,
            inputs: self.inputs,
            outputs: self.outputs,
            shared_memory_bytes,
            local_workgroup_size: self.local_size,
            body: root_scope,
            comptime_metadata: self.comptime_metadata,
        }
    }
}

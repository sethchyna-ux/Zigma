use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Supported element primitive data types for CubeCL tensors and variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElemType {
    F32,
    F16,
    BF16,
    I32,
    U32,
    Bool,
}

impl ElemType {
    pub fn size_bytes(&self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Bool => 1,
        }
    }

    pub fn alignment_bytes(&self) -> usize {
        self.size_bytes()
    }

    pub fn ptx_type_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "b16",
            Self::I32 => "s32",
            Self::U32 => "u32",
            Self::Bool => "pred",
        }
    }

    pub fn spirv_type_str(&self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::BF16 => "bfloat16",
            Self::I32 => "int",
            Self::U32 => "uint",
            Self::Bool => "bool",
        }
    }
}

impl fmt::Display for ElemType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F16 => write!(f, "f16"),
            Self::BF16 => write!(f, "bf16"),
            Self::I32 => write!(f, "i32"),
            Self::U32 => write!(f, "u32"),
            Self::Bool => write!(f, "bool"),
        }
    }
}

/// Vector width / SIMD lane width for automatic vectorization and packed memory access.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum VectorWidth {
    #[default]
    Scalar = 1,
    Vec2 = 2,
    Vec4 = 4,
    Vec8 = 8,
    Vec16 = 16,
}

impl VectorWidth {
    pub fn count(&self) -> usize {
        *self as usize
    }

    pub fn total_bytes(&self, elem: ElemType) -> usize {
        self.count() * elem.size_bytes()
    }

    pub fn ptx_suffix(&self) -> &'static str {
        match self {
            Self::Scalar => "",
            Self::Vec2 => ".v2",
            Self::Vec4 => ".v4",
            Self::Vec8 => ".v8",
            Self::Vec16 => ".v16",
        }
    }
}

impl fmt::Display for VectorWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar => write!(f, "scalar"),
            Self::Vec2 => write!(f, "vec2"),
            Self::Vec4 => write!(f, "vec4"),
            Self::Vec8 => write!(f, "vec8"),
            Self::Vec16 => write!(f, "vec16"),
        }
    }
}

/// Target memory space hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemorySpace {
    Global,
    Shared,
    Local,
    Constant,
}

impl fmt::Display for MemorySpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Global => write!(f, "global"),
            Self::Shared => write!(f, "shared"),
            Self::Local => write!(f, "local"),
            Self::Constant => write!(f, "constant"),
        }
    }
}

/// Unique variable identifier within a kernel scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VariableId(pub usize);

impl fmt::Display for VariableId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "var_{}", self.0)
    }
}

/// Built-in hardware GPU execution coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X => write!(f, "x"),
            Self::Y => write!(f, "y"),
            Self::Z => write!(f, "z"),
        }
    }
}

/// Built-in GPU execution environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinVariable {
    GlobalInvocationId(Axis),
    LocalInvocationId(Axis),
    WorkgroupId(Axis),
    NumWorkgroups(Axis),
    SubgroupInvocationId,
    SubgroupSize,
}

impl fmt::Display for BuiltinVariable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GlobalInvocationId(axis) => write!(f, "global_id.{}", axis),
            Self::LocalInvocationId(axis) => write!(f, "local_id.{}", axis),
            Self::WorkgroupId(axis) => write!(f, "workgroup_id.{}", axis),
            Self::NumWorkgroups(axis) => write!(f, "num_workgroups.{}", axis),
            Self::SubgroupInvocationId => write!(f, "subgroup_lane_id"),
            Self::SubgroupSize => write!(f, "subgroup_size"),
        }
    }
}

/// Literal constant value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiteralValue {
    F32(f32),
    F16(f32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

impl fmt::Display for LiteralValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32(v) => write!(f, "{:?}f32", v),
            Self::F16(v) => write!(f, "{:?}f16", v),
            Self::I32(v) => write!(f, "{}", v),
            Self::U32(v) => write!(f, "{}u", v),
            Self::Bool(v) => write!(f, "{}", v),
        }
    }
}

/// Classification of variable storage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VariableKind {
    GlobalInput { binding: u32, name: String },
    GlobalOutput { binding: u32, name: String },
    SharedMemory { name: String, size_elements: usize },
    LocalRegister { id: usize },
    Constant(LiteralValue),
    Builtin(BuiltinVariable),
}

/// Intermediate Representation variable instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Variable {
    pub id: VariableId,
    pub elem_type: ElemType,
    pub vector_width: VectorWidth,
    pub kind: VariableKind,
}

impl Variable {
    pub fn is_constant(&self) -> bool {
        matches!(self.kind, VariableKind::Constant(_))
    }

    pub fn as_constant(&self) -> Option<&LiteralValue> {
        match &self.kind {
            VariableKind::Constant(c) => Some(c),
            _ => None,
        }
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            VariableKind::GlobalInput { name, .. } => write!(f, "{}", name),
            VariableKind::GlobalOutput { name, .. } => write!(f, "{}", name),
            VariableKind::SharedMemory { name, .. } => write!(f, "smem_{}", name),
            VariableKind::LocalRegister { id } => write!(f, "reg_{}", id),
            VariableKind::Constant(lit) => write!(f, "{}", lit),
            VariableKind::Builtin(b) => write!(f, "builtin_{}", b),
        }
    }
}

/// Binary operator for arithmetic, bitwise, and comparison operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryOperator {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    ShiftLeft,
    ShiftRight,
    Equal,
    NotEqual,
    LessThan,
    LessEqual,
    GreaterThan,
    GreaterEqual,
}

impl fmt::Display for BinaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Add => write!(f, "+"),
            Self::Sub => write!(f, "-"),
            Self::Mul => write!(f, "*"),
            Self::Div => write!(f, "/"),
            Self::Mod => write!(f, "%"),
            Self::BitwiseAnd => write!(f, "&"),
            Self::BitwiseOr => write!(f, "|"),
            Self::BitwiseXor => write!(f, "^"),
            Self::ShiftLeft => write!(f, "<<"),
            Self::ShiftRight => write!(f, ">>"),
            Self::Equal => write!(f, "=="),
            Self::NotEqual => write!(f, "!="),
            Self::LessThan => write!(f, "<"),
            Self::LessEqual => write!(f, "<="),
            Self::GreaterThan => write!(f, ">"),
            Self::GreaterEqual => write!(f, ">="),
        }
    }
}

/// Unary math or logic operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryOperator {
    Neg,
    Abs,
    Sqrt,
    Rsqrt,
    Exp,
    Log,
}

impl fmt::Display for UnaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Neg => write!(f, "-"),
            Self::Abs => write!(f, "abs"),
            Self::Sqrt => write!(f, "sqrt"),
            Self::Rsqrt => write!(f, "rsqrt"),
            Self::Exp => write!(f, "exp"),
            Self::Log => write!(f, "log"),
        }
    }
}

/// Barrier synchronization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarrierKind {
    WorkgroupSync,
    SubgroupSync,
    GlobalMemory,
}

/// Dynamic Intermediate Representation instruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Instruction {
    Assign {
        dest: Variable,
        src: Variable,
    },
    LoadGlobal {
        dest: Variable,
        tensor_id: VariableId,
        offset: Variable,
    },
    StoreGlobal {
        tensor_id: VariableId,
        offset: Variable,
        value: Variable,
    },
    LoadShared {
        dest: Variable,
        shared_id: VariableId,
        offset: Variable,
    },
    StoreShared {
        shared_id: VariableId,
        offset: Variable,
        value: Variable,
    },
    BinaryOp {
        op: BinaryOperator,
        dest: Variable,
        lhs: Variable,
        rhs: Variable,
    },
    UnaryOp {
        op: UnaryOperator,
        dest: Variable,
        src: Variable,
    },
    Fma {
        dest: Variable,
        a: Variable,
        b: Variable,
        c: Variable,
    },
    VectorPack {
        dest: Variable,
        elements: Vec<Variable>,
    },
    VectorExtract {
        dest: Variable,
        vec: Variable,
        index: usize,
    },
    Barrier(BarrierKind),
    Branch {
        condition: Variable,
        then_scope: Scope,
        else_scope: Option<Scope>,
    },
    Loop {
        iter_var: Variable,
        start: Variable,
        end: Variable,
        step: usize,
        body: Scope,
    },
    Return,
}

/// Nested scope block containing ordered IR instructions.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Scope {
    pub instructions: Vec<Instruction>,
}

impl Scope {
    pub fn new() -> Self {
        Self {
            instructions: Vec::new(),
        }
    }

    pub fn push(&mut self, inst: Instruction) {
        self.instructions.push(inst);
    }

    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
    }

    pub fn len(&self) -> usize {
        self.instructions.len()
    }
}

/// Kernel input or output argument declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelArg {
    pub id: VariableId,
    pub name: String,
    pub elem_type: ElemType,
    pub vector_width: VectorWidth,
    pub is_output: bool,
    pub binding: u32,
}

/// Top-level dynamically constructed Kernel Intermediate Representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelIR {
    #[serde(default)]
    pub shared_allocations: Vec<(VariableId, usize, ElemType)>,
    pub name: String,
    pub inputs: Vec<KernelArg>,
    pub outputs: Vec<KernelArg>,
    pub shared_memory_bytes: usize,
    pub local_workgroup_size: [u32; 3],
    pub body: Scope,
    pub comptime_metadata: HashMap<String, String>,
}

impl KernelIR {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            shared_allocations: Vec::new(),
            name: name.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            shared_memory_bytes: 0,
            local_workgroup_size: [16, 16, 1],
            body: Scope::new(),
            comptime_metadata: HashMap::new(),
        }
    }

    pub fn total_args(&self) -> usize {
        self.inputs.len() + self.outputs.len()
    }
}

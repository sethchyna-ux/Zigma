use super::ir::*;
use std::collections::HashSet;

/// Dynamic Automatic Vectorization Engine for CubeCL.
///
/// Analyzes memory alignment, tensor dimensions, and element type sizes to compute
/// optimal vectorization factors (Vec2, Vec4, Vec8, Vec16) for SIMD memory packing
/// (e.g., 128-bit memory transactions: ld.global.v4.f32 in CUDA, OpTypeVector in SPIR-V).
#[derive(Debug, Clone)]
pub struct AutoVectorizer {
    pub max_vector_width: VectorWidth,
}

impl Default for AutoVectorizer {
    fn default() -> Self {
        Self {
            max_vector_width: VectorWidth::Vec4,
        }
    }
}

impl AutoVectorizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_width(mut self, width: VectorWidth) -> Self {
        self.max_vector_width = width;
        self
    }

    /// Dynamically determine the maximum safe vectorization factor based on
    /// pointer memory alignment in bytes, element data type, and total tensor elements.
    pub fn determine_vector_width(
        &self,
        elem: ElemType,
        alignment_bytes: usize,
        total_elements: usize,
    ) -> VectorWidth {
        let max_candidates = [
            VectorWidth::Vec16,
            VectorWidth::Vec8,
            VectorWidth::Vec4,
            VectorWidth::Vec2,
        ];

        for &candidate in &max_candidates {
            if candidate > self.max_vector_width {
                continue;
            }

            let candidate_bytes = candidate.total_bytes(elem);
            let count = candidate.count();

            // Hardware constraint: vector memory access requires base pointer alignment
            // to match or exceed the vector payload size (e.g. 16-byte alignment for float4).
            let is_aligned = alignment_bytes >= candidate_bytes;
            let is_divisible = total_elements.is_multiple_of(count);

            if is_aligned && is_divisible {
                return candidate;
            }
        }

        VectorWidth::Scalar
    }

    /// Apply automatic vectorization transformation pass on a KernelIR.
    pub fn vectorize(&self, mut ir: KernelIR, target_width: VectorWidth) -> KernelIR {
        if target_width == VectorWidth::Scalar {
            return ir;
        }

        // Identify vectorizable tensor IDs
        let mut vectorized_tensor_ids = HashSet::new();

        for input in &mut ir.inputs {
            input.vector_width = target_width;
            vectorized_tensor_ids.insert(input.id);
        }
        for output in &mut ir.outputs {
            output.vector_width = target_width;
            vectorized_tensor_ids.insert(output.id);
        }

        ir.body = self.vectorize_scope(&ir.body, &vectorized_tensor_ids, target_width);
        ir
    }

    fn vectorize_scope(
        &self,
        scope: &Scope,
        vectorized_tensors: &HashSet<VariableId>,
        width: VectorWidth,
    ) -> Scope {
        let mut new_scope = Scope::new();

        for inst in &scope.instructions {
            match inst {
                Instruction::LoadGlobal {
                    dest,
                    tensor_id,
                    offset,
                } => {
                    if vectorized_tensors.contains(tensor_id) {
                        let mut vec_dest = dest.clone();
                        vec_dest.vector_width = width;
                        new_scope.push(Instruction::LoadGlobal {
                            dest: vec_dest,
                            tensor_id: *tensor_id,
                            offset: offset.clone(),
                        });
                    } else {
                        new_scope.push(inst.clone());
                    }
                }
                Instruction::StoreGlobal {
                    tensor_id,
                    offset,
                    value,
                } => {
                    if vectorized_tensors.contains(tensor_id) {
                        let mut vec_value = value.clone();
                        vec_value.vector_width = width;
                        new_scope.push(Instruction::StoreGlobal {
                            tensor_id: *tensor_id,
                            offset: offset.clone(),
                            value: vec_value,
                        });
                    } else {
                        new_scope.push(inst.clone());
                    }
                }
                Instruction::BinaryOp { op, dest, lhs, rhs } => {
                    // Propagate vector width if either operand is vectorized
                    let op_width = if lhs.vector_width == width || rhs.vector_width == width {
                        width
                    } else {
                        dest.vector_width
                    };

                    let mut vec_dest = dest.clone();
                    vec_dest.vector_width = op_width;
                    let mut vec_lhs = lhs.clone();
                    vec_lhs.vector_width = op_width;
                    let mut vec_rhs = rhs.clone();
                    vec_rhs.vector_width = op_width;

                    new_scope.push(Instruction::BinaryOp {
                        op: *op,
                        dest: vec_dest,
                        lhs: vec_lhs,
                        rhs: vec_rhs,
                    });
                }
                Instruction::Fma { dest, a, b, c } => {
                    let fma_width = if a.vector_width == width
                        || b.vector_width == width
                        || c.vector_width == width
                    {
                        width
                    } else {
                        dest.vector_width
                    };

                    let mut vec_dest = dest.clone();
                    vec_dest.vector_width = fma_width;
                    let mut vec_a = a.clone();
                    vec_a.vector_width = fma_width;
                    let mut vec_b = b.clone();
                    vec_b.vector_width = fma_width;
                    let mut vec_c = c.clone();
                    vec_c.vector_width = fma_width;

                    new_scope.push(Instruction::Fma {
                        dest: vec_dest,
                        a: vec_a,
                        b: vec_b,
                        c: vec_c,
                    });
                }
                Instruction::Branch {
                    condition,
                    then_scope,
                    else_scope,
                } => {
                    new_scope.push(Instruction::Branch {
                        condition: condition.clone(),
                        then_scope: self.vectorize_scope(then_scope, vectorized_tensors, width),
                        else_scope: else_scope
                            .as_ref()
                            .map(|s| self.vectorize_scope(s, vectorized_tensors, width)),
                    });
                }
                Instruction::Loop {
                    iter_var,
                    start,
                    end,
                    step,
                    body,
                } => {
                    new_scope.push(Instruction::Loop {
                        iter_var: iter_var.clone(),
                        start: start.clone(),
                        end: end.clone(),
                        step: *step,
                        body: self.vectorize_scope(body, vectorized_tensors, width),
                    });
                }
                _ => {
                    new_scope.push(inst.clone());
                }
            }
        }

        new_scope
    }
}

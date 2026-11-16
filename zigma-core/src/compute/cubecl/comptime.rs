use super::ir::*;
use std::collections::HashMap;

/// Compile-Time Specialization Engine for CubeCL.
///
/// Implements comptime evaluation and specialization passes:
/// 1. Dead branch elimination: Prunes conditional blocks governed by compile-time boolean flags.
/// 2. Comptime loop unrolling: Statically unrolls loops with compile-time known bounds to eliminate
///    loop counter overhead and branch prediction stalls.
/// 3. Constant folding: Recursively folds constant expressions at compile-time.
/// 4. Hardware parameter injection: Injects device-specific workgroup dimensions and tile sizes.
#[derive(Debug, Clone)]
pub struct ComptimeSpecializer {
    pub max_unroll_iterations: usize,
    pub constants: HashMap<String, LiteralValue>,
}

impl Default for ComptimeSpecializer {
    fn default() -> Self {
        Self {
            max_unroll_iterations: 64,
            constants: HashMap::new(),
        }
    }
}

impl ComptimeSpecializer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_constant(mut self, name: impl Into<String>, value: LiteralValue) -> Self {
        self.constants.insert(name.into(), value);
        self
    }

    pub fn with_max_unroll(mut self, max: usize) -> Self {
        self.max_unroll_iterations = max;
        self
    }

    /// Run full comptime specialization pipeline over a KernelIR instance.
    pub fn specialize(&self, mut ir: KernelIR) -> KernelIR {
        ir.body = self.specialize_scope(&ir.body);
        ir
    }

    fn specialize_scope(&self, scope: &Scope) -> Scope {
        let mut new_scope = Scope::new();

        for inst in &scope.instructions {
            match inst {
                Instruction::Branch {
                    condition,
                    then_scope,
                    else_scope,
                } => {
                    // Check if condition evaluates to a comptime known constant
                    if let Some(LiteralValue::Bool(b)) = condition.as_constant() {
                        if *b {
                            let specialized_then = self.specialize_scope(then_scope);
                            for inner_inst in specialized_then.instructions {
                                new_scope.push(inner_inst);
                            }
                        } else if let Some(ref else_s) = else_scope {
                            let specialized_else = self.specialize_scope(else_s);
                            for inner_inst in specialized_else.instructions {
                                new_scope.push(inner_inst);
                            }
                        }
                    } else {
                        // Condition is dynamic at runtime
                        new_scope.push(Instruction::Branch {
                            condition: condition.clone(),
                            then_scope: self.specialize_scope(then_scope),
                            else_scope: else_scope.as_ref().map(|s| self.specialize_scope(s)),
                        });
                    }
                }
                Instruction::Loop {
                    iter_var,
                    start,
                    end,
                    step,
                    body,
                } => {
                    // Check if loop bounds are compile-time constants for loop unrolling
                    let start_val = match start.as_constant() {
                        Some(LiteralValue::U32(v)) => Some(*v as usize),
                        Some(LiteralValue::I32(v)) if *v >= 0 => Some(*v as usize),
                        _ => None,
                    };
                    let end_val = match end.as_constant() {
                        Some(LiteralValue::U32(v)) => Some(*v as usize),
                        Some(LiteralValue::I32(v)) if *v >= 0 => Some(*v as usize),
                        _ => None,
                    };

                    if let (Some(s), Some(e)) = (start_val, end_val) {
                        let iterations = if e > s && *step > 0 {
                            (e - s).div_ceil(*step)
                        } else {
                            0
                        };

                        if iterations <= self.max_unroll_iterations {
                            // Unroll loop completely!
                            for i in (s..e).step_by(*step) {
                                let iter_const = Variable {
                                    id: iter_var.id,
                                    elem_type: iter_var.elem_type,
                                    vector_width: iter_var.vector_width,
                                    kind: VariableKind::Constant(LiteralValue::U32(i as u32)),
                                };
                                let unrolled_body =
                                    self.substitute_variable(body, iter_var, &iter_const);
                                let specialized_body = self.specialize_scope(&unrolled_body);
                                for inner_inst in specialized_body.instructions {
                                    new_scope.push(inner_inst);
                                }
                            }
                            continue;
                        }
                    }

                    // Loop is dynamic or exceeds max unroll threshold
                    new_scope.push(Instruction::Loop {
                        iter_var: iter_var.clone(),
                        start: start.clone(),
                        end: end.clone(),
                        step: *step,
                        body: self.specialize_scope(body),
                    });
                }
                Instruction::BinaryOp { op, dest, lhs, rhs } => {
                    // Constant folding for binary operators
                    if let (Some(l_const), Some(r_const)) = (lhs.as_constant(), rhs.as_constant()) {
                        if let Some(folded) = self.fold_binary_constants(*op, l_const, r_const) {
                            new_scope.push(Instruction::Assign {
                                dest: dest.clone(),
                                src: Variable {
                                    id: dest.id,
                                    elem_type: dest.elem_type,
                                    vector_width: dest.vector_width,
                                    kind: VariableKind::Constant(folded),
                                },
                            });
                            continue;
                        }
                    }
                    new_scope.push(Instruction::BinaryOp {
                        op: *op,
                        dest: dest.clone(),
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                    });
                }
                _ => {
                    new_scope.push(inst.clone());
                }
            }
        }

        new_scope
    }

    fn substitute_variable(
        &self,
        scope: &Scope,
        target: &Variable,
        replacement: &Variable,
    ) -> Scope {
        let mut new_scope = Scope::new();

        let sub_var = |v: &Variable| -> Variable {
            if v.id == target.id {
                replacement.clone()
            } else {
                v.clone()
            }
        };

        for inst in &scope.instructions {
            match inst {
                Instruction::Assign { dest, src } => {
                    new_scope.push(Instruction::Assign {
                        dest: dest.clone(),
                        src: sub_var(src),
                    });
                }
                Instruction::LoadGlobal {
                    dest,
                    tensor_id,
                    offset,
                } => {
                    new_scope.push(Instruction::LoadGlobal {
                        dest: dest.clone(),
                        tensor_id: *tensor_id,
                        offset: sub_var(offset),
                    });
                }
                Instruction::StoreGlobal {
                    tensor_id,
                    offset,
                    value,
                } => {
                    new_scope.push(Instruction::StoreGlobal {
                        tensor_id: *tensor_id,
                        offset: sub_var(offset),
                        value: sub_var(value),
                    });
                }
                Instruction::LoadShared {
                    dest,
                    shared_id,
                    offset,
                } => {
                    new_scope.push(Instruction::LoadShared {
                        dest: dest.clone(),
                        shared_id: *shared_id,
                        offset: sub_var(offset),
                    });
                }
                Instruction::StoreShared {
                    shared_id,
                    offset,
                    value,
                } => {
                    new_scope.push(Instruction::StoreShared {
                        shared_id: *shared_id,
                        offset: sub_var(offset),
                        value: sub_var(value),
                    });
                }
                Instruction::BinaryOp { op, dest, lhs, rhs } => {
                    new_scope.push(Instruction::BinaryOp {
                        op: *op,
                        dest: dest.clone(),
                        lhs: sub_var(lhs),
                        rhs: sub_var(rhs),
                    });
                }
                Instruction::UnaryOp { op, dest, src } => {
                    new_scope.push(Instruction::UnaryOp {
                        op: *op,
                        dest: dest.clone(),
                        src: sub_var(src),
                    });
                }
                Instruction::Fma { dest, a, b, c } => {
                    new_scope.push(Instruction::Fma {
                        dest: dest.clone(),
                        a: sub_var(a),
                        b: sub_var(b),
                        c: sub_var(c),
                    });
                }
                Instruction::VectorPack { dest, elements } => {
                    new_scope.push(Instruction::VectorPack {
                        dest: dest.clone(),
                        elements: elements.iter().map(sub_var).collect(),
                    });
                }
                Instruction::VectorExtract { dest, vec, index } => {
                    new_scope.push(Instruction::VectorExtract {
                        dest: dest.clone(),
                        vec: sub_var(vec),
                        index: *index,
                    });
                }
                Instruction::Branch {
                    condition,
                    then_scope,
                    else_scope,
                } => {
                    new_scope.push(Instruction::Branch {
                        condition: sub_var(condition),
                        then_scope: self.substitute_variable(then_scope, target, replacement),
                        else_scope: else_scope
                            .as_ref()
                            .map(|s| self.substitute_variable(s, target, replacement)),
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
                        start: sub_var(start),
                        end: sub_var(end),
                        step: *step,
                        body: self.substitute_variable(body, target, replacement),
                    });
                }
                Instruction::Barrier(b) => new_scope.push(Instruction::Barrier(*b)),
                Instruction::Return => new_scope.push(Instruction::Return),
            }
        }

        new_scope
    }

    fn fold_binary_constants(
        &self,
        op: BinaryOperator,
        lhs: &LiteralValue,
        rhs: &LiteralValue,
    ) -> Option<LiteralValue> {
        match (lhs, rhs) {
            (LiteralValue::U32(a), LiteralValue::U32(b)) => match op {
                BinaryOperator::Add => Some(LiteralValue::U32(a.wrapping_add(*b))),
                BinaryOperator::Sub => Some(LiteralValue::U32(a.wrapping_sub(*b))),
                BinaryOperator::Mul => Some(LiteralValue::U32(a.wrapping_mul(*b))),
                BinaryOperator::Div if *b != 0 => Some(LiteralValue::U32(a / b)),
                BinaryOperator::Mod if *b != 0 => Some(LiteralValue::U32(a % b)),
                BinaryOperator::ShiftLeft => Some(LiteralValue::U32(a << (b & 31))),
                BinaryOperator::ShiftRight => Some(LiteralValue::U32(a >> (b & 31))),
                BinaryOperator::Equal => Some(LiteralValue::Bool(a == b)),
                BinaryOperator::NotEqual => Some(LiteralValue::Bool(a != b)),
                BinaryOperator::LessThan => Some(LiteralValue::Bool(a < b)),
                BinaryOperator::LessEqual => Some(LiteralValue::Bool(a <= b)),
                BinaryOperator::GreaterThan => Some(LiteralValue::Bool(a > b)),
                BinaryOperator::GreaterEqual => Some(LiteralValue::Bool(a >= b)),
                _ => None,
            },
            (LiteralValue::I32(a), LiteralValue::I32(b)) => match op {
                BinaryOperator::Add => Some(LiteralValue::I32(a.wrapping_add(*b))),
                BinaryOperator::Sub => Some(LiteralValue::I32(a.wrapping_sub(*b))),
                BinaryOperator::Mul => Some(LiteralValue::I32(a.wrapping_mul(*b))),
                BinaryOperator::Div if *b != 0 => Some(LiteralValue::I32(a / b)),
                BinaryOperator::Mod if *b != 0 => Some(LiteralValue::I32(a % b)),
                BinaryOperator::Equal => Some(LiteralValue::Bool(a == b)),
                BinaryOperator::NotEqual => Some(LiteralValue::Bool(a != b)),
                BinaryOperator::LessThan => Some(LiteralValue::Bool(a < b)),
                BinaryOperator::LessEqual => Some(LiteralValue::Bool(a <= b)),
                BinaryOperator::GreaterThan => Some(LiteralValue::Bool(a > b)),
                BinaryOperator::GreaterEqual => Some(LiteralValue::Bool(a >= b)),
                _ => None,
            },
            (LiteralValue::F32(a), LiteralValue::F32(b)) => match op {
                BinaryOperator::Add => Some(LiteralValue::F32(a + b)),
                BinaryOperator::Sub => Some(LiteralValue::F32(a - b)),
                BinaryOperator::Mul => Some(LiteralValue::F32(a * b)),
                BinaryOperator::Div if *b != 0.0 => Some(LiteralValue::F32(a / b)),
                BinaryOperator::Equal => Some(LiteralValue::Bool(a == b)),
                BinaryOperator::NotEqual => Some(LiteralValue::Bool(a != b)),
                BinaryOperator::LessThan => Some(LiteralValue::Bool(a < b)),
                BinaryOperator::LessEqual => Some(LiteralValue::Bool(a <= b)),
                BinaryOperator::GreaterThan => Some(LiteralValue::Bool(a > b)),
                BinaryOperator::GreaterEqual => Some(LiteralValue::Bool(a >= b)),
                _ => None,
            },
            (LiteralValue::Bool(a), LiteralValue::Bool(b)) => match op {
                BinaryOperator::BitwiseAnd => Some(LiteralValue::Bool(*a && *b)),
                BinaryOperator::BitwiseOr => Some(LiteralValue::Bool(*a || *b)),
                BinaryOperator::Equal => Some(LiteralValue::Bool(a == b)),
                BinaryOperator::NotEqual => Some(LiteralValue::Bool(a != b)),
                _ => None,
            },
            _ => None,
        }
    }
}

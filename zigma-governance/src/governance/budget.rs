use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BudgetError {
    #[error("Token budget exceeded: consumed {consumed} tokens (prompt: {prompt}, completion: {completion}), limit is {limit}")]
    TokenLimitExceeded {
        consumed: u64,
        prompt: u64,
        completion: u64,
        limit: u64,
    },
    #[error("Iteration cap exceeded: current iteration {current}, hard cap is {cap}")]
    IterationCapExceeded { current: u32, cap: u32 },
    #[error("Financial cost budget exceeded: estimated ${consumed_micros} micro-dollars, limit is ${limit_micros} micro-dollars")]
    CostLimitExceeded {
        consumed_micros: u64,
        limit_micros: u64,
    },
}

/// Real-time token budget tracker enforcing per-task limits.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenBudget {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub max_tokens: Option<u64>,
    pub max_prompt_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
}

impl TokenBudget {
    pub fn new(max_tokens: Option<u64>) -> Self {
        Self {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            max_tokens,
            max_prompt_tokens: None,
            max_completion_tokens: None,
        }
    }

    pub fn with_detailed_limits(
        max_tokens: Option<u64>,
        max_prompt_tokens: Option<u64>,
        max_completion_tokens: Option<u64>,
    ) -> Self {
        Self {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            max_tokens,
            max_prompt_tokens,
            max_completion_tokens,
        }
    }

    /// Record token consumption from a reasoning turn.
    pub fn record_usage(&mut self, prompt: u64, completion: u64) -> Result<(), BudgetError> {
        self.prompt_tokens = self.prompt_tokens.saturating_add(prompt);
        self.completion_tokens = self.completion_tokens.saturating_add(completion);
        self.total_tokens = self
            .total_tokens
            .saturating_add(prompt.saturating_add(completion));

        self.check_limits()
    }

    /// Check if any configured token limits are breached.
    pub fn check_limits(&self) -> Result<(), BudgetError> {
        if let Some(limit) = self.max_tokens {
            if self.total_tokens > limit {
                return Err(BudgetError::TokenLimitExceeded {
                    consumed: self.total_tokens,
                    prompt: self.prompt_tokens,
                    completion: self.completion_tokens,
                    limit,
                });
            }
        }
        if let Some(limit) = self.max_prompt_tokens {
            if self.prompt_tokens > limit {
                return Err(BudgetError::TokenLimitExceeded {
                    consumed: self.prompt_tokens,
                    prompt: self.prompt_tokens,
                    completion: self.completion_tokens,
                    limit,
                });
            }
        }
        if let Some(limit) = self.max_completion_tokens {
            if self.completion_tokens > limit {
                return Err(BudgetError::TokenLimitExceeded {
                    consumed: self.completion_tokens,
                    prompt: self.prompt_tokens,
                    completion: self.completion_tokens,
                    limit,
                });
            }
        }
        Ok(())
    }

    pub fn remaining_tokens(&self) -> Option<u64> {
        self.max_tokens
            .map(|max| max.saturating_sub(self.total_tokens))
    }
}

/// Hard execution iteration tracker preventing recursive runaway reasoning loops.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IterationBudget {
    pub current_iteration: u32,
    pub hard_cap: u32,
}

impl IterationBudget {
    pub fn new(hard_cap: u32) -> Self {
        Self {
            current_iteration: 0,
            hard_cap,
        }
    }

    /// Increment and validate iteration counter.
    pub fn increment(&mut self) -> Result<u32, BudgetError> {
        if self.current_iteration >= self.hard_cap {
            Err(BudgetError::IterationCapExceeded {
                current: self.current_iteration.saturating_add(1),
                cap: self.hard_cap,
            })
        } else {
            self.current_iteration = self.current_iteration.saturating_add(1);
            Ok(self.current_iteration)
        }
    }

    /// Validate current iteration against the hard cap.
    pub fn check_limits(&self) -> Result<(), BudgetError> {
        if self.current_iteration >= self.hard_cap {
            Err(BudgetError::IterationCapExceeded {
                current: self.current_iteration,
                cap: self.hard_cap,
            })
        } else {
            Ok(())
        }
    }

    pub fn remaining_iterations(&self) -> u32 {
        self.hard_cap.saturating_sub(self.current_iteration)
    }
}

/// Financial cost calculator (denominated in micro-USD, 1 USD = 1,000,000 micros)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CostBudget {
    pub prompt_micro_rate_per_1k: u64,
    pub completion_micro_rate_per_1k: u64,
    pub consumed_micros: u64,
    #[serde(default)]
    pub remainder_millimicros: u64,
    pub max_cost_micros: Option<u64>,
}

impl CostBudget {
    pub fn new(
        prompt_micro_rate_per_1k: u64,
        completion_micro_rate_per_1k: u64,
        max_cost_micros: Option<u64>,
    ) -> Self {
        Self {
            prompt_micro_rate_per_1k,
            completion_micro_rate_per_1k,
            consumed_micros: 0,
            remainder_millimicros: 0,
            max_cost_micros,
        }
    }

    pub fn record_tokens(&mut self, prompt: u64, completion: u64) -> Result<(), BudgetError> {
        let total_millimicros = u128::from(self.remainder_millimicros)
            .saturating_add(
                u128::from(prompt).saturating_mul(u128::from(self.prompt_micro_rate_per_1k)),
            )
            .saturating_add(
                u128::from(completion)
                    .saturating_mul(u128::from(self.completion_micro_rate_per_1k)),
            );
        let added_micros = u64::try_from(total_millimicros / 1000).unwrap_or(u64::MAX);
        self.remainder_millimicros = (total_millimicros % 1000) as u64;
        self.consumed_micros = self.consumed_micros.saturating_add(added_micros);

        if let Some(limit) = self.max_cost_micros {
            if self.consumed_micros > limit {
                return Err(BudgetError::CostLimitExceeded {
                    consumed_micros: self.consumed_micros,
                    limit_micros: limit,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cost_budget_accumulates_sub_1k_turns_without_truncation() {
        let mut batched = CostBudget::new(500, 750, None);
        batched.record_tokens(1000, 1000).unwrap();
        assert_eq!(batched.consumed_micros, 1250);

        let mut streaming = CostBudget::new(500, 750, None);
        for _ in 0..1000 {
            streaming.record_tokens(1, 1).unwrap();
        }
        assert_eq!(streaming.consumed_micros, batched.consumed_micros);
        assert_eq!(streaming.remainder_millimicros, 0);

        let mut capped = CostBudget::new(500, 0, Some(499));
        for _ in 0..999 {
            capped.record_tokens(1, 0).unwrap();
        }
        let err = capped.record_tokens(1, 0).unwrap_err();
        assert_eq!(
            err,
            BudgetError::CostLimitExceeded {
                consumed_micros: 500,
                limit_micros: 499,
            }
        );
    }
}

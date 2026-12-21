//! Learning-rate schedules: legacy constant/cosine plus Warmup–Stable–Decay (WSD).
//!
//! The default [`ScheduleConfig`] (`Constant`) serializes to nothing so legacy BPE
//! checkpoints, manifests and worker snapshots remain byte-compatible. WSD adds an
//! explicit constant-LR stable pretraining phase between linear warmup and cooldown
//! decay, which is what makes curated-mix cooldown branches and model-soup averaging
//! meaningful.
//!
//! Step numbering follows the existing CLI/distributed convention: `step` is the
//! zero-based index of the optimizer update about to be applied.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Learning-rate schedule family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LrSchedule {
    /// Constant base learning rate (legacy default).
    #[default]
    Constant,
    /// Linear warmup followed by cosine decay to `min_lr`.
    Cosine,
    /// Linear warmup, constant-LR stable phase, then decay/cooldown to `min_lr`.
    Wsd,
}

impl LrSchedule {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub const CLI_VALUES: &'static [&'static str] = &["constant", "cosine", "wsd"];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Cosine => "cosine",
            Self::Wsd => "wsd",
        }
    }
}

impl fmt::Display for LrSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LrSchedule {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "constant" | "const" => Ok(Self::Constant),
            "cosine" => Ok(Self::Cosine),
            "wsd" | "warmup-stable-decay" => Ok(Self::Wsd),
            other => Err(format!(
                "Unsupported learning-rate schedule '{other}'; expected one of: {}",
                Self::CLI_VALUES.join(", ")
            )),
        }
    }
}

/// Cooldown decay shape for WSD (and accepted for compatibility on cosine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecayShape {
    /// Linear decay from peak to floor across the decay phase.
    #[default]
    Linear,
    /// Cosine decay from peak to floor across the decay phase.
    Cosine,
}

impl DecayShape {
    pub const CLI_VALUES: &'static [&'static str] = &["linear", "cosine"];

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Cosine => "cosine",
        }
    }
}

impl fmt::Display for DecayShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DecayShape {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "cosine" => Ok(Self::Cosine),
            other => Err(format!(
                "Unsupported decay shape '{other}'; expected one of: {}",
                Self::CLI_VALUES.join(", ")
            )),
        }
    }
}

/// Current learning-rate phase for a given optimizer step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SchedulePhase {
    /// Constant schedule (no warmup/decay phases).
    #[default]
    Constant,
    Warmup,
    Stable,
    Decay,
}

impl SchedulePhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Warmup => "warmup",
            Self::Stable => "stable",
            Self::Decay => "decay",
        }
    }
}

impl fmt::Display for SchedulePhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

/// Complete, serializable schedule configuration attached to `TrainerConfig`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ScheduleConfig {
    #[serde(default, skip_serializing_if = "LrSchedule::is_default")]
    pub schedule: LrSchedule,
    /// Linear warmup steps after which the peak LR is reached.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub warmup_steps: usize,
    /// WSD stable (constant peak-LR) phase length after warmup.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub stable_steps: usize,
    /// Optional LR floor; defaults to `0.1 * base_lr` for decaying schedules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_lr: Option<f64>,
    #[serde(default, skip_serializing_if = "DecayShape::is_default")]
    pub decay_shape: DecayShape,
}

impl ScheduleConfig {
    pub fn constant() -> Self {
        Self::default()
    }

    pub fn cosine(warmup_steps: usize, min_lr: Option<f64>) -> Self {
        Self {
            schedule: LrSchedule::Cosine,
            warmup_steps,
            stable_steps: 0,
            min_lr,
            decay_shape: DecayShape::Cosine,
        }
    }

    pub fn wsd(
        warmup_steps: usize,
        stable_steps: usize,
        min_lr: Option<f64>,
        decay_shape: DecayShape,
    ) -> Self {
        Self {
            schedule: LrSchedule::Wsd,
            warmup_steps,
            stable_steps,
            min_lr,
            decay_shape,
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validates schedule fields against the requested base learning rate.
    pub fn validate(&self, base_lr: f64) -> Result<(), String> {
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return Err(format!(
                "base learning rate must be finite and positive, got {base_lr}"
            ));
        }
        if let Some(min_lr) = self.min_lr {
            if !min_lr.is_finite() || min_lr < 0.0 {
                return Err(format!(
                    "min_lr must be finite and non-negative, got {min_lr}"
                ));
            }
            if min_lr > base_lr {
                return Err(format!(
                    "min_lr ({min_lr}) must not exceed base learning rate ({base_lr})"
                ));
            }
        }
        if matches!(self.schedule, LrSchedule::Constant)
            && (self.warmup_steps != 0
                || self.stable_steps != 0
                || self.min_lr.is_some()
                || !self.decay_shape.is_default())
        {
            return Err(
                "schedule 'constant' does not accept warmup/stable/min-lr/decay-shape; use --lr-schedule cosine or wsd"
                    .into(),
            );
        }
        if matches!(self.schedule, LrSchedule::Cosine) && self.stable_steps != 0 {
            return Err("--stable-steps requires --lr-schedule wsd".into());
        }
        Ok(())
    }

    /// Effective LR floor, clamped to `[0, base_lr]`.
    pub fn floor_lr(&self, base_lr: f64) -> f64 {
        self.min_lr
            .unwrap_or(base_lr * 0.1)
            .clamp(0.0, base_lr.max(0.0))
    }

    /// Phase at zero-based optimizer `step`.
    pub fn phase(&self, step: usize, max_steps: usize) -> SchedulePhase {
        match self.schedule {
            LrSchedule::Constant => SchedulePhase::Constant,
            LrSchedule::Cosine => {
                if self.warmup_steps > 0 && step < self.warmup_steps {
                    SchedulePhase::Warmup
                } else {
                    SchedulePhase::Decay
                }
            }
            LrSchedule::Wsd => {
                if self.warmup_steps > 0 && step < self.warmup_steps {
                    return SchedulePhase::Warmup;
                }
                let decay_start = self
                    .warmup_steps
                    .saturating_add(self.stable_steps)
                    .min(max_steps);
                if step < decay_start {
                    SchedulePhase::Stable
                } else {
                    SchedulePhase::Decay
                }
            }
        }
    }

    /// Effective learning rate for zero-based optimizer `step`.
    pub fn learning_rate(&self, base_lr: f64, step: usize, max_steps: usize) -> f64 {
        match self.schedule {
            LrSchedule::Constant => base_lr,
            LrSchedule::Cosine => {
                let floor_lr = self.floor_lr(base_lr);
                if self.warmup_steps > 0 && step < self.warmup_steps {
                    return base_lr * ((step + 1) as f64 / self.warmup_steps as f64);
                }
                if max_steps <= self.warmup_steps {
                    return floor_lr;
                }
                let decay_span = (max_steps - self.warmup_steps) as f64;
                let progress = (step.saturating_sub(self.warmup_steps) as f64 / decay_span)
                    .clamp(0.0, 1.0);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                floor_lr + (base_lr - floor_lr) * cosine
            }
            LrSchedule::Wsd => {
                let floor_lr = self.floor_lr(base_lr);
                if self.warmup_steps > 0 && step < self.warmup_steps {
                    return base_lr * ((step + 1) as f64 / self.warmup_steps as f64);
                }
                let stable_end = self.warmup_steps.saturating_add(self.stable_steps);
                if step < stable_end {
                    return base_lr;
                }
                if max_steps <= stable_end {
                    return floor_lr;
                }
                let decay_span = (max_steps - stable_end) as f64;
                let progress =
                    (step.saturating_sub(stable_end) as f64 / decay_span).clamp(0.0, 1.0);
                let factor = match self.decay_shape {
                    DecayShape::Linear => 1.0 - progress,
                    DecayShape::Cosine => {
                        0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
                    }
                };
                floor_lr + (base_lr - floor_lr) * factor
            }
        }
    }

    /// Compact human-readable schedule summary for manifests/logs.
    pub fn summary(&self) -> String {
        match self.schedule {
            LrSchedule::Constant => "constant".into(),
            LrSchedule::Cosine => format!(
                "cosine(warmup={},min_lr={})",
                self.warmup_steps,
                self.min_lr
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_else(|| "0.1*base".into())
            ),
            LrSchedule::Wsd => format!(
                "wsd(warmup={},stable={},decay={},min_lr={})",
                self.warmup_steps,
                self.stable_steps,
                self.decay_shape,
                self.min_lr
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_else(|| "0.1*base".into())
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_schedule_is_legacy_compatible_and_omitted_when_default() {
        let cfg = ScheduleConfig::default();
        assert!(cfg.is_default());
        assert_eq!(cfg.learning_rate(3e-4, 17, 1000), 3e-4);
        assert_eq!(cfg.phase(17, 1000), SchedulePhase::Constant);
        assert_eq!(serde_json::to_string(&cfg).expect("serialize"), "{}");
        let parsed: ScheduleConfig = serde_json::from_str("{}").expect("legacy parse");
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn wsd_phase_transitions_warmup_stable_decay() {
        let cfg = ScheduleConfig::wsd(10, 20, Some(1e-4), DecayShape::Linear);
        let base = 1e-3;
        // Start of warmup: step 0 gets 1/10 of base; step 9 reaches base.
        assert_eq!(cfg.phase(0, 100), SchedulePhase::Warmup);
        assert!((cfg.learning_rate(base, 0, 100) - 1e-4).abs() < 1e-12);
        assert_eq!(cfg.phase(9, 100), SchedulePhase::Warmup);
        assert!((cfg.learning_rate(base, 9, 100) - 1e-3).abs() < 1e-12);
        // Stable phase runs steps 10..30 at constant peak LR.
        assert_eq!(cfg.phase(10, 100), SchedulePhase::Stable);
        assert_eq!(cfg.phase(29, 100), SchedulePhase::Stable);
        assert!((cfg.learning_rate(base, 10, 100) - 1e-3).abs() < 1e-12);
        assert!((cfg.learning_rate(base, 29, 100) - 1e-3).abs() < 1e-12);
        // Decay phase runs steps 30..100 linearly from peak to floor.
        assert_eq!(cfg.phase(30, 100), SchedulePhase::Decay);
        assert_eq!(cfg.phase(99, 100), SchedulePhase::Decay);
        assert!((cfg.learning_rate(base, 30, 100) - 1e-3).abs() < 1e-12);
        let mid = cfg.learning_rate(base, 65, 100);
        let expected = 1e-4 + (1e-3 - 1e-4) * 0.5;
        assert!((mid - expected).abs() < 1e-12, "mid={mid}");
        assert!((cfg.learning_rate(base, 100, 100) - 1e-4).abs() < 1e-12);
    }

    #[test]
    fn wsd_cosine_decay_shape_reaches_floor() {
        let cfg = ScheduleConfig::wsd(0, 10, None, DecayShape::Cosine);
        let base = 2e-4;
        assert_eq!(cfg.phase(0, 20), SchedulePhase::Stable);
        assert_eq!(cfg.phase(10, 20), SchedulePhase::Decay);
        let mid = cfg.learning_rate(base, 15, 20);
        let floor = 2e-5;
        let expected = floor + (base - floor) * 0.5;
        assert!((mid - expected).abs() < 1e-12, "mid={mid}");
        assert!((cfg.learning_rate(base, 20, 20) - floor).abs() < 1e-12);
    }

    #[test]
    fn cosine_matches_legacy_formula_and_validates_drift() {
        let cfg = ScheduleConfig::cosine(100, Some(3e-5));
        assert!(cfg.validate(3e-4).is_ok());
        assert!((cfg.learning_rate(3e-4, 0, 1100) - 3e-6).abs() < 1e-12);
        assert!((cfg.learning_rate(3e-4, 99, 1100) - 3e-4).abs() < 1e-12);
        assert!((cfg.learning_rate(3e-4, 1100, 1100) - 3e-5).abs() < 1e-12);
        let bad = ScheduleConfig::cosine(0, Some(9e-4));
        assert!(bad.validate(3e-4).is_err());
        let bad_stable = ScheduleConfig::wsd(0, 5, None, DecayShape::Linear);
        assert!(bad_stable.validate(3e-4).is_ok());
        let constant_with_warmup = ScheduleConfig {
            warmup_steps: 5,
            ..Default::default()
        };
        assert!(constant_with_warmup.validate(3e-4).is_err());
    }

    #[test]
    fn schedule_json_omits_default_fields_and_round_trips_wsd() {
        let cfg = ScheduleConfig::wsd(50, 250, Some(2e-5), DecayShape::Cosine);
        let json = serde_json::to_string(&cfg).expect("serialize");
        assert!(json.contains("\"schedule\":\"wsd\""));
        assert!(json.contains("\"stable_steps\":250"));
        let parsed: ScheduleConfig = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed, cfg);
        assert!(cfg.summary().contains("stable=250"));
    }
}

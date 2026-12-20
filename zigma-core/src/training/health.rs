//! Runtime health guards and minimal flight-recorder diagnostics.
//!
//! All guards are opt-in (zero/default disables) so legacy training behavior is
//! unchanged. Diagnostics are bounded and serializable so a tripped run can be
//! inspected from its checkpoint/manifest without re-running.

use serde::{Deserialize, Serialize};

use super::schedule::SchedulePhase;

pub const DEFAULT_FLIGHT_RECORDER_CAPACITY: usize = 16;
pub const MAX_FLIGHT_RECORDER_CAPACITY: usize = 1024;

fn default_flight_recorder_capacity() -> usize {
    DEFAULT_FLIGHT_RECORDER_CAPACITY
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

fn is_default_flight_capacity(value: &usize) -> bool {
    *value == DEFAULT_FLIGHT_RECORDER_CAPACITY
}

/// Health guard settings persisted with the trainer configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HealthConfig {
    /// Trip when the pre-clip gradient norm exceeds this multiple of the recent
    /// moving average (`0.0` disables the guard).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub grad_norm_spike_multiplier: f64,
    /// Number of recent step diagnostics retained in memory/checkpoints.
    #[serde(
        default = "default_flight_recorder_capacity",
        skip_serializing_if = "is_default_flight_capacity"
    )]
    pub flight_recorder_capacity: usize,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            grad_norm_spike_multiplier: 0.0,
            flight_recorder_capacity: DEFAULT_FLIGHT_RECORDER_CAPACITY,
        }
    }
}

impl HealthConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.grad_norm_spike_multiplier.is_finite()
            || self.grad_norm_spike_multiplier < 0.0
        {
            return Err(format!(
                "grad_norm_spike_multiplier must be finite and non-negative, got {}",
                self.grad_norm_spike_multiplier
            ));
        }
        if self.flight_recorder_capacity == 0
            || self.flight_recorder_capacity > MAX_FLIGHT_RECORDER_CAPACITY
        {
            return Err(format!(
                "flight_recorder_capacity must be in 1..={MAX_FLIGHT_RECORDER_CAPACITY}, got {}",
                self.flight_recorder_capacity
            ));
        }
        Ok(())
    }
}

/// One bounded flight-recorder trace entry emitted after an optimizer update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FlightEvent {
    pub step: usize,
    pub loss: f32,
    pub gradient_norm: f64,
    pub learning_rate: f64,
    #[serde(default)]
    pub phase: SchedulePhase,
}

impl Default for FlightEvent {
    fn default() -> Self {
        Self {
            step: 0,
            loss: 0.0,
            gradient_norm: 0.0,
            learning_rate: 0.0,
            phase: SchedulePhase::Constant,
        }
    }
}

/// Rolling gradient-norm spike guard mirroring `LossTracker` semantics.
#[derive(Debug, Clone)]
pub struct GradNormTracker {
    history: Vec<f64>,
    window_size: usize,
    min_samples: usize,
    spike_multiplier: f64,
}

impl GradNormTracker {
    pub fn new(window_size: usize, spike_multiplier: f64) -> Self {
        Self {
            history: Vec::with_capacity(window_size.max(1)),
            window_size: window_size.max(1),
            min_samples: 5,
            spike_multiplier,
        }
    }

    pub fn moving_average(&self) -> Option<f64> {
        if self.history.len() < self.min_samples {
            return None;
        }
        let sum: f64 = self.history.iter().sum();
        let avg = sum / self.history.len() as f64;
        (avg.is_finite() && avg > 0.0).then_some(avg)
    }

    /// Returns `Some((moving_avg, multiplier))` when `gradient_norm` spikes,
    /// otherwise records the finite norm and returns `None`.
    pub fn check_and_update(&mut self, gradient_norm: f64) -> Option<(f64, f64)> {
        if self.spike_multiplier <= 0.0 || !self.spike_multiplier.is_finite() {
            return None;
        }
        if !gradient_norm.is_finite() || gradient_norm < 0.0 {
            return None;
        }
        if let Some(avg) = self.moving_average() {
            if gradient_norm > self.spike_multiplier * avg {
                return Some((avg, self.spike_multiplier));
            }
        }
        if self.history.len() >= self.window_size {
            self.history.remove(0);
        }
        self.history.push(gradient_norm);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_default_is_omitted_and_validates_bounds() {
        let cfg = HealthConfig::default();
        assert!(cfg.is_default());
        assert_eq!(serde_json::to_string(&cfg).expect("serialize"), "{}");
        assert!(cfg.validate().is_ok());
        let bad = HealthConfig {
            grad_norm_spike_multiplier: -1.0,
            ..Default::default()
        };
        assert!(bad.validate().is_err());
        let bad_cap = HealthConfig {
            flight_recorder_capacity: 0,
            ..Default::default()
        };
        assert!(bad_cap.validate().is_err());
    }

    #[test]
    fn grad_norm_tracker_trips_only_after_baseline_and_respects_floor() {
        let mut tracker = GradNormTracker::new(20, 3.0);
        for _ in 0..5 {
            assert!(tracker.check_and_update(1.0).is_none());
        }
        // Below the 3.0 * baseline (1.0) floor: recorded, not a spike.
        assert!(tracker.check_and_update(2.9).is_none());
        // A fresh baseline: 3.5 exceeds 3.0 * 1.0.
        let mut tracker = GradNormTracker::new(20, 3.0);
        for _ in 0..5 {
            assert!(tracker.check_and_update(1.0).is_none());
        }
        let spike = tracker.check_and_update(3.5).expect("spike");
        assert_eq!(spike, (1.0, 3.0));
        let mut disabled = GradNormTracker::new(20, 0.0);
        assert!(disabled.check_and_update(100.0).is_none());
    }
}

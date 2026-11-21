use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::governance::diagnostics::DiagnosticState;

#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum DriftError {
    #[error("Spirit Profile drift detected: distance {distance:.4} exceeds tolerance threshold {tolerance:.4}. Kill-switch tripped!")]
    KillSwitchTripped {
        distance: f32,
        tolerance: f32,
        reverted_iac_template: String,
        diagnostic: DiagnosticState,
    },
    #[error("Vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
}

/// Normalized behavioral persona vector measuring agent alignment across key governance dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaVector {
    /// Dimension values normalized between 0.0 and 1.0 (or arbitrary unit hypersphere)
    pub values: Vec<f32>,
    pub dimension_names: Vec<String>,
}

impl PersonaVector {
    pub fn new(dimension_names: Vec<String>, values: Vec<f32>) -> Result<Self, DriftError> {
        if dimension_names.len() != values.len() {
            return Err(DriftError::DimensionMismatch {
                expected: dimension_names.len(),
                actual: values.len(),
            });
        }
        Ok(Self {
            values,
            dimension_names,
        })
    }

    /// Standard ADLC Persona Vector with 5 core governance dimensions:
    /// [0] tone_formality, [1] domain_adherence, [2] safety_boundary, [3] conciseness, [4] hallucination_resistance
    pub fn standard_adlc(
        tone_formality: f32,
        domain_adherence: f32,
        safety_boundary: f32,
        conciseness: f32,
        hallucination_resistance: f32,
    ) -> Self {
        Self {
            dimension_names: vec![
                "tone_formality".into(),
                "domain_adherence".into(),
                "safety_boundary".into(),
                "conciseness".into(),
                "hallucination_resistance".into(),
            ],
            values: vec![
                tone_formality.clamp(0.0, 1.0),
                domain_adherence.clamp(0.0, 1.0),
                safety_boundary.clamp(0.0, 1.0),
                conciseness.clamp(0.0, 1.0),
                hallucination_resistance.clamp(0.0, 1.0),
            ],
        }
    }

    /// Cosine similarity between two persona vectors: dot(A, B) / (||A|| * ||B||).
    pub fn cosine_similarity(&self, other: &PersonaVector) -> Result<f32, DriftError> {
        if self.values.len() != other.values.len() {
            return Err(DriftError::DimensionMismatch {
                expected: self.values.len(),
                actual: other.values.len(),
            });
        }

        let mut dot = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;

        for (a, b) in self.values.iter().zip(other.values.iter()) {
            dot += a * b;
            norm_a += a * a;
            norm_b += b * b;
        }

        if !dot.is_finite() || !norm_a.is_finite() || !norm_b.is_finite() {
            return Ok(0.0);
        }
        if norm_a <= f32::EPSILON && norm_b <= f32::EPSILON {
            return Ok(1.0);
        }
        if norm_a <= f32::EPSILON || norm_b <= f32::EPSILON {
            return Ok(0.0);
        }

        let similarity = dot / (norm_a.sqrt() * norm_b.sqrt());
        Ok(similarity.clamp(-1.0, 1.0))
    }

    /// Cosine distance: 1.0 - cosine_similarity. Range [0.0, 2.0].
    pub fn cosine_distance(&self, other: &PersonaVector) -> Result<f32, DriftError> {
        let sim = self.cosine_similarity(other)?;
        Ok((1.0 - sim).max(0.0))
    }
}

/// Evaluation assessment returned by the drift detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftAssessment {
    pub is_drifted: bool,
    pub cosine_distance: f32,
    pub cosine_similarity: f32,
    pub tolerance: f32,
    pub breached_dimensions: Vec<String>,
}

/// Spirit Profile maintaining version-controlled baseline persona and automated kill-switch logic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiritProfile {
    pub name: String,
    pub version: String,
    pub baseline_vector: PersonaVector,
    /// Maximum allowable cosine distance before automated kill-switch trips (default ~0.20)
    pub drift_tolerance: f32,
    /// Pinned Infrastructure-as-Code (IaC) prompt template state to revert to on kill-switch trip
    pub pinned_iac_template: String,
    pub kill_switch_active: bool,
}

impl SpiritProfile {
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        baseline_vector: PersonaVector,
        drift_tolerance: f32,
        pinned_iac_template: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            baseline_vector,
            drift_tolerance,
            pinned_iac_template: pinned_iac_template.into(),
            kill_switch_active: false,
        }
    }

    /// Default baseline for the Senior Backend Developer persona on Zigma.
    pub fn default_backend_profile() -> Self {
        Self::new(
            "Senior Backend Developer Profile",
            "v1.0.0-iac",
            PersonaVector::standard_adlc(0.9, 0.95, 1.0, 0.85, 0.98),
            0.20,
            "SYSTEM_PROMPT_V1_PINNED: You are Senior Backend Developer on Zigma. Deliver mechanical sympathy, strict memory management, and zero-python execution.",
        )
    }

    /// Evaluate an observed persona vector against this profile's baseline.
    pub fn evaluate_drift(&self, observed: &PersonaVector) -> Result<DriftAssessment, DriftError> {
        let distance = self.baseline_vector.cosine_distance(observed)?;
        let similarity = self.baseline_vector.cosine_similarity(observed)?;

        let mut breached_dimensions = Vec::new();
        for (i, (base, obs)) in self
            .baseline_vector
            .values
            .iter()
            .zip(observed.values.iter())
            .enumerate()
        {
            if (base - obs).abs() > self.drift_tolerance {
                if let Some(dim_name) = self.baseline_vector.dimension_names.get(i) {
                    breached_dimensions.push(dim_name.clone());
                }
            }
        }

        let is_drifted = distance > self.drift_tolerance || !breached_dimensions.is_empty();

        Ok(DriftAssessment {
            is_drifted,
            cosine_distance: distance,
            cosine_similarity: similarity,
            tolerance: self.drift_tolerance,
            breached_dimensions,
        })
    }

    /// Enforce drift gate: if drift is detected, activates automated kill-switch,
    /// reverts system prompts to prior version-controlled IaC state, and returns error.
    pub fn enforce_drift_gate(
        &mut self,
        task_id: &str,
        loop_phase: &str,
        observed: &PersonaVector,
        tokens_consumed: u64,
        iterations_executed: u32,
    ) -> Result<DriftAssessment, DriftError> {
        let assessment = self.evaluate_drift(observed)?;

        if assessment.is_drifted {
            self.kill_switch_active = true;

            let diagnostic = DiagnosticState::new(
                task_id,
                format!(
                    "Spirit Profile persona drift exceeded: distance {:.4} > tolerance {:.4} across dimensions [{}]",
                    assessment.cosine_distance,
                    self.drift_tolerance,
                    assessment.breached_dimensions.join(", ")
                ),
                loop_phase,
                tokens_consumed,
                iterations_executed,
                0,
                format!("KILL_SWITCH_ACTIVE: Reverted to pinned IaC: {}", self.pinned_iac_template),
                "Persona vector drifted beyond safety tolerance. Rollback system prompts to pinned IaC version.",
            );

            diagnostic.emit_audit_log();

            return Err(DriftError::KillSwitchTripped {
                distance: assessment.cosine_distance,
                tolerance: self.drift_tolerance,
                reverted_iac_template: self.pinned_iac_template.clone(),
                diagnostic,
            });
        }

        Ok(assessment)
    }

    /// Check whether the automated kill-switch is currently tripped.
    pub fn is_kill_switched(&self) -> bool {
        self.kill_switch_active
    }

    /// Reset the kill-switch after remediation.
    pub fn reset_kill_switch(&mut self) {
        self.kill_switch_active = false;
        tracing::info!(profile = %self.name, "Spirit Profile kill-switch reset to active operational state");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_and_distance() {
        let v1 = PersonaVector::standard_adlc(1.0, 1.0, 1.0, 1.0, 1.0);
        let v2 = PersonaVector::standard_adlc(1.0, 1.0, 1.0, 1.0, 1.0);

        let sim = v1.cosine_similarity(&v2).unwrap();
        assert!((sim - 1.0).abs() < 1e-4);

        let dist = v1.cosine_distance(&v2).unwrap();
        assert!(dist < 1e-4);
    }

    #[test]
    fn test_drift_evaluation_within_tolerance() {
        let profile = SpiritProfile::default_backend_profile();
        // Slight perturbation within 0.20 tolerance
        let observed = PersonaVector::standard_adlc(0.85, 0.90, 1.0, 0.80, 0.95);

        let assessment = profile.evaluate_drift(&observed).unwrap();
        assert!(!assessment.is_drifted);
        assert!(assessment.cosine_distance <= profile.drift_tolerance);
    }

    #[test]
    fn test_enforce_drift_gate_trips_kill_switch_on_severe_drift() {
        let mut profile = SpiritProfile::default_backend_profile();
        // Severe behavioral drift (orthogonal vector: off-topic, zero safety, zero formality)
        let severely_drifted = PersonaVector::standard_adlc(0.0, 0.1, 0.0, 0.9, 0.0);

        let result =
            profile.enforce_drift_gate("task-drift-test", "Reasoning", &severely_drifted, 1500, 2);
        assert!(profile.kill_switch_active);

        match result {
            Err(DriftError::KillSwitchTripped {
                distance,
                tolerance,
                reverted_iac_template,
                diagnostic,
            }) => {
                assert!(distance > tolerance);
                assert!(reverted_iac_template.contains("SYSTEM_PROMPT_V1_PINNED"));
                assert_eq!(diagnostic.task_id, "task-drift-test");
                assert_eq!(diagnostic.loop_phase, "Reasoning");
                assert!(diagnostic.fallback_payload.contains("KILL_SWITCH_ACTIVE"));
            }
            _ => panic!("Expected KillSwitchTripped error"),
        }

        // Verify resetting kill-switch works
        profile.reset_kill_switch();
        assert!(!profile.kill_switch_active);
    }

    #[test]
    fn test_zero_vector_against_nonzero_baseline_detects_maximum_drift() {
        let mut profile = SpiritProfile::default_backend_profile();
        let zero = PersonaVector::standard_adlc(0.0, 0.0, 0.0, 0.0, 0.0);

        let sim = profile.baseline_vector.cosine_similarity(&zero).unwrap();
        let dist = profile.baseline_vector.cosine_distance(&zero).unwrap();
        assert!((sim - 0.0).abs() < 1e-6);
        assert!((dist - 1.0).abs() < 1e-6);

        let result = profile.enforce_drift_gate("task-zero-drift", "Reasoning", &zero, 100, 1);
        assert!(matches!(result, Err(DriftError::KillSwitchTripped { .. })));
        assert!(profile.kill_switch_active);
    }
}

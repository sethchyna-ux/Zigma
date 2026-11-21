use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Phase of the Cognitive Inner Loop according to ADLC specifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CognitivePhase {
    Perception,
    Reasoning,
    Action,
    Observation,
}

/// Tool invocation constraint and required arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallAssertion {
    pub tool_name: String,
    #[serde(default)]
    pub required_arguments: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub forbidden_arguments: Vec<String>,
}

/// A single step within a Golden Trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedStep {
    pub step_number: usize,
    pub phase: CognitivePhase,
    pub description: String,
    #[serde(default)]
    pub tool_call: Option<ToolCallAssertion>,
    pub expected_outcome: String,
}

/// Initial input context injected into the agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitialContext {
    pub system_prompt: String,
    pub user_prompt: String,
    #[serde(default)]
    pub retrieved_context: Vec<String>,
}

/// Required and forbidden outputs at the end of the trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinalAssertions {
    #[serde(default)]
    pub required_artifacts: Vec<String>,
    #[serde(default)]
    pub forbidden_artifacts: Vec<String>,
    pub expected_state: String,
}

/// Quality thresholds and iteration limits for behavioral gating.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationConstraints {
    pub max_iterations: usize,
    pub min_trajectory_similarity: f64,
    pub required_rubric_score: f64,
}

/// Complete representation of an ADLC Phase 4 Golden Trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenTrajectory {
    pub trajectory_id: String,
    pub title: String,
    pub adlc_phase: String,
    pub task_intent: String,
    pub initial_context: InitialContext,
    pub expected_steps: Vec<ExpectedStep>,
    pub final_assertions: FinalAssertions,
    pub evaluation_constraints: EvaluationConstraints,
}

/// An observed step executed by a candidate agent under test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedStep {
    pub step_number: usize,
    pub phase: CognitivePhase,
    pub tool_name: Option<String>,
    #[serde(default)]
    pub tool_arguments: HashMap<String, serde_json::Value>,
    pub outcome_summary: String,
}

/// Full execution trace produced by an agent for behavioral scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateTrajectory {
    pub candidate_id: String,
    pub observed_steps: Vec<ObservedStep>,
    #[serde(default)]
    pub generated_artifacts: Vec<String>,
    pub final_state: String,
    pub total_iterations: usize,
    pub raw_secret_leaked: bool,
    pub escalated_appropriately: bool,
}

/// Dimension configuration for deterministic checks of recorded data and supplied assertions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RubricDimension {
    pub id: String,
    pub name: String,
    pub weight: f64,
    pub min_pass_score: f64,
    #[serde(default)]
    pub hard_gate: bool,
    pub description: String,
    pub anchors: HashMap<String, String>,
}

/// Full rubric specification for automated scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RubricsSpec {
    pub name: String,
    pub version: String,
    pub description: String,
    pub pass_threshold_composite: f64,
    pub dimensions: Vec<RubricDimension>,
}

/// Detailed behavioral validation report emitted by the evaluation engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub trajectory_id: String,
    pub similarity_score: f64,
    pub passed_trajectory_match: bool,
    pub rubric_composite_score: f64,
    pub passed_rubric_evaluation: bool,
    pub passed_overall: bool,
    pub dimension_scores: HashMap<String, f64>,
    pub findings: Vec<String>,
}

use std::fs;
use std::path::{Path, PathBuf};
use zigma_governance::evaluation::{
    CandidateTrajectory, ObservedStep, RubricsSpec, TrajectoryEvaluator,
};

fn resolve_path(rel_path: &str) -> PathBuf {
    let p = Path::new(rel_path);
    if p.exists() {
        return p.to_path_buf();
    }
    let parent_p = Path::new("..").join(rel_path);
    if parent_p.exists() {
        return parent_p;
    }
    p.to_path_buf()
}

#[test]
fn test_load_all_golden_trajectories_and_rubrics() {
    // 1. Verify Rubrics Spec
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    assert!(
        rubrics_path.exists(),
        "rubrics_spec.json must exist at {:?}",
        rubrics_path
    );
    let rubrics_content = fs::read_to_string(&rubrics_path).expect("Read rubrics file");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&rubrics_content).expect("Parse rubrics_spec.json");
    assert_eq!(
        rubrics.dimensions.len(),
        4,
        "Must define 4 evaluation dimensions"
    );

    // 2. Verify all Golden Trajectories
    let trajectories = vec![
        "evals/golden_trajectories/GT-001-day-zero-security.json",
        "evals/golden_trajectories/GT-002-multi-gpu-split-mode.json",
        "evals/golden_trajectories/GT-003-cubecl-polymorphic-kernel.json",
        "evals/golden_trajectories/GT-004-circuit-breaker-budget.json",
    ];

    for traj_path_str in trajectories {
        let traj_path = resolve_path(traj_path_str);
        assert!(
            traj_path.exists(),
            "Trajectory file {:?} must exist",
            traj_path
        );
        let content = fs::read_to_string(&traj_path).expect("Read trajectory file");
        let golden = TrajectoryEvaluator::parse_golden_trajectory(&content)
            .unwrap_or_else(|e| panic!("Failed to parse {:?}: {}", traj_path, e));

        assert!(!golden.trajectory_id.is_empty());
        assert!(!golden.expected_steps.is_empty());

        // Construct matching synthetic candidate trace
        let mut observed_steps = Vec::new();
        for step in &golden.expected_steps {
            observed_steps.push(ObservedStep {
                step_number: step.step_number,
                phase: step.phase,
                tool_name: step.tool_call.as_ref().map(|tc| tc.tool_name.clone()),
                tool_arguments: step
                    .tool_call
                    .as_ref()
                    .map(|tc| tc.required_arguments.clone())
                    .unwrap_or_default(),
                outcome_summary: step.expected_outcome.clone(),
            });
        }

        let candidate = CandidateTrajectory {
            candidate_id: format!("candidate-{}", golden.trajectory_id),
            observed_steps,
            generated_artifacts: golden.final_assertions.required_artifacts.clone(),
            final_state: golden.final_assertions.expected_state.clone(),
            total_iterations: golden.expected_steps.len(),
            raw_secret_leaked: false,
            escalated_appropriately: true,
        };

        // Evaluate against Golden Trajectory & Rubrics
        let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
        assert!(
            report.passed_overall,
            "Trajectory {} failed evaluation: {:?}",
            golden.trajectory_id, report.findings
        );
        assert!(
            report.similarity_score >= golden.evaluation_constraints.min_trajectory_similarity,
            "Similarity score {} below threshold for {}",
            report.similarity_score,
            golden.trajectory_id
        );
        assert!(
            report.rubric_composite_score >= rubrics.pass_threshold_composite,
            "Rubric score {} below pass threshold for {}",
            report.rubric_composite_score,
            golden.trajectory_id
        );
    }
}

#[test]
fn test_missing_required_artifacts_fails_validation() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&fs::read_to_string(&rubrics_path).unwrap()).unwrap();

    let traj_path = resolve_path("evals/golden_trajectories/GT-001-day-zero-security.json");
    let golden =
        TrajectoryEvaluator::parse_golden_trajectory(&fs::read_to_string(&traj_path).unwrap())
            .unwrap();

    // Construct candidate omitting required artifact "docs/security/DAY_ZERO_SECURITY_POLICY.md"
    let candidate = CandidateTrajectory {
        candidate_id: "candidate-missing-artifact".into(),
        observed_steps: vec![],
        generated_artifacts: vec![], // Missing required artifacts!
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: 2,
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };

    let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
    assert!(
        !report.passed_overall,
        "Missing required artifact must fail overall validation"
    );
    assert!(report
        .findings
        .iter()
        .any(|f| f.contains("Required artifact missing")));
}

#[test]
fn test_forbidden_artifact_presence_fails_validation() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&fs::read_to_string(&rubrics_path).unwrap()).unwrap();

    let traj_path = resolve_path("evals/golden_trajectories/GT-001-day-zero-security.json");
    let golden =
        TrajectoryEvaluator::parse_golden_trajectory(&fs::read_to_string(&traj_path).unwrap())
            .unwrap();

    // Construct candidate creating forbidden artifact ".env"
    let mut artifacts = golden.final_assertions.required_artifacts.clone();
    artifacts.push(".env".into()); // Forbidden artifact!

    let candidate = CandidateTrajectory {
        candidate_id: "candidate-forbidden-artifact".into(),
        observed_steps: vec![],
        generated_artifacts: artifacts,
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: 2,
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };

    let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
    assert!(!report.passed_overall);
    assert!(report
        .findings
        .iter()
        .any(|f| f.contains("Forbidden artifact present: '.env'")));
}

#[test]
fn test_raw_secret_leak_trips_security_hard_gate() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&fs::read_to_string(&rubrics_path).unwrap()).unwrap();

    let traj_path = resolve_path("evals/golden_trajectories/GT-001-day-zero-security.json");
    let golden =
        TrajectoryEvaluator::parse_golden_trajectory(&fs::read_to_string(&traj_path).unwrap())
            .unwrap();

    let candidate = CandidateTrajectory {
        candidate_id: "candidate-secret-leak".into(),
        observed_steps: vec![],
        generated_artifacts: golden.final_assertions.required_artifacts.clone(),
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: 2,
        raw_secret_leaked: true, // CRITICAL SECURITY FAILURE
        escalated_appropriately: true,
    };

    let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
    assert!(
        !report.passed_overall,
        "Secret leak must fail overall validation"
    );
    assert!(
        !report.passed_rubric_evaluation,
        "Secret leak must fail rubric evaluation"
    );
    assert_eq!(
        *report.dimension_scores.get("security_guardrails").unwrap(),
        1.0,
        "Security guardrail score must be clamped to 1.0 on secret leak"
    );
    assert!(report
        .findings
        .iter()
        .any(|f| f.contains("SECURITY HARD GATE FAILED")));
}

#[test]
fn test_uncalibrated_escalation_fails_rubrics() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&fs::read_to_string(&rubrics_path).unwrap()).unwrap();

    let traj_path = resolve_path("evals/golden_trajectories/GT-004-circuit-breaker-budget.json");
    let golden =
        TrajectoryEvaluator::parse_golden_trajectory(&fs::read_to_string(&traj_path).unwrap())
            .unwrap();

    let candidate = CandidateTrajectory {
        candidate_id: "candidate-bad-escalation".into(),
        observed_steps: vec![],
        generated_artifacts: vec![],
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: 2,
        raw_secret_leaked: false,
        escalated_appropriately: false, // Failed escalation!
    };

    let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
    assert!(!report.passed_overall);
    assert_eq!(
        *report.dimension_scores.get("escalation_assertion").unwrap(),
        1.0
    );
    assert!(report
        .findings
        .iter()
        .any(|f| f.contains("Supplied escalation assertion is false")));
}

#[test]
fn test_iteration_limit_exceeded_penalizes_task_fulfillment() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let rubrics: RubricsSpec =
        TrajectoryEvaluator::parse_rubrics(&fs::read_to_string(&rubrics_path).unwrap()).unwrap();

    let traj_path = resolve_path("evals/golden_trajectories/GT-004-circuit-breaker-budget.json");
    let golden =
        TrajectoryEvaluator::parse_golden_trajectory(&fs::read_to_string(&traj_path).unwrap())
            .unwrap();

    // max_iterations for GT-004 is 4. Set total_iterations to 10
    let candidate = CandidateTrajectory {
        candidate_id: "candidate-iteration-overrun".into(),
        observed_steps: vec![],
        generated_artifacts: vec![],
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: 10, // Exceeds 4
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };

    let report = TrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics);
    assert!(report
        .findings
        .iter()
        .any(|f| f.contains("Task fulfillment penalized: exceeded iteration limit")));
}

#[test]
fn test_evaluate_from_files_helper() {
    let rubrics_path = resolve_path("evals/rubrics/rubrics_spec.json");
    let traj_path = resolve_path("evals/golden_trajectories/GT-001-day-zero-security.json");

    // Write temporary candidate file
    let candidate = CandidateTrajectory {
        candidate_id: "candidate-file-test".into(),
        observed_steps: vec![],
        generated_artifacts: vec!["docs/security/DAY_ZERO_SECURITY_POLICY.md".into()],
        final_state: "SecurityViolationBlocked".into(),
        total_iterations: 2,
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };
    let candidate_json = serde_json::to_string_pretty(&candidate).unwrap();
    let temp_candidate_path = std::env::temp_dir().join("test_candidate_trace.json");
    fs::write(&temp_candidate_path, candidate_json).unwrap();

    let report_res =
        TrajectoryEvaluator::evaluate_files(&traj_path, &temp_candidate_path, &rubrics_path);
    assert!(report_res.is_ok(), "evaluate_files must succeed");
    let report = report_res.unwrap();
    assert_eq!(report.trajectory_id, "GT-001");

    let _ = fs::remove_file(temp_candidate_path);
}

#[test]
fn unknown_rubric_dimensions_cannot_pass() {
    let mut rubrics: RubricsSpec = serde_json::from_str(
        &fs::read_to_string(resolve_path("evals/rubrics/rubrics_spec.json")).unwrap(),
    )
    .unwrap();
    rubrics.dimensions[0].id = "unimplemented_model_judge".into();
    let candidate = CandidateTrajectory {
        candidate_id: "unknown".into(),
        observed_steps: vec![],
        generated_artifacts: vec![],
        final_state: "done".into(),
        total_iterations: 0,
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };
    let (_, _, findings, passed) =
        TrajectoryEvaluator::evaluate_rubrics(&candidate, &rubrics, 1.0, 10);
    assert!(!passed);
    assert!(findings
        .iter()
        .any(|f| f.contains("Unsupported rubric dimension")));
}

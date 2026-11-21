# Deterministic trajectory and assertion checks

`DeterministicTrajectoryEvaluator` compares recorded phase/tool sequences,
required and forbidden arguments, final state, artifacts and iteration limits.
`TrajectoryEvaluator` remains a compatibility alias. No LLM judge is invoked.

Security and escalation flags in candidate JSON are supplied assertions, not
independent evidence of secret scanning, architectural quality or calibrated
escalation. Scores are deterministic checks of those fields. Unknown rubric IDs
fail evaluation instead of receiving arbitrary scores. Model-based judging and
sandbox guarantees require separate implementations.

Run `cargo test -p zigma-core --test behavioral_validation_test`. The CI gate tests
these deterministic checks. Golden JSON fixtures test the evaluator; they are not
proof that GPU work or external tools executed. Numerical GPU/training evidence
comes from the dedicated integration tests described in the compiler and training
documentation.

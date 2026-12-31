//! Deeply integrated Zigma Agent Engine (`context`, `watchdog`, `permissions`).
//!
//! Shared across `zigma-core`, `zigma-cli`, `zigma-node`, and `zigma-ui`.

pub mod context;
pub mod learning;
pub mod permissions;
pub mod watchdog;

pub use context::{
    collect_git_snapshot, inspect_key_specs, read_metrics_jsonl_tail, read_workspace_file,
    safe_workspace_path, search_workspace_text, summarize_telemetry, AgentContextPacket,
    FileSnippet, GitSnapshot, KeySpecsSnapshot, SearchHit, TelemetryWindowSummary,
    WorkerCapabilitySnapshot,
};
pub use learning::{
    extract_keywords, CapabilityScorecard, ContinuousLearningEngine, ContinuousLearningStats,
    ExperienceEpisode, RecordEpisodeInput, RetrievedLesson, SftExportSummary,
};
pub use permissions::{
    suggest_non_destructive_path, AgentAction, AutomationBudget, PermissionDecision,
    PermissionGate, PermissionTier,
};
pub use watchdog::{
    evaluate_telemetry_window, normalize_error_signature, run_preflight_check, AnomalyKind,
    FailureEscalationReport, PreflightConfig, PreflightReport, RepeatedFailureDetector,
    WatchdogAlert, WatchdogSeverity,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{MetricPoint, RunRow, ZirconDb};
    use std::path::PathBuf;

    fn sample_metric(step: u64, loss: f64, grad_norm: f64, step_ms: f64) -> MetricPoint {
        MetricPoint {
            step,
            tokens_seen: step * 512,
            train_loss: loss,
            val_loss: None,
            tok_per_sec: if step_ms > 0.0 {
                512_000.0 / step_ms
            } else {
                0.0
            },
            step_ms,
            lr: 1e-4,
            grad_norm,
            boundary_kib: 0.0,
            rpc_ms: 2.5,
            vram_gib: Some(4.2),
        }
    }

    #[test]
    fn context_packet_assembles_zircondb_telemetry_and_workspace_state() {
        let tmp_dir =
            std::env::temp_dir().join(format!("zigma_agent_ctx_test_{}", crate::db::now_ms()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let db = ZirconDb::open(&tmp_dir.join("test.db")).unwrap();

        let run = RunRow {
            run_id: "vlm_run_01".into(),
            pid: 1234,
            source: "cli".into(),
            status: "running".into(),
            preset: "vlm".into(),
            backend: "metal".into(),
            split_mode: "layer".into(),
            worker_endpoint: Some("10.77.0.2:50051".into()),
            data_path: "data/starter_vision".into(),
            val_data_path: None,
            checkpoint_dir: "checkpoints/vlm".into(),
            plan_path: None,
            argv_json: "[]".into(),
            max_steps: 500,
            started_at_ms: crate::db::now_ms(),
            heartbeat_ms: crate::db::now_ms(),
        };
        db.register_run(&run).unwrap();
        db.insert_metric("vlm_run_01", &sample_metric(1, 5.2, 1.1, 120.0))
            .unwrap();
        db.insert_metric("vlm_run_01", &sample_metric(2, 4.1, 0.9, 118.0))
            .unwrap();

        let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let worker = WorkerCapabilitySnapshot {
            endpoint: Some("10.77.0.2:50051".into()),
            reachable: true,
            arch: Some("sm_61".into()),
            native_bf16: Some(false),
            vram_mib: Some(8192),
            free_vram_mib: Some(7400),
            rpc_token_configured: true,
            allowed_model_dir_configured: true,
            probed_at_ms: Some(crate::db::now_ms()),
            notes: Vec::new(),
        };

        let pkt = AgentContextPacket::assemble(
            &ws,
            Some(&db),
            Some("vlm_run_01"),
            worker,
            vec!["step 2 minor warning".into()],
            &["Cargo.toml"],
        );
        assert_eq!(
            pkt.active_run.as_ref().map(|r| r.run_id.as_str()),
            Some("vlm_run_01")
        );
        let summary = pkt.telemetry_summary.as_ref().expect("summary present");
        assert_eq!(summary.sample_count, 2);
        assert_eq!(summary.latest_step, 2);
        assert!((summary.latest_loss.unwrap_or(0.0) - 4.1).abs() < 1e-6);
        assert!(!pkt.key_specs.proto_rpcs.is_empty());
        assert_eq!(pkt.relevant_files.len(), 1);
        let md = pkt.to_prompt_markdown();
        assert!(md.contains("vlm_run_01"));
        assert!(md.contains("sm_61"));
        assert!(md.contains("probed "));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn watchdog_detects_nan_loss_spike_step_regression_and_pascal_preflight() {
        // 1. NaN critical alert
        let nan_pts = vec![
            sample_metric(1, 3.0, 1.0, 100.0),
            sample_metric(2, f64::NAN, 1.0, 100.0),
        ];
        let alerts = evaluate_telemetry_window(&nan_pts);
        assert!(alerts
            .iter()
            .any(|a| a.kind == AnomalyKind::NonFiniteMetric
                && a.severity == WatchdogSeverity::Critical));

        // 2. Sustained loss spike + step-time regression + grad norm jump
        let spike_pts = vec![
            sample_metric(1, 2.0, 1.0, 100.0),
            sample_metric(2, 1.9, 1.1, 102.0),
            sample_metric(3, 1.8, 1.0, 101.0),
            sample_metric(4, 1.85, 0.9, 100.0),
            sample_metric(5, 4.9, 12.0, 320.0),
            sample_metric(6, 5.4, 85.0, 340.0),
        ];
        let spike_alerts = evaluate_telemetry_window(&spike_pts);
        assert!(spike_alerts
            .iter()
            .any(|a| a.kind == AnomalyKind::LossSpike));
        assert!(spike_alerts
            .iter()
            .any(|a| a.kind == AnomalyKind::GradNormJump));
        assert!(spike_alerts
            .iter()
            .any(|a| a.kind == AnomalyKind::StepTimeRegression));

        // 3. Pre-flight Pascal sm_61 SDXL guardrail
        let pf = run_preflight_check(&PreflightConfig {
            run_kind: "image_lora".into(),
            model_path: None,
            dataset_path: None,
            output_path: None,
            is_sdxl: true,
            base_storage_f16: false,
            allow_cuda_sdxl: false,
            learning_rate: 1e-4,
            grad_clip_norm: 1.0,
            micro_batches: 1,
            resolution: Some(512),
            worker: Some(WorkerCapabilitySnapshot {
                endpoint: Some("10.77.0.2:50051".into()),
                reachable: true,
                arch: Some("sm_61".into()),
                native_bf16: Some(false),
                vram_mib: Some(8192),
                free_vram_mib: Some(7200),
                rpc_token_configured: false,
                allowed_model_dir_configured: true,
                probed_at_ms: Some(crate::db::now_ms()),
                notes: Vec::new(),
            }),
        });
        assert!(!pf.passed);
        assert!(pf.alerts.iter().any(|a| a.title.contains("SDXL guardrail")));
        assert!(pf
            .alerts
            .iter()
            .any(|a| a.title.contains("FP16 frozen storage")));
    }

    #[test]
    fn repeated_failure_detector_escalates_on_normalized_repeats() {
        let mut det = RepeatedFailureDetector::new(2);
        assert!(det
            .record_failure("train_lora", "CUDA OOM at step 14 (alloc 512 MiB)", None)
            .is_none());
        let report = det
            .record_failure("train_lora", "CUDA OOM at step 29 (alloc 528 MiB)", None)
            .expect("second identical normalized failure should escalate");
        assert_eq!(report.consecutive_count, 2);
        assert!(report.diagnosis.contains("OOM"));
        assert!(!report.fix_options.is_empty());

        det.record_success("train_lora");
        assert!(det
            .record_failure("train_lora", "CUDA OOM at step 1 (alloc 512 MiB)", None)
            .is_none());
    }

    #[test]
    fn permission_gate_enforces_tier1_tier2_and_tier3_boundaries() {
        let gate = PermissionGate::new(AutomationBudget {
            allow_tier2_auto: false,
            max_steps_per_run: 250,
            max_retries: 2,
            retries_used: 0,
        });

        // Tier 1: always allowed
        assert_eq!(
            gate.evaluate(&AgentAction::GitInspect, false),
            PermissionDecision::Allowed
        );
        assert_eq!(
            gate.evaluate(&AgentAction::QueryZirconDb, false),
            PermissionDecision::Allowed
        );

        // Tier 2: needs approval when allow_tier2_auto == false; allowed when approved
        let run_action = AgentAction::StartTrainingRun {
            preset: "image_lora".into(),
            steps: 100,
            output_path: Some(PathBuf::from(
                "/tmp/nonexistent_zigma_lora_99999.safetensors",
            )),
        };
        assert!(matches!(
            gate.evaluate(&run_action, false),
            PermissionDecision::NeedsApproval {
                tier: PermissionTier::Tier2BoundedAutomation,
                ..
            }
        ));
        assert_eq!(
            gate.evaluate(&run_action, true),
            PermissionDecision::Allowed
        );

        // Tier 3: always requires explicit approval
        let del = AgentAction::DeleteCheckpoint {
            path: PathBuf::from("checkpoints/old.zigma"),
        };
        assert!(matches!(
            gate.evaluate(&del, false),
            PermissionDecision::NeedsApproval {
                tier: PermissionTier::Tier3Destructive,
                ..
            }
        ));
        assert_eq!(gate.evaluate(&del, true), PermissionDecision::Allowed);
    }

    #[test]
    fn symlink_escape_rejected_and_nonexistent_child_handled_safely() {
        let base =
            std::env::temp_dir().join(format!("zigma_agent_jail_test_{}", crate::db::now_ms()));
        let ws = base.join("ws");
        let ext = base.join("external");
        std::fs::create_dir_all(ws.join("sub")).unwrap();
        std::fs::create_dir_all(&ext).unwrap();
        let secret = ext.join("secret.txt");
        std::fs::write(&secret, "TOP_SECRET_MARKER").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret, ws.join("escape_link.txt")).unwrap();
            assert!(
                safe_workspace_path(&ws, "escape_link.txt").is_err(),
                "symlink pointing outside workspace must be rejected"
            );
            let hits = search_workspace_text(&ws, "TOP_SECRET_MARKER", 10).unwrap();
            assert!(
                hits.is_empty(),
                "workspace search must not follow escaping symlinks"
            );
        }

        // Non-existent child inside existing subdir is allowed
        let new_file = safe_workspace_path(&ws, "sub/new_artifact.safetensors").unwrap();
        assert!(new_file.ends_with("sub/new_artifact.safetensors"));

        // Non-existent traversal path is rejected
        assert!(safe_workspace_path(&ws, "sub/../../external/new.txt").is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn truncated_metrics_jsonl_and_sparse_eval_rows_parsed_cleanly() {
        let path =
            std::env::temp_dir().join(format!("zigma_metrics_tail_{}.jsonl", crate::db::now_ms()));
        let content = concat!(
            "{\"step\": 1, \"train_loss\": 4.2, \"step_time_ms\": 115.0, \"lr\": 0.0001}\n",
            "{\"step\": 2, \"val_loss\": 3.9}\n",
            "{\"step\": 3, \"train_loss\": 3.5, \"grad_norm\": 1.2, \"step_ms\": 110.0}\n",
            "{\"step\": 4, \"train_lo"
        );
        std::fs::write(&path, content).unwrap();

        let pts = read_metrics_jsonl_tail(&path, 10);
        assert_eq!(pts.len(), 3, "truncated trailing line should be skipped");
        assert!((pts[0].step_ms - 115.0).abs() < 1e-6);
        assert!(
            pts[1].train_loss.is_finite(),
            "sparse eval-only row must not inject NaN train_loss"
        );
        assert_eq!(pts[1].val_loss, Some(3.9));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn non_finite_metrics_flagged_and_serialized_to_strict_json() {
        let pts = vec![
            sample_metric(1, 3.0, 1.0, 100.0),
            sample_metric(2, f64::NAN, 1.0, 100.0),
            sample_metric(3, f64::INFINITY, 2.0, 105.0),
        ];
        let summary = summarize_telemetry(&pts).unwrap();
        assert_eq!(summary.non_finite_count, 2);
        assert_eq!(summary.non_finite_steps, vec![2, 3]);
        assert_eq!(summary.min_loss, Some(3.0));

        let pkt = AgentContextPacket {
            generated_at_ms: crate::db::now_ms(),
            workspace_root: ".".into(),
            telemetry_window: pts,
            telemetry_summary: Some(summary),
            ..Default::default()
        };
        let json = pkt.to_safe_json_pretty().expect("safe JSON must succeed");
        let parsed: serde_json::Value =
            serde_json::from_str(&json).expect("output must be strict valid JSON");
        assert_eq!(
            parsed["telemetry_summary"]["non_finite_count"].as_u64(),
            Some(2)
        );
        assert!(pkt.to_prompt_markdown().contains("NON-FINITE"));
    }

    #[test]
    fn repeated_failure_detector_requires_consecutive_repeats_and_scopes_runs() {
        let mut det = RepeatedFailureDetector::new(2);
        assert!(det
            .record_failure("train::run_a", "CUDA OOM step 1", None)
            .is_none());
        // Different error breaks consecutive streak
        assert!(det
            .record_failure("train::run_a", "RPC timeout step 2", None)
            .is_none());
        assert!(det
            .record_failure("train::run_a", "CUDA OOM step 3", None)
            .is_none());
        // Second consecutive OOM triggers escalation
        let esc = det
            .record_failure("train::run_a", "CUDA OOM step 4", None)
            .expect("2nd consecutive identical failure must escalate");
        assert_eq!(esc.consecutive_count, 2);
        // Unrelated run scope is unaffected
        assert!(det
            .record_failure("train::run_b", "CUDA OOM step 1", None)
            .is_none());
    }

    #[test]
    fn suggest_non_destructive_path_skips_occupied_versions_and_remote_model_is_info() {
        let dir =
            std::env::temp_dir().join(format!("zigma_nondestructive_{}", crate::db::now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("lora.safetensors");
        let v2 = dir.join("lora_v2.safetensors");
        std::fs::write(&base, b"1").unwrap();
        std::fs::write(&v2, b"2").unwrap();
        let next = suggest_non_destructive_path(&base);
        assert_eq!(next, dir.join("lora_v3.safetensors"));

        let pf = run_preflight_check(&PreflightConfig {
            run_kind: "image_lora".into(),
            model_path: Some(PathBuf::from("/remote/only/model.safetensors")),
            learning_rate: 1e-4,
            grad_clip_norm: 1.0,
            base_storage_f16: true,
            worker: Some(WorkerCapabilitySnapshot {
                endpoint: Some("http://10.77.0.2:50051".into()),
                reachable: true,
                rpc_token_configured: true,
                probed_at_ms: Some(crate::db::now_ms()),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(
            pf.passed,
            "remote worker model path should be Info, not Critical"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

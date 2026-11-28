use crate::commands::plan::validate_plan_link_budget;
use crate::commands::probe::error_metrics;
use crate::telemetry::{normalize_sha256_digest, verify_dataset_sha256};
use zigma_core::compute::{
    GpuDevice, InterconnectLink, InterconnectTopology, InterconnectType, ModelSpec,
    MultiGpuPlanner, SplitMode,
};

#[test]
fn reports_kernel_error_metrics() {
    let (max_abs, mean_abs, relative_l2) = error_metrics(&[1.0, 3.0], &[1.0, 2.0]);
    assert!((max_abs - 1.0).abs() < 1e-12);
    assert!((mean_abs - 0.5).abs() < 1e-12);
    assert!((relative_l2 - (1.0f64 / 5.0f64.sqrt())).abs() < 1e-12);
}

#[test]
fn rejects_live_link_below_plan_budget() {
    let mut topology =
        InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
    topology.insert_link(
        InterconnectLink::new(0, 1, InterconnectType::HostBridge)
            .with_bandwidth(1.0)
            .with_latency_us(1_000.0)
            .with_p2p(false),
    );
    topology.insert_link(
        InterconnectLink::new(1, 0, InterconnectType::HostBridge)
            .with_bandwidth(1.0)
            .with_latency_us(1_000.0)
            .with_p2p(false),
    );
    let devices = vec![
        GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
        GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
    ];
    let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
    let plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        None,
        None,
    )
    .expect("plan");
    assert!(validate_plan_link_budget(&plan, 500.0, 2.0).is_err());
    assert!(validate_plan_link_budget(&plan, 7_900.0, 2.0).is_err());
    assert!(validate_plan_link_budget(&plan, 8_100.0, 1.0).is_ok());
}

#[test]
fn verify_expected_data_sha256_accepts_match_and_rejects_mismatch_or_bad_hex() {
    let temp_file = std::env::temp_dir().join(format!("zigma_cli_sha_{}.txt", std::process::id()));
    std::fs::write(&temp_file, b"zigma deterministic dataset check").unwrap();

    let actual = zigma_core::training::try_file_identity(&temp_file).unwrap();
    let bare_hex = actual.strip_prefix("sha256:").unwrap().to_ascii_uppercase();
    assert_eq!(normalize_sha256_digest(&bare_hex).unwrap(), actual);
    assert_eq!(verify_dataset_sha256(&temp_file, &actual).unwrap(), actual);
    assert_eq!(
        verify_dataset_sha256(&temp_file, &bare_hex).unwrap(),
        actual
    );

    assert!(verify_dataset_sha256(&temp_file, &"0".repeat(64)).is_err());
    assert!(verify_dataset_sha256(&temp_file, "not-a-hex-digest").is_err());

    let _ = std::fs::remove_file(&temp_file);
}

#[test]
fn validate_and_resolve_plan_lora_enforces_plan_mode_and_presence() {
    use crate::commands::validate_and_resolve_plan_lora;
    use zigma_core::compute::{LoraAdapter, LoraApplyMode, LoraPatch};

    let topology = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
    let devices = vec![
        GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
        GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
    ];
    let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
    let adapter = LoraAdapter::new("adapter".to_string(), 2, 4.0, vec!["q_proj".to_string()]);

    let runtime_plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        Some(&adapter),
        Some(LoraApplyMode::Runtime),
    )
    .expect("runtime plan");

    assert!(validate_and_resolve_plan_lora(Some(&runtime_plan), None, false).is_err());

    let patch_file =
        std::env::temp_dir().join(format!("zigma_cli_lora_{}.json", std::process::id()));
    let patches = vec![LoraPatch {
        tensor_name: "layer_0.attn.w_q".to_string(),
        input_dim: 4,
        output_dim: 4,
        rank: 2,
        a: vec![0.1; 8],
        b: vec![0.2; 8],
        scale: 2.0,
    }];
    std::fs::write(&patch_file, serde_json::to_vec(&patches).unwrap()).unwrap();

    assert!(validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), true).is_err());
    let (static_gen, runtime_gen, _) =
        validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), false)
            .expect("runtime lora generate");
    assert!(static_gen.is_empty());
    assert_eq!(runtime_gen.len(), 1);

    let immediate_plan = MultiGpuPlanner::plan(
        SplitMode::Layer,
        &devices,
        &topology,
        &model,
        1,
        8,
        None,
        Some(&adapter),
        Some(LoraApplyMode::Immediately),
    )
    .expect("immediate plan");

    let (static_train, runtime_train, _) =
        validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), true)
            .expect("immediate lora train");
    assert_eq!(static_train.len(), 1);
    assert!(runtime_train.is_empty());

    let (static_imm_gen, runtime_imm_gen, _) =
        validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), false)
            .expect("immediate lora generate");
    assert_eq!(static_imm_gen.len(), 1);
    assert!(runtime_imm_gen.is_empty());

    let _ = std::fs::remove_file(&patch_file);
}

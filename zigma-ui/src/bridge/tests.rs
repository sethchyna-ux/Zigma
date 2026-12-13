use super::checkpoints::{
    decode_hex, extract_json_string, scan_checkpoints, upsert_checkpoint_cache,
};
use super::format_adapter_summary;
use super::probes::normalize_worker_endpoint;
use zigma_core::compute::GpuAdapterSummary;

#[test]
fn normalizes_worker_endpoints_with_and_without_scheme() {
    assert_eq!(
        normalize_worker_endpoint("10.77.0.2:50051"),
        ("http://10.77.0.2:50051".into(), "10.77.0.2:50051".into())
    );
    assert_eq!(
        normalize_worker_endpoint("  http://10.77.0.2:50051/  "),
        ("http://10.77.0.2:50051".into(), "10.77.0.2:50051".into())
    );
    assert_eq!(
        normalize_worker_endpoint("https://worker.local:50051/"),
        (
            "https://worker.local:50051".into(),
            "worker.local:50051".into()
        )
    );
}

#[test]
fn formats_apple_silicon_unified_gpu_without_zero_pci_noise() {
    let apple = GpuAdapterSummary {
        name: "Apple M4".into(),
        vendor: 0,
        device: 0,
        device_type: "IntegratedGpu".into(),
        driver: String::new(),
        backend: "Metal".into(),
    };
    let summary = format_adapter_summary(&apple, Some(16.0));
    assert!(summary.contains("Apple M4 | Metal (Unified GPU)"));
    assert!(summary.contains("16.0 GiB total (~12.0 GiB Metal budget)"));
    assert!(!summary.contains("0x0000"));
}

#[test]
fn formats_discrete_gpu_with_pci_ids() {
    let nvidia = GpuAdapterSummary {
        name: "NVIDIA GeForce GTX 1070".into(),
        vendor: 0x10de,
        device: 0x1b81,
        device_type: "DiscreteGpu".into(),
        driver: "NVIDIA".into(),
        backend: "Vulkan".into(),
    };
    let summary = format_adapter_summary(&nvidia, Some(32.0));
    assert!(summary.contains("PCI 10de:1b81"));
    assert!(summary.contains("System RAM: 32.0 GiB"));
}

#[test]
fn scans_real_or_mock_checkpoint_metadata_without_deserializing_weights() {
    if let Some(real_dir) = std::env::var_os("ZIGMA_TEST_CHECKPOINT_DIR")
        .map(std::path::PathBuf::from)
        .filter(|d| d.is_dir())
    {
        let scanned = scan_checkpoints(&real_dir).expect("scan checkpoints");
        assert!(!scanned.is_empty(), "Expected to discover real checkpoints");
        for ckpt in &scanned {
            assert!(ckpt.step >= 1500);
            assert!(ckpt.loss > 0.0);
            assert!(ckpt.bytes > 1_000_000);
        }
    } else {
        let temp_dir = std::env::temp_dir().join(format!(
            "zigma-ui-scan-{}-{}",
            std::process::id(),
            zigma_core::db::now_ms()
        ));
        let manager = zigma_core::training::CheckpointManager::new(&temp_dir).expect("mgr");
        let mut weights = std::collections::HashMap::new();
        weights.insert("token_embeddings".to_string(), vec![0.25f32; 16]);
        let ckpt = zigma_core::training::TrainingCheckpoint {
            resume: Default::default(),
            step: 1500,
            epoch: 1,
            loss: 2.5,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: zigma_core::training::TransformerConfig::micro_config(),
            weights,
            optimizer_m: std::collections::HashMap::new(),
            optimizer_v: std::collections::HashMap::new(),
            timestamp_utc: "2026-11-19T00:00:00Z".into(),
        };
        manager.save(&ckpt).expect("save mock ckpt");
        let scanned = scan_checkpoints(&temp_dir).expect("scan mock checkpoints");
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].step, 1500);
        assert!((scanned[0].loss - 2.5).abs() < 1e-4);
        assert!(scanned[0].verified_ok);

        // Flip 1 tensor byte inside the .zbin sidecar and verify scan & cache reflect failure.
        let step_dir = temp_dir.join("step_00001500");
        let meta = zigma_core::training::CheckpointManager::load_metadata(&step_dir)
            .expect("load metadata");
        let zbin_path = step_dir.join(meta.tensors_file.expect("tensors file"));
        let mut raw = std::fs::read(&zbin_path).expect("read .zbin");
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        std::fs::write(&zbin_path, raw).expect("write tampered .zbin");

        let tampered = scan_checkpoints(&temp_dir).expect("rescan tampered");
        assert_eq!(tampered.len(), 1);
        assert!(!tampered[0].verified_ok);
        assert!(tampered[0]
            .verification_detail
            .as_deref()
            .is_some_and(|d| d.contains("SHA-256 mismatch")));

        if let Ok(db) = zigma_core::db::ZirconDb::open_workspace(&temp_dir) {
            upsert_checkpoint_cache(&db, &tampered[0]);
            let cached = db.list_cached_checkpoints(10).expect("list cached");
            assert_eq!(cached.len(), 1);
            assert!(!cached[0].verified_ok);
        }
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}

#[test]
fn extract_json_string_handles_null_and_escapes() {
    let src = r#"{"execution_plan_hash": null, "next_key": "value", "escaped": "a\"b\\c"}"#;
    assert_eq!(extract_json_string(src, "\"execution_plan_hash\":"), None);
    assert_eq!(
        extract_json_string(src, "\"next_key\":").as_deref(),
        Some("value")
    );
    assert_eq!(
        extract_json_string(src, "\"escaped\":").as_deref(),
        Some(r#"a"b\c"#)
    );
}

#[test]
fn decode_hex_rejects_multibyte_utf8_without_panic() {
    assert!(decode_hex("aéa").is_err());
    assert!(decode_hex("🔑").is_err());
}

#[cfg(unix)]
#[test]
fn validate_signal_pid_rejects_zero_and_overflow_values() {
    assert!(super::validate_signal_pid(0).is_err());
    assert!(super::validate_signal_pid((i32::MAX as u32) + 1).is_err());
    assert!(super::validate_signal_pid(u32::MAX).is_err());
    assert!(super::send_unix_signal(0, libc::SIGTERM).is_err());
    assert!(super::send_unix_signal(u32::MAX, libc::SIGTERM).is_err());

    assert_eq!(super::validate_signal_pid(1).expect("pid 1"), 1);
    assert_eq!(super::validate_signal_pid(4242).expect("pid 4242"), 4242);
    assert_eq!(
        super::validate_signal_pid(i32::MAX as u32).expect("pid i32::MAX"),
        i32::MAX
    );
}

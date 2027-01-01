use super::codec::{
    encode_snapshot, pack_f32_to_bf16_bytes, pack_weights_bin, unpack_bf16_bytes_to_f32,
    unpack_weights_bin,
};
use super::diffusion_worker::{read_worker_frame, resolve_worker_safetensors_path};
use super::service::blocking_worker_rpc;
use super::*;
use crate::training::model::TransformerConfig;
use std::collections::HashMap;
use tonic::Status;

#[tokio::test(flavor = "current_thread")]
async fn blocking_training_keeps_the_rpc_runtime_responsive() {
    let (send, receive) = std::sync::mpsc::channel();
    let task = tokio::spawn(blocking_worker_rpc(async move {
        receive
            .recv_timeout(std::time::Duration::from_secs(1))
            .map_err(|e| Status::internal(e.to_string()))
    }));
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    send.send(())
        .expect("RPC runtime must run while GPU work blocks");
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn blocking_worker_rpc_pins_all_calls_to_one_os_thread() {
    let mut ids = Vec::new();
    for _ in 0..8 {
        let tid = blocking_worker_rpc(async { Ok(std::thread::current().id()) })
            .await
            .expect("worker rpc");
        ids.push(tid);
    }
    let first = ids[0];
    assert!(
        ids.iter().all(|&id| id == first),
        "all GPU worker RPCs must run on one stable OS thread for CubeCL StreamId affinity"
    );
}

#[test]
fn test_heterogeneous_pipeline_layer_partitioning() {
    let mac = NodeHardwareProfile::mac_apple_silicon("node-mac-m2", 32);
    let arch = NodeHardwareProfile::arch_linux_nvidia("node-arch-rtx4090", 24);

    let spec = DistributedTrainingSpec::new_mac_and_arch_nvidia(
        mac,
        arch,
        12, // 12-layer transformer
        "http://192.168.1.100:50051",
    );

    assert!(spec.stage_split_layer > 0);
    assert!(spec.stage_split_layer < 12);

    match spec.mac_role() {
        TrainingNodeRole::MacCoordinator { stage_layers } => {
            assert_eq!(stage_layers.start, 0);
            assert_eq!(stage_layers.end, spec.stage_split_layer);
        }
        _ => panic!("Expected MacCoordinator"),
    }

    match spec.arch_role() {
        TrainingNodeRole::ArchComputeWorker { stage_layers } => {
            assert_eq!(stage_layers.start, spec.stage_split_layer);
            assert_eq!(stage_layers.end, 12);
        }
        _ => panic!("Expected ArchComputeWorker"),
    }
}

#[tokio::test]
async fn test_grpc_distributed_training_handshake_and_step() {
    use tonic::transport::Server;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("Bind ephemeral port");
    let local_addr = listener.local_addr().expect("Get local addr");
    drop(listener);

    let test_checkpoint_dir =
        std::env::temp_dir().join(format!("zigma-rpc-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&test_checkpoint_dir).expect("Create temp checkpoint root");

    let server_endpoint = format!("http://{}", local_addr);
    let worker_service = DistributedTrainingWorkerService::new("arch-test-node")
        .with_allowed_model_dirs(vec![test_checkpoint_dir.clone()]);

    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(DistributedTrainingServiceServer::new(worker_service))
            .serve(local_addr)
            .await;
    });

    // Give the listener time to accept incoming connections
    let mut connected = false;
    let mut client = None;
    for _ in 0..20 {
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
        if let Ok(c) = DistributedCoordinatorClient::connect(server_endpoint.clone()).await {
            client = Some(c);
            connected = true;
            break;
        }
    }
    assert!(connected, "Failed to connect to ephemeral test worker");
    let mut client = client.unwrap();
    let probe_payload = vec![0xA5_u8; 4096];
    let probe = client
        .probe_worker_payload(&probe_payload)
        .await
        .expect("Probe worker");
    assert_eq!(probe.payload, probe_payload);
    assert_eq!(probe.node_id, "arch-test-node");

    let cfg = TransformerConfig::micro_config();
    let init_resp = client
        .init_session("test-session-1", &cfg, 1, 2, 1e-3, 0.01, None)
        .await
        .expect("Init session");

    assert!(init_resp.ready);
    assert_eq!(init_resp.allocated_layers, 1);

    // Run step
    let seq_len = 16;
    let activations = vec![0.5f32; seq_len * cfg.d_model];
    let targets = vec![3u32; seq_len];
    let eval_activations = activations.clone();
    let eval_targets = targets.clone();

    let (loss, grad_activations) = client
        .step_pipeline(
            "test-session-1",
            0,
            seq_len,
            cfg.d_model,
            activations,
            targets,
            false,
        )
        .await
        .expect("Pipeline step");

    assert!(loss > 0.0);
    assert_eq!(grad_activations.len(), seq_len * cfg.d_model);
    let partial = client
        .tensor_parallel_matmul(
            "test-session-1",
            0,
            2,
            4,
            3,
            0,
            2,
            vec![1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 3.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .await
        .expect("Tensor-parallel worker partial");
    assert_eq!(partial, vec![9.0, 12.0, 15.0, 6.0, 9.0, 12.0]);
    let reduced = client
        .tensor_parallel_matmul_with_worker_shard(
            "test-session-1",
            0,
            &[1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 3.0],
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            2,
            4,
            3,
            &[0.5, 0.5],
            1,
        )
        .await
        .expect("two-party tensor-parallel all-reduce");
    assert_eq!(reduced, vec![70.0, 80.0, 90.0, 36.0, 42.0, 48.0]);
    let commit = client
        .commit_pipeline_gradients("test-session-1", 0)
        .await
        .expect("Commit accumulated gradients");
    assert!(commit.success);
    assert_eq!(commit.step, 1);
    let eval_loss = client
        .evaluate_pipeline(
            "test-session-1",
            1,
            seq_len,
            cfg.d_model,
            eval_activations,
            eval_targets,
        )
        .await
        .expect("Distributed evaluation");
    assert!(eval_loss.is_finite() && eval_loss > 0.0);

    // Checkpoint
    let ckpt_resp = client
        .save_checkpoint("test-session-1", 1, test_checkpoint_dir.to_str().unwrap())
        .await
        .expect("Save checkpoint");
    assert!(ckpt_resp.success);

    // Stream checkpoint directly to file and verify exact parity with in-memory stream
    let streamed_mem = client
        .stream_checkpoint_snapshot("test-session-1", 1)
        .await
        .expect("Stream checkpoint to memory");
    let streamed_file_path = test_checkpoint_dir.join("streamed.zgs2");
    let (streamed_len, streamed_hash) = client
        .stream_checkpoint_snapshot_to_file("test-session-1", 1, &streamed_file_path)
        .await
        .expect("Stream checkpoint to file");
    let file_bytes = std::fs::read(&streamed_file_path).expect("Read streamed file");
    assert_eq!(streamed_len, streamed_mem.len() as u64);
    assert_eq!(file_bytes, streamed_mem);
    let expected_hash = format!(
        "sha256:{:x}",
        <sha2::Sha256 as sha2::Digest>::digest(&streamed_mem)
    );
    assert_eq!(streamed_hash, expected_hash);
    let (hdr, extracted_w) = read_snapshot_header_and_weights_from_file(&streamed_file_path)
        .expect("Read header and weights from streamed snapshot");
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.step, 1);
    assert!(!extracted_w.is_empty());

    // Terminate
    let term_ok = client
        .terminate_session("test-session-1")
        .await
        .expect("Terminate session");
    assert!(term_ok);
    std::fs::remove_dir_all(test_checkpoint_dir).unwrap();
}

#[test]
fn test_pack_unpack_weights_bin_alignment() {
    let mut original = HashMap::new();
    original.insert(
        "layer_0.attn.wq".to_string(),
        vec![1.0f32, 2.5, -3.25, 4.125],
    );
    original.insert("ln_f.weight".to_string(), vec![0.5f32, -0.5]);

    let packed = pack_weights_bin(&original);

    // Test normal unpacking
    let unpacked = unpack_weights_bin(&packed);
    assert_eq!(unpacked, original);

    // Test unaligned unpacking (shift packed buffer into an odd offset)
    let mut unaligned_buffer = vec![0u8; packed.len() + 3];
    unaligned_buffer[1..1 + packed.len()].copy_from_slice(&packed);
    let unaligned_slice = &unaligned_buffer[1..1 + packed.len()];

    let unpacked_unaligned = unpack_weights_bin(unaligned_slice);
    assert_eq!(unpacked_unaligned, original);
}

#[test]
fn encoded_snapshots_are_stable_for_manifest_hashing() {
    let mut first = HashMap::new();
    first.insert("z.weight".into(), vec![3.0]);
    first.insert("a.weight".into(), vec![1.0, 2.0]);
    let mut second = HashMap::new();
    second.insert("a.weight".into(), vec![1.0, 2.0]);
    second.insert("z.weight".into(), vec![3.0]);
    let snapshot = |weights| crate::training::checkpoint::WorkerSnapshot {
        version: 2,
        step: 4,
        start_layer: 1,
        end_layer: 2,
        config: TransformerConfig::micro_config(),
        weights,
        optimizer_m: HashMap::new(),
        optimizer_v: HashMap::new(),
        trainer: crate::training::trainer::TrainerConfig::default(),
    };
    assert_eq!(
        encode_snapshot(&snapshot(first)).expect("encode first"),
        encode_snapshot(&snapshot(second)).expect("encode second")
    );

    let snap = snapshot(HashMap::from([
        ("a.weight".into(), vec![1.0, 2.0]),
        ("z.weight".into(), vec![3.0]),
    ]));
    let expected = encode_snapshot(&snap).expect("encode snap");
    let mut streamed = Vec::new();
    let written = encode_snapshot_to_writer(&mut streamed, &snap).expect("stream encode");
    assert_eq!(written, expected.len() as u64);
    assert_eq!(streamed, expected);
    assert_eq!(
        hash_snapshot(&snap).expect("hash snap"),
        format!(
            "sha256:{:x}",
            <sha2::Sha256 as sha2::Digest>::digest(&expected)
        )
    );

    // Trailing bytes must be rejected by read_snapshot_header_and_weights_from_file
    let tmp_path =
        std::env::temp_dir().join(format!("zigma-snap-trailing-{}.zgs2", uuid::Uuid::new_v4()));
    let mut corrupted = expected;
    corrupted.push(0xAA);
    std::fs::write(&tmp_path, &corrupted).expect("write corrupted snap");
    let err =
        read_snapshot_header_and_weights_from_file(&tmp_path).expect_err("trailing byte must fail");
    assert!(err.contains("trailing snapshot data"));
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_bf16_boundary_quantization_roundtrip() {
    let original = vec![
        0.0f32,
        1.0,
        -1.0,
        0.5,
        std::f32::consts::PI,
        -0.0078125,
        42.0,
    ];
    let packed = pack_f32_to_bf16_bytes(&original);
    assert_eq!(packed.len(), original.len() * 2);
    let unpacked = unpack_bf16_bytes_to_f32(&packed);
    assert_eq!(unpacked.len(), original.len());
    for (&orig, &unp) in original.iter().zip(unpacked.iter()) {
        let diff = (orig - unp).abs();
        // bf16 has 8 bits of significand (relative precision ~ 1/256 ≈ 0.0039)
        assert!(
            diff < 0.05 * orig.abs().max(1.0),
            "orig={orig}, unp={unp}, diff={diff}"
        );
    }
}

#[tokio::test]
async fn worker_accepts_unauthenticated_requests() {
    use tonic::transport::Server;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("Bind ephemeral port");
    let local_addr = listener.local_addr().expect("Get local addr");
    drop(listener);

    let endpoint = format!("http://{local_addr}");
    let service = DistributedTrainingWorkerService::new("unauthenticated-test-node");

    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(DistributedTrainingServiceServer::new(service))
            .serve(local_addr)
            .await;
    });

    let mut client = None;
    for _ in 0..20 {
        tokio::time::sleep(tokio::time::Duration::from_millis(25)).await;
        if let Ok(c) = DistributedCoordinatorClient::connect(&endpoint).await {
            client = Some(c);
            break;
        }
    }
    let mut client = client.expect("connect unauthenticated client");
    let ok = client
        .probe_worker()
        .await
        .expect("unauthenticated probe succeeds");
    assert_eq!(ok.node_id, "unauthenticated-test-node");
}

#[test]
fn resolve_worker_safetensors_path_enforces_allowlist_and_extension() {
    let root = std::env::temp_dir().join(format!("zigma-allowlist-{}", uuid::Uuid::new_v4()));
    let allowed_dir = root.join("models");
    let outside_dir = root.join("outside");
    std::fs::create_dir_all(&allowed_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let valid_file = allowed_dir.join("valid.safetensors");
    let wrong_ext = allowed_dir.join("notes.txt");
    let outside_file = outside_dir.join("escape.safetensors");
    std::fs::write(&valid_file, b"ok").unwrap();
    std::fs::write(&wrong_ext, b"no").unwrap();
    std::fs::write(&outside_file, b"no").unwrap();

    let allowlist = vec![allowed_dir.clone()];
    assert!(resolve_worker_safetensors_path("/etc/passwd", &allowlist).is_none());
    assert!(resolve_worker_safetensors_path("../outside/escape.safetensors", &allowlist).is_none());
    assert!(resolve_worker_safetensors_path(outside_file.to_str().unwrap(), &allowlist).is_none());
    assert!(resolve_worker_safetensors_path("notes.txt", &allowlist).is_none());
    assert!(resolve_worker_safetensors_path(wrong_ext.to_str().unwrap(), &allowlist).is_none());

    let expected = std::fs::canonicalize(&valid_file).unwrap();
    assert_eq!(
        resolve_worker_safetensors_path("valid.safetensors", &allowlist),
        Some(expected.clone())
    );
    assert_eq!(
        resolve_worker_safetensors_path(valid_file.to_str().unwrap(), &allowlist),
        Some(expected)
    );

    let workspace_allowlist = vec![root.clone()];
    assert_eq!(
        resolve_worker_safetensors_path("models/valid.safetensors", &workspace_allowlist),
        Some(std::fs::canonicalize(&valid_file).unwrap())
    );

    let absolute_reference = root
        .join("models")
        .join("nested")
        .join("adapter.safetensors");
    assert_eq!(
        logical_worker_asset_reference(&absolute_reference),
        "models/nested/adapter.safetensors"
    );
    assert_eq!(
        logical_worker_asset_reference(std::path::Path::new("models/valid.safetensors")),
        "models/valid.safetensors"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn read_worker_frame_rejects_oversized_frame_without_allocating() {
    let oversized_len = (128u32 * 1024 * 1024).to_le_bytes();
    let mut cursor = std::io::Cursor::new(&oversized_len);
    let err = read_worker_frame(&mut cursor).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn bf16_roundtrip_preserves_nan_and_infinity() {
    let snan = f32::from_bits(0x7F80_0001);
    let qnan = f32::NAN;
    let vals = [qnan, snan, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.5];
    let packed = pack_f32_to_bf16_bytes(&vals);
    let unpacked = unpack_bf16_bytes_to_f32(&packed);
    assert!(unpacked[0].is_nan(), "qNaN must stay NaN");
    assert!(
        unpacked[1].is_nan(),
        "sNaN must stay NaN, got {}",
        unpacked[1]
    );
    assert!(unpacked[2].is_infinite() && unpacked[2].is_sign_positive());
    assert!(unpacked[3].is_infinite() && unpacked[3].is_sign_negative());
    assert_eq!(unpacked[4], 0.0);
    assert!(unpacked[5] == 0.0 && unpacked[5].is_sign_negative());
    assert!((unpacked[6] - 1.5).abs() < 1e-3);
}

#[tokio::test]
async fn bf16_boundary_transport_halves_wire_bytes_and_converges_close_to_fp32() {
    use tonic::transport::Server;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("Bind ephemeral port");
    let local_addr = listener.local_addr().expect("Get local addr");
    drop(listener);

    let server_endpoint = format!("http://{local_addr}");
    let worker_service = DistributedTrainingWorkerService::new("bf16-test-node");
    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(DistributedTrainingServiceServer::new(worker_service))
            .serve(local_addr)
            .await;
    });

    let mut client = None;
    for _ in 0..20 {
        tokio::time::sleep(tokio::time::Duration::from_millis(25)).await;
        if let Ok(c) = DistributedCoordinatorClient::connect(server_endpoint.clone()).await {
            client = Some(c);
            break;
        }
    }
    let mut client = client.expect("Failed to connect to ephemeral bf16 test worker");

    let cfg = TransformerConfig::micro_config();
    let model = crate::training::model::TransformerLm::new_seeded(cfg.clone(), 42);
    let initial_weights = model.export_weights();
    let optimizer = crate::training::trainer::TrainerConfig::default();

    let seq_len = 8;
    let activations: Vec<f32> = (0..seq_len * cfg.d_model)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let targets: Vec<u32> = (0..seq_len).map(|i| (i % cfg.vocab_size) as u32).collect();

    let fp32_init = client
        .init_session_state_with_transport(
            "sess-fp32",
            &cfg,
            1,
            cfg.num_layers,
            optimizer.learning_rate,
            optimizer.weight_decay,
            Some(&initial_weights),
            None,
            &optimizer,
            false,
        )
        .await
        .expect("init fp32 session");
    assert!(fp32_init.ready);
    assert!(!fp32_init.bf16_boundary_enabled);

    let (fp32_loss, fp32_grads, fp32_sent, fp32_recv) = client
        .step_pipeline_with_dtype(
            "sess-fp32",
            0,
            seq_len,
            cfg.d_model,
            activations.clone(),
            targets.clone(),
            true,
            false,
        )
        .await
        .expect("fp32 pipeline step");
    let fp32_eval = client
        .evaluate_pipeline_with_dtype(
            "sess-fp32",
            1,
            seq_len,
            cfg.d_model,
            activations.clone(),
            targets.clone(),
            false,
        )
        .await
        .expect("fp32 pipeline eval");

    let bf16_init = client
        .init_session_state_with_transport(
            "sess-bf16",
            &cfg,
            1,
            cfg.num_layers,
            optimizer.learning_rate,
            optimizer.weight_decay,
            Some(&initial_weights),
            None,
            &optimizer,
            true,
        )
        .await
        .expect("init bf16 session");
    assert!(bf16_init.ready);
    assert!(bf16_init.bf16_boundary_enabled);

    let (bf16_loss, bf16_grads, bf16_sent, bf16_recv) = client
        .step_pipeline_with_dtype(
            "sess-bf16",
            0,
            seq_len,
            cfg.d_model,
            activations.clone(),
            targets.clone(),
            true,
            true,
        )
        .await
        .expect("bf16 pipeline step");
    let bf16_eval = client
        .evaluate_pipeline_with_dtype(
            "sess-bf16",
            1,
            seq_len,
            cfg.d_model,
            activations,
            targets,
            true,
        )
        .await
        .expect("bf16 pipeline eval");

    assert_eq!(
        fp32_sent,
        seq_len * cfg.d_model * std::mem::size_of::<f32>()
    );
    assert_eq!(
        fp32_recv,
        seq_len * cfg.d_model * std::mem::size_of::<f32>()
    );
    assert_eq!(bf16_sent, fp32_sent / 2);
    assert_eq!(bf16_recv, fp32_recv / 2);
    assert!(fp32_loss.is_finite() && bf16_loss.is_finite());
    assert!(fp32_eval.is_finite() && bf16_eval.is_finite());
    assert!(
        (fp32_loss - bf16_loss).abs() < 0.05,
        "fp32_loss={fp32_loss}, bf16_loss={bf16_loss}"
    );
    assert!(
        (fp32_eval - bf16_eval).abs() < 0.05,
        "fp32_eval={fp32_eval}, bf16_eval={bf16_eval}"
    );
    assert_eq!(fp32_grads.len(), bf16_grads.len());
    let max_grad_diff = fp32_grads
        .iter()
        .zip(bf16_grads.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_grad_diff < 0.05, "max_grad_diff={max_grad_diff}");

    let term_ok = client
        .terminate_session("sess-bf16")
        .await
        .expect("terminate bf16 session");
    assert!(term_ok);
}

#[tokio::test]
async fn device_resident_stage_matches_cpu_multi_microbatch_clip_and_eval() {
    let cfg = TransformerConfig {
        vocab_size: 16,
        d_model: 16,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 32,
        max_seq_len: 8,
        ..Default::default()
    };
    let model = crate::training::model::TransformerLm::new_seeded(cfg.clone(), 23);
    let init_weights = model.export_weights();
    let opt_cfg = crate::training::trainer::TrainerConfig {
        learning_rate: 1e-3,
        weight_decay: 0.01,
        grad_clip_norm: 0.05,
        ..Default::default()
    };

    let mut cpu_worker = DistributedStageWorker::new(
        "ref-cpu",
        cfg.clone(),
        1,
        2,
        opt_cfg.learning_rate,
        opt_cfg.weight_decay,
    );
    cpu_worker.optimizer_config = opt_cfg.clone();
    cpu_worker.load_weights(&init_weights);

    let mut res_worker = DistributedStageWorker::new(
        "dev-res",
        cfg.clone(),
        1,
        2,
        opt_cfg.learning_rate,
        opt_cfg.weight_decay,
    )
    .with_device_resident(true);
    res_worker.optimizer_config = opt_cfg.clone();
    res_worker.load_weights(&init_weights);

    let seq_len = 6;
    let eval_act: Vec<f32> = (0..seq_len * cfg.d_model)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.15)
        .collect();
    let eval_targets: Vec<u32> = (0..seq_len)
        .map(|i| ((i + 1) % cfg.vocab_size) as u32)
        .collect();

    let eval_before_cpu = cpu_worker
        .evaluate_batch(&eval_act, &eval_targets, seq_len)
        .expect("cpu initial eval");
    let eval_before_res = res_worker
        .evaluate_batch(&eval_act, &eval_targets, seq_len)
        .expect("resident initial eval");
    assert!((eval_before_cpu - eval_before_res).abs() <= 1e-5);

    let assert_close = |actual: &[f32], reference: &[f32], label: &str| {
        assert_eq!(actual.len(), reference.len(), "{label} length mismatch");
        for (i, (&a, &r)) in actual.iter().zip(reference.iter()).enumerate() {
            assert!(
                a.is_finite() && r.is_finite() && (a - r).abs() <= 2e-5 * (1.0 + r.abs()),
                "{label}[{i}]: actual={a}, ref={r}"
            );
        }
    };

    let mut saw_active_clip = false;
    for step_idx in 0..2 {
        for mb_idx in 0..3 {
            let activations: Vec<f32> = (0..seq_len * cfg.d_model)
                .map(|i| (((i + step_idx * 5 + mb_idx * 11) % 13) as f32 - 6.0) * 0.2)
                .collect();
            let targets: Vec<u32> = (0..seq_len)
                .map(|i| ((i * 3 + mb_idx + step_idx) % cfg.vocab_size) as u32)
                .collect();

            let (cpu_loss, cpu_grad_act) = cpu_worker
                .step_async_with_commit(&activations, &targets, seq_len, false)
                .await
                .expect("cpu micro-batch");
            let (res_loss, res_grad_act) = res_worker
                .step_async_with_commit(&activations, &targets, seq_len, false)
                .await
                .expect("resident micro-batch");

            assert!(
                (cpu_loss - res_loss).abs() <= 1e-5,
                "step {step_idx} mb {mb_idx}: cpu_loss={cpu_loss} vs res_loss={res_loss}"
            );
            assert_close(&res_grad_act, &cpu_grad_act, "grad_activations");
        }

        let cpu_prep = cpu_worker.prepare_pending_gradients().expect("cpu prepare");
        let res_prep = res_worker
            .prepare_pending_gradients()
            .expect("resident prepare");
        assert!(cpu_prep.gradients_finite && res_prep.gradients_finite);
        assert_eq!(res_prep.pending_steps, 3);
        assert!((cpu_prep.mean_loss - res_prep.mean_loss).abs() <= 1e-5);
        assert!(
            (cpu_prep.grad_norm_sq - res_prep.grad_norm_sq).abs()
                <= 1e-5 * (1.0 + cpu_prep.grad_norm_sq),
            "cpu_sq={} vs res_sq={}",
            cpu_prep.grad_norm_sq,
            res_prep.grad_norm_sq
        );

        let scale = crate::training::autodiff::compute_grad_clip_scale(
            cpu_prep.grad_norm_sq.sqrt(),
            opt_cfg.grad_clip_norm,
        );
        if scale < 1.0 {
            saw_active_clip = true;
        }
        let cpu_commit_loss = cpu_worker
            .commit_pending_gradients_with_scale(Some(scale))
            .expect("cpu commit");
        let res_commit_loss = res_worker
            .commit_pending_gradients_with_scale(Some(scale))
            .expect("resident commit");
        assert!((cpu_commit_loss - res_commit_loss).abs() <= 1e-5);

        let cpu_eval_after = cpu_worker
            .evaluate_batch(&eval_act, &eval_targets, seq_len)
            .expect("cpu eval after commit");
        let res_eval_after = res_worker
            .evaluate_batch(&eval_act, &eval_targets, seq_len)
            .expect("resident eval after commit");
        assert!(
            (cpu_eval_after - res_eval_after).abs() <= 1e-5,
            "eval_after cpu={cpu_eval_after} vs res={res_eval_after}"
        );
        assert!(
            (res_eval_after - eval_before_res).abs() > 1e-6,
            "resident evaluate_batch must reflect committed weight updates"
        );
    }
    assert!(
        saw_active_clip,
        "test should exercise active gradient clipping"
    );

    let cpu_snap = cpu_worker.try_snapshot().expect("cpu snapshot");
    let res_snap = res_worker.try_snapshot().expect("resident snapshot");
    assert_eq!(cpu_snap.step, 2);
    assert_eq!(res_snap.step, 2);
    for (name, ref_w) in &cpu_snap.weights {
        let act_w = res_snap.weights.get(name).expect("resident weight present");
        assert_close(act_w, ref_w, name);
    }
    for (name, ref_m) in &cpu_snap.optimizer_m {
        let act_m = res_snap
            .optimizer_m
            .get(name)
            .expect("resident optimizer_m present");
        assert_close(act_m, ref_m, name);
    }
    for (name, ref_v) in &cpu_snap.optimizer_v {
        let act_v = res_snap
            .optimizer_v
            .get(name)
            .expect("resident optimizer_v present");
        assert_close(act_v, ref_v, name);
    }
}

#[test]
fn int8_block_codec_handles_tiny_subnormal_values_and_rejects_overflow_scales() {
    use super::codec::{pack_f32_to_int8_block_bytes, unpack_int8_block_bytes_to_f32};

    let tiny = vec![1e-37_f32, -5e-38_f32, 0.0, 1e-40_f32, 1e-44_f32];
    let packed = pack_f32_to_int8_block_bytes(&tiny).expect("pack tiny values");
    let unpacked = unpack_int8_block_bytes_to_f32(&packed).expect("unpack tiny values");
    assert_eq!(unpacked.len(), tiny.len());
    assert!(
        unpacked.iter().all(|v| v.is_finite()),
        "unpacked tiny gradients must remain finite, got {unpacked:?}"
    );

    // Craft a block with scale = 1e38 (where 127 * 1e38 overflows f32 to +Inf)
    let mut bad = Vec::new();
    bad.extend_from_slice(&1u32.to_le_bytes());
    bad.extend_from_slice(&1e38_f32.to_le_bytes());
    bad.push(127u8);
    assert!(
        unpack_int8_block_bytes_to_f32(&bad).is_err(),
        "unpack must reject scales whose 127*scale overflows f32"
    );
}

#[test]
fn malformed_zgs2_huge_counts_fail_without_oom() {
    use super::codec::{decode_snapshot, try_unpack_weights_bin};

    // Claim 100M tensors in a 12-byte buffer
    let mut bad_bin = Vec::new();
    bad_bin.extend_from_slice(&100_000_000u32.to_le_bytes());
    bad_bin.extend_from_slice(&[0u8; 8]);
    assert!(try_unpack_weights_bin(&bad_bin).is_err());

    // Claim a 3 GiB ZGS2 tensor section on a 32-byte truncated stream
    let mut bad_zgs2 = Vec::from(*b"ZGS2");
    bad_zgs2.extend_from_slice(&2u32.to_le_bytes()); // header len = 2 ("{}")
    bad_zgs2.extend_from_slice(b"{}");
    bad_zgs2.extend_from_slice(&(3u32 * 1024 * 1024 * 1024).to_le_bytes()); // bogus 3 GiB weights section
    bad_zgs2.extend_from_slice(&1u32.to_le_bytes()); // 1 tensor
    bad_zgs2.extend_from_slice(&1u16.to_le_bytes()); // name len 1
    bad_zgs2.push(b'w');
    bad_zgs2.extend_from_slice(&(500_000_000u32).to_le_bytes()); // 2 GiB float array on truncated stream
    assert!(decode_snapshot(&bad_zgs2).is_err());
}

#[test]
fn micro_batch_idempotency_and_cpu_commit_nonfinite_guard() {
    let config = TransformerConfig {
        vocab_size: 16,
        d_model: 8,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 16,
        max_seq_len: 8,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
    };
    let mut worker = DistributedStageWorker::new("idem-session", config, 1, 2, 1e-3, 0.01);
    assert!(worker.check_micro_batch_idempotency(42).unwrap().is_none());
    worker.record_micro_batch_result(42, 1.25, &[0.1, -0.2]);
    let replayed = worker
        .check_micro_batch_idempotency(42)
        .expect("latest micro_batch_id should replay cleanly")
        .expect("cached result present");
    assert_eq!(replayed.0, 1.25);
    assert_eq!(replayed.1, vec![0.1, -0.2]);

    worker.record_micro_batch_result(43, 1.10, &[0.3, -0.4]);
    assert!(
        worker.check_micro_batch_idempotency(42).is_err(),
        "older duplicate micro_batch_id must be rejected"
    );

    // CPU commit path must reject non-finite pending gradients and clear state
    worker.pending_steps = 1;
    worker.pending_loss = 1.0;
    worker
        .pending_gradients
        .insert("lm_head".into(), vec![f32::INFINITY; 8 * 16]);
    let commit_err = worker.commit_pending_gradients_with_scale(Some(1.0));
    assert!(matches!(commit_err, Err(DistributedError::NonFinite(_))));
    assert_eq!(worker.pending_steps, 0);
    assert_eq!(worker.step, 0);
}

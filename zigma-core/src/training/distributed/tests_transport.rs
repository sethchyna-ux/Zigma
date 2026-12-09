use super::codec::{
    decode_wire_tensor, decode_wire_tensor_response, pack_f32_le_bytes, pack_f32_to_bf16_bytes,
    pack_weights_bin, unpack_bf16_bytes_to_f32, unpack_f32_le_bytes,
};
use super::*;
use crate::training::model::TransformerConfig;
use crate::zgeneration::distributed_training_service_server::DistributedTrainingService;
use crate::zgeneration::{
    InitSessionRequest, PipelineStepRequest, TensorParallelMatmulRequest, TensorWireDtype,
};
use std::time::Duration;
use tonic::Request;

#[tokio::test]
async fn device_resident_stage_non_finite_leaves_weights_and_moments_untouched() {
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
    let model = crate::training::model::TransformerLm::new_seeded(cfg.clone(), 31);
    let init_weights = model.export_weights();
    let mut res_worker =
        DistributedStageWorker::new("res-nonfinite", cfg.clone(), 1, 2, 1e-3, 0.01)
            .with_device_resident(true);
    res_worker.load_weights(&init_weights);

    let seq_len = 4;
    let clean_act = vec![0.25f32; seq_len * cfg.d_model];
    let targets = vec![2u32; seq_len];

    res_worker
        .step_async_with_commit(&clean_act, &targets, seq_len, true)
        .await
        .expect("clean step 0");
    assert_eq!(res_worker.step, 1);

    let pre_snap = res_worker.try_snapshot().expect("pre-overflow snapshot");
    assert!(!pre_snap.optimizer_m.is_empty());
    assert!(!pre_snap.optimizer_v.is_empty());

    res_worker
        .step_async_with_commit(&clean_act, &targets, seq_len, false)
        .await
        .expect("clean micro-batch accumulation");
    assert_eq!(res_worker.pending_steps, 1);

    // Inject extreme finite weights directly into the live resident parameters
    // so forward logits overflow to +Inf and cross-entropy loss becomes NaN.
    {
        let resident = res_worker.resident.as_mut().expect("resident initialized");
        let dev = resident.model.device.clone();
        let norm_len = resident
            .model
            .params
            .get("final_norm.gamma")
            .expect("final_norm.gamma present")
            .dims();
        let head_len = resident
            .model
            .params
            .get("lm_head")
            .expect("lm_head present")
            .dims();
        resident.model.params.insert(
            "final_norm.gamma".into(),
            burn::tensor::Tensor::from_data(
                burn::tensor::TensorData::new(vec![1e25f32; norm_len[0] * norm_len[1]], norm_len),
                &dev,
            )
            .require_grad(),
        );
        resident.model.params.insert(
            "lm_head".into(),
            burn::tensor::Tensor::from_data(
                burn::tensor::TensorData::new(vec![1e25f32; head_len[0] * head_len[1]], head_len),
                &dev,
            )
            .require_grad(),
        );
        resident.host_synced = false;
    }
    let pre_snap = res_worker.try_snapshot().expect("pre-overflow snapshot");
    assert!(!pre_snap.optimizer_m.is_empty());
    assert!(!pre_snap.optimizer_v.is_empty());

    let err = res_worker
        .step_async_with_commit(&clean_act, &targets, seq_len, false)
        .await
        .expect_err("overflow must trip NonFinite guard");
    assert!(matches!(err, DistributedError::NonFinite(_)), "got {err:?}");

    assert_eq!(res_worker.pending_steps, 0);
    assert_eq!(res_worker.step, 1);
    let post_snap = res_worker.try_snapshot().expect("post-overflow snapshot");
    assert_eq!(post_snap.step, pre_snap.step);
    assert_eq!(post_snap.weights, pre_snap.weights);
    assert_eq!(post_snap.optimizer_m, pre_snap.optimizer_m);
    assert_eq!(post_snap.optimizer_v, pre_snap.optimizer_v);

    // Also verify resident prepare/commit NonFinite guard preserves step, weights, and moments.
    res_worker.load_weights(&init_weights);
    res_worker
        .step_async_with_commit(&clean_act, &targets, seq_len, false)
        .await
        .expect("clean micro-batch on restored weights");
    let pre_commit_snap = res_worker.try_snapshot().expect("pre-commit snapshot");
    {
        let resident = res_worker.resident.as_mut().expect("resident initialized");
        let lm_dims = resident.pending_gradients["lm_head"].dims();
        resident.pending_gradients.insert(
            "lm_head".into(),
            burn::tensor::Tensor::from_data(
                burn::tensor::TensorData::new(vec![f32::NAN; lm_dims[0] * lm_dims[1]], lm_dims),
                &resident.base_device,
            ),
        );
    }
    let prep = res_worker
        .prepare_pending_gradients()
        .expect("prepare returns finite flag");
    assert!(!prep.gradients_finite);
    let commit_err = res_worker
        .commit_pending_gradients_with_scale(None)
        .expect_err("commit must reject non-finite resident gradients");
    assert!(matches!(commit_err, DistributedError::NonFinite(_)));
    assert_eq!(res_worker.pending_steps, 0);
    assert_eq!(res_worker.step, pre_commit_snap.step);
    let after_commit_err_snap = res_worker
        .try_snapshot()
        .expect("after-commit-err snapshot");
    assert_eq!(after_commit_err_snap.weights, pre_commit_snap.weights);
    assert_eq!(
        after_commit_err_snap.optimizer_m,
        pre_commit_snap.optimizer_m
    );
    assert_eq!(
        after_commit_err_snap.optimizer_v,
        pre_commit_snap.optimizer_v
    );
}

#[test]
fn f32_and_bf16_wire_codecs_roundtrip_and_reject_malformed_lengths() {
    let values = vec![-3.25f32, 0.0, 1.5, 42.125, -0.0078125];
    let packed_f32 = pack_f32_le_bytes(&values);
    assert_eq!(packed_f32.len(), values.len() * 4);
    assert_eq!(unpack_f32_le_bytes(&packed_f32).unwrap(), values);
    assert!(unpack_f32_le_bytes(&packed_f32[..packed_f32.len() - 1]).is_err());

    let packed_bf16 = pack_f32_to_bf16_bytes(&values);
    assert_eq!(packed_bf16.len(), values.len() * 2);
    let unpacked_bf16 = unpack_bf16_bytes_to_f32(&packed_bf16);
    assert_eq!(unpacked_bf16.len(), values.len());
    for (a, b) in unpacked_bf16.iter().zip(values.iter()) {
        assert!((a - b).abs() <= 0.02 + 0.02 * b.abs());
    }

    let conflict = decode_wire_tensor(
        &packed_f32,
        TensorWireDtype::TensorWireF32Le as i32,
        &[],
        &values,
        values.len(),
        "test",
    );
    assert_eq!(conflict.unwrap_err().code(), tonic::Code::InvalidArgument);

    let unknown_dtype = decode_wire_tensor(&packed_f32, 99, &[], &[], values.len(), "test");
    assert_eq!(
        unknown_dtype.unwrap_err().code(),
        tonic::Code::InvalidArgument
    );

    let wrong_count = decode_wire_tensor(
        &packed_f32,
        TensorWireDtype::TensorWireF32Le as i32,
        &[],
        &[],
        values.len() + 1,
        "test",
    );
    assert_eq!(
        wrong_count.unwrap_err().code(),
        tonic::Code::InvalidArgument
    );

    let odd_bf16_resp = decode_wire_tensor_response(
        &[0u8; 3],
        TensorWireDtype::TensorWireBf16Le as i32,
        &[],
        &[],
        "test",
    );
    assert!(odd_bf16_resp.is_err());
}

#[tokio::test]
async fn binary_wire_rpc_rejects_non_finite_and_handles_tp_matmul_and_parity() {
    use tonic::transport::Server;

    let cfg = TransformerConfig {
        vocab_size: 8,
        d_model: 8,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 16,
        max_seq_len: 8,
        ..Default::default()
    };
    let model = crate::training::model::TransformerLm::new_seeded(cfg.clone(), 99);
    let weights = model.export_weights();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind port");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);

    let service = DistributedTrainingWorkerService::new("wire-test-worker");
    let server_svc = service.clone();
    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(DistributedTrainingServiceServer::new(server_svc))
            .serve(addr)
            .await;
    });

    let endpoint = format!("http://{addr}");
    let mut client = None;
    for _ in 0..30 {
        if let Ok(c) = DistributedCoordinatorClient::connect(endpoint.clone()).await {
            client = Some(c);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let mut client = client.expect("connect to test worker");

    client
        .init_session("wire-sess", &cfg, 1, 2, 1e-3, 0.01, Some(&weights))
        .await
        .expect("init session");

    let seq_len = 4;
    let act = vec![0.25f32; seq_len * cfg.d_model];
    let targets = vec![1u32, 2, 3, 4];

    let mut bad_act = act.clone();
    bad_act[0] = f32::NAN;
    let nan_step = client
        .step_pipeline_with_dtype(
            "wire-sess",
            0,
            seq_len,
            cfg.d_model,
            bad_act.clone(),
            targets.clone(),
            false,
            false,
        )
        .await;
    assert!(nan_step.is_err());

    bad_act[0] = f32::INFINITY;
    let inf_eval = client
        .evaluate_pipeline_with_dtype(
            "wire-sess",
            0,
            seq_len,
            cfg.d_model,
            bad_act,
            targets.clone(),
            true,
        )
        .await;
    assert!(inf_eval.is_err());

    let tp_input = vec![1.0, 2.0, 3.0, 4.0];
    let tp_weight_shard = vec![0.5, -1.0, 2.0, 0.25];
    let tp_bin = client
        .tensor_parallel_matmul(
            "wire-sess",
            0,
            2,
            2,
            2,
            0,
            2,
            tp_input.clone(),
            tp_weight_shard.clone(),
        )
        .await
        .expect("binary tensor_parallel_matmul");
    assert_eq!(tp_bin, vec![4.5, -0.5, 9.5, -2.0]);

    let legacy_tp_resp = service
        .tensor_parallel_matmul(Request::new(TensorParallelMatmulRequest {
            session_id: "wire-sess".into(),
            step: 0,
            m: 2,
            k: 2,
            n: 2,
            row_start: 0,
            row_end: 2,
            input: tp_input.clone(),
            weight_shard: tp_weight_shard.clone(),
            ..Default::default()
        }))
        .await
        .expect("legacy tensor_parallel_matmul fallback")
        .into_inner();
    assert_eq!(
        unpack_f32_le_bytes(&legacy_tp_resp.partial_output_bin).unwrap(),
        tp_bin
    );

    let mut bad_tp_input = tp_input;
    bad_tp_input[1] = f32::NAN;
    let bad_tp = service
        .tensor_parallel_matmul(Request::new(TensorParallelMatmulRequest {
            session_id: "wire-sess".into(),
            step: 0,
            m: 2,
            k: 2,
            n: 2,
            row_start: 0,
            row_end: 2,
            input_bin: pack_f32_le_bytes(&bad_tp_input),
            weight_shard_bin: pack_f32_le_bytes(&tp_weight_shard),
            wire_dtype: TensorWireDtype::TensorWireF32Le as i32,
            ..Default::default()
        }))
        .await
        .unwrap_err();
    assert_eq!(bad_tp.code(), tonic::Code::InvalidArgument);

    let (bin_loss0, bin_grad0, sent0, recv0) = client
        .step_pipeline_with_dtype(
            "wire-sess",
            0,
            seq_len,
            cfg.d_model,
            act.clone(),
            targets.clone(),
            false,
            false,
        )
        .await
        .expect("binary micro-batch 0");
    assert_eq!(sent0, act.len() * 4);
    assert_eq!(recv0, act.len() * 4);
    let (bin_loss1, bin_grad1, _, _) = client
        .step_pipeline_with_dtype(
            "wire-sess",
            0,
            seq_len,
            cfg.d_model,
            act.clone(),
            targets.clone(),
            true,
            false,
        )
        .await
        .expect("binary micro-batch 1 commit");

    let legacy_svc = DistributedTrainingWorkerService::new("legacy-test-worker");
    legacy_svc
        .init_training_session(Request::new(InitSessionRequest {
            session_id: "legacy-sess".into(),
            config_json: serde_json::to_string(&cfg).unwrap(),
            stage_start_layer: 1,
            stage_end_layer: 2,
            learning_rate: 1e-3,
            weight_decay: 0.01,
            initial_weights_bin: pack_weights_bin(&weights),
            optimizer_config_json: serde_json::to_string(&crate::training::TrainerConfig {
                learning_rate: 1e-3,
                weight_decay: 0.01,
                ..Default::default()
            })
            .unwrap(),
            ..Default::default()
        }))
        .await
        .expect("init legacy session");
    let leg0 = legacy_svc
        .step_pipeline(Request::new(PipelineStepRequest {
            session_id: "legacy-sess".into(),
            step: 0,
            seq_len: seq_len as u32,
            hidden_dim: cfg.d_model as u32,
            activations: act.clone(),
            target_tokens: targets.clone(),
            commit_update: false,
            ..Default::default()
        }))
        .await
        .expect("legacy micro-batch 0")
        .into_inner();
    let leg1 = legacy_svc
        .step_pipeline(Request::new(PipelineStepRequest {
            session_id: "legacy-sess".into(),
            step: 0,
            seq_len: seq_len as u32,
            hidden_dim: cfg.d_model as u32,
            activations: act,
            target_tokens: targets,
            commit_update: true,
            ..Default::default()
        }))
        .await
        .expect("legacy micro-batch 1")
        .into_inner();
    assert_eq!(bin_loss0.to_bits(), leg0.loss.to_bits());
    assert_eq!(bin_loss1.to_bits(), leg1.loss.to_bits());
    assert_eq!(
        bin_grad0,
        unpack_f32_le_bytes(&leg0.grad_activations_bin).unwrap()
    );
    assert_eq!(
        bin_grad1,
        unpack_f32_le_bytes(&leg1.grad_activations_bin).unwrap()
    );
}

mod phase4_tests {
    use super::codec::decode_wire_tensor;
    use crate::training::autodiff::DifferentiableModel;
    use crate::training::distributed::{
        distributed_vision_train_step_accumulated, int8_block_wire_byte_len,
        pack_f32_to_fp16_bytes, pack_f32_to_int8_block_bytes, pack_weights_bin,
        unpack_fp16_bytes_to_f32, unpack_int8_block_bytes_to_f32, validate_remote_sdxl_policy,
        ChunkedBlobAssembler, DistributedCoordinatorClient, DistributedTrainingWorkerService,
        DistributedVlmStepConfig, WorkerHardwareCapability, IMAGE_LORA_STREAM_CHUNK_BYTES,
    };
    use crate::training::image_lora::{ImageLoraEvent, ImageLoraSummary};
    use crate::training::model::{TransformerConfig, TransformerLm};
    use crate::training::trainer::TrainerConfig;
    use crate::training::vision::{
        init_vision_weights, VisionConfig, VisionEncoderModel, VlmMicroBatch,
    };
    use crate::zgeneration::distributed_training_service_server::{
        DistributedTrainingService, DistributedTrainingServiceServer,
    };
    use crate::zgeneration::{
        ImageLoraDatasetEntry, ImageLoraEventKind, InitSessionRequest, TensorWireDtype,
        TrainImageLoraRequest,
    };
    use burn::tensor::Device;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;
    use tonic::Request;

    fn tiny_vlm_llm_config() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 64,
            d_model: 32,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }

    async fn spawn_loopback_service(
        service: DistributedTrainingWorkerService,
    ) -> DistributedCoordinatorClient {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback port");
        let addr = listener.local_addr().expect("loopback local addr");
        drop(listener);

        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(
                    DistributedTrainingServiceServer::new(service)
                        .max_decoding_message_size(64 * 1024 * 1024)
                        .max_encoding_message_size(64 * 1024 * 1024),
                )
                .serve(addr)
                .await;
        });

        let endpoint = format!("http://{addr}");
        for _ in 0..30 {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            if let Ok(client) = DistributedCoordinatorClient::connect(&endpoint).await {
                return client;
            }
        }
        panic!("timed out connecting to loopback worker service at {endpoint}");
    }

    #[tokio::test]
    async fn fp16_wire_codec_roundtrip_clamp_and_pascal_fallback() {
        let input = vec![0.0_f32, -1.25, 3.5, 100_000.0, -90_000.0];
        let packed = pack_f32_to_fp16_bytes(&input).expect("pack finite fp16");
        assert_eq!(packed.len(), input.len() * 2);
        let unpacked = unpack_fp16_bytes_to_f32(&packed).expect("unpack fp16");
        assert_eq!(unpacked.len(), input.len());
        assert!((unpacked[0] - 0.0).abs() < 1e-4);
        assert!((unpacked[1] - (-1.25)).abs() < 1e-2);
        assert!((unpacked[2] - 3.5).abs() < 1e-2);
        assert_eq!(unpacked[3], 65504.0);
        assert_eq!(unpacked[4], -65504.0);

        assert!(pack_f32_to_fp16_bytes(&[1.0, f32::NAN]).is_err());
        assert!(pack_f32_to_fp16_bytes(&[1.0, f32::INFINITY]).is_err());
        assert!(pack_f32_to_fp16_bytes(&[1.0, f32::NEG_INFINITY]).is_err());

        let pascal_cap = WorkerHardwareCapability {
            gpu_arch: "sm_61".into(),
            supports_native_bf16: false,
            vram_bytes: 8 * 1024 * 1024 * 1024,
        };
        assert!(validate_remote_sdxl_policy(true, false, &pascal_cap).is_err());
        assert!(validate_remote_sdxl_policy(true, true, &pascal_cap).is_ok());

        let cfg = tiny_vlm_llm_config();
        let weights = TransformerLm::new(cfg.clone()).export_weights();
        let pascal_svc = DistributedTrainingWorkerService::new("pascal-test")
            .with_hardware_capability(pascal_cap);
        let resp = pascal_svc
            .init_training_session(Request::new(InitSessionRequest {
                session_id: "pascal-fallback-sess".into(),
                config_json: serde_json::to_string(&cfg).expect("serialize config"),
                stage_start_layer: 1,
                stage_end_layer: 2,
                learning_rate: 1e-3,
                weight_decay: 0.0,
                initial_weights_bin: pack_weights_bin(&weights),
                optimizer_config_json: serde_json::to_string(&TrainerConfig::default())
                    .expect("serialize trainer config"),
                requested_wire_dtype: TensorWireDtype::TensorWireBf16Le as i32,
                freeze_llm: false,
                ..Default::default()
            }))
            .await
            .expect("init pascal fallback session")
            .into_inner();
        assert_eq!(
            resp.negotiated_wire_dtype,
            TensorWireDtype::TensorWireFp16Le as i32
        );
        assert!(!resp.wire_dtype_warning.is_empty());
        assert_eq!(resp.gpu_arch, "sm_61");
        assert!(!resp.supports_native_bf16);
    }

    #[tokio::test]
    async fn loopback_distributed_vlm_stage_split_frozen_and_unfrozen() {
        let llm_cfg = tiny_vlm_llm_config();
        let vision_cfg = VisionConfig {
            image_size: 8,
            patch_size: 4,
            in_channels: 3,
            vision_dim: 16,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: llm_cfg.d_model,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        };
        let trainer_cfg = TrainerConfig {
            learning_rate: 1e-2,
            weight_decay: 0.0,
            ..Default::default()
        };

        let init_llm = TransformerLm::new(llm_cfg.clone()).export_weights();
        let init_vision = init_vision_weights(&vision_cfg, 123).expect("init vision weights");

        let service = DistributedTrainingWorkerService::new("vlm-worker");
        let worker_handle = Arc::clone(&service.worker);
        let mut client = spawn_loopback_service(service).await;

        let init_frozen = client
            .init_session_state_with_options(
                "vlm-frozen",
                &llm_cfg,
                1,
                2,
                1e-2,
                0.0,
                Some(&init_llm),
                None,
                &trainer_cfg,
                TensorWireDtype::TensorWireFp16Le,
                true,
            )
            .await
            .expect("init frozen vlm session");
        let wire_dtype =
            TensorWireDtype::try_from(init_frozen.negotiated_wire_dtype).expect("valid dtype");

        let dev = Device::flex();
        let mut vision_model =
            VisionEncoderModel::new(&vision_cfg, &init_vision, dev.clone(), true)
                .expect("vision model");
        let mut llm_stage1 =
            DifferentiableModel::new_for_stage(&llm_cfg, &init_llm, dev.clone(), 0..1, true, false)
                .expect("llm stage1");

        let mut vision_weights = init_vision.clone();
        let mut vision_m = HashMap::new();
        let mut vision_v = HashMap::new();
        let mut llm_weights = init_llm.clone();
        let mut llm_m = HashMap::new();
        let mut llm_v = HashMap::new();

        let stage2_before = worker_handle
            .lock()
            .await
            .as_ref()
            .expect("worker initialized")
            .export_weights();
        let stage1_before: HashMap<String, Vec<f32>> = llm_weights
            .iter()
            .filter(|(k, _)| k.as_str() == "token_embeddings" || k.starts_with("layer_0."))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let n_patches = vision_cfg.num_patches();
        let patch_dim = vision_cfg.patch_dim();
        let patches: Vec<f32> = (0..n_patches * patch_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.15)
            .collect();
        let caption_tokens = [1u32, 5, 9, 13, 17, 21];
        let batches = [VlmMicroBatch {
            patches: &patches,
            caption_tokens: &caption_tokens,
            prompt_mask_len: 1,
        }];

        let mut frozen_losses = Vec::new();
        for step in 0..5usize {
            let step_cfg = DistributedVlmStepConfig {
                session_id: "vlm-frozen",
                split_layer: 1,
                trainer_cfg: &trainer_cfg,
                vision_lr: Some(2e-2),
                llm_lr: Some(2e-2),
                step,
                freeze_llm: true,
                wire_dtype,
            };
            let out = distributed_vision_train_step_accumulated(
                &mut client,
                &mut vision_model,
                &mut llm_stage1,
                &mut vision_weights,
                &mut vision_m,
                &mut vision_v,
                &mut llm_weights,
                &mut llm_m,
                &mut llm_v,
                &batches,
                &step_cfg,
            )
            .await
            .expect("frozen vlm step");
            assert!(out.loss.is_finite());
            frozen_losses.push(out.loss);
        }
        assert!(
            frozen_losses.last() < frozen_losses.first(),
            "expected frozen VLM loss to decrease: {frozen_losses:?}"
        );
        assert_ne!(
            vision_weights.get("vision.patch_proj"),
            init_vision.get("vision.patch_proj")
        );
        assert_ne!(
            vision_weights.get("vision.mm_proj_1"),
            init_vision.get("vision.mm_proj_1")
        );
        assert_ne!(
            vision_weights.get("vision.mm_proj_2"),
            init_vision.get("vision.mm_proj_2")
        );

        for (k, before) in &stage1_before {
            let after = llm_weights.get(k).expect("stage1 key present");
            assert_eq!(
                before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Stage 1 LLM weight {k} mutated while freeze_llm=true"
            );
        }
        let stage2_after = worker_handle
            .lock()
            .await
            .as_ref()
            .expect("worker present")
            .export_weights();
        for (k, before) in &stage2_before {
            let after = stage2_after.get(k).expect("stage2 key present");
            assert_eq!(
                before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Stage 2 LLM weight {k} mutated while freeze_llm=true"
            );
        }

        // Now verify Stage 2 joint unfrozen training (`freeze_llm = false`).
        client
            .init_session_state_with_options(
                "vlm-unfrozen",
                &llm_cfg,
                1,
                2,
                1e-2,
                0.0,
                Some(&init_llm),
                None,
                &trainer_cfg,
                TensorWireDtype::TensorWireF32Le,
                false,
            )
            .await
            .expect("init unfrozen vlm session");
        let mut vision_model_u =
            VisionEncoderModel::new(&vision_cfg, &init_vision, dev.clone(), true)
                .expect("vision model u");
        let mut llm_stage1_u =
            DifferentiableModel::new_for_stage(&llm_cfg, &init_llm, dev, 0..1, true, false)
                .expect("llm stage1 u");
        let mut vision_w_u = init_vision.clone();
        let mut vision_mu = HashMap::new();
        let mut vision_vu = HashMap::new();
        let mut llm_w_u = init_llm.clone();
        let mut llm_mu = HashMap::new();
        let mut llm_vu = HashMap::new();

        let mut unfrozen_losses = Vec::new();
        for step in 0..4usize {
            let step_cfg = DistributedVlmStepConfig {
                session_id: "vlm-unfrozen",
                split_layer: 1,
                trainer_cfg: &trainer_cfg,
                vision_lr: Some(2e-2),
                llm_lr: Some(2e-2),
                step,
                freeze_llm: false,
                wire_dtype: TensorWireDtype::TensorWireF32Le,
            };
            let out = distributed_vision_train_step_accumulated(
                &mut client,
                &mut vision_model_u,
                &mut llm_stage1_u,
                &mut vision_w_u,
                &mut vision_mu,
                &mut vision_vu,
                &mut llm_w_u,
                &mut llm_mu,
                &mut llm_vu,
                &batches,
                &step_cfg,
            )
            .await
            .expect("unfrozen vlm step");
            assert!(out.loss.is_finite());
            unfrozen_losses.push(out.loss);
        }
        assert!(
            unfrozen_losses.last() < unfrozen_losses.first(),
            "expected unfrozen VLM loss to decrease: {unfrozen_losses:?}"
        );
        assert_ne!(
            vision_w_u.get("vision.mm_proj_2"),
            init_vision.get("vision.mm_proj_2")
        );
        assert_ne!(
            llm_w_u.get("token_embeddings"),
            init_llm.get("token_embeddings")
        );
        let stage2_unfrozen_after = worker_handle
            .lock()
            .await
            .as_ref()
            .expect("worker present")
            .export_weights();
        assert_ne!(
            stage2_unfrozen_after.get("lm_head"),
            stage2_before.get("lm_head")
        );
    }

    #[tokio::test]
    async fn loopback_train_image_lora_streaming_chunks_and_cancel() {
        let temp_root = std::env::temp_dir().join(format!(
            "zigma_lora_rpc_test_{}_{}",
            std::process::id(),
            crate::db::now_ms()
        ));
        std::fs::create_dir_all(&temp_root).expect("create temp test dir");
        let ckpt_path = temp_root.join("sd15_dummy.safetensors");
        // Tiny valid non-SDXL safetensors header so `detect_safetensors_is_sdxl` inspects cleanly.
        let header_json = br#"{"model.diffusion_model.time_embed.0.weight":{"dtype":"F16","shape":[1,1],"data_offsets":[0,2]}}"#;
        let mut dummy_st = Vec::with_capacity(8 + header_json.len() + 2);
        dummy_st.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        dummy_st.extend_from_slice(header_json);
        dummy_st.extend_from_slice(&[0u8, 0u8]);
        std::fs::write(&ckpt_path, &dummy_st).expect("write dummy safetensors");

        let expected_artifact: Vec<u8> = (0..4_500_000usize)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let artifact_for_runner = expected_artifact.clone();
        let preview_png = vec![137u8, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4];
        let preview_for_runner = preview_png.clone();

        let preview_root = temp_root.clone();
        let service = DistributedTrainingWorkerService::new("lora-stream-node")
            .with_allowed_model_dirs(vec![temp_root.clone()])
            .with_image_lora_runner(Arc::new(move |cfg, mut emit| {
                emit(ImageLoraEvent::DatasetLoaded { image_count: 2 });
                emit(ImageLoraEvent::Step {
                    step: 1,
                    total_steps: cfg.steps,
                    loss: 0.42,
                    lr: cfg.learning_rate,
                    step_ms: 12.5,
                });
                emit(ImageLoraEvent::Preview {
                    step: 1,
                    png_path: preview_root.join("preview_1.png"),
                    png_bytes: preview_for_runner.clone(),
                });
                emit(ImageLoraEvent::Step {
                    step: 2,
                    total_steps: cfg.steps,
                    loss: 0.19,
                    lr: cfg.learning_rate,
                    step_ms: 11.0,
                });
                if let Some(parent) = cfg.output_path.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                std::fs::write(&cfg.output_path, &artifact_for_runner)
                    .map_err(|e| e.to_string())?;
                Ok(ImageLoraSummary {
                    output_path: cfg.output_path,
                    image_count: 2,
                    steps_completed: 2,
                    final_loss: 0.19,
                    lora_layers: 16,
                    device_label: "test-cuda-pascal".into(),
                })
            }));

        let mut client = spawn_loopback_service(service).await;
        let out_lora = temp_root.join("worker_out.safetensors");
        let mut stream = client
            .train_image_lora(TrainImageLoraRequest {
                job_id: "job-stream-1".into(),
                model_path: ckpt_path.display().to_string(),
                image_dir: String::new(),
                output_path: out_lora.display().to_string(),
                default_caption: "photo".into(),
                resolution: 512,
                micro_batches: 1,
                steps: 2,
                learning_rate: 1e-4,
                grad_clip_norm: 1.0,
                warmup_steps: 0,
                rank: 4,
                alpha: 4.0,
                min_snr_gamma: 5.0,
                preview_interval: 1,
                stream_artifact: true,
                inline_samples: vec![ImageLoraDatasetEntry {
                    file_name: "sample.png".into(),
                    caption: "a red apple".into(),
                    image_bytes: preview_png.clone(),
                }],
                ..Default::default()
            })
            .await
            .expect("start train_image_lora stream");

        let mut steps_seen = Vec::new();
        let mut preview_asm = ChunkedBlobAssembler::new(1024 * 1024);
        let mut artifact_asm = ChunkedBlobAssembler::new(32 * 1024 * 1024);
        let mut artifact_chunk_count = 0usize;
        let mut completed_seen = false;

        while let Some(ev) = stream.message().await.expect("read lora stream event") {
            match ImageLoraEventKind::try_from(ev.kind).expect("known event kind") {
                ImageLoraEventKind::ImageLoraEventStep => {
                    steps_seen.push((ev.step, ev.loss));
                }
                ImageLoraEventKind::ImageLoraEventPreview => {
                    preview_asm
                        .push(
                            ev.chunk_offset,
                            ev.chunk_total_size,
                            &ev.chunk_data,
                            ev.chunk_eof,
                        )
                        .expect("push preview chunk");
                }
                ImageLoraEventKind::ImageLoraEventArtifactChunk => {
                    assert!(ev.chunk_data.len() <= IMAGE_LORA_STREAM_CHUNK_BYTES);
                    artifact_chunk_count += 1;
                    artifact_asm
                        .push(
                            ev.chunk_offset,
                            ev.chunk_total_size,
                            &ev.chunk_data,
                            ev.chunk_eof,
                        )
                        .expect("push artifact chunk");
                }
                ImageLoraEventKind::ImageLoraEventCompleted => {
                    completed_seen = true;
                    assert_eq!(ev.lora_layers, 16);
                    assert_eq!(ev.device_label, "test-cuda-pascal");
                }
                ImageLoraEventKind::ImageLoraEventError => {
                    panic!("unexpected LoRA error event: {}", ev.status);
                }
                _ => {}
            }
        }
        assert!(completed_seen);
        assert_eq!(steps_seen.len(), 2);
        assert_eq!(preview_asm.finish().expect("finish preview"), preview_png);
        assert!(artifact_chunk_count >= 3);
        assert_eq!(
            artifact_asm.finish().expect("finish artifact"),
            expected_artifact
        );

        // Now test remote cancellation (`CancelImageLora`).
        let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
        let started_tx = Arc::new(std::sync::Mutex::new(Some(started_tx)));
        let cancel_svc = DistributedTrainingWorkerService::new("lora-cancel-node")
            .with_allowed_model_dirs(vec![temp_root.clone()])
            .with_image_lora_runner(Arc::new(move |cfg, _emit| {
                if let Some(tx) = started_tx.lock().expect("lock started").take() {
                    let _ = tx.send(());
                }
                let flag = cfg.cancel_flag.expect("runner has cancel_flag");
                for _ in 0..200 {
                    if flag.load(std::sync::atomic::Ordering::SeqCst) {
                        return Err("cancelled by remote coordinator".into());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err("cancel signal was not delivered in time".into())
            }));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind cancel port");
        let cancel_addr = listener.local_addr().expect("cancel local addr");
        drop(listener);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(DistributedTrainingServiceServer::new(cancel_svc))
                .serve(cancel_addr)
                .await;
        });

        let endpoint = format!("http://{cancel_addr}");
        let mut c1 = loop {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            if let Ok(c) = DistributedCoordinatorClient::connect(&endpoint).await {
                break c;
            }
        };
        let mut c2 = DistributedCoordinatorClient::connect(&endpoint)
            .await
            .expect("second cancel client");

        let mut cancel_stream = c1
            .train_image_lora(TrainImageLoraRequest {
                job_id: "job-cancel-1".into(),
                model_path: ckpt_path.display().to_string(),
                image_dir: temp_root.display().to_string(),
                output_path: temp_root
                    .join("cancelled.safetensors")
                    .display()
                    .to_string(),
                resolution: 512,
                micro_batches: 1,
                steps: 10,
                learning_rate: 1e-4,
                rank: 4,
                alpha: 4.0,
                ..Default::default()
            })
            .await
            .expect("start cancellable train_image_lora");

        let _ = started_rx.await;
        let cancel_resp = c2
            .cancel_image_lora("job-cancel-1")
            .await
            .expect("send cancel_image_lora");
        assert!(cancel_resp.cancelled);

        let mut saw_error = false;
        while let Some(ev) = cancel_stream
            .message()
            .await
            .expect("drain cancelled stream")
        {
            if ImageLoraEventKind::try_from(ev.kind).ok()
                == Some(ImageLoraEventKind::ImageLoraEventError)
            {
                saw_error = true;
                assert!(ev.status.contains("cancelled"));
            }
        }
        assert!(saw_error, "expected ImageLoraEventError after cancellation");

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[tokio::test]
    async fn bearer_auth_token_verification_and_path_diagnostics() {
        let test_token = ["zigma", "auth", "fixture"].join("-");
        let temp_root =
            std::env::temp_dir().join(format!("zigma_auth_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).expect("create test temp root");

        let auth_svc = DistributedTrainingWorkerService::new("test-auth-worker")
            .with_auth_token(&test_token)
            .with_allowed_model_dirs(vec![temp_root.clone()]);

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test port");
        let auth_addr = listener.local_addr().expect("local addr");
        drop(listener);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(DistributedTrainingServiceServer::new(auth_svc))
                .serve(auth_addr)
                .await;
        });

        let endpoint = format!("http://{auth_addr}");
        let client_no_auth = loop {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            if let Ok(c) = DistributedCoordinatorClient::connect_with_token(&endpoint, None).await {
                break c;
            }
        };

        // 1. Unauthenticated request should fail with Unauthenticated
        let mut c_unauth = client_no_auth.clone();
        let unauth_err = c_unauth
            .probe_worker()
            .await
            .expect_err("should reject without token");
        assert!(
            unauth_err.to_string().contains("Authentication required")
                || unauth_err.to_string().contains("missing Authorization"),
            "expected Unauthenticated error, got: {unauth_err}"
        );

        // 2. Invalid token should fail with PermissionDenied
        let mut c_wrong = DistributedCoordinatorClient::connect_with_token(
            &endpoint,
            Some("wrong_token_here".into()),
        )
        .await
        .expect("connect with wrong token");
        let wrong_err = c_wrong
            .probe_worker()
            .await
            .expect_err("should reject wrong token");
        assert!(
            wrong_err.to_string().contains("Authentication failed")
                || wrong_err.to_string().contains("mismatch"),
            "expected PermissionDenied error, got: {wrong_err}"
        );

        // 3. Valid token should succeed
        let mut c_valid =
            DistributedCoordinatorClient::connect_with_token(&endpoint, Some(test_token))
                .await
                .expect("connect with valid token");
        let probe = c_valid
            .probe_worker()
            .await
            .expect("valid token probe succeeds");
        assert_eq!(probe.node_id, "test-auth-worker");

        // 4. Test path outside allowed_model_dirs fails with clear diagnostic mentioning --allowed-model-dir
        let forbidden_path = std::env::temp_dir()
            .join(format!("zigma_forbidden_{}", uuid::Uuid::new_v4()))
            .join("model.safetensors");
        let dir_err = c_valid
            .train_image_lora(TrainImageLoraRequest {
                model_path: forbidden_path.display().to_string(),
                image_dir: temp_root.display().to_string(),
                output_path: temp_root.join("out.safetensors").display().to_string(),
                steps: 1,
                rank: 4,
                resolution: 512,
                learning_rate: 1e-4,
                alpha: 4.0,
                ..Default::default()
            })
            .await
            .expect_err("forbidden path must be rejected");
        assert!(
            dir_err.to_string().contains("allowed worker directories")
                && dir_err.to_string().contains("--allowed-model-dir"),
            "expected clear allowed-model-dir diagnostic, got: {dir_err}"
        );

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn int8_block_wire_codec_roundtrip_and_validation() {
        for &len in &[0usize, 17, 64, 65, 512] {
            let mut src = Vec::with_capacity(len);
            for i in 0..len {
                let scale = if (i / 64) % 2 == 0 { 1.0 } else { 1e-12 };
                src.push(((i as f32 * 0.137).sin()) * scale);
            }
            let packed = pack_f32_to_int8_block_bytes(&src).expect("pack int8");
            assert_eq!(
                Some(packed.len()),
                int8_block_wire_byte_len(len),
                "unexpected byte len for {len}"
            );
            let decoded = unpack_int8_block_bytes_to_f32(&packed).expect("unpack int8");
            assert_eq!(decoded.len(), len);
            if len > 0 {
                let mut dot = 0.0f64;
                let mut norm_a = 0.0f64;
                let mut norm_b = 0.0f64;
                for (&a, &b) in src.iter().zip(decoded.iter()) {
                    dot += f64::from(a) * f64::from(b);
                    norm_a += f64::from(a) * f64::from(a);
                    norm_b += f64::from(b) * f64::from(b);
                }
                let cos = dot / (norm_a.sqrt() * norm_b.sqrt());
                assert!(
                    cos > 0.999,
                    "cosine similarity too low for len {len}: {cos}"
                );
            }
            let wire_dec = decode_wire_tensor(
                &packed,
                TensorWireDtype::TensorWireInt8BlockLe as i32,
                &[],
                &[],
                len,
                "test_int8",
            )
            .expect("decode_wire_tensor int8");
            assert_eq!(wire_dec.len(), len);
        }

        // All-zero block decodes cleanly to zeros.
        let zeros = vec![0.0f32; 70];
        let z_packed = pack_f32_to_int8_block_bytes(&zeros).expect("pack zeros");
        let z_decoded = unpack_int8_block_bytes_to_f32(&z_packed).expect("unpack zeros");
        assert!(z_decoded.iter().all(|&v| v == 0.0));

        // Reject NaN/Inf on pack.
        assert!(pack_f32_to_int8_block_bytes(&[1.0, f32::NAN]).is_err());
        assert!(pack_f32_to_int8_block_bytes(&[1.0, f32::INFINITY]).is_err());

        // Reject malformed header / truncated payload / non-finite or negative block scale.
        assert!(unpack_int8_block_bytes_to_f32(&[0, 1, 2]).is_err());
        let mut bad_scale = pack_f32_to_int8_block_bytes(&vec![1.0f32; 64]).expect("pack 64");
        bad_scale[4..8].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(unpack_int8_block_bytes_to_f32(&bad_scale).is_err());
        bad_scale[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(unpack_int8_block_bytes_to_f32(&bad_scale).is_err());
        assert!(unpack_int8_block_bytes_to_f32(&bad_scale[..bad_scale.len() - 1]).is_err());
    }

    #[tokio::test]
    async fn loopback_distributed_batched_b2_and_int8_wire_parity() {
        let cfg = TransformerConfig {
            vocab_size: 24,
            d_model: 16,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 16,
            ..Default::default()
        };
        let model = crate::training::model::TransformerLm::new_seeded(cfg.clone(), 42);
        let init_weights = model.export_weights();
        let trainer_cfg = crate::training::trainer::TrainerConfig {
            seq_len: 6,
            batch_size: 2,
            learning_rate: 1e-3,
            weight_decay: 0.0,
            max_steps: 2,
            ..Default::default()
        };

        let svc_f32 = DistributedTrainingWorkerService::new("loopback-b2-f32");
        let listener_f32 = std::net::TcpListener::bind("127.0.0.1:0").expect("bind f32 port");
        let addr_f32 = listener_f32.local_addr().expect("f32 addr");
        drop(listener_f32);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(DistributedTrainingServiceServer::new(svc_f32))
                .serve(addr_f32)
                .await;
        });

        let svc_int8 = DistributedTrainingWorkerService::new("loopback-b2-int8");
        let listener_int8 = std::net::TcpListener::bind("127.0.0.1:0").expect("bind int8 port");
        let addr_int8 = listener_int8.local_addr().expect("int8 addr");
        drop(listener_int8);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(DistributedTrainingServiceServer::new(svc_int8))
                .serve(addr_int8)
                .await;
        });

        let mut client_f32 = loop {
            tokio::time::sleep(Duration::from_millis(20)).await;
            if let Ok(c) =
                DistributedCoordinatorClient::connect(&format!("http://{addr_f32}")).await
            {
                break c;
            }
        };
        let mut client_int8 = loop {
            tokio::time::sleep(Duration::from_millis(20)).await;
            if let Ok(c) =
                DistributedCoordinatorClient::connect(&format!("http://{addr_int8}")).await
            {
                break c;
            }
        };

        client_f32
            .init_session_state_with_batch_options(
                "b2-f32",
                &cfg,
                1,
                2,
                trainer_cfg.learning_rate,
                trainer_cfg.weight_decay,
                Some(&init_weights),
                None,
                &trainer_cfg,
                TensorWireDtype::TensorWireF32Le,
                false,
                2,
            )
            .await
            .expect("init f32 b2 session");
        client_int8
            .init_session_state_with_batch_options(
                "b2-int8",
                &cfg,
                1,
                2,
                trainer_cfg.learning_rate,
                trainer_cfg.weight_decay,
                Some(&init_weights),
                None,
                &trainer_cfg,
                TensorWireDtype::TensorWireInt8BlockLe,
                false,
                2,
            )
            .await
            .expect("init int8 b2 session");

        let batch_size = 2usize;
        let seq_len = 6usize;
        let boundary: Vec<f32> = (0..(batch_size * seq_len * cfg.d_model))
            .map(|i| ((i as f32 * 0.11).sin()) * 0.5)
            .collect();
        let targets: Vec<u32> = (0..(batch_size * seq_len))
            .map(|i| ((i * 5 + 3) % cfg.vocab_size) as u32)
            .collect();

        let eval_f32 = client_f32
            .evaluate_pipeline_batched_with_wire_dtype(
                "b2-f32",
                0,
                batch_size,
                seq_len,
                cfg.d_model,
                boundary.clone(),
                targets.clone(),
                TensorWireDtype::TensorWireF32Le,
            )
            .await
            .expect("eval f32");
        let eval_int8 = client_int8
            .evaluate_pipeline_batched_with_wire_dtype(
                "b2-int8",
                0,
                batch_size,
                seq_len,
                cfg.d_model,
                boundary.clone(),
                targets.clone(),
                TensorWireDtype::TensorWireInt8BlockLe,
            )
            .await
            .expect("eval int8");
        assert!(eval_f32.is_finite() && eval_int8.is_finite());
        assert!(
            (eval_f32 - eval_int8).abs() < 0.05,
            "eval loss drift: f32={eval_f32}, int8={eval_int8}"
        );

        let (loss_f32, grad_f32, sent_f32, recv_f32) = client_f32
            .step_pipeline_batched_with_wire_dtype(
                "b2-f32",
                0,
                batch_size,
                seq_len,
                cfg.d_model,
                boundary.clone(),
                targets.clone(),
                true,
                TensorWireDtype::TensorWireF32Le,
            )
            .await
            .expect("step f32");
        let (loss_int8, grad_int8, sent_int8, recv_int8) = client_int8
            .step_pipeline_batched_with_wire_dtype(
                "b2-int8",
                0,
                batch_size,
                seq_len,
                cfg.d_model,
                boundary,
                targets,
                true,
                TensorWireDtype::TensorWireInt8BlockLe,
            )
            .await
            .expect("step int8");
        assert_eq!(grad_f32.len(), batch_size * seq_len * cfg.d_model);
        assert_eq!(grad_int8.len(), batch_size * seq_len * cfg.d_model);
        assert!(sent_int8 < sent_f32 / 3 && recv_int8 < recv_f32 / 3);
        assert!(
            (loss_f32 - loss_int8).abs() < 0.05,
            "step loss drift: f32={loss_f32}, int8={loss_int8}"
        );
        assert!(grad_int8.iter().all(|v| v.is_finite()));

        let _ = client_f32.terminate_session("b2-f32").await;
        let _ = client_int8.terminate_session("b2-int8").await;
    }
}

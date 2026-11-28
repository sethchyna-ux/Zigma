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

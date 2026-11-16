use futures::StreamExt;
use tonic::Request;
use zigma_core::zgeneration::distributed_training_service_server::DistributedTrainingService;
use zigma_core::{training::*, zgeneration::*};
fn cfg() -> TransformerConfig {
    TransformerConfig {
        vocab_size: 8,
        d_model: 8,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 12,
        max_seq_len: 8,
        ..Default::default()
    }
}
fn request() -> InitSessionRequest {
    InitSessionRequest {
        session_id: "s".into(),
        config_json: serde_json::to_string(&cfg()).unwrap(),
        stage_start_layer: 1,
        stage_end_layer: 2,
        learning_rate: 0.001,
        weight_decay: 0.01,
        ..Default::default()
    }
}
fn step() -> PipelineStepRequest {
    PipelineStepRequest {
        session_id: "s".into(),
        step: 0,
        seq_len: 4,
        hidden_dim: 8,
        activations: vec![0.5; 32],
        target_tokens: vec![1; 4],
        commit_update: true,
    }
}
#[tokio::test]
async fn worker_rejects_bad_requests_and_restores_complete_snapshot() {
    let service = DistributedTrainingWorkerService::new("test");
    service
        .init_training_session(Request::new(request()))
        .await
        .unwrap();
    let mut invalid = step();
    invalid.activations.pop();
    assert_eq!(
        service
            .step_pipeline(Request::new(invalid))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    let mut stale = step();
    stale.session_id = "other".into();
    assert!(service.step_pipeline(Request::new(stale)).await.is_err());
    service.step_pipeline(Request::new(step())).await.unwrap();
    assert!(service.step_pipeline(Request::new(step())).await.is_err());
    let dir = std::env::temp_dir().join(format!("zigma-worker-{}", uuid::Uuid::new_v4()));
    let response = service
        .save_checkpoint(Request::new(WorkerSaveCheckpointRequest {
            session_id: "s".into(),
            step: 1,
            checkpoint_dir: dir.display().to_string(),
            keep_checkpoints: 3,
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(std::path::Path::new(&response.checkpoint_path).is_file());
    let snapshot: checkpoint::WorkerSnapshot =
        zigma_core::training::distributed::decode_snapshot(&response.snapshot_json).unwrap();
    assert!(!snapshot.optimizer_m.is_empty());
    assert_eq!(snapshot.step, 1);
    let mut stream = service
        .stream_checkpoint_chunk(Request::new(StreamCheckpointRequest {
            session_id: "s".into(),
            step: 1,
        }))
        .await
        .unwrap()
        .into_inner();
    let mut streamed = Vec::new();
    let mut expected_offset = 0_u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        assert_eq!(chunk.offset, expected_offset);
        expected_offset += chunk.data.len() as u64;
        streamed.extend_from_slice(&chunk.data);
        if chunk.eof {
            assert_eq!(expected_offset, chunk.total_size);
        }
    }
    let streamed_snapshot = zigma_core::training::distributed::decode_snapshot(&streamed).unwrap();
    assert_eq!(streamed_snapshot.step, 1);
    let restored = DistributedTrainingWorkerService::new("restored");
    let mut init = request();
    init.resume_snapshot_json = response.snapshot_json;
    restored
        .init_training_session(Request::new(init))
        .await
        .unwrap();
    let mut next = step();
    next.step = 1;
    let a = service
        .step_pipeline(Request::new(next.clone()))
        .await
        .unwrap()
        .into_inner();
    let b = restored
        .step_pipeline(Request::new(next))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(a.loss, b.loss);
    assert_eq!(a.grad_activations, b.grad_activations);
    {
        let a = service.worker.lock().await;
        let b = restored.worker.lock().await;
        let a = a.as_ref().unwrap();
        let b = b.as_ref().unwrap();
        assert_eq!(a.export_weights(), b.export_weights());
        assert_eq!(a.optimizer_m, b.optimizer_m);
        assert_eq!(a.optimizer_v, b.optimizer_v);
    }
    let invalid_path = dir.join("not-a-directory");
    std::fs::write(&invalid_path, b"occupied").unwrap();
    assert!(restored
        .save_checkpoint(Request::new(WorkerSaveCheckpointRequest {
            session_id: "s".into(),
            step: 2,
            checkpoint_dir: invalid_path.display().to_string(),
            keep_checkpoints: 3,
        }))
        .await
        .is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn worker_commits_accumulated_gradients_at_boundary() {
    let service = DistributedTrainingWorkerService::new("accumulator");
    service
        .init_training_session(Request::new(request()))
        .await
        .expect("initialize worker");
    let mut first = step();
    first.commit_update = false;
    service
        .step_pipeline(Request::new(first))
        .await
        .expect("accumulate first micro-batch");
    let second = step();
    service
        .step_pipeline(Request::new(second))
        .await
        .expect("commit second micro-batch");
    let snapshot = service.worker.lock().await.as_ref().unwrap().snapshot();
    assert_eq!(snapshot.step, 1);
    assert!(!snapshot.optimizer_m.is_empty());
}
#[test]
fn file_batches_resume_and_short_inputs_stop() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("zigma-data-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    let file = dir.join("data");
    std::fs::write(&file, (0..32).collect::<Vec<u8>>()).unwrap();
    let mut original = FileTokenStream::open(&file, 256).unwrap();
    original.next_batch(4).unwrap();
    let cursor = original.cursor();
    let mut restored = FileTokenStream::open(&file, 256).unwrap();
    restored.seek(cursor).unwrap();
    assert_eq!(original.next_batch(4), restored.next_batch(4));
    let binary = dir.join("binary");
    let mut f = std::fs::File::create(&binary).unwrap();
    for i in 0..32u16 {
        f.write_all(&i.to_le_bytes()).unwrap();
    }
    drop(f);
    let mut original = BinaryTokenStream::open(&binary, 256).unwrap();
    original.next_batch(4).unwrap();
    let mut restored = BinaryTokenStream::open(&binary, 256).unwrap();
    restored.seek(original.cursor()).unwrap();
    assert_eq!(original.next_batch(4), restored.next_batch(4));
    std::fs::write(&file, b"a").unwrap();
    let mut short = FileTokenStream::open(&file, 256).unwrap();
    assert!(short.next_batch(4).is_none());
    assert!(SyntheticTokenDataset::new(0, 8).next_batch(4).is_none());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn changed_dataset_and_legacy_resume_are_rejected() {
    let dir = std::env::temp_dir().join(format!("zigma-resume-{}", uuid::Uuid::new_v4()));
    let config = TrainerConfig {
        max_steps: 1,
        seq_len: 4,
        ..Default::default()
    };
    let mut trainer =
        Trainer::new(TransformerLm::new_seeded(cfg(), 4), config.clone(), &dir).unwrap();
    assert!(matches!(
        trainer.train(&mut SyntheticTokenDataset::new(64, 8)),
        TrainExitStatus::Completed { .. }
    ));
    let path = dir.join("step_00000001");
    let mut resumed = Trainer::resume_from(&path, config.clone(), &dir).unwrap();
    assert!(matches!(
        resumed.train(&mut SyntheticTokenDataset::new(65, 8)),
        TrainExitStatus::Aborted(_)
    ));
    let mut snapshot = CheckpointManager::load(&path).unwrap();
    snapshot.resume.version = 0;
    CheckpointManager::new(&dir)
        .unwrap()
        .save(&snapshot)
        .unwrap();
    assert!(Trainer::resume_from(&path, config, &dir).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn incomplete_snapshot_is_not_published_as_latest() {
    let dir = std::env::temp_dir().join(format!("zigma-atomic-{}", uuid::Uuid::new_v4()));
    let mut trainer = Trainer::new(
        TransformerLm::new_seeded(cfg(), 7),
        TrainerConfig {
            max_steps: 1,
            seq_len: 4,
            ..Default::default()
        },
        &dir,
    )
    .unwrap();
    assert!(matches!(
        trainer.train(&mut SyntheticTokenDataset::new(64, 8)),
        TrainExitStatus::Completed { .. }
    ));
    let incomplete = dir.join("step_99999999");
    std::fs::create_dir(&incomplete).unwrap();
    std::fs::write(incomplete.join(".checkpoint-crash.tmp"), b"{incomplete").unwrap();
    let manager = CheckpointManager::new(&dir).unwrap();
    assert_eq!(manager.latest().unwrap().unwrap().step, 1);
    assert_eq!(manager.list().unwrap().len(), 1);
    assert_eq!(manager.prune(1).unwrap(), 0);
    assert!(dir.join("step_00000001/checkpoint.json").is_file());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn compact_worker_snapshot_roundtrip_and_truncation() {
    use zigma_core::training::distributed::{
        decode_snapshot, encode_snapshot, DistributedStageWorker,
    };
    let worker = DistributedStageWorker::new("wire-test", cfg(), 1, 2, 0.001, 0.01);
    let mut snapshot = worker.snapshot();
    snapshot.step = 1;
    snapshot.optimizer_m = snapshot
        .weights
        .iter()
        .map(|(n, v)| (n.clone(), vec![0.1; v.len()]))
        .collect();
    snapshot.optimizer_v = snapshot.optimizer_m.clone();
    let bytes = encode_snapshot(&snapshot).unwrap();
    let decoded = decode_snapshot(&bytes).unwrap();
    assert_eq!(decoded.weights, snapshot.weights);
    assert_eq!(decoded.optimizer_m, snapshot.optimizer_m);
    assert_eq!(decoded.optimizer_v, snapshot.optimizer_v);
    assert_eq!(decoded.step, 1);
    let floats = snapshot.weights.values().map(Vec::len).sum::<usize>() * 3;
    assert!(bytes.len() < floats * 4 + 8192);
    assert!(decode_snapshot(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(decode_snapshot(&trailing).is_err());
    assert_eq!(
        decode_snapshot(&serde_json::to_vec(&snapshot).unwrap())
            .unwrap()
            .weights,
        snapshot.weights
    );
}

#[test]
fn tampered_worker_manifest_hash_rejects_exact_resume() {
    let dir = std::env::temp_dir().join(format!("zigma-hash-{}", uuid::Uuid::new_v4()));
    let config = cfg();
    let model = TransformerLm::new_seeded(config.clone(), 9);
    let worker = checkpoint::WorkerSnapshot {
        version: 2,
        step: 0,
        start_layer: 1,
        end_layer: 2,
        config: config.clone(),
        weights: std::collections::HashMap::new(),
        optimizer_m: std::collections::HashMap::new(),
        optimizer_v: std::collections::HashMap::new(),
        trainer: TrainerConfig::default(),
    };
    let checkpoint = TrainingCheckpoint {
        resume: checkpoint::ResumeState {
            version: 2,
            trainer: Some(TrainerConfig::default()),
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot_hash: Some("sha256:tampered".into()),
            execution_plan_hash: None,
            worker: Some(worker),
        },
        step: 0,
        epoch: 0,
        loss: 0.0,
        validation_loss: None,
        learning_rate: 3e-4,
        dataset_cursor: 0,
        config,
        weights: model.export_weights(),
        optimizer_m: std::collections::HashMap::new(),
        optimizer_v: std::collections::HashMap::new(),
        timestamp_utc: "2026-11-12T00:00:00Z".into(),
    };
    let manager = CheckpointManager::new(&dir).unwrap();
    let path = manager.save(&checkpoint).unwrap();
    let result = Trainer::resume_from(&path, TrainerConfig::default(), &dir);
    assert!(result
        .err()
        .is_some_and(|error| error.to_string().contains("manifest hash mismatch")));
    std::fs::remove_dir_all(dir).unwrap();
}

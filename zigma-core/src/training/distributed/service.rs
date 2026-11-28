use super::codec::{
    decode_snapshot, decode_wire_tensor, encode_snapshot, encode_wire_tensor,
    pack_f32_to_bf16_bytes, unpack_weights_bin, validate_optimizer_moment_map, validate_weights,
};
use super::diffusion_worker::{
    default_allowed_model_dirs, init_diffusion_worker_session, step_diffusion_unet_session,
    DiffusionWorkerSession,
};
use super::stage_worker::DistributedStageWorker;
use super::DistributedError;
use crate::training::model::TransformerConfig;
use crate::zgeneration::distributed_training_service_server::DistributedTrainingService;
use crate::zgeneration::{
    CheckpointChunk, CommitPipelineGradientsRequest, CommitPipelineGradientsResponse,
    DiscardPipelineGradientsRequest, DiscardPipelineGradientsResponse, EvaluatePipelineRequest,
    EvaluatePipelineResponse, InitDiffusionWorkerRequest, InitDiffusionWorkerResponse,
    InitSessionRequest, InitSessionResponse, PipelineStepRequest, PipelineStepResponse,
    PreparePipelineCommitRequest, PreparePipelineCommitResponse, ProbeWorkerRequest,
    ProbeWorkerResponse, StepDiffusionUnetRequest, StepDiffusionUnetResponse,
    StreamCheckpointRequest, TensorParallelMatmulRequest, TensorParallelMatmulResponse,
    TensorWireDtype, TerminateDiffusionWorkerRequest, TerminateDiffusionWorkerResponse,
    TerminateSessionRequest, TerminateSessionResponse, WorkerSaveCheckpointRequest,
    WorkerSaveCheckpointResponse,
};
use futures::Stream;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use tonic::{Request, Response, Status};

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Tonic gRPC service for distributed training compute workers.
#[derive(Clone)]
pub struct DistributedTrainingWorkerService {
    pub node_id: String,
    pub worker: Arc<tokio::sync::Mutex<Option<DistributedStageWorker>>>,
    pub gpu: Option<Arc<crate::compute::WgpuEngine>>,
    pub diffusion_worker: Arc<tokio::sync::Mutex<Option<DiffusionWorkerSession>>>,
    auth_token: Option<String>,
    allowed_model_dirs: Vec<std::path::PathBuf>,
}

impl DistributedTrainingWorkerService {
    pub fn new(node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            worker: Arc::new(tokio::sync::Mutex::new(None)),
            gpu: None,
            diffusion_worker: Arc::new(tokio::sync::Mutex::new(None)),
            auth_token: None,
            allowed_model_dirs: default_allowed_model_dirs(),
        }
    }

    pub fn with_gpu(mut self, gpu: Option<Arc<crate::compute::WgpuEngine>>) -> Self {
        self.gpu = gpu;
        self
    }

    pub fn with_auth_token(mut self, token: Option<String>) -> Self {
        self.auth_token = token.and_then(|t| {
            let trimmed = t.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        self
    }

    pub fn with_allowed_model_dirs(mut self, dirs: Vec<std::path::PathBuf>) -> Self {
        if !dirs.is_empty() {
            self.allowed_model_dirs = dirs;
        }
        self
    }

    fn authorize<T>(&self, request: &Request<T>) -> Result<(), Status> {
        let Some(ref expected) = self.auth_token else {
            return Ok(());
        };
        let header = request
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| Status::unauthenticated("missing or invalid bearer token"))?;
        let presented = header
            .strip_prefix("Bearer ")
            .or_else(|| header.strip_prefix("bearer "))
            .unwrap_or("");
        if !constant_time_eq(presented.as_bytes(), expected.as_bytes()) {
            return Err(Status::unauthenticated("missing or invalid bearer token"));
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl DistributedTrainingService for DistributedTrainingWorkerService {
    type StreamCheckpointChunkStream =
        Pin<Box<dyn Stream<Item = Result<CheckpointChunk, Status>> + Send + 'static>>;

    async fn probe_worker(
        &self,
        request: Request<ProbeWorkerRequest>,
    ) -> Result<Response<ProbeWorkerResponse>, Status> {
        self.authorize(&request)?;
        let lock = self.worker.lock().await;
        let (backend, session_active, step) = lock
            .as_ref()
            .map(|worker| (worker.training_backend.clone(), true, worker.step as u64))
            .unwrap_or_else(|| ("idle".into(), false, 0));
        Ok(Response::new(ProbeWorkerResponse {
            node_id: self.node_id.clone(),
            backend,
            session_active,
            step,
            payload: request.into_inner().payload,
        }))
    }

    async fn init_training_session(
        &self,
        request: Request<InitSessionRequest>,
    ) -> Result<Response<InitSessionResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let config: TransformerConfig =
                serde_json::from_str(&req.config_json).map_err(|e| {
                    Status::invalid_argument(format!("Malformed TransformerConfig JSON: {e}"))
                })?;

            config.validate().map_err(Status::invalid_argument)?;
            if req.session_id.is_empty()
                || req.stage_start_layer >= req.stage_end_layer
                || req.stage_end_layer as usize > config.num_layers
            {
                return Err(Status::invalid_argument(
                    "invalid session or layer partition",
                ));
            }
            let backend_trimmed = req.training_backend.trim();
            if !backend_trimmed.is_empty() && !matches!(backend_trimmed, "cpu" | "wgpu") {
                return Err(Status::invalid_argument("unknown training backend"));
            }
            let effective_backend = if backend_trimmed.is_empty() {
                tracing::warn!(
                    node_id = %service.node_id,
                    session_id = %req.session_id,
                    "init_training_session received empty training_backend; defaulting to 'cpu'"
                );
                "cpu"
            } else {
                backend_trimmed
            };
            let allocated_layers = req.stage_end_layer.saturating_sub(req.stage_start_layer);
            let backend = format!("Burn autodiff / {effective_backend}");

            // Check if this is an incremental optimizer chunk upload for an already-initialized session
            if !req.resume_snapshot_json.is_empty()
                && req.initial_weights_bin.is_empty()
                && req.initial_weights_json.is_empty()
            {
                let snapshot: crate::training::checkpoint::WorkerSnapshot =
                    decode_snapshot(&req.resume_snapshot_json)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?;
                if snapshot.weights.is_empty()
                    && (!snapshot.optimizer_m.is_empty()
                        || !snapshot.optimizer_v.is_empty()
                        || snapshot.step > 0)
                {
                    let mut lock = service.worker.lock().await;
                    let Some(existing) = lock.as_mut() else {
                        return Err(Status::failed_precondition(
                            "Incremental optimizer snapshot sent without active worker session",
                        ));
                    };
                    if snapshot.version != 2
                        || existing.session_id != req.session_id
                        || snapshot.config != existing.config
                        || snapshot.start_layer != existing.stage_start_layer
                        || snapshot.end_layer != existing.stage_end_layer
                    {
                        return Err(Status::invalid_argument("incompatible worker snapshot"));
                    }
                    let expected = existing.export_weights();
                    validate_optimizer_moment_map(&expected, &snapshot.optimizer_m, "optimizer_m")?;
                    validate_optimizer_moment_map(&expected, &snapshot.optimizer_v, "optimizer_v")?;
                    existing.optimizer_m.extend(snapshot.optimizer_m);
                    existing.optimizer_v.extend(snapshot.optimizer_v);
                    existing.resident = None;
                    if snapshot.step > 0 {
                        if existing.optimizer_m.len() != expected.len()
                            || existing.optimizer_v.len() != expected.len()
                        {
                            return Err(Status::invalid_argument(
                                "incomplete worker optimizer snapshot",
                            ));
                        }
                        existing.step = snapshot.step;
                        if !req.optimizer_config_json.is_empty() {
                            existing.optimizer_config =
                                serde_json::from_str(&req.optimizer_config_json)
                                    .map_err(|e| Status::invalid_argument(e.to_string()))?;
                        } else {
                            existing.optimizer_config = snapshot.trainer;
                        }
                        if !existing.optimizer_config.learning_rate.is_finite()
                            || existing.optimizer_config.learning_rate <= 0.0
                            || !existing.optimizer_config.weight_decay.is_finite()
                            || existing.optimizer_config.weight_decay < 0.0
                            || !existing.optimizer_config.beta1.is_finite()
                            || existing.optimizer_config.beta1 <= 0.0
                            || existing.optimizer_config.beta1 >= 1.0
                            || !existing.optimizer_config.beta2.is_finite()
                            || existing.optimizer_config.beta2 <= 0.0
                            || existing.optimizer_config.beta2 >= 1.0
                            || !existing.optimizer_config.eps.is_finite()
                            || existing.optimizer_config.eps <= 0.0
                            || !existing.optimizer_config.grad_clip_norm.is_finite()
                            || existing.optimizer_config.grad_clip_norm < 0.0
                        {
                            return Err(Status::invalid_argument(
                                "invalid optimizer hyperparameters",
                            ));
                        }
                    }
                    return Ok(Response::new(InitSessionResponse {
                        ready: true,
                        backend,
                        allocated_layers,
                        bf16_boundary_enabled: existing.use_bf16_boundary,
                        message: format!(
                            "Worker '{}' optimizer chunk loaded ({}/{} m, {}/{} v)",
                            service.node_id,
                            existing.optimizer_m.len(),
                            expected.len(),
                            existing.optimizer_v.len(),
                            expected.len()
                        ),
                    }));
                }
            }

            // 1. Evict any loaded Diffusion UNet / VAE session and drop old training worker FIRST
            // so memory is reclaimed before allocating the new stage_worker.
            {
                let mut diff_lock = service.diffusion_worker.lock().await;
                *diff_lock = None;
            }
            {
                let mut lock = service.worker.lock().await;
                let mut should_flush_wgpu = effective_backend == "wgpu" || service.gpu.is_some();
                if let Some(old_worker) = lock.take() {
                    if old_worker.training_backend == "wgpu" {
                        should_flush_wgpu = true;
                    }
                    if let Some(ref gpu) = old_worker.gpu {
                        gpu.flush_and_reclaim();
                    }
                    drop(old_worker);
                }
                if should_flush_wgpu {
                    let wgpu_dev = burn::tensor::Device::wgpu(Default::default());
                    let _ = wgpu_dev.sync();
                    wgpu_dev.memory_cleanup();
                }
            }

            let mut stage_worker = DistributedStageWorker::new(
                req.session_id,
                config,
                req.stage_start_layer as usize,
                req.stage_end_layer as usize,
                req.learning_rate,
                req.weight_decay,
            );
            stage_worker.gpu = service.gpu.clone();
            stage_worker.training_backend = effective_backend.to_string();
            stage_worker.use_bf16_boundary = req.use_bf16_boundary;
            if !req.optimizer_config_json.is_empty() {
                stage_worker.optimizer_config = serde_json::from_str(&req.optimizer_config_json)
                    .map_err(|e| Status::invalid_argument(e.to_string()))?;
            }
            if !req.resume_snapshot_json.is_empty() {
                let snapshot: crate::training::checkpoint::WorkerSnapshot =
                    decode_snapshot(&req.resume_snapshot_json)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?;
                if snapshot.version != 2
                    || snapshot.config != stage_worker.config
                    || snapshot.start_layer != stage_worker.stage_start_layer
                    || snapshot.end_layer != stage_worker.stage_end_layer
                {
                    return Err(Status::invalid_argument("incompatible worker snapshot"));
                }
                validate_weights(&stage_worker.export_weights(), &snapshot.weights)?;
                stage_worker.load_weights(&snapshot.weights);
                if snapshot.step > 0 {
                    let expected = stage_worker.export_weights();
                    if snapshot.optimizer_m.len() != expected.len()
                        || snapshot.optimizer_v.len() != expected.len()
                        || expected.iter().any(|(n, w)| {
                            snapshot.optimizer_m.get(n).is_none_or(|v| {
                                v.len() != w.len()
                                    || !crate::compute::zig_kernels::check_finite_f32(v)
                            }) || snapshot.optimizer_v.get(n).is_none_or(|v| {
                                v.len() != w.len()
                                    || !crate::compute::zig_kernels::check_finite_f32(v)
                            })
                        })
                    {
                        return Err(Status::invalid_argument(
                            "incomplete worker optimizer snapshot",
                        ));
                    }
                }
                stage_worker.optimizer_m = snapshot.optimizer_m;
                stage_worker.optimizer_v = snapshot.optimizer_v;
                stage_worker.step = snapshot.step;
                if req.optimizer_config_json.is_empty() {
                    stage_worker.optimizer_config = snapshot.trainer;
                }
            }

            if req.resume_snapshot_json.is_empty() && !req.initial_weights_bin.is_empty() {
                let weights = unpack_weights_bin(&req.initial_weights_bin);
                validate_weights(&stage_worker.export_weights(), &weights)?;
                stage_worker.load_weights(&weights);
            } else if req.resume_snapshot_json.is_empty() && !req.initial_weights_json.is_empty() {
                let weights =
                    serde_json::from_str::<HashMap<String, Vec<f32>>>(&req.initial_weights_json)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?;
                validate_weights(&stage_worker.export_weights(), &weights)?;
                stage_worker.load_weights(&weights);
            }

            if !stage_worker.optimizer_config.learning_rate.is_finite()
                || stage_worker.optimizer_config.learning_rate <= 0.0
                || !stage_worker.optimizer_config.weight_decay.is_finite()
                || stage_worker.optimizer_config.weight_decay < 0.0
                || !stage_worker.optimizer_config.beta1.is_finite()
                || stage_worker.optimizer_config.beta1 <= 0.0
                || stage_worker.optimizer_config.beta1 >= 1.0
                || !stage_worker.optimizer_config.beta2.is_finite()
                || stage_worker.optimizer_config.beta2 <= 0.0
                || stage_worker.optimizer_config.beta2 >= 1.0
                || !stage_worker.optimizer_config.eps.is_finite()
                || stage_worker.optimizer_config.eps <= 0.0
                || !stage_worker.optimizer_config.grad_clip_norm.is_finite()
                || stage_worker.optimizer_config.grad_clip_norm < 0.0
            {
                return Err(Status::invalid_argument(
                    "invalid optimizer hyperparameters",
                ));
            }

            let is_resident = stage_worker.is_device_resident();
            let bf16_enabled = stage_worker.use_bf16_boundary;
            tracing::info!(
                node_id = %service.node_id,
                session_id = %stage_worker.session_id,
                backend = effective_backend,
                device_resident = is_resident,
                bf16_boundary = bf16_enabled,
                allocated_layers,
                "Initialized distributed training worker session"
            );

            let mut lock = service.worker.lock().await;
            *lock = Some(stage_worker);

            Ok(Response::new(InitSessionResponse {
                ready: true,
                backend,
                allocated_layers,
                bf16_boundary_enabled: bf16_enabled,
                message: format!(
                    "Worker '{}' initialized with {} pipeline layers (backend: {}, device_resident: {})",
                    service.node_id, allocated_layers, effective_backend, is_resident
                ),
            }))
        })
        .await
    }

    async fn step_pipeline(
        &self,
        request: Request<PipelineStepRequest>,
    ) -> Result<Response<PipelineStepResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let seq = req.seq_len as usize;
            let hidden_dim = req.hidden_dim as usize;
            if seq == 0 || hidden_dim == 0 || req.target_tokens.len() != seq {
                return Err(Status::invalid_argument(
                    "invalid pipeline tensor dimensions or target tokens",
                ));
            }
            let expected_elems = seq
                .checked_mul(hidden_dim)
                .ok_or_else(|| Status::invalid_argument("pipeline tensor size overflow"))?;
            let req_used_legacy_bf16 =
                req.activations_bin.is_empty() && !req.activations_bf16.is_empty();
            let req_bf16 = (!req.activations_bin.is_empty()
                && req.wire_dtype == TensorWireDtype::TensorWireBf16Le as i32)
                || req_used_legacy_bf16;
            let activations = decode_wire_tensor(
                &req.activations_bin,
                req.wire_dtype,
                &req.activations_bf16,
                &req.activations,
                expected_elems,
                "pipeline boundary activations",
            )?;
            let target_tokens = req.target_tokens;

            let (loss, grad_activations, respond_bf16) = {
                let mut lock = service.worker.lock().await;
                let worker = lock.as_mut().ok_or_else(|| {
                    Status::failed_precondition(
                        "Distributed training session uninitialized on worker",
                    )
                })?;

                if req.session_id != worker.session_id || req.step != worker.step as u64 {
                    return Err(Status::failed_precondition("session/step mismatch; restore the last complete checkpoint after transport failure"));
                }
                if seq > worker.config.max_seq_len
                    || hidden_dim != worker.config.d_model
                    || target_tokens
                        .iter()
                        .any(|&t| t as usize >= worker.config.vocab_size)
                {
                    return Err(Status::invalid_argument(
                        "invalid pipeline tensor dimensions, tokens, or values",
                    ));
                }
                let respond_bf16 = worker.use_bf16_boundary || req_bf16;
                let (loss, grad_activations) = worker
                    .step_async_with_commit_inner(
                        &activations,
                        &target_tokens,
                        seq,
                        req.commit_update,
                        true,
                    )
                    .await
                    .map_err(|e| match e {
                        DistributedError::NonFinite(msg) => {
                            Status::failed_precondition(format!("NON_FINITE: {msg}"))
                        }
                        other => Status::internal(other.to_string()),
                    })?;
                (loss, grad_activations, respond_bf16)
            };

            let wire_dtype = if respond_bf16 {
                TensorWireDtype::TensorWireBf16Le
            } else {
                TensorWireDtype::TensorWireF32Le
            };
            let (grad_activations_bf16, grad_activations_bin) = if req_used_legacy_bf16 {
                (pack_f32_to_bf16_bytes(&grad_activations), Vec::new())
            } else {
                (Vec::new(), encode_wire_tensor(&grad_activations, wire_dtype))
            };

            Ok(Response::new(PipelineStepResponse {
                loss,
                grad_activations: Vec::new(),
                grad_activations_bf16,
                grad_activations_bin,
                wire_dtype: wire_dtype as i32,
                step: req.step,
            }))
        })
        .await
    }

    async fn evaluate_pipeline(
        &self,
        request: Request<EvaluatePipelineRequest>,
    ) -> Result<Response<EvaluatePipelineResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let seq = req.seq_len as usize;
            let hidden_dim = req.hidden_dim as usize;
            if seq == 0 || hidden_dim == 0 || req.target_tokens.len() != seq {
                return Err(Status::invalid_argument(
                    "invalid evaluation tensor dimensions or target tokens",
                ));
            }
            let expected_elems = seq
                .checked_mul(hidden_dim)
                .ok_or_else(|| Status::invalid_argument("evaluation tensor size overflow"))?;
            let activations = decode_wire_tensor(
                &req.activations_bin,
                req.wire_dtype,
                &req.activations_bf16,
                &req.activations,
                expected_elems,
                "evaluation boundary activations",
            )?;
            let target_tokens = req.target_tokens;

            let loss = {
                let lock = service.worker.lock().await;
                let worker = lock.as_ref().ok_or_else(|| {
                    Status::failed_precondition(
                        "Distributed training session uninitialized on worker",
                    )
                })?;
                if req.session_id != worker.session_id || req.step != worker.step as u64 {
                    return Err(Status::failed_precondition("session/step mismatch"));
                }
                if hidden_dim != worker.config.d_model {
                    return Err(Status::invalid_argument(
                        "invalid evaluation hidden dimension",
                    ));
                }
                worker
                    .evaluate_batch_inner(&activations, &target_tokens, seq, true)
                    .map_err(|error| Status::invalid_argument(error.to_string()))?
            };
            Ok(Response::new(EvaluatePipelineResponse { loss }))
        })
        .await
    }

    async fn prepare_pipeline_commit(
        &self,
        request: Request<PreparePipelineCommitRequest>,
    ) -> Result<Response<PreparePipelineCommitResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch"));
            }
            let prepared = worker
                .prepare_pending_gradients()
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
            Ok(Response::new(PreparePipelineCommitResponse {
                grad_norm_sq: prepared.grad_norm_sq,
                gradients_finite: prepared.gradients_finite,
                pending_steps: prepared.pending_steps as u32,
                mean_loss: prepared.mean_loss,
            }))
        })
        .await
    }

    async fn discard_pipeline_gradients(
        &self,
        request: Request<DiscardPipelineGradientsRequest>,
    ) -> Result<Response<DiscardPipelineGradientsResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch"));
            }
            worker.discard_pending_gradients();
            Ok(Response::new(DiscardPipelineGradientsResponse {
                success: true,
            }))
        })
        .await
    }

    async fn commit_pipeline_gradients(
        &self,
        request: Request<CommitPipelineGradientsRequest>,
    ) -> Result<Response<CommitPipelineGradientsResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch"));
            }
            if req.learning_rate > 0.0 {
                worker.learning_rate = req.learning_rate;
                worker.optimizer_config.learning_rate = req.learning_rate;
            }
            let external_scale = req.use_external_grad_scale.then_some(req.grad_scale);
            let loss = worker
                .commit_pending_gradients_with_scale(external_scale)
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
            Ok(Response::new(CommitPipelineGradientsResponse {
                success: true,
                step: worker.step as u64,
                loss,
            }))
        })
        .await
    }

    async fn tensor_parallel_matmul(
        &self,
        request: Request<TensorParallelMatmulRequest>,
    ) -> Result<Response<TensorParallelMatmulResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let lock = service.worker.lock().await;
            let worker = lock.as_ref().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch"));
            }
            let m = req.m as usize;
            let k = req.k as usize;
            let n = req.n as usize;
            let row_start = req.row_start as usize;
            let row_end = req.row_end as usize;
            if m == 0 || k == 0 || n == 0 || row_start >= row_end || row_end > k {
                return Err(Status::invalid_argument(
                    "invalid tensor-parallel dimensions",
                ));
            }
            let input_elems = m
                .checked_mul(k)
                .ok_or_else(|| Status::invalid_argument("tensor-parallel input size overflow"))?;
            let shard_rows = row_end - row_start;
            let weight_elems = shard_rows
                .checked_mul(n)
                .ok_or_else(|| Status::invalid_argument("tensor-parallel weight size overflow"))?;
            let input = decode_wire_tensor(
                &req.input_bin,
                req.wire_dtype,
                &[],
                &req.input,
                input_elems,
                "tensor-parallel input",
            )?;
            let weight_shard = decode_wire_tensor(
                &req.weight_shard_bin,
                req.wire_dtype,
                &[],
                &req.weight_shard,
                weight_elems,
                "tensor-parallel weight shard",
            )?;
            let mut partial = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut value = 0.0;
                    for shard_row in row_start..row_end {
                        value += input[row * k + shard_row]
                            * weight_shard[(shard_row - row_start) * n + col];
                    }
                    partial[row * n + col] = value;
                }
            }
            let wire_dtype = if !req.input_bin.is_empty() || !req.weight_shard_bin.is_empty() {
                TensorWireDtype::try_from(req.wire_dtype)
                    .unwrap_or(TensorWireDtype::TensorWireF32Le)
            } else {
                TensorWireDtype::TensorWireF32Le
            };
            let partial_output_bin = encode_wire_tensor(&partial, wire_dtype);
            Ok(Response::new(TensorParallelMatmulResponse {
                partial_output: Vec::new(),
                partial_output_bin,
                wire_dtype: wire_dtype as i32,
                row_start: req.row_start,
                row_end: req.row_end,
            }))
        })
        .await
    }

    async fn save_checkpoint(
        &self,
        request: Request<WorkerSaveCheckpointRequest>,
    ) -> Result<Response<WorkerSaveCheckpointResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("No active session to checkpoint"))?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition(
                    "checkpoint session/step mismatch",
                ));
            }
            let snapshot = worker
                .try_snapshot()
                .map_err(|e| Status::internal(e.to_string()))?;
            let snapshot_json = encode_snapshot(&snapshot).map_err(Status::internal)?;
            let manager = crate::training::checkpoint::CheckpointManager::new(
                std::path::Path::new(&req.checkpoint_dir).join("worker"),
            )
            .map_err(|e| Status::internal(e.to_string()))?;
            let checkpoint = crate::training::checkpoint::TrainingCheckpoint {
                resume: crate::training::checkpoint::ResumeState {
                    version: 2,
                    trainer: Some(snapshot.trainer.clone()),
                    dataset_identity: None,
                    dataset_path: None,
                    worker_snapshot_hash: None,
                    execution_plan_hash: None,
                    worker: Some(snapshot),
                },
                step: worker.step,
                epoch: 0,
                loss: 0.0,
                validation_loss: None,
                learning_rate: worker.optimizer_config.learning_rate,
                dataset_cursor: 0,
                config: worker.config.clone(),
                weights: HashMap::new(),
                optimizer_m: HashMap::new(),
                optimizer_v: HashMap::new(),
                timestamp_utc: chrono::Utc::now().to_rfc3339(),
            };
            let path = manager
                .save_with_retention(&checkpoint, req.keep_checkpoints as usize)
                .map_err(|e| Status::internal(e.to_string()))?;
            Ok(Response::new(WorkerSaveCheckpointResponse {
                success: true,
                checkpoint_path: path.display().to_string(),
                message: "Worker snapshot persisted".into(),
                weights_json: String::new(),
                weights_bin: Vec::new(),
                snapshot_json,
            }))
        })
        .await
    }

    async fn stream_checkpoint_chunk(
        &self,
        request: Request<StreamCheckpointRequest>,
    ) -> Result<Response<Self::StreamCheckpointChunkStream>, Status> {
        self.authorize(&request)?;
        const CHUNK_BYTES: usize = 8 * 1024 * 1024;
        let service = self.clone();
        let bytes = blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("No active session to stream"))?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition(
                    "checkpoint session/step mismatch",
                ));
            }
            let snapshot = worker
                .try_snapshot()
                .map_err(|e| Status::internal(e.to_string()))?;
            encode_snapshot(&snapshot).map_err(Status::internal)
        })
        .await?;
        let total_size = bytes.len() as u64;
        let bytes = std::sync::Arc::new(bytes);
        let chunk_count = bytes.len().div_ceil(CHUNK_BYTES).max(1);
        let stream = futures::stream::iter((0..chunk_count).map(move |index| {
            let start = (index * CHUNK_BYTES).min(bytes.len());
            let end = ((index + 1) * CHUNK_BYTES).min(bytes.len());
            Ok(CheckpointChunk {
                offset: start as u64,
                data: bytes[start..end].to_vec(),
                eof: index + 1 == chunk_count,
                total_size,
            })
        }));
        Ok(Response::new(Box::pin(stream)))
    }

    async fn terminate_session(
        &self,
        request: Request<TerminateSessionRequest>,
    ) -> Result<Response<TerminateSessionResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let mut lock = service.worker.lock().await;
            if lock
                .as_ref()
                .is_none_or(|w| w.session_id != request.into_inner().session_id)
            {
                return Err(Status::failed_precondition("session mismatch"));
            }
            *lock = None;
            Ok(Response::new(TerminateSessionResponse { success: true }))
        })
        .await
    }

    async fn init_diffusion_worker(
        &self,
        request: Request<InitDiffusionWorkerRequest>,
    ) -> Result<Response<InitDiffusionWorkerResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let (session, resp) = init_diffusion_worker_session(req, &service.allowed_model_dirs)?;
            let mut lock = service.diffusion_worker.lock().await;
            *lock = Some(session);
            Ok(Response::new(resp))
        })
        .await
    }

    async fn step_diffusion_unet(
        &self,
        request: Request<StepDiffusionUnetRequest>,
    ) -> Result<Response<StepDiffusionUnetResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.diffusion_worker.lock().await;
            let session = lock
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("No active diffusion worker session"))?;
            let resp = step_diffusion_unet_session(session, req)?;
            Ok(Response::new(resp))
        })
        .await
    }

    async fn terminate_diffusion_worker(
        &self,
        request: Request<TerminateDiffusionWorkerRequest>,
    ) -> Result<Response<TerminateDiffusionWorkerResponse>, Status> {
        self.authorize(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let mut lock = service.diffusion_worker.lock().await;
            if lock
                .as_ref()
                .is_some_and(|s| s.session_id == request.into_inner().session_id)
            {
                *lock = None;
            }
            Ok(Response::new(TerminateDiffusionWorkerResponse { ok: true }))
        })
        .await
    }
}

// Burn readback, model initialization and JSON checkpoint writes are synchronous.
// Poll them on a blocking worker so HTTP/2 can continue acknowledging keep-alives.
pub(super) async fn blocking_worker_rpc<T: Send + 'static>(
    work: impl std::future::Future<Output = Result<T, Status>> + Send + 'static,
) -> Result<T, Status> {
    tokio::task::spawn_blocking(move || tokio::runtime::Handle::current().block_on(work))
        .await
        .map_err(|e| Status::internal(format!("Worker task failed: {e}")))?
}

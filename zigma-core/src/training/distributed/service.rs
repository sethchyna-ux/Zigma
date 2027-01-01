use super::codec::{
    decode_snapshot, decode_wire_tensor, encode_snapshot, encode_snapshot_to_writer,
    encode_wire_tensor, encoded_snapshot_len, pack_f32_to_bf16_bytes, try_unpack_weights_bin,
    validate_optimizer_moment_map, validate_weights, IMAGE_LORA_STREAM_CHUNK_BYTES,
};
use super::diffusion_worker::{
    default_allowed_model_dirs, init_diffusion_worker_session, resolve_worker_safetensors_path,
    step_diffusion_unet_session, DiffusionWorkerSession,
};
use super::stage_worker::DistributedStageWorker;
use super::{
    configured_grpc_max_message_bytes, detect_local_worker_capability, negotiate_wire_dtype,
    validate_remote_sdxl_policy, DistributedError, WorkerHardwareCapability,
};
use crate::inference::dit_gguf_pipeline::DitGgufParams;
use crate::inference::ltx_pipeline::LtxGenerationParams;
use crate::training::image_lora::{
    detect_safetensors_is_sdxl, train_sd15_image_lora, ImageLoraConfig, ImageLoraEvent,
    ImageLoraSummary,
};
use crate::training::model::TransformerConfig;
use crate::training::video_lora::{
    train_video_lora as run_video_lora_training, VideoLoraConfig, VideoLoraEvent, VideoTrainTarget,
};
use crate::zgeneration::distributed_training_service_server::DistributedTrainingService;
use crate::zgeneration::{
    CancelDitImageRequest, CancelDitImageResponse, CancelImageLoraRequest, CancelImageLoraResponse,
    CancelLtxVideoRequest, CancelLtxVideoResponse, CancelMotionVideoRequest,
    CancelMotionVideoResponse, CancelVideoLoraRequest, CancelVideoLoraResponse, CheckpointChunk,
    CommitPipelineGradientsRequest, CommitPipelineGradientsResponse, DecodeDiffusionVaeRequest,
    DecodeDiffusionVaeResponse, DiscardPipelineGradientsRequest, DiscardPipelineGradientsResponse,
    DitImageEventKind, EvaluatePipelineRequest, EvaluatePipelineResponse, GenerateDitImageEvent,
    GenerateDitImageRequest, GenerateLtxVideoEvent, GenerateLtxVideoRequest,
    GenerateMotionVideoEvent, GenerateMotionVideoRequest, GenerateTextEvent, GenerateTextRequest,
    GenerateTextResponse, ImageLoraEventKind, InitDiffusionWorkerRequest,
    InitDiffusionWorkerResponse, InitSessionRequest, InitSessionResponse, LtxVideoEventKind,
    MotionVideoEventKind, PipelineStepRequest, PipelineStepResponse, PreparePipelineCommitRequest,
    PreparePipelineCommitResponse, ProbeWorkerRequest, ProbeWorkerResponse,
    StepDiffusionUnetRequest, StepDiffusionUnetResponse, StreamCheckpointRequest,
    SynthesizeSpeechRequest, SynthesizeSpeechResponse, TensorParallelMatmulRequest,
    TensorParallelMatmulResponse, TensorWireDtype, TerminateDiffusionWorkerRequest,
    TerminateDiffusionWorkerResponse, TerminateSessionRequest, TerminateSessionResponse,
    TokenizeBatchRequest, TokenizeBatchResponse, TrainImageLoraEvent, TrainImageLoraRequest,
    TrainVideoLoraEvent, TrainVideoLoraRequest, TranscribeAudioRequest, TranscribeAudioResponse,
    VideoLoraEventKind, WorkerSaveCheckpointRequest, WorkerSaveCheckpointResponse,
};
use futures::Stream;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
use tonic::{Request, Response, Status};

pub type ImageLoraRunner = Arc<
    dyn Fn(
            ImageLoraConfig,
            Box<dyn FnMut(ImageLoraEvent) + Send>,
        ) -> Result<ImageLoraSummary, String>
        + Send
        + Sync,
>;

/// Tonic gRPC service for distributed training compute workers.
#[derive(Clone)]
pub struct DistributedTrainingWorkerService {
    pub node_id: String,
    pub worker: Arc<tokio::sync::Mutex<Option<DistributedStageWorker>>>,
    pub gpu: Option<Arc<crate::compute::WgpuEngine>>,
    pub diffusion_workers: Arc<tokio::sync::Mutex<HashMap<String, DiffusionWorkerSession>>>,
    allowed_model_dirs: Vec<std::path::PathBuf>,
    hardware_capability: WorkerHardwareCapability,
    active_image_lora_jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    active_video_lora_jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    active_ltx_video_jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    active_dit_image_jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    active_motion_video_jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    scratch_dit_session:
        Arc<tokio::sync::Mutex<Option<crate::training::image_scratch::WorkerScratchDitSession>>>,
    image_lora_runner: Option<ImageLoraRunner>,
    auth_token: Option<String>,
    thermal_pause_flag: Option<Arc<AtomicBool>>,
}

impl DistributedTrainingWorkerService {
    pub fn new(node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            worker: Arc::new(tokio::sync::Mutex::new(None)),
            gpu: None,
            diffusion_workers: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            allowed_model_dirs: default_allowed_model_dirs(),
            hardware_capability: detect_local_worker_capability(),
            active_image_lora_jobs: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            active_video_lora_jobs: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            active_ltx_video_jobs: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            active_dit_image_jobs: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            active_motion_video_jobs: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            scratch_dit_session: Arc::new(tokio::sync::Mutex::new(None)),
            image_lora_runner: None,
            auth_token: None,
            thermal_pause_flag: None,
        }
    }

    pub fn with_gpu(mut self, gpu: Option<Arc<crate::compute::WgpuEngine>>) -> Self {
        self.gpu = gpu;
        self
    }

    pub fn with_allowed_model_dirs(mut self, dirs: Vec<std::path::PathBuf>) -> Self {
        if !dirs.is_empty() {
            self.allowed_model_dirs = dirs;
        }
        self
    }

    pub fn with_hardware_capability(mut self, capability: WorkerHardwareCapability) -> Self {
        self.hardware_capability = capability;
        self
    }

    pub fn with_image_lora_runner(mut self, runner: ImageLoraRunner) -> Self {
        self.image_lora_runner = Some(runner);
        self
    }

    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        let t = token.into();
        let trimmed = t.trim().to_string();
        if !trimmed.is_empty() {
            self.auth_token = Some(trimmed);
        }
        self
    }

    /// Attaches an external thermal/battery governor pause flag (e.g. from Android `ZigmaNodeService`).
    /// When set to `true`, compute-bearing RPCs are rejected with `RESOURCE_EXHAUSTED`.
    pub fn with_thermal_pause_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.thermal_pause_flag = Some(flag);
        self
    }

    fn check_thermal_pause(&self) -> Result<(), Status> {
        if self
            .thermal_pause_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::SeqCst))
        {
            return Err(Status::resource_exhausted(
                "Worker compute paused by thermal/battery governor",
            ));
        }
        Ok(())
    }

    fn check_auth<T>(&self, request: &Request<T>) -> Result<(), Status> {
        if let Some(expected) = &self.auth_token {
            let auth_header = request.metadata().get("authorization").ok_or_else(|| {
                Status::unauthenticated(
                    "Authentication required: missing Authorization metadata header (set ZIGMA_RPC_TOKEN on coordinator)",
                )
            })?;
            let auth_str = auth_header.to_str().map_err(|_| {
                Status::unauthenticated("Malformed Authorization metadata header: invalid ASCII")
            })?;
            let token = auth_str
                .strip_prefix("Bearer ")
                .or_else(|| auth_str.strip_prefix("bearer "))
                .unwrap_or(auth_str)
                .trim();
            if !constant_time_eq(token.as_bytes(), expected.as_bytes()) {
                return Err(Status::permission_denied(
                    "Authentication failed: ZIGMA_RPC_TOKEN mismatch between coordinator and worker",
                ));
            }
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl DistributedTrainingService for DistributedTrainingWorkerService {
    type StreamCheckpointChunkStream =
        Pin<Box<dyn Stream<Item = Result<CheckpointChunk, Status>> + Send + 'static>>;
    type TrainImageLoraStream =
        Pin<Box<dyn Stream<Item = Result<TrainImageLoraEvent, Status>> + Send + 'static>>;
    type TrainVideoLoraStream =
        Pin<Box<dyn Stream<Item = Result<TrainVideoLoraEvent, Status>> + Send + 'static>>;
    type GenerateTextStreamStream =
        Pin<Box<dyn Stream<Item = Result<GenerateTextEvent, Status>> + Send + 'static>>;
    type GenerateLtxVideoStream =
        Pin<Box<dyn Stream<Item = Result<GenerateLtxVideoEvent, Status>> + Send + 'static>>;
    type GenerateDitImageStream =
        Pin<Box<dyn Stream<Item = Result<GenerateDitImageEvent, Status>> + Send + 'static>>;
    type GenerateMotionVideoStream =
        Pin<Box<dyn Stream<Item = Result<GenerateMotionVideoEvent, Status>> + Send + 'static>>;

    async fn probe_worker(
        &self,
        request: Request<ProbeWorkerRequest>,
    ) -> Result<Response<ProbeWorkerResponse>, Status> {
        self.check_auth(&request)?;
        const MAX_PROBE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
        let payload = request.into_inner().payload;
        if payload.len() > MAX_PROBE_PAYLOAD_BYTES {
            return Err(Status::invalid_argument(format!(
                "ProbeWorker payload {} bytes exceeds {} byte cap",
                payload.len(),
                MAX_PROBE_PAYLOAD_BYTES
            )));
        }
        let lock = self.worker.lock().await;
        let (backend, session_active, step) = lock
            .as_ref()
            .map(|worker| (worker.training_backend.clone(), true, worker.step as u64))
            .unwrap_or_else(|| ("idle".into(), false, 0));
        drop(lock);
        let diffusion_active = !self.diffusion_workers.lock().await.is_empty();
        let (backend, session_active) = if diffusion_active && !session_active {
            ("diffusion".into(), true)
        } else {
            (backend, session_active || diffusion_active)
        };
        let host = crate::host_stats::sample_cached();
        Ok(Response::new(ProbeWorkerResponse {
            cpu_percent: host.cpu_percent,
            ram_used_bytes: host.ram_used_bytes,
            ram_total_bytes: host.ram_total_bytes,
            has_gpu_stats: host.gpu.is_some(),
            gpu_util_percent: host.gpu.map(|g| g.util_percent).unwrap_or(0.0),
            vram_used_bytes: host.gpu.map(|g| g.vram_used_bytes).unwrap_or(0),
            node_id: self.node_id.clone(),
            backend,
            session_active,
            step,
            payload,
            gpu_arch: self.hardware_capability.gpu_arch.clone(),
            supports_native_bf16: self.hardware_capability.supports_native_bf16,
            vram_bytes: self.hardware_capability.vram_bytes,
            supported_image_routes: vec![
                "sd15".into(),
                "sdxl".into(),
                "ltx_video".into(),
                "dit_gguf".into(),
                "motion_video".into(),
            ],
        }))
    }

    async fn init_training_session(
        &self,
        request: Request<InitSessionRequest>,
    ) -> Result<Response<InitSessionResponse>, Status> {
        self.check_auth(&request)?;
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
            if !backend_trimmed.is_empty()
                && !matches!(
                    backend_trimmed,
                    "auto" | "cpu" | "wgpu" | "cuda" | "native-cuda" | "metal"
                )
            {
                return Err(Status::invalid_argument("unknown training backend"));
            }
            let effective_backend = if backend_trimmed.is_empty() {
                tracing::warn!(
                    node_id = %service.node_id,
                    session_id = %req.session_id,
                    "init_training_session received empty training_backend; defaulting to 'cpu'"
                );
                "cpu"
            } else if backend_trimmed == "auto" {
                if cfg!(has_native_cuda) {
                    "native-cuda"
                } else if cfg!(has_native_metal) {
                    "metal"
                } else if cfg!(feature = "burn-cuda") {
                    "cuda"
                } else if service.gpu.is_some() {
                    "wgpu"
                } else {
                    "cpu"
                }
            } else {
                backend_trimmed
            };
            if effective_backend == "metal" && !cfg!(has_native_metal) {
                return Err(Status::invalid_argument(
                    "worker was not compiled with native Metal support (macOS only); pass --worker-backend native-cuda or wgpu",
                ));
            }
            if effective_backend == "native-cuda" && !cfg!(has_native_cuda) {
                return Err(Status::invalid_argument(
                    "worker was not compiled with native CUDA/cuBLAS support; rebuild zigma-node with `--features native-cuda` or pass --worker-backend wgpu",
                ));
            }
            let allocated_layers = req.stage_end_layer.saturating_sub(req.stage_start_layer);
            let backend = match effective_backend {
                "native-cuda" => "Native CUDA (cuBLAS + FA2)".to_string(),
                "cuda" if cfg!(has_native_cuda) => "Native CUDA (cuBLAS + FA2)".to_string(),
                "metal" => "Native Metal (MPS + FA2)".to_string(),
                other => format!("Burn autodiff / {other}"),
            };
            let requested_wire = if req.requested_wire_dtype != 0 {
                TensorWireDtype::try_from(req.requested_wire_dtype).map_err(|_| {
                    Status::invalid_argument(format!(
                        "unsupported requested_wire_dtype: {}",
                        req.requested_wire_dtype
                    ))
                })?
            } else if req.use_bf16_boundary {
                TensorWireDtype::TensorWireBf16Le
            } else {
                TensorWireDtype::TensorWireF32Le
            };
            let (negotiated_wire, wire_dtype_warning) =
                negotiate_wire_dtype(requested_wire, &service.hardware_capability);

            let validate_opt_cfg =
                |cfg: &crate::training::trainer::TrainerConfig| -> Result<(), Status> {
                    if !cfg.learning_rate.is_finite()
                        || cfg.learning_rate <= 0.0
                        || !cfg.weight_decay.is_finite()
                        || cfg.weight_decay < 0.0
                        || !cfg.beta1.is_finite()
                        || cfg.beta1 <= 0.0
                        || cfg.beta1 >= 1.0
                        || !cfg.beta2.is_finite()
                        || cfg.beta2 <= 0.0
                        || cfg.beta2 >= 1.0
                        || !cfg.eps.is_finite()
                        || cfg.eps <= 0.0
                        || !cfg.grad_clip_norm.is_finite()
                        || cfg.grad_clip_norm < 0.0
                    {
                        return Err(Status::invalid_argument(
                            "invalid optimizer hyperparameters",
                        ));
                    }
                    Ok(())
                };

            // Decode resume snapshot once (reused for both incremental Phase-2 and full-snapshot init).
            let decoded_resume_snapshot = if !req.resume_snapshot_json.is_empty() {
                Some(
                    decode_snapshot(&req.resume_snapshot_json)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?,
                )
            } else {
                None
            };

            // Check if this is an incremental optimizer chunk upload for an already-initialized session
            let is_incremental_chunk = req.initial_weights_bin.is_empty()
                && req.initial_weights_json.is_empty()
                && decoded_resume_snapshot.as_ref().is_some_and(|snapshot| {
                    snapshot.weights.is_empty()
                        && (!snapshot.optimizer_m.is_empty()
                            || !snapshot.optimizer_v.is_empty()
                            || snapshot.step > 0)
                });
            if is_incremental_chunk {
                if let Some(snapshot) = decoded_resume_snapshot {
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
                        validate_optimizer_moment_map(
                            &expected,
                            &snapshot.optimizer_m,
                            "optimizer_m",
                        )?;
                        validate_optimizer_moment_map(
                            &expected,
                            &snapshot.optimizer_v,
                            "optimizer_v",
                        )?;

                        // Validate final-chunk completeness & hyperparameters BEFORE mutating `existing`.
                        let candidate_opt = if snapshot.step > 0 {
                            let new_m_count = existing.optimizer_m.len()
                                + snapshot
                                    .optimizer_m
                                    .keys()
                                    .filter(|k| !existing.optimizer_m.contains_key(*k))
                                    .count();
                            let new_v_count = existing.optimizer_v.len()
                                + snapshot
                                    .optimizer_v
                                    .keys()
                                    .filter(|k| !existing.optimizer_v.contains_key(*k))
                                    .count();
                            if !existing.freeze_llm
                                && (new_m_count != expected.len() || new_v_count != expected.len())
                            {
                                return Err(Status::invalid_argument(
                                    "incomplete worker optimizer snapshot",
                                ));
                            }
                            let opt = if !req.optimizer_config_json.is_empty() {
                                serde_json::from_str(&req.optimizer_config_json)
                                    .map_err(|e| Status::invalid_argument(e.to_string()))?
                            } else {
                                snapshot.trainer.clone()
                            };
                            validate_opt_cfg(&opt)?;
                            Some(opt)
                        } else {
                            None
                        };

                        existing.optimizer_m.extend(snapshot.optimizer_m);
                        existing.optimizer_v.extend(snapshot.optimizer_v);
                        existing.resident = None;
                        existing.native_resident = None;
                        if let Some(opt) = candidate_opt {
                            existing.step = snapshot.step;
                            existing.peak_learning_rate = opt.learning_rate;
                            existing.learning_rate = opt.learning_rate;
                            existing.optimizer_config = opt;
                            existing.resume_pending = req.resume_pending;
                        } else if !req.resume_pending {
                            existing.resume_pending = false;
                        }
                        return Ok(Response::new(InitSessionResponse {
                            ready: !existing.resume_pending,
                            backend,
                            allocated_layers,
                            bf16_boundary_enabled: existing.use_bf16_boundary,
                            negotiated_wire_dtype: existing.boundary_wire_dtype as i32,
                            wire_dtype_warning: String::new(),
                            gpu_arch: service.hardware_capability.gpu_arch.clone(),
                            supports_native_bf16: service.hardware_capability.supports_native_bf16,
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

            // Build and fully validate the new host-side stage worker BEFORE evicting active sessions
            // so malformed InitSession requests cannot destroy a live session.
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
            stage_worker.boundary_wire_dtype = negotiated_wire;
            stage_worker.use_bf16_boundary = negotiated_wire == TensorWireDtype::TensorWireBf16Le;
            stage_worker.freeze_llm = req.freeze_llm;
            stage_worker.resume_pending = req.resume_pending;
            stage_worker.max_batch_size =
                usize::try_from(req.max_batch_size).unwrap_or(1).clamp(1, 64);
            if !req.optimizer_config_json.is_empty() {
                stage_worker.optimizer_config = serde_json::from_str(&req.optimizer_config_json)
                    .map_err(|e| Status::invalid_argument(e.to_string()))?;
            }
            if let Some(snapshot) = decoded_resume_snapshot {
                if snapshot.version != 2
                    || snapshot.config != stage_worker.config
                    || snapshot.start_layer != stage_worker.stage_start_layer
                    || snapshot.end_layer != stage_worker.stage_end_layer
                {
                    return Err(Status::invalid_argument("incompatible worker snapshot"));
                }
                let expected = stage_worker.export_weights();
                validate_weights(&expected, &snapshot.weights)?;
                if snapshot.step > 0
                    && !stage_worker.freeze_llm
                    && (snapshot.optimizer_m.len() != expected.len()
                        || snapshot.optimizer_v.len() != expected.len()
                        || expected.iter().any(|(n, w)| {
                            snapshot.optimizer_m.get(n).is_none_or(|v| {
                                v.len() != w.len()
                                    || !crate::compute::zig_kernels::check_finite_f32(v)
                            }) || snapshot.optimizer_v.get(n).is_none_or(|v| {
                                v.len() != w.len()
                                    || !crate::compute::zig_kernels::check_finite_f32(v)
                            })
                        }))
                {
                    return Err(Status::invalid_argument(
                        "incomplete worker optimizer snapshot",
                    ));
                }
                stage_worker.load_weights(&snapshot.weights);
                stage_worker.optimizer_m = snapshot.optimizer_m;
                stage_worker.optimizer_v = snapshot.optimizer_v;
                stage_worker.step = snapshot.step;
                if req.optimizer_config_json.is_empty() {
                    stage_worker.optimizer_config = snapshot.trainer;
                }
            } else if !req.initial_weights_bin.is_empty() {
                let weights = try_unpack_weights_bin(&req.initial_weights_bin)
                    .map_err(Status::invalid_argument)?;
                validate_weights(&stage_worker.export_weights(), &weights)?;
                stage_worker.load_weights(&weights);
            } else if !req.initial_weights_json.is_empty() {
                let weights =
                    serde_json::from_str::<HashMap<String, Vec<f32>>>(&req.initial_weights_json)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?;
                validate_weights(&stage_worker.export_weights(), &weights)?;
                stage_worker.load_weights(&weights);
            }

            validate_opt_cfg(&stage_worker.optimizer_config)?;
            stage_worker.peak_learning_rate = stage_worker.optimizer_config.learning_rate;
            stage_worker.learning_rate = stage_worker.optimizer_config.learning_rate;

            // Now that validation succeeded, evict any loaded Diffusion UNet / VAE session and
            // drop the old training worker so GPU memory is reclaimed before the new session runs.
            {
                let mut diff_lock = service.diffusion_workers.lock().await;
                diff_lock.clear();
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

            let is_resident = stage_worker.is_device_resident();
            let bf16_enabled = stage_worker.use_bf16_boundary;
            let negotiated_wire_dtype = stage_worker.boundary_wire_dtype as i32;
            let freeze_llm = stage_worker.freeze_llm;
            tracing::info!(
                node_id = %service.node_id,
                session_id = %stage_worker.session_id,
                backend = effective_backend,
                device_resident = is_resident,
                bf16_boundary = bf16_enabled,
                negotiated_wire_dtype,
                freeze_llm,
                resume_pending = stage_worker.resume_pending,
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
                negotiated_wire_dtype,
                wire_dtype_warning: wire_dtype_warning.unwrap_or_default(),
                gpu_arch: service.hardware_capability.gpu_arch.clone(),
                supports_native_bf16: service.hardware_capability.supports_native_bf16,
                message: format!(
                    "Worker '{}' initialized with {} pipeline layers (backend: {}, device_resident: {}, freeze_llm: {})",
                    service.node_id, allocated_layers, effective_backend, is_resident, freeze_llm
                ),
            }))
        })
        .await
    }

    async fn step_pipeline(
        &self,
        request: Request<PipelineStepRequest>,
    ) -> Result<Response<PipelineStepResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let prefix_len = req.prefix_len as usize;
        let vlm_grid = (req.vlm_grid > 0).then_some(req.vlm_grid as usize);
        let batch_size = (req.batch_size as usize).max(1);
        let seq = req.seq_len as usize;
        let hidden_dim = req.hidden_dim as usize;
        if seq == 0 || hidden_dim == 0 {
            return Err(Status::invalid_argument(
                "invalid pipeline tensor dimensions or target tokens",
            ));
        }
        let total_tokens = batch_size
            .checked_mul(seq)
            .ok_or_else(|| Status::invalid_argument("pipeline batch size overflow"))?;
        let masked_targets: Vec<i64> = if !req.masked_target_tokens.is_empty() {
            if req.masked_target_tokens.len() != total_tokens {
                return Err(Status::invalid_argument(
                    "masked_target_tokens length must match batch_size * seq_len",
                ));
            }
            req.masked_target_tokens
        } else {
            if req.target_tokens.len() != total_tokens {
                return Err(Status::invalid_argument(
                    "invalid pipeline tensor dimensions or target tokens",
                ));
            }
            req.target_tokens.into_iter().map(i64::from).collect()
        };
        let expected_elems = total_tokens
            .checked_mul(hidden_dim)
            .ok_or_else(|| Status::invalid_argument("pipeline tensor size overflow"))?;
        let req_used_legacy_bf16 =
            req.activations_bin.is_empty() && !req.activations_bf16.is_empty();
        let has_activations_bin = !req.activations_bin.is_empty();
        let req_wire =
            TensorWireDtype::try_from(req.wire_dtype).unwrap_or(TensorWireDtype::TensorWireF32Le);
        // Decode boundary activations BEFORE acquiring the dedicated GPU worker thread/mutex
        // so wire decoding of RPC k+1 overlaps 100% with GPU compute of RPC k.
        let activations = decode_wire_tensor(
            &req.activations_bin,
            req.wire_dtype,
            &req.activations_bf16,
            &req.activations,
            expected_elems,
            "pipeline boundary activations",
        )?;

        let service = self.clone();
        let session_id = req.session_id;
        let step = req.step;
        let commit_update = req.commit_update;
        let freeze_weights = req.freeze_weights;
        let micro_batch_id = req.micro_batch_id;

        let (loss, grad_activations, resp_wire_dtype) = blocking_worker_rpc(async move {
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition(
                    "Distributed training session uninitialized on worker",
                )
            })?;

            if worker.resume_pending {
                return Err(Status::failed_precondition(
                    "worker resume Phase-2 optimizer state upload is incomplete",
                ));
            }
            if session_id != worker.session_id || step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch; restore the last complete checkpoint after transport failure"));
            }
            if seq > worker.config.max_seq_len
                || (worker.use_native_backend() && batch_size > worker.max_batch_size)
                || hidden_dim != worker.config.d_model
            {
                return Err(Status::invalid_argument(
                    "invalid pipeline tensor dimensions, tokens, or values",
                ));
            }
            let resp_wire_dtype =
                if worker.boundary_wire_dtype != TensorWireDtype::TensorWireF32Le {
                    worker.boundary_wire_dtype
                } else if has_activations_bin && req_wire != TensorWireDtype::TensorWireF32Le {
                    req_wire
                } else if req_used_legacy_bf16 {
                    TensorWireDtype::TensorWireBf16Le
                } else {
                    TensorWireDtype::TensorWireF32Le
                };
            if let Some((cached_loss, cached_grads)) = worker
                .check_micro_batch_idempotency(micro_batch_id)
                .map_err(|e| Status::already_exists(e.to_string()))?
            {
                return Ok((cached_loss, cached_grads, resp_wire_dtype));
            }
            let (loss, grad_activations) = worker
                .step_async_batched_masked_with_commit_inner(
                    &activations,
                    &masked_targets,
                    batch_size,
                    seq,
                    commit_update,
                    freeze_weights,
                    true,
                    prefix_len,
                    vlm_grid,
                )
                .await
                .map_err(|e| match e {
                    DistributedError::NonFinite(msg) => {
                        Status::failed_precondition(format!("NON_FINITE: {msg}"))
                    }
                    DistributedError::Worker(msg) if msg.contains("invalid training batch") => {
                        Status::invalid_argument(msg)
                    }
                    other => Status::internal(other.to_string()),
                })?;
            if !commit_update {
                worker.record_micro_batch_result(micro_batch_id, loss, &grad_activations);
            }
            Ok((loss, grad_activations, resp_wire_dtype))
        })
        .await?;

        // Encode response boundary gradients AFTER releasing the GPU worker thread so
        // encoding/flushing overlaps the next incoming RPC's GPU pass.
        let (grad_activations_bf16, grad_activations_bin) = if req_used_legacy_bf16 {
            (pack_f32_to_bf16_bytes(&grad_activations), Vec::new())
        } else {
            (
                Vec::new(),
                encode_wire_tensor(&grad_activations, resp_wire_dtype)
                    .map_err(|e| Status::failed_precondition(format!("NON_FINITE: {e}")))?,
            )
        };

        Ok(Response::new(PipelineStepResponse {
            loss,
            grad_activations: Vec::new(),
            grad_activations_bf16,
            grad_activations_bin,
            wire_dtype: resp_wire_dtype as i32,
            step,
        }))
    }

    async fn evaluate_pipeline(
        &self,
        request: Request<EvaluatePipelineRequest>,
    ) -> Result<Response<EvaluatePipelineResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let prefix_len = req.prefix_len as usize;
        let vlm_grid = (req.vlm_grid > 0).then_some(req.vlm_grid as usize);
        let batch_size = (req.batch_size as usize).max(1);
        let seq = req.seq_len as usize;
        let hidden_dim = req.hidden_dim as usize;
        if seq == 0 || hidden_dim == 0 {
            return Err(Status::invalid_argument(
                "invalid evaluation tensor dimensions or target tokens",
            ));
        }
        let total_tokens = batch_size
            .checked_mul(seq)
            .ok_or_else(|| Status::invalid_argument("evaluation batch size overflow"))?;
        let masked_targets: Vec<i64> = if !req.masked_target_tokens.is_empty() {
            if req.masked_target_tokens.len() != total_tokens {
                return Err(Status::invalid_argument(
                    "masked_target_tokens length must match batch_size * seq_len",
                ));
            }
            req.masked_target_tokens
        } else {
            if req.target_tokens.len() != total_tokens {
                return Err(Status::invalid_argument(
                    "invalid evaluation tensor dimensions or target tokens",
                ));
            }
            req.target_tokens.into_iter().map(i64::from).collect()
        };
        let expected_elems = total_tokens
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

        let service = self.clone();
        let session_id = req.session_id;
        let step = req.step;

        blocking_worker_rpc(async move {
            let loss = {
                let lock = service.worker.lock().await;
                let worker = lock.as_ref().ok_or_else(|| {
                    Status::failed_precondition(
                        "Distributed training session uninitialized on worker",
                    )
                })?;
                if worker.resume_pending {
                    return Err(Status::failed_precondition(
                        "worker resume Phase-2 optimizer state upload is incomplete",
                    ));
                }
                if session_id != worker.session_id || step != worker.step as u64 {
                    return Err(Status::failed_precondition("session/step mismatch"));
                }
                if hidden_dim != worker.config.d_model {
                    return Err(Status::invalid_argument(
                        "invalid evaluation hidden dimension",
                    ));
                }
                worker
                    .evaluate_batch_batched_masked_inner(
                        &activations,
                        &masked_targets,
                        batch_size,
                        seq,
                        true,
                        prefix_len,
                        vlm_grid,
                    )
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
        self.check_auth(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if worker.resume_pending {
                return Err(Status::failed_precondition(
                    "worker resume Phase-2 optimizer state upload is incomplete",
                ));
            }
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
        self.check_auth(&request)?;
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
        self.check_auth(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.worker.lock().await;
            let worker = lock.as_mut().ok_or_else(|| {
                Status::failed_precondition("Distributed training session uninitialized on worker")
            })?;
            if worker.resume_pending {
                return Err(Status::failed_precondition(
                    "worker resume Phase-2 optimizer state upload is incomplete",
                ));
            }
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition("session/step mismatch"));
            }
            if !req.learning_rate.is_finite() || req.learning_rate < 0.0 {
                return Err(Status::invalid_argument(format!(
                    "invalid learning_rate: {}",
                    req.learning_rate
                )));
            }
            let effective_lr = if req.learning_rate > 0.0 {
                req.learning_rate
            } else {
                worker.peak_learning_rate
            };
            let external_scale = req.use_external_grad_scale.then_some(req.grad_scale);
            if let Some(scale) = external_scale {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(Status::invalid_argument(format!(
                        "invalid grad_scale: {scale}"
                    )));
                }
            }
            worker.learning_rate = effective_lr;
            worker.optimizer_config.learning_rate = effective_lr;
            let loss = worker
                .commit_pending_gradients_with_scale(external_scale)
                .map_err(|error| match error {
                    DistributedError::NonFinite(msg) => {
                        Status::failed_precondition(format!("NON_FINITE: {msg}"))
                    }
                    other => Status::failed_precondition(other.to_string()),
                })?;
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
        self.check_auth(&request)?;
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
            let output_elems = m
                .checked_mul(n)
                .ok_or_else(|| Status::invalid_argument("tensor-parallel output size overflow"))?;
            let max_output_elems = configured_grpc_max_message_bytes() / 4;
            if output_elems > max_output_elems {
                return Err(Status::invalid_argument(format!(
                    "tensor-parallel output ({output_elems} floats) exceeds configured gRPC message limit ({max_output_elems} floats)"
                )));
            }
            let mut partial = vec![0.0f32; output_elems];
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
            let partial_output_bin = encode_wire_tensor(&partial, wire_dtype)
                .map_err(|e| Status::failed_precondition(format!("NON_FINITE: {e}")))?;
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
        self.check_auth(&request)?;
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
            let worker_checkpoint_dir =
                resolve_worker_checkpoint_dir(&req.checkpoint_dir, &service.allowed_model_dirs)
                    .ok_or_else(|| {
                        Status::invalid_argument(format!(
                            "Checkpoint directory '{}' must reside inside allowed worker directories (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                            req.checkpoint_dir
                        ))
                    })?;
            let snapshot = worker
                .try_snapshot()
                .map_err(|e| Status::internal(e.to_string()))?;
            let snapshot_json = encode_snapshot(&snapshot).map_err(Status::internal)?;
            let manager =
                crate::training::checkpoint::CheckpointManager::new(worker_checkpoint_dir)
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
                    ..Default::default()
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
        self.check_auth(&request)?;
        const CHUNK_BYTES: usize = 8 * 1024 * 1024;
        let service = self.clone();
        let (snapshot, total_size) = blocking_worker_rpc(async move {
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
            let total_size = encoded_snapshot_len(&snapshot).map_err(Status::internal)?;
            Ok((snapshot, total_size))
        })
        .await?;

        // Stream ZGS2 directly through a bounded channel without materializing a second multi-GB Vec<u8>.
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<CheckpointChunk, Status>>(4);
        tokio::task::spawn_blocking(move || {
            struct ChunkedMpscWriter {
                tx: tokio::sync::mpsc::Sender<Result<CheckpointChunk, Status>>,
                buf: Vec<u8>,
                offset: u64,
                total_size: u64,
                chunk_bytes: usize,
            }
            impl std::io::Write for ChunkedMpscWriter {
                fn write(&mut self, mut input: &[u8]) -> std::io::Result<usize> {
                    let written = input.len();
                    while !input.is_empty() {
                        let space = self.chunk_bytes.saturating_sub(self.buf.len());
                        let take = input.len().min(space);
                        self.buf.extend_from_slice(&input[..take]);
                        input = &input[take..];
                        if self.buf.len() >= self.chunk_bytes {
                            let data = std::mem::replace(
                                &mut self.buf,
                                Vec::with_capacity(self.chunk_bytes),
                            );
                            let chunk_len = data.len() as u64;
                            let next_offset = self.offset.saturating_add(chunk_len);
                            let eof = next_offset >= self.total_size;
                            let chunk = CheckpointChunk {
                                offset: self.offset,
                                data,
                                eof,
                                total_size: self.total_size,
                            };
                            self.offset = next_offset;
                            if self.tx.blocking_send(Ok(chunk)).is_err() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::BrokenPipe,
                                    "checkpoint stream receiver dropped",
                                ));
                            }
                        }
                    }
                    Ok(written)
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    if !self.buf.is_empty() || self.offset == 0 {
                        let data = std::mem::take(&mut self.buf);
                        let chunk_len = data.len() as u64;
                        let chunk = CheckpointChunk {
                            offset: self.offset,
                            data,
                            eof: true,
                            total_size: self.total_size,
                        };
                        self.offset = self.offset.saturating_add(chunk_len);
                        if self.tx.blocking_send(Ok(chunk)).is_err() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "checkpoint stream receiver dropped",
                            ));
                        }
                    }
                    Ok(())
                }
            }

            let mut writer = ChunkedMpscWriter {
                tx: tx.clone(),
                buf: Vec::with_capacity(CHUNK_BYTES.min(total_size as usize)),
                offset: 0,
                total_size,
                chunk_bytes: CHUNK_BYTES,
            };
            let res = encode_snapshot_to_writer(&mut writer, &snapshot)
                .and_then(|_| std::io::Write::flush(&mut writer).map_err(|e| e.to_string()));
            drop(snapshot);
            if let Err(err) = res {
                if !err.contains("checkpoint stream receiver dropped") {
                    let _ = tx.blocking_send(Err(Status::internal(err)));
                }
            }
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn terminate_session(
        &self,
        request: Request<TerminateSessionRequest>,
    ) -> Result<Response<TerminateSessionResponse>, Status> {
        self.check_auth(&request)?;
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
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            if req.session_id.trim().is_empty() {
                return Err(Status::invalid_argument(
                    "diffusion worker session_id must not be empty",
                ));
            }
            // Validate & initialize before evicting? Evict prior diffusion sessions first so GPU
            // VRAM is freed (capping diffusion_workers at 1 active session prevents leaks).
            let req_path = resolve_worker_safetensors_path(&req.model_path, &service.allowed_model_dirs)
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "Safetensors checkpoint '{}' not found in allowed worker directories",
                        req.model_path
                    ))
                })?;
            let _ = req_path;
            {
                let mut lock = service.diffusion_workers.lock().await;
                lock.clear();
            }
            let (session, resp) = init_diffusion_worker_session(req, &service.allowed_model_dirs)?;
            let mut lock = service.diffusion_workers.lock().await;
            lock.insert(session.session_id.clone(), session);
            Ok(Response::new(resp))
        })
        .await
    }

    async fn step_diffusion_unet(
        &self,
        request: Request<StepDiffusionUnetRequest>,
    ) -> Result<Response<StepDiffusionUnetResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let mut lock = service.diffusion_workers.lock().await;
            let session = lock
                .get_mut(&req.session_id)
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
        self.check_auth(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let session_id = request.into_inner().session_id;
            let mut lock = service.diffusion_workers.lock().await;
            lock.remove(&session_id);
            Ok(Response::new(TerminateDiffusionWorkerResponse { ok: true }))
        })
        .await
    }

    async fn decode_diffusion_vae(
        &self,
        request: Request<DecodeDiffusionVaeRequest>,
    ) -> Result<Response<DecodeDiffusionVaeResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        // Validate payload and checkpoint path BEFORE clearing active UNet sessions.
        super::diffusion_worker::validate_vae_decode_payload(
            req.latent_height,
            req.latent_width,
            &req.latent_f32,
        )?;
        let model_path = resolve_worker_safetensors_path(&req.model_path, &self.allowed_model_dirs)
            .ok_or_else(|| {
                Status::not_found(format!(
                    "Safetensors checkpoint '{}' not found in allowed worker directories {:?}",
                    req.model_path, self.allowed_model_dirs
                ))
            })?;
        // Now release prior UNet sessions before allocating FP32 VAE.
        self.diffusion_workers.lock().await.clear();
        blocking_worker_rpc(async move {
            let (device, _, device_label) = crate::inference::sd_pipeline::select_worker_device();
            let vae =
                crate::inference::sd_pipeline::load_fp32_vae_public(&model_path, &device, &None)
                    .map_err(|error| {
                        Status::internal(format!("Failed loading worker VAE: {error}"))
                    })?;
            let latents = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                &req.latent_f32,
                &[1, 4, req.latent_height as usize, req.latent_width as usize],
                &device,
                candle::DType::F32,
            )
            .map_err(Status::invalid_argument)?;
            let decoded = crate::inference::sd_pipeline::vae_decode_fp32_auto(
                &vae,
                &latents,
                &device,
                &None,
                |_, _| {},
            )
            .map_err(|error| Status::internal(format!("Worker VAE decode failed: {error}")))?;
            let image = crate::inference::sd_pipeline::tensor_to_rgba_public(&decoded).map_err(
                |error| Status::internal(format!("Worker VAE output conversion failed: {error}")),
            )?;
            #[cfg(target_os = "macos")]
            if matches!(device, candle::Device::Metal(_)) {
                let _ = device.synchronize();
            }
            Ok(Response::new(DecodeDiffusionVaeResponse {
                width: image.width,
                height: image.height,
                rgba: image.rgba,
                device_label: if device_label.contains("CUDA") {
                    "NVIDIA CUDA (FP32 VAE)".into()
                } else {
                    "CPU (FP32 VAE)".into()
                },
            }))
        })
        .await
    }

    async fn generate_ltx_video(
        &self,
        request: Request<GenerateLtxVideoRequest>,
    ) -> Result<Response<Self::GenerateLtxVideoStream>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let job_id = if req.job_id.trim().is_empty() {
            format!("ltx-{}", uuid::Uuid::new_v4())
        } else {
            req.job_id.trim().to_string()
        };
        if req.steps == 0 || req.width == 0 || req.height == 0 || req.num_frames == 0 {
            return Err(Status::invalid_argument(
                "LTX generation requires non-zero width, height, num_frames, and steps",
            ));
        }
        if !req.cfg_scale.is_finite() || !req.stg_scale.is_finite() {
            return Err(Status::invalid_argument(
                "LTX cfg_scale and stg_scale must be finite",
            ));
        }

        let model_path = resolve_worker_llm_path(&req.model_path, &self.allowed_model_dirs)
            .ok_or_else(|| {
                Status::not_found(format!(
                    "LTX model '{}' not found in allowed worker model directories",
                    req.model_path
                ))
            })?;
        let resolve_optional = |raw: &str, label: &str| -> Result<Option<PathBuf>, Status> {
            if raw.trim().is_empty() {
                Ok(None)
            } else {
                resolve_worker_llm_path(raw, &self.allowed_model_dirs)
                    .map(Some)
                    .ok_or_else(|| {
                        Status::not_found(format!(
                            "LTX {label} '{}' not found in allowed worker model directories",
                            raw
                        ))
                    })
            }
        };
        let vae_path = resolve_optional(&req.vae_path, "VAE")?;
        let t5_path = resolve_optional(&req.t5_path, "T5 encoder")?;
        let t5_tokenizer_path = resolve_optional(&req.t5_tokenizer_path, "T5 tokenizer")?;

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<GenerateLtxVideoEvent, Status>>(32);
        let jobs = Arc::clone(&self.active_ltx_video_jobs);
        {
            let mut active = jobs.lock().await;
            if active.contains_key(&job_id) {
                return Err(Status::already_exists(format!(
                    "LTX generation job '{}' is already active",
                    job_id
                )));
            }
            active.insert(job_id.clone(), Arc::new(AtomicBool::new(false)));
        }
        let cancel_flag = {
            let active = jobs.lock().await;
            active
                .get(&job_id)
                .cloned()
                .ok_or_else(|| Status::internal("LTX job registration disappeared"))?
        };
        let inline_image = req.inline_i2v_image;
        let inline_filename = req.inline_i2v_filename;
        let job_id_task = job_id.clone();
        tokio::task::spawn_blocking(move || {
            let job_dir =
                std::env::temp_dir().join(format!("zigma_worker_ltx_{}", uuid::Uuid::new_v4()));
            let _ = std::fs::create_dir_all(&job_dir);
            let _cleanup = TempJobDirGuard(Some(job_dir.clone()));
            let i2v_source_image = if inline_image.is_empty() {
                None
            } else {
                let extension = Path::new(&inline_filename)
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .filter(|ext| ext.len() <= 8 && ext.chars().all(|c| c.is_ascii_alphanumeric()))
                    .unwrap_or("png");
                let path = job_dir.join(format!("source.{extension}"));
                match std::fs::write(&path, &inline_image) {
                    Ok(()) => Some(path),
                    Err(error) => {
                        let _ = tx.blocking_send(Ok(GenerateLtxVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: LtxVideoEventKind::LtxVideoEventError as i32,
                            status: format!("Failed staging inline I2V image: {error}"),
                            ..Default::default()
                        }));
                        cleanup_active_job(&jobs, &job_id_task);
                        return;
                    }
                }
            };
            let emit = |event: GenerateLtxVideoEvent| {
                let _ = tx.blocking_send(Ok(event));
            };
            let params = LtxGenerationParams {
                model_path,
                vae_path,
                t5_path,
                t5_tokenizer_path,
                i2v_source_image,
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                width: req.width as usize,
                height: req.height as usize,
                num_frames: req.num_frames as usize,
                fps: req.fps.max(1),
                steps: req.steps as usize,
                cfg_scale: req.cfg_scale,
                stg_scale: req.stg_scale,
                seed: req.seed,
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            };
            let result = crate::inference::ltx_pipeline::run_ltx_video_pipeline_with_events(
                &params,
                |event| match event {
                    crate::inference::sd_pipeline::SdPipelineEvent::StageStarted {
                        status, ..
                    } => {
                        emit(GenerateLtxVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: LtxVideoEventKind::LtxVideoEventStage as i32,
                            status,
                            ..Default::default()
                        });
                    }
                    crate::inference::sd_pipeline::SdPipelineEvent::DenoiseStep {
                        step,
                        total_steps,
                        step_ms,
                        ..
                    } => {
                        emit(GenerateLtxVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: LtxVideoEventKind::LtxVideoEventStep as i32,
                            step: step as u32,
                            total_steps: total_steps as u32,
                            step_ms,
                            ..Default::default()
                        });
                    }
                    _ => {}
                },
            );
            match result {
                Ok(output) => {
                    let total_frames = output.frames_png.len() as u32;
                    let device_label = output.device_label.clone();
                    let architecture = output.architecture.clone();
                    for (frame_index, frame_png) in output.frames_png.into_iter().enumerate() {
                        emit(GenerateLtxVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: LtxVideoEventKind::LtxVideoEventFrame as i32,
                            frame_index: frame_index as u32,
                            total_frames,
                            frame_png,
                            device_label: device_label.clone(),
                            architecture: architecture.clone(),
                            ..Default::default()
                        });
                    }
                    emit(GenerateLtxVideoEvent {
                        job_id: job_id_task.clone(),
                        kind: LtxVideoEventKind::LtxVideoEventCompleted as i32,
                        total_frames,
                        device_label,
                        architecture,
                        status: "completed".into(),
                        ..Default::default()
                    });
                }
                Err(error) => emit(GenerateLtxVideoEvent {
                    job_id: job_id_task.clone(),
                    kind: LtxVideoEventKind::LtxVideoEventError as i32,
                    status: error,
                    ..Default::default()
                }),
            }
            cleanup_active_job(&jobs, &job_id_task);
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn cancel_ltx_video(
        &self,
        request: Request<CancelLtxVideoRequest>,
    ) -> Result<Response<CancelLtxVideoResponse>, Status> {
        self.check_auth(&request)?;
        let job_id = request.into_inner().job_id;
        let active = self.active_ltx_video_jobs.lock().await;
        if let Some(flag) = active.get(job_id.trim()) {
            flag.store(true, Ordering::SeqCst);
            Ok(Response::new(CancelLtxVideoResponse {
                cancelled: true,
                message: format!("Cancellation signalled for LTX job '{}'", job_id),
            }))
        } else {
            Ok(Response::new(CancelLtxVideoResponse {
                cancelled: false,
                message: format!("No active LTX job '{}'", job_id),
            }))
        }
    }

    async fn generate_dit_image(
        &self,
        request: Request<GenerateDitImageRequest>,
    ) -> Result<Response<Self::GenerateDitImageStream>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let job_id = if req.job_id.trim().is_empty() {
            format!("dit-{}", uuid::Uuid::new_v4())
        } else {
            req.job_id.trim().to_string()
        };
        if req.steps == 0 || req.width == 0 || req.height == 0 {
            return Err(Status::invalid_argument(
                "DiT generation requires non-zero width, height, and steps",
            ));
        }
        if !req.cfg_scale.is_finite() {
            return Err(Status::invalid_argument("DiT cfg_scale must be finite"));
        }
        let model_path = resolve_worker_llm_path(&req.model_path, &self.allowed_model_dirs)
            .ok_or_else(|| {
                Status::not_found(format!(
                    "DiT GGUF '{}' not found in allowed worker model directories",
                    req.model_path
                ))
            })?;
        let resolve_optional = |raw: &str, label: &str| -> Result<Option<PathBuf>, Status> {
            if raw.trim().is_empty() {
                Ok(None)
            } else {
                resolve_worker_llm_path(raw, &self.allowed_model_dirs)
                    .map(Some)
                    .ok_or_else(|| {
                        Status::not_found(format!(
                            "DiT {label} '{}' not found in allowed worker model directories",
                            raw
                        ))
                    })
            }
        };
        let text_encoder_path = resolve_optional(&req.text_encoder_path, "text encoder")?;
        let vae_path = resolve_optional(&req.vae_path, "VAE")?;
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<GenerateDitImageEvent, Status>>(32);
        let jobs = Arc::clone(&self.active_dit_image_jobs);
        {
            let mut active = jobs.lock().await;
            if active.contains_key(&job_id) {
                return Err(Status::already_exists(format!(
                    "DiT generation job '{}' is already active",
                    job_id
                )));
            }
            active.insert(job_id.clone(), Arc::new(AtomicBool::new(false)));
        }
        let cancel_flag = {
            let active = jobs.lock().await;
            active
                .get(&job_id)
                .cloned()
                .ok_or_else(|| Status::internal("DiT job registration disappeared"))?
        };
        let job_id_task = job_id.clone();
        tokio::task::spawn_blocking(move || {
            let emit = |event: GenerateDitImageEvent| {
                let _ = tx.blocking_send(Ok(event));
            };
            let params = DitGgufParams {
                model_path,
                text_encoder_path,
                vae_path,
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                width: req.width as usize,
                height: req.height as usize,
                steps: req.steps as usize,
                cfg_scale: req.cfg_scale,
                seed: req.seed,
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            };
            let result =
                crate::inference::dit_gguf_pipeline::run_dit_gguf_pipeline(&params, |event| {
                    match event {
                        crate::inference::sd_pipeline::SdPipelineEvent::StageStarted {
                            status,
                            ..
                        } => {
                            emit(GenerateDitImageEvent {
                                job_id: job_id_task.clone(),
                                kind: DitImageEventKind::DitImageEventStage as i32,
                                status,
                                ..Default::default()
                            });
                        }
                        crate::inference::sd_pipeline::SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps,
                            step_ms,
                            ..
                        } => {
                            emit(GenerateDitImageEvent {
                                job_id: job_id_task.clone(),
                                kind: DitImageEventKind::DitImageEventStep as i32,
                                step: step as u32,
                                total_steps: total_steps as u32,
                                step_ms,
                                ..Default::default()
                            });
                        }
                        _ => {}
                    }
                });
            match result {
                Ok(output) => {
                    let mut image_png = Vec::new();
                    let encoder = image::codecs::png::PngEncoder::new(&mut image_png);
                    let encoded = image::ImageEncoder::write_image(
                        encoder,
                        &output.image.rgba,
                        output.image.width,
                        output.image.height,
                        image::ExtendedColorType::Rgba8,
                    );
                    match encoded {
                        Ok(()) => emit(GenerateDitImageEvent {
                            job_id: job_id_task.clone(),
                            kind: DitImageEventKind::DitImageEventCompleted as i32,
                            status: "completed".into(),
                            image_png,
                            device_label: output.device_label,
                            architecture: output.architecture,
                            ..Default::default()
                        }),
                        Err(error) => emit(GenerateDitImageEvent {
                            job_id: job_id_task.clone(),
                            kind: DitImageEventKind::DitImageEventError as i32,
                            status: format!("Failed encoding DiT image: {error}"),
                            ..Default::default()
                        }),
                    }
                }
                Err(error) => emit(GenerateDitImageEvent {
                    job_id: job_id_task.clone(),
                    kind: DitImageEventKind::DitImageEventError as i32,
                    status: error,
                    ..Default::default()
                }),
            }
            cleanup_active_job(&jobs, &job_id_task);
        });
        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn cancel_dit_image(
        &self,
        request: Request<CancelDitImageRequest>,
    ) -> Result<Response<CancelDitImageResponse>, Status> {
        self.check_auth(&request)?;
        let job_id = request.into_inner().job_id;
        let active = self.active_dit_image_jobs.lock().await;
        if let Some(flag) = active.get(job_id.trim()) {
            flag.store(true, Ordering::SeqCst);
            Ok(Response::new(CancelDitImageResponse {
                cancelled: true,
                message: format!("Cancellation signalled for DiT job '{}'", job_id),
            }))
        } else {
            Ok(Response::new(CancelDitImageResponse {
                cancelled: false,
                message: format!("No active DiT job '{}'", job_id),
            }))
        }
    }

    async fn generate_motion_video(
        &self,
        request: Request<GenerateMotionVideoRequest>,
    ) -> Result<Response<Self::GenerateMotionVideoStream>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let job_id = if req.job_id.trim().is_empty() {
            format!("motion-{}", uuid::Uuid::new_v4())
        } else {
            req.job_id.trim().to_string()
        };
        if req.steps == 0 || req.width == 0 || req.height == 0 || req.num_frames < 2 {
            return Err(Status::invalid_argument(
                "Motion video requires non-zero width, height, steps, and at least two frames",
            ));
        }
        if !req.cfg_scale.is_finite() || !req.temporal_noise_alpha.is_finite() {
            return Err(Status::invalid_argument(
                "Motion video cfg_scale and temporal_noise_alpha must be finite",
            ));
        }
        let resolve_required = |raw: &str, label: &str| -> Result<PathBuf, Status> {
            resolve_worker_safetensors_path(raw, &self.allowed_model_dirs).ok_or_else(|| {
                Status::not_found(format!(
                    "Motion video {label} '{}' not found in allowed worker directories",
                    raw
                ))
            })
        };
        let model_path = resolve_required(&req.model_path, "model")?;
        let motion_module_path = resolve_required(&req.motion_module_path, "motion module")?;
        let lora_path = if req.lora_path.trim().is_empty() {
            None
        } else {
            Some(resolve_required(&req.lora_path, "LoRA")?)
        };
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<GenerateMotionVideoEvent, Status>>(32);
        let jobs = Arc::clone(&self.active_motion_video_jobs);
        {
            let mut active = jobs.lock().await;
            if active.contains_key(&job_id) {
                return Err(Status::already_exists(format!(
                    "Motion video job '{}' is already active",
                    job_id
                )));
            }
            active.insert(job_id.clone(), Arc::new(AtomicBool::new(false)));
        }
        let cancel_flag = {
            let active = jobs.lock().await;
            active
                .get(&job_id)
                .cloned()
                .ok_or_else(|| Status::internal("Motion video job registration disappeared"))?
        };
        let inline_image = req.inline_i2v_image;
        let inline_filename = req.inline_i2v_filename;
        let job_id_task = job_id.clone();
        tokio::task::spawn_blocking(move || {
            let job_dir =
                std::env::temp_dir().join(format!("zigma_worker_motion_{}", uuid::Uuid::new_v4()));
            let _ = std::fs::create_dir_all(&job_dir);
            let _cleanup = TempJobDirGuard(Some(job_dir.clone()));
            let i2v_source_image = if inline_image.is_empty() {
                None
            } else {
                let extension = Path::new(&inline_filename)
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .filter(|ext| ext.len() <= 8 && ext.chars().all(|c| c.is_ascii_alphanumeric()))
                    .unwrap_or("png");
                let path = job_dir.join(format!("source.{extension}"));
                match std::fs::write(&path, &inline_image) {
                    Ok(()) => Some(path),
                    Err(error) => {
                        let _ = tx.blocking_send(Ok(GenerateMotionVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: MotionVideoEventKind::MotionVideoEventError as i32,
                            status: format!("Failed staging inline I2V image: {error}"),
                            ..Default::default()
                        }));
                        cleanup_active_job(&jobs, &job_id_task);
                        return;
                    }
                }
            };
            let emit = |event: GenerateMotionVideoEvent| {
                let _ = tx.blocking_send(Ok(event));
            };
            let params = crate::inference::video_pipeline::VideoGenerationParams {
                model_path,
                motion_module_path: Some(motion_module_path),
                lora_path,
                lora_scale: req.lora_scale,
                i2v_source_image,
                i2v_noise_aug: req.i2v_noise_aug,
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                width: req.width as usize,
                height: req.height as usize,
                num_frames: req.num_frames as usize,
                fps: req.fps.clamp(1, 60),
                motion_scale: req.motion_scale,
                temporal_noise_alpha: req.temporal_noise_alpha,
                steps: req.steps as usize,
                cfg_scale: req.cfg_scale,
                sampler: req.sampler,
                scheduler: req.scheduler,
                seed: req.seed,
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            };
            let result =
                crate::inference::video_pipeline::run_safetensors_video_pipeline_with_events(
                    &params,
                    |event| match event {
                        crate::inference::sd_pipeline::SdPipelineEvent::StageStarted {
                            status,
                            ..
                        } => {
                            emit(GenerateMotionVideoEvent {
                                job_id: job_id_task.clone(),
                                kind: MotionVideoEventKind::MotionVideoEventStage as i32,
                                status,
                                ..Default::default()
                            });
                        }
                        crate::inference::sd_pipeline::SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps,
                            step_ms,
                            ..
                        } => {
                            emit(GenerateMotionVideoEvent {
                                job_id: job_id_task.clone(),
                                kind: MotionVideoEventKind::MotionVideoEventStep as i32,
                                step: step as u32,
                                total_steps: total_steps as u32,
                                step_ms,
                                ..Default::default()
                            });
                        }
                        _ => {}
                    },
                );
            match result {
                Ok(output) => {
                    let total_frames = output.frames_png.len() as u32;
                    let device_label = output.device_label.clone();
                    let architecture = output.architecture.clone();
                    for (frame_index, frame_png) in output.frames_png.into_iter().enumerate() {
                        emit(GenerateMotionVideoEvent {
                            job_id: job_id_task.clone(),
                            kind: MotionVideoEventKind::MotionVideoEventFrame as i32,
                            frame_index: frame_index as u32,
                            total_frames,
                            frame_png,
                            device_label: device_label.clone(),
                            architecture: architecture.clone(),
                            ..Default::default()
                        });
                    }
                    emit(GenerateMotionVideoEvent {
                        job_id: job_id_task.clone(),
                        kind: MotionVideoEventKind::MotionVideoEventCompleted as i32,
                        status: "completed".into(),
                        total_frames,
                        device_label,
                        architecture,
                        ..Default::default()
                    });
                }
                Err(error) => emit(GenerateMotionVideoEvent {
                    job_id: job_id_task.clone(),
                    kind: MotionVideoEventKind::MotionVideoEventError as i32,
                    status: error,
                    ..Default::default()
                }),
            }
            cleanup_active_job(&jobs, &job_id_task);
        });
        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn cancel_motion_video(
        &self,
        request: Request<CancelMotionVideoRequest>,
    ) -> Result<Response<CancelMotionVideoResponse>, Status> {
        self.check_auth(&request)?;
        let job_id = request.into_inner().job_id;
        let active = self.active_motion_video_jobs.lock().await;
        if let Some(flag) = active.get(job_id.trim()) {
            flag.store(true, Ordering::SeqCst);
            Ok(Response::new(CancelMotionVideoResponse {
                cancelled: true,
                message: format!("Cancellation signalled for motion video job '{}'", job_id),
            }))
        } else {
            Ok(Response::new(CancelMotionVideoResponse {
                cancelled: false,
                message: format!("No active motion video job '{}'", job_id),
            }))
        }
    }

    async fn generate_text(
        &self,
        request: Request<GenerateTextRequest>,
    ) -> Result<Response<GenerateTextResponse>, Status> {
        self.check_auth(&request)?;
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let model_path = resolve_worker_llm_path(&req.model_path, &service.allowed_model_dirs)
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "LLM model '{}' not found in allowed worker model directories ({:?})",
                        req.model_path, service.allowed_model_dirs
                    ))
                })?;
            let tokenizer_path = if req.tokenizer_path.trim().is_empty() {
                None
            } else {
                resolve_worker_llm_path(&req.tokenizer_path, &service.allowed_model_dirs)
            };
            let params = crate::inference::model_loader::SafetensorsLlmParams {
                model_path,
                tokenizer_path,
                prompt: req.prompt,
                system_prompt: (!req.system_prompt.trim().is_empty()).then_some(req.system_prompt),
                max_new_tokens: (req.max_new_tokens as usize).clamp(16, 2048),
                temperature: req.temperature.clamp(0.0, 2.0),
                top_k: if req.top_k == 0 {
                    40
                } else {
                    req.top_k as usize
                },
                top_p: if req.top_p <= 0.0 || req.top_p > 1.0 {
                    0.9
                } else {
                    req.top_p
                },
                seed: if req.seed == 0 { 42 } else { req.seed },
                stop_sequence: (!req.stop_sequence.is_empty()).then_some(req.stop_sequence),
                repeat_penalty: if req.repeat_penalty.is_finite() && req.repeat_penalty >= 1.0 {
                    req.repeat_penalty
                } else {
                    1.10
                },
            };
            let out =
                crate::inference::model_loader::run_safetensors_llm_generation(&params, |_| {})
                    .map_err(Status::internal)?;
            Ok(Response::new(GenerateTextResponse {
                text: out.text,
                tokens_generated: out.token_ids.len() as u32,
                ttft_ms: out.ttft_ms,
                tok_per_sec: out.tok_per_sec,
                device_label: out.device_label,
                model_label: out.model_label,
                stop_reason: out.stop_reason.unwrap_or_default(),
            }))
        })
        .await
    }

    async fn generate_text_stream(
        &self,
        request: Request<GenerateTextRequest>,
    ) -> Result<Response<Self::GenerateTextStreamStream>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let model_path = resolve_worker_llm_path(&req.model_path, &self.allowed_model_dirs)
            .ok_or_else(|| {
                Status::not_found(format!(
                    "LLM model '{}' not found in allowed worker model directories ({:?})",
                    req.model_path, self.allowed_model_dirs
                ))
            })?;
        let tokenizer_path = if req.tokenizer_path.trim().is_empty() {
            None
        } else {
            resolve_worker_llm_path(&req.tokenizer_path, &self.allowed_model_dirs)
        };
        let params = crate::inference::model_loader::SafetensorsLlmParams {
            model_path,
            tokenizer_path,
            prompt: req.prompt,
            system_prompt: (!req.system_prompt.trim().is_empty()).then_some(req.system_prompt),
            max_new_tokens: (req.max_new_tokens as usize).clamp(16, 2048),
            temperature: req.temperature.clamp(0.0, 2.0),
            top_k: if req.top_k == 0 {
                40
            } else {
                req.top_k as usize
            },
            top_p: if req.top_p <= 0.0 || req.top_p > 1.0 {
                0.9
            } else {
                req.top_p
            },
            seed: if req.seed == 0 { 42 } else { req.seed },
            stop_sequence: (!req.stop_sequence.is_empty()).then_some(req.stop_sequence),
            repeat_penalty: if req.repeat_penalty.is_finite() && req.repeat_penalty >= 1.0 {
                req.repeat_penalty
            } else {
                1.10
            },
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<GenerateTextEvent, Status>>(64);
        tokio::task::spawn_blocking(move || {
            let res = if crate::inference::gguf_loader::is_gguf_file(&params.model_path) {
                crate::inference::gguf_loader::run_gguf_llm_generation_streaming(&params, |piece| {
                    tx.blocking_send(Ok(GenerateTextEvent {
                        token: piece.to_string(),
                        done: false,
                        tokens_generated: 0,
                        ttft_ms: 0.0,
                        tok_per_sec: 0.0,
                        device_label: String::new(),
                        model_label: String::new(),
                        stop_reason: String::new(),
                    }))
                    .is_ok()
                })
            } else {
                crate::inference::model_loader::run_safetensors_llm_generation(&params, |piece| {
                    let _ = tx.blocking_send(Ok(GenerateTextEvent {
                        token: piece.to_string(),
                        done: false,
                        tokens_generated: 0,
                        ttft_ms: 0.0,
                        tok_per_sec: 0.0,
                        device_label: String::new(),
                        model_label: String::new(),
                        stop_reason: String::new(),
                    }));
                })
            };
            match res {
                Ok(out) => {
                    let _ = tx.blocking_send(Ok(GenerateTextEvent {
                        token: String::new(),
                        done: true,
                        tokens_generated: out.token_ids.len() as u32,
                        ttft_ms: out.ttft_ms,
                        tok_per_sec: out.tok_per_sec,
                        device_label: out.device_label,
                        model_label: out.model_label,
                        stop_reason: out.stop_reason.unwrap_or_default(),
                    }));
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(Status::internal(e)));
                }
            }
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn tokenize_batch(
        &self,
        request: Request<TokenizeBatchRequest>,
    ) -> Result<Response<TokenizeBatchResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let node_id = self.node_id.clone();
        let allowed_dirs = self.allowed_model_dirs.clone();

        let resp = tokio::task::spawn_blocking(move || -> Result<TokenizeBatchResponse, Status> {
            let started = std::time::Instant::now();
            let cache = remote_tokenizer_cache();
            let cache_key = if !req.tokenizer_id.trim().is_empty() {
                req.tokenizer_id.trim().to_string()
            } else if !req.tokenizer_path.trim().is_empty() {
                format!("path:{}", req.tokenizer_path.trim())
            } else if !req.strategy.trim().is_empty() {
                format!("strategy:{}", req.strategy.trim().to_ascii_lowercase())
            } else {
                String::new()
            };

            let mut cache_hit = false;
            let cached_tok = if !cache_key.is_empty() {
                cache
                    .lock()
                    .ok()
                    .and_then(|guard| guard.get(&cache_key).cloned())
            } else {
                None
            };

            let tokenizer: Arc<dyn crate::training::Tokenizer> = if let Some(tok) = cached_tok {
                cache_hit = true;
                tok
            } else {
                let loaded: Arc<dyn crate::training::Tokenizer> = if !req.tokenizer_json.is_empty()
                {
                    let hf = crate::training::HfTokenizer::from_bytes(&req.tokenizer_json)
                        .map_err(|e| {
                            Status::invalid_argument(format!(
                                "Failed to parse inline tokenizer_json: {e}"
                            ))
                        })?;
                    Arc::new(hf)
                } else if !req.tokenizer_path.trim().is_empty() {
                    let resolved = resolve_worker_llm_path(&req.tokenizer_path, &allowed_dirs)
                        .ok_or_else(|| {
                            Status::not_found(format!(
                                "Tokenizer file '{}' not found in allowed worker directories",
                                req.tokenizer_path
                            ))
                        })?;
                    crate::training::resolve_converter_tokenizer(Some(&resolved), None, None)
                        .map_err(|e| {
                            Status::invalid_argument(format!("Tokenizer load failed: {e}"))
                        })?
                } else if !req.strategy.trim().is_empty() {
                    crate::training::resolve_converter_tokenizer(
                        None,
                        Some(req.strategy.trim()),
                        None,
                    )
                    .map_err(|e| {
                        Status::invalid_argument(format!("Tokenizer strategy failed: {e}"))
                    })?
                } else {
                    return Err(Status::failed_precondition("TOKENIZER_CACHE_MISS"));
                };

                if !cache_key.is_empty() {
                    if let Ok(mut guard) = cache.lock() {
                        if guard.len() >= 8 {
                            guard.clear();
                        }
                        guard.insert(cache_key, Arc::clone(&loaded));
                    }
                }
                loaded
            };

            let texts = req.texts;
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8);

            let per_text: Vec<Vec<u32>> = if texts.len() >= 16 && n_threads > 1 {
                let chunk_size = texts.len().div_ceil(n_threads);
                let mut results: Vec<Result<Vec<Vec<u32>>, String>> = Vec::with_capacity(n_threads);
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for slice in texts.chunks(chunk_size) {
                        let tok = Arc::clone(&tokenizer);
                        handles.push(s.spawn(move || -> Result<Vec<Vec<u32>>, String> {
                            let mut out = Vec::with_capacity(slice.len());
                            for text in slice {
                                out.push(tok.encode_checked(text)?);
                            }
                            Ok(out)
                        }));
                    }
                    for handle in handles {
                        match handle.join() {
                            Ok(r) => results.push(r),
                            Err(_) => {
                                results.push(Err("Worker tokenizer thread panicked".to_string()))
                            }
                        }
                    }
                });
                let mut merged = Vec::with_capacity(texts.len());
                for chunk_res in results {
                    let chunk_vecs = chunk_res.map_err(Status::internal)?;
                    merged.extend(chunk_vecs);
                }
                merged
            } else {
                let mut out = Vec::with_capacity(texts.len());
                for text in &texts {
                    out.push(tokenizer.encode_checked(text).map_err(Status::internal)?);
                }
                out
            };

            let total_tokens: usize = per_text.iter().map(|v| v.len()).sum();
            let mut token_ids = Vec::with_capacity(total_tokens);
            let mut lengths = Vec::with_capacity(per_text.len());
            for toks in per_text {
                lengths.push(toks.len() as u32);
                token_ids.extend_from_slice(&toks);
            }

            Ok(TokenizeBatchResponse {
                token_ids,
                lengths,
                vocab_size: tokenizer.vocab_size() as u32,
                tokenizer_identity: tokenizer.identity(),
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                cache_hit,
                device_label: format!("{node_id} ({n_threads}T CPU)"),
            })
        })
        .await
        .map_err(|e| Status::internal(format!("TokenizeBatch worker task failed: {e}")))??;

        Ok(Response::new(resp))
    }

    async fn synthesize_speech(
        &self,
        request: Request<SynthesizeSpeechRequest>,
    ) -> Result<Response<SynthesizeSpeechResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let node_id = self.node_id.clone();

        let resp = tokio::task::spawn_blocking(move || -> Result<SynthesizeSpeechResponse, Status> {
            const MAX_TTS_TEXT_BYTES: usize = 32 * 1024;
            let started = std::time::Instant::now();
            let text = req.text.trim().to_string();
            if text.is_empty() || text.contains('\0') || text.len() > MAX_TTS_TEXT_BYTES {
                return Err(Status::invalid_argument(
                    "SynthesizeSpeech text is empty, contains NUL bytes, or exceeds 32 KiB limit",
                ));
            }
            let engine = req.engine.trim().to_ascii_lowercase();
            if !engine.is_empty() {
                validate_cli_token(&engine, "engine")?;
            }
            let voice = req.voice.trim().to_string();
            if !voice.is_empty() {
                validate_cli_token(&voice, "voice")?;
            }
            let reference_text = req.reference_text.trim().to_string();
            if reference_text.contains('\0') || reference_text.len() > MAX_TTS_TEXT_BYTES {
                return Err(Status::invalid_argument(
                    "SynthesizeSpeech reference_text contains NUL bytes or exceeds 32 KiB limit",
                ));
            }
            let speed = if req.speed <= 0.1 || !req.speed.is_finite() {
                1.0f32
            } else {
                req.speed.clamp(0.5, 2.0)
            };
            let exaggeration = if req.exaggeration <= 0.0 || !req.exaggeration.is_finite() {
                0.75f32
            } else {
                req.exaggeration.clamp(0.0, 1.5)
            };
            let cfg_weight = if req.cfg_weight <= 0.0 || !req.cfg_weight.is_finite() {
                0.30f32
            } else {
                req.cfg_weight.clamp(0.0, 1.0)
            };

            let tmp_dir = std::env::temp_dir().join(format!("zigma_tts_{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&tmp_dir)
                .map_err(|e| Status::internal(format!("Failed creating temp TTS dir: {e}")))?;
            let _tmp_guard = TempJobDirGuard(Some(tmp_dir.clone()));
            let out_wav = tmp_dir.join("out.wav");

            let ref_wav_path = if !req.reference_wav.is_empty() {
                let p = tmp_dir.join("ref.wav");
                std::fs::write(&p, &req.reference_wav)
                    .map_err(|e| Status::internal(format!("Failed writing ref wav: {e}")))?;
                Some(p)
            } else {
                None
            };

            let script_path = std::env::var("ZIGMA_TTS_SCRIPT")
                .ok()
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .or_else(|| {
                    let cand = PathBuf::from("scripts/tts_worker.py");
                    cand.is_file().then_some(cand)
                });

            let wants_neural = matches!(engine.as_str(), "kokoro" | "voice_clone" | "neural")
                || ref_wav_path.is_some();

            let mut engine_used = String::new();
            let synth_res: Result<(), String> = if wants_neural {
                if let Some(script) = script_path {
                    let python_bin = [
                        PathBuf::from(".zigma/chatterbox-venv/bin/python"),
                        PathBuf::from(".zigma/voice-venv/bin/python"),
                    ]
                    .into_iter()
                    .find(|p| p.is_file())
                    .unwrap_or_else(|| PathBuf::from("python3"));
                    let mut cmd = std::process::Command::new(python_bin);
                    cmd.args(build_neural_tts_args(
                        &script,
                        &text,
                        &out_wav,
                        &engine,
                        speed,
                        exaggeration,
                        cfg_weight,
                        &voice,
                        ref_wav_path.as_deref(),
                        &reference_text,
                    ));
                    match cmd.output() {
                        Ok(out) if out.status.success() && out_wav.is_file() => {
                            let stdout = String::from_utf8_lossy(&out.stdout);
                            engine_used = stdout
                                .lines()
                                .find_map(|l| l.strip_prefix("ENGINE:"))
                                .map(str::trim)
                                .unwrap_or("neural-python")
                                .to_string();
                            Ok(())
                        }
                        Ok(out) => {
                            let stderr = String::from_utf8_lossy(&out.stderr);
                            let stdout = String::from_utf8_lossy(&out.stdout);
                            Err(format!(
                                "Neural TTS worker failed: {} {}",
                                stderr.trim(),
                                stdout.trim()
                            ))
                        }
                        Err(e) => Err(format!("Failed launching python3 tts_worker.py: {e}")),
                    }
                } else {
                    Err("scripts/tts_worker.py not found on worker (set ZIGMA_TTS_SCRIPT or sync scripts/tts_worker.py)".into())
                }
            } else {
                // Fast built-in system TTS fallback: macOS `say` or Linux `espeak-ng`
                if Path::new("/usr/bin/say").is_file() {
                    let wpm = (190.0 * speed).round().clamp(90.0, 360.0) as u32;
                    let mut cmd = std::process::Command::new("/usr/bin/say");
                    cmd.args(build_say_args(&voice, wpm, &out_wav, &text));
                    match cmd.output() {
                        Ok(o) if o.status.success() => {
                            engine_used = "macos-say".into();
                            Ok(())
                        }
                        Ok(o) => Err(format!("say failed: {}", String::from_utf8_lossy(&o.stderr))),
                        Err(e) => Err(format!("Failed running say: {e}")),
                    }
                } else if Path::new("/usr/bin/espeak-ng").is_file() {
                    let wpm = (165.0 * speed).round().clamp(80.0, 320.0) as u32;
                    let mut cmd = std::process::Command::new("/usr/bin/espeak-ng");
                    cmd.args(build_espeak_args(wpm, &out_wav, &text));
                    match cmd.output() {
                        Ok(o) if o.status.success() => {
                            engine_used = "espeak-ng".into();
                            Ok(())
                        }
                        Ok(o) => Err(format!(
                            "espeak-ng failed: {}",
                            String::from_utf8_lossy(&o.stderr)
                        )),
                        Err(e) => Err(format!("Failed running espeak-ng: {e}")),
                    }
                } else {
                    Err("No system TTS binary (say / espeak-ng) found on worker".into())
                }
            };

            if let Err(err) = synth_res {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return Err(Status::internal(err));
            }

            let wav_bytes = std::fs::read(&out_wav)
                .map_err(|e| Status::internal(format!("Failed reading synthesized WAV: {e}")))?;
            let _ = std::fs::remove_dir_all(&tmp_dir);

            let (sample_rate, duration_secs) = parse_wav_header_meta(&wav_bytes);
            Ok(SynthesizeSpeechResponse {
                wav_bytes,
                sample_rate,
                duration_secs,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                engine_used,
                device_label: node_id,
            })
        })
        .await
        .map_err(|e| Status::internal(format!("SynthesizeSpeech task failed: {e}")))??;

        Ok(Response::new(resp))
    }

    async fn transcribe_audio(
        &self,
        request: Request<TranscribeAudioRequest>,
    ) -> Result<Response<TranscribeAudioResponse>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let node_id = self.node_id.clone();
        let allowed_dirs = self.allowed_model_dirs.clone();

        let resp =
            tokio::task::spawn_blocking(move || -> Result<TranscribeAudioResponse, Status> {
                let started = std::time::Instant::now();
                if req.wav_bytes.is_empty() {
                    return Err(Status::invalid_argument(
                        "TranscribeAudio wav_bytes is empty",
                    ));
                }
                let language = req.language.trim();
                if !language.is_empty() {
                    validate_cli_token(language, "language")?;
                }
                let whisper_bin = [
                    "/opt/homebrew/bin/whisper-cli",
                    "/usr/local/bin/whisper-cli",
                    "/usr/bin/whisper-cli",
                ]
                .iter()
                .map(PathBuf::from)
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    Status::failed_precondition("whisper-cli not installed on worker")
                })?;

                let model_path = if !req.model_path.trim().is_empty() {
                    resolve_worker_whisper_model_path(&req.model_path, &allowed_dirs)
                } else {
                    [
                        "models/whisper/ggml-base.en.bin",
                        "models/ggml-base.en.bin",
                        "whisper/ggml-base.en.bin",
                        "ggml-base.en.bin",
                    ]
                    .into_iter()
                    .find_map(|cand| resolve_worker_whisper_model_path(cand, &allowed_dirs))
                }
                .ok_or_else(|| {
                    Status::not_found(
                        "Whisper GGML model not found in allowed worker directories (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                    )
                })?;

                let tmp_dir =
                    std::env::temp_dir().join(format!("zigma_stt_{}", uuid::Uuid::new_v4()));
                std::fs::create_dir_all(&tmp_dir)
                    .map_err(|e| Status::internal(format!("Failed creating temp STT dir: {e}")))?;
                let _tmp_guard = TempJobDirGuard(Some(tmp_dir.clone()));
                let in_wav = tmp_dir.join("in.wav");
                std::fs::write(&in_wav, &req.wav_bytes)
                    .map_err(|e| Status::internal(format!("Failed writing temp wav: {e}")))?;

                let mut cmd = std::process::Command::new(whisper_bin);
                cmd.arg("-m")
                    .arg(&model_path)
                    .arg("-f")
                    .arg(&in_wav)
                    .args(["--no-timestamps", "-nt"]);
                if !language.is_empty() {
                    cmd.arg("-l").arg(language);
                }
                let out = cmd.output();

                match out {
                    Ok(o) if o.status.success() => {
                        let text = String::from_utf8_lossy(&o.stdout)
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .collect::<Vec<_>>()
                            .join(" ");
                        Ok(TranscribeAudioResponse {
                            text,
                            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                            device_label: node_id,
                        })
                    }
                    Ok(o) => Err(Status::internal(format!(
                        "whisper-cli failed: {}",
                        String::from_utf8_lossy(&o.stderr).trim()
                    ))),
                    Err(e) => Err(Status::internal(format!("Failed running whisper-cli: {e}"))),
                }
            })
            .await
            .map_err(|e| Status::internal(format!("TranscribeAudio task failed: {e}")))??;

        Ok(Response::new(resp))
    }

    async fn init_scratch_dit(
        &self,
        request: Request<crate::zgeneration::InitScratchDitRequest>,
    ) -> Result<Response<crate::zgeneration::InitScratchDitResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let cfg = crate::training::image_scratch::ScratchDitConfig {
            image_size: req.image_size as usize,
            patch_size: req.patch_size as usize,
            dim: req.dim as usize,
            layers: req.layers as usize,
            heads: req.heads as usize,
            vocab_size: req.vocab_size as usize,
            max_text_len: req.max_text_len as usize,
            text_layers: req.text_layers as usize,
            latent_channels: req.latent_channels as usize,
            vae_downsample: if req.vae_downsample == 0 {
                if req.latent_channels > 0 {
                    4
                } else {
                    1
                }
            } else {
                req.vae_downsample as usize
            },
            latent_scale: 1.0,
        };
        let slot = Arc::clone(&self.scratch_dit_session);
        // Drop any previous Scratch DiT session BEFORE allocating the new one to avoid a 2x VRAM spike.
        {
            *slot.lock().await = None;
        }
        let (sess, device_label, param_count) = tokio::task::spawn_blocking(move || {
            crate::training::image_scratch::WorkerScratchDitSession::init(
                cfg,
                req.mode,
                req.split_layer as usize,
                &req.initial_weights_safetensors,
            )
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(Status::invalid_argument)?;
        *slot.lock().await = Some(sess);
        Ok(Response::new(crate::zgeneration::InitScratchDitResponse {
            ok: true,
            message: "Scratch DiT worker session initialized".into(),
            device_label,
            param_count: param_count as u64,
        }))
    }

    async fn step_scratch_dit_pipeline(
        &self,
        request: Request<crate::zgeneration::ScratchDitPipelineStepRequest>,
    ) -> Result<Response<crate::zgeneration::ScratchDitPipelineStepResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let slot = Arc::clone(&self.scratch_dit_session);
        let resp = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let use_f16 = !req.hidden_f16.is_empty();
            let hidden_f32 = if use_f16 {
                crate::training::image_scratch::decode_bf16_bytes(&req.hidden_f16)?
            } else {
                req.hidden_f32
            };
            let t_cond_f32 = if !req.t_cond_f16.is_empty() {
                crate::training::image_scratch::decode_bf16_bytes(&req.t_cond_f16)?
            } else {
                req.t_cond_f32
            };
            let text_ctx_f32 = if !req.text_ctx_f16.is_empty() {
                crate::training::image_scratch::decode_bf16_bytes(&req.text_ctx_f16)?
            } else {
                req.text_ctx_f32
            };
            let v_target_f32 = if !req.v_target_f16.is_empty() {
                crate::training::image_scratch::decode_bf16_bytes(&req.v_target_f16)?
            } else {
                req.v_target_f32
            };

            let mut guard = slot.blocking_lock();
            let sess = guard
                .as_mut()
                .ok_or_else(|| "Scratch DiT worker session not initialized".to_string())?;
            let (loss, grad_norm, grad_hidden_f32, grad_t_cond_f32, grad_text_ctx_f32) = sess
                .step_pipeline(
                    req.batch_size as usize,
                    req.num_patches as usize,
                    req.text_len as usize,
                    hidden_f32,
                    t_cond_f32,
                    text_ctx_f32,
                    v_target_f32,
                    req.lr,
                    req.grad_clip,
                    req.accumulate_only,
                )?;
            if use_f16 {
                Ok(crate::zgeneration::ScratchDitPipelineStepResponse {
                    loss,
                    grad_norm,
                    grad_hidden_f32: Vec::new(),
                    grad_t_cond_f32: Vec::new(),
                    grad_text_ctx_f32: Vec::new(),
                    grad_hidden_f16: crate::training::image_scratch::encode_bf16_bytes(
                        &grad_hidden_f32,
                    ),
                    grad_t_cond_f16: crate::training::image_scratch::encode_bf16_bytes(
                        &grad_t_cond_f32,
                    ),
                    grad_text_ctx_f16: crate::training::image_scratch::encode_bf16_bytes(
                        &grad_text_ctx_f32,
                    ),
                })
            } else {
                Ok(crate::zgeneration::ScratchDitPipelineStepResponse {
                    loss,
                    grad_norm,
                    grad_hidden_f32,
                    grad_t_cond_f32,
                    grad_text_ctx_f32,
                    grad_hidden_f16: Vec::new(),
                    grad_t_cond_f16: Vec::new(),
                    grad_text_ctx_f16: Vec::new(),
                })
            }
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(Status::internal)?;
        Ok(Response::new(resp))
    }

    async fn step_scratch_dit_data_parallel(
        &self,
        request: Request<crate::zgeneration::ScratchDitDataParallelStepRequest>,
    ) -> Result<Response<crate::zgeneration::ScratchDitDataParallelStepResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let slot = Arc::clone(&self.scratch_dit_session);
        let resp = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let mut guard = slot.blocking_lock();
            let sess = guard
                .as_mut()
                .ok_or_else(|| "Scratch DiT worker session not initialized".to_string())?;
            let (loss, grad_norm, worker_grads_bin) = sess.step_data_parallel(
                req.batch_size as usize,
                req.x_t_f32,
                req.t_vals_f32,
                req.tokens_u32,
                req.v_target_f32,
                req.apply_averaged_grads,
                &req.averaged_grads_bin,
                req.lr,
                req.grad_clip,
            )?;
            Ok(crate::zgeneration::ScratchDitDataParallelStepResponse {
                loss,
                grad_norm,
                worker_grads_bin,
            })
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(Status::internal)?;
        Ok(Response::new(resp))
    }

    async fn export_scratch_dit_weights(
        &self,
        request: Request<crate::zgeneration::ExportScratchDitWeightsRequest>,
    ) -> Result<Response<crate::zgeneration::ExportScratchDitWeightsResponse>, Status> {
        self.check_auth(&request)?;
        let slot = Arc::clone(&self.scratch_dit_session);
        let safetensors_bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, Status> {
            let guard = slot.blocking_lock();
            let sess = guard.as_ref().ok_or_else(|| {
                Status::failed_precondition("Scratch DiT worker session not initialized")
            })?;
            sess.export_safetensors_bytes().map_err(Status::internal)
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))??;
        Ok(Response::new(
            crate::zgeneration::ExportScratchDitWeightsResponse { safetensors_bytes },
        ))
    }

    async fn train_image_lora(
        &self,
        request: Request<TrainImageLoraRequest>,
    ) -> Result<Response<Self::TrainImageLoraStream>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let job_id = if req.job_id.trim().is_empty() {
            format!("lora-{}", uuid::Uuid::new_v4())
        } else {
            req.job_id.trim().to_string()
        };
        if req.steps == 0
            || req.rank == 0
            || req.resolution == 0
            || !req.resolution.is_multiple_of(8)
        {
            return Err(Status::invalid_argument(
                "invalid TrainImageLora parameters (steps, rank, resolution)",
            ));
        }
        if !req.learning_rate.is_finite()
            || req.learning_rate <= 0.0
            || !req.alpha.is_finite()
            || req.alpha <= 0.0
        {
            return Err(Status::invalid_argument(
                "TrainImageLora learning_rate and alpha must be finite and positive",
            ));
        }

        let resolved_model =
            resolve_worker_safetensors_path(&req.model_path, &self.allowed_model_dirs).ok_or_else(
                || {
                    Status::not_found(format!(
                        "Safetensors checkpoint '{}' not found in allowed worker directories (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                        req.model_path
                    ))
                },
            )?;

        let is_sdxl = detect_safetensors_is_sdxl(&resolved_model)
            .unwrap_or_else(|_| req.model_path.to_ascii_lowercase().contains("sdxl"));
        validate_remote_sdxl_policy(is_sdxl, req.allow_cuda_sdxl, &self.hardware_capability)
            .map_err(Status::failed_precondition)?;

        let job_dir =
            std::env::temp_dir().join(format!("zigma_worker_lora_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&job_dir)
            .map_err(|e| Status::internal(format!("Failed creating worker temp dir: {e}")))?;
        let mut temp_guard = TempJobDirGuard(Some(job_dir.clone()));

        let effective_image_dir = if !req.inline_samples.is_empty() {
            let ds_dir = job_dir.join("dataset");
            std::fs::create_dir_all(&ds_dir).map_err(|e| {
                Status::internal(format!("Failed creating dataset staging dir: {e}"))
            })?;
            for (idx, entry) in req.inline_samples.iter().enumerate() {
                let raw_name = Path::new(&entry.file_name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|n| !n.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("sample_{idx:04}.png"));
                // Prefix index so identical basenames from different subdirectories never overwrite each other.
                let img_path = ds_dir.join(format!("{idx:04}_{raw_name}"));
                std::fs::write(&img_path, &entry.image_bytes)
                    .map_err(|e| Status::internal(format!("Failed writing inline image: {e}")))?;
                if !entry.caption.trim().is_empty() {
                    let txt_path = img_path.with_extension("txt");
                    std::fs::write(&txt_path, entry.caption.trim()).map_err(|e| {
                        Status::internal(format!("Failed writing inline caption: {e}"))
                    })?;
                }
            }
            ds_dir
        } else {
            resolve_worker_allowed_dir(&req.image_dir, &self.allowed_model_dirs).ok_or_else(
                || {
                    Status::invalid_argument(format!(
                        "Image directory '{}' not found in allowed worker directories (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                        req.image_dir
                    ))
                },
            )?
        };

        let staged_output_path = if req.stream_artifact || req.output_path.trim().is_empty() {
            job_dir.join("output_lora.safetensors")
        } else {
            resolve_worker_output_safetensors_path(&req.output_path, &self.allowed_model_dirs)
                .ok_or_else(|| {
                    Status::invalid_argument(format!(
                        "Output path '{}' must reside inside allowed worker directories (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                        req.output_path
                    ))
                })?
        };

        let resolved_resume_lora = if req.resume_lora.trim().is_empty() {
            None
        } else {
            Some(
                resolve_worker_safetensors_path(&req.resume_lora, &self.allowed_model_dirs)
                    .ok_or_else(|| {
                        Status::not_found(format!(
                            "Resume LoRA '{}' not found in allowed worker directories",
                            req.resume_lora
                        ))
                    })?,
            )
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut jobs = self.active_image_lora_jobs.lock().await;
            if jobs.contains_key(&job_id) {
                return Err(Status::already_exists(format!(
                    "TrainImageLora job '{job_id}' is already active"
                )));
            }
            jobs.insert(job_id.clone(), Arc::clone(&cancel_flag));
        }

        let cfg = ImageLoraConfig {
            model_path: resolved_model,
            image_dir: effective_image_dir,
            output_path: staged_output_path.clone(),
            default_caption: if req.default_caption.trim().is_empty() {
                "photo".into()
            } else {
                req.default_caption.clone()
            },
            resolution: req.resolution as usize,
            micro_batches: req.micro_batches.max(1) as usize,
            steps: req.steps as usize,
            learning_rate: req.learning_rate,
            grad_clip_norm: req.grad_clip_norm,
            warmup_steps: req.warmup_steps as usize,
            rank: req.rank as usize,
            alpha: req.alpha,
            min_snr_gamma: (req.min_snr_gamma > 0.0).then_some(req.min_snr_gamma),
            caption_dropout: req.caption_dropout,
            random_flip: req.random_flip,
            aspect_bucketing: req.aspect_bucketing,
            base_storage_f16: req.base_storage_f16,
            resume_lora: resolved_resume_lora,
            preview_interval: req.preview_interval as usize,
            preview_prompt: (!req.preview_prompt.trim().is_empty()).then_some(req.preview_prompt),
            preview_dir: Some(job_dir.join("previews")),
            prefer_cuda_sdxl: req.allow_cuda_sdxl,
            seed: req.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<TrainImageLoraEvent, Status>>(64);
        let jobs_map = Arc::clone(&self.active_image_lora_jobs);
        let custom_runner = self.image_lora_runner.clone();
        let stream_artifact = req.stream_artifact;
        let requested_output = req.output_path;
        let job_id_task = job_id.clone();
        let cancel_on_drop = Arc::clone(&cancel_flag);
        let cancel_cb = Arc::clone(&cancel_flag);

        tokio::task::spawn_blocking(move || {
            let _cleanup = temp_guard.take();
            let _job_guard = ActiveJobGuard::new(jobs_map, job_id_task.clone(), cancel_on_drop);
            let job_id_cb = job_id_task.clone();
            let tx_cb = tx.clone();
            let last_tensor_count = Arc::new(AtomicUsize::new(0));
            let last_tensor_count_cb = Arc::clone(&last_tensor_count);

            let callback = Box::new(move |ev: ImageLoraEvent| {
                let send_ok = match ev {
                    ImageLoraEvent::Stage { status } => tx_cb
                        .blocking_send(Ok(TrainImageLoraEvent {
                            job_id: job_id_cb.clone(),
                            kind: ImageLoraEventKind::ImageLoraEventStage as i32,
                            status,
                            ..Default::default()
                        }))
                        .is_ok(),
                    ImageLoraEvent::DeviceSelected {
                        device_label,
                        is_cpu_fallback,
                        ..
                    } => {
                        let mut status = format!("Device selected: {device_label}");
                        if is_cpu_fallback {
                            status.push_str(" (CPU fallback)");
                        }
                        tx_cb
                            .blocking_send(Ok(TrainImageLoraEvent {
                                job_id: job_id_cb.clone(),
                                kind: ImageLoraEventKind::ImageLoraEventDeviceSelected as i32,
                                status,
                                device_label,
                                ..Default::default()
                            }))
                            .is_ok()
                    }
                    ImageLoraEvent::DatasetLoaded { image_count } => tx_cb
                        .blocking_send(Ok(TrainImageLoraEvent {
                            job_id: job_id_cb.clone(),
                            kind: ImageLoraEventKind::ImageLoraEventDatasetLoaded as i32,
                            image_count: image_count as u32,
                            ..Default::default()
                        }))
                        .is_ok(),
                    ImageLoraEvent::Step {
                        step,
                        total_steps,
                        loss,
                        lr,
                        step_ms,
                    } => tx_cb
                        .blocking_send(Ok(TrainImageLoraEvent {
                            job_id: job_id_cb.clone(),
                            kind: ImageLoraEventKind::ImageLoraEventStep as i32,
                            step: step as u32,
                            total_steps: total_steps as u32,
                            loss,
                            learning_rate: lr,
                            step_ms,
                            ..Default::default()
                        }))
                        .is_ok(),
                    ImageLoraEvent::Preview {
                        step, png_bytes, ..
                    } => {
                        send_chunked_lora_event(
                            &tx_cb,
                            &job_id_cb,
                            ImageLoraEventKind::ImageLoraEventPreview,
                            step as u32,
                            &png_bytes,
                        );
                        true
                    }
                    ImageLoraEvent::Saved {
                        output_path,
                        tensor_count,
                    } => {
                        last_tensor_count_cb.store(tensor_count, Ordering::Relaxed);
                        tx_cb
                            .blocking_send(Ok(TrainImageLoraEvent {
                                job_id: job_id_cb.clone(),
                                kind: ImageLoraEventKind::ImageLoraEventStage as i32,
                                status: format!(
                                    "Exported {tensor_count} Kohya LoRA tensors at {}",
                                    output_path.display()
                                ),
                                tensor_count: tensor_count as u32,
                                ..Default::default()
                            }))
                            .is_ok()
                    }
                };
                if !send_ok {
                    cancel_cb.store(true, Ordering::SeqCst);
                }
            });

            let run_result = match custom_runner {
                Some(runner) => runner(cfg.clone(), callback),
                None => train_sd15_image_lora(&cfg, callback),
            };

            match run_result {
                Ok(summary) => {
                    if stream_artifact {
                        match std::fs::read(&summary.output_path) {
                            Ok(bytes) => {
                                send_chunked_lora_event(
                                    &tx,
                                    &job_id_task,
                                    ImageLoraEventKind::ImageLoraEventArtifactChunk,
                                    summary.steps_completed as u32,
                                    &bytes,
                                );
                            }
                            Err(err) => {
                                let _ = tx.blocking_send(Ok(TrainImageLoraEvent {
                                    job_id: job_id_task.clone(),
                                    kind: ImageLoraEventKind::ImageLoraEventError as i32,
                                    status: format!("Failed reading staged LoRA artifact: {err}"),
                                    ..Default::default()
                                }));
                                return;
                            }
                        }
                    }
                    let reported_out = if requested_output.trim().is_empty() {
                        summary.output_path.display().to_string()
                    } else {
                        requested_output
                    };
                    let _ = tx.blocking_send(Ok(TrainImageLoraEvent {
                        job_id: job_id_task.clone(),
                        kind: ImageLoraEventKind::ImageLoraEventCompleted as i32,
                        step: summary.steps_completed as u32,
                        total_steps: cfg.steps as u32,
                        loss: summary.final_loss,
                        image_count: summary.image_count as u32,
                        output_path: reported_out,
                        tensor_count: last_tensor_count.load(Ordering::Relaxed) as u32,
                        lora_layers: summary.lora_layers as u32,
                        device_label: summary.device_label,
                        status: "completed".into(),
                        ..Default::default()
                    }));
                }
                Err(err) => {
                    let _ = tx.blocking_send(Ok(TrainImageLoraEvent {
                        job_id: job_id_task.clone(),
                        kind: ImageLoraEventKind::ImageLoraEventError as i32,
                        status: err,
                        ..Default::default()
                    }));
                }
            }
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn cancel_image_lora(
        &self,
        request: Request<CancelImageLoraRequest>,
    ) -> Result<Response<CancelImageLoraResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let jobs = self.active_image_lora_jobs.lock().await;
        if let Some(flag) = jobs.get(req.job_id.trim()) {
            flag.store(true, Ordering::SeqCst);
            Ok(Response::new(CancelImageLoraResponse {
                cancelled: true,
                message: format!("Cancellation signalled for job '{}'", req.job_id),
            }))
        } else {
            Ok(Response::new(CancelImageLoraResponse {
                cancelled: false,
                message: format!("No active TrainImageLora job '{}'", req.job_id),
            }))
        }
    }

    async fn train_video_lora(
        &self,
        request: Request<TrainVideoLoraRequest>,
    ) -> Result<Response<Self::TrainVideoLoraStream>, Status> {
        self.check_auth(&request)?;
        self.check_thermal_pause()?;
        let req = request.into_inner();
        let job_id = if req.job_id.trim().is_empty() {
            format!("vlora-{}", uuid::Uuid::new_v4())
        } else {
            req.job_id.trim().to_string()
        };
        if req.steps == 0
            || req.rank == 0
            || req.resolution == 0
            || !req.resolution.is_multiple_of(8)
            || req.num_frames < 2
        {
            return Err(Status::invalid_argument(
                "invalid TrainVideoLora parameters (steps, rank, resolution, num_frames >= 2)",
            ));
        }
        if !req.learning_rate.is_finite()
            || req.learning_rate <= 0.0
            || !req.alpha.is_finite()
            || req.alpha <= 0.0
        {
            return Err(Status::invalid_argument(
                "TrainVideoLora learning_rate and alpha must be finite and positive",
            ));
        }
        let train_target = if req.train_target.trim().is_empty() {
            VideoTrainTarget::MotionLora
        } else {
            VideoTrainTarget::parse(&req.train_target).map_err(Status::invalid_argument)?
        };

        let resolved_model =
            resolve_worker_safetensors_path(&req.model_path, &self.allowed_model_dirs).ok_or_else(
                || {
                    Status::not_found(format!(
                        "Safetensors checkpoint '{}' not found in allowed worker directories",
                        req.model_path
                    ))
                },
            )?;
        let resolved_motion = if req.motion_module_path.trim().is_empty() {
            None
        } else {
            Some(
                resolve_worker_safetensors_path(&req.motion_module_path, &self.allowed_model_dirs)
                    .ok_or_else(|| {
                        Status::not_found(format!(
                            "Motion module '{}' not found in allowed worker directories",
                            req.motion_module_path
                        ))
                    })?,
            )
        };

        let job_dir =
            std::env::temp_dir().join(format!("zigma_worker_vlora_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&job_dir)
            .map_err(|e| Status::internal(format!("Failed creating worker temp dir: {e}")))?;
        let mut temp_guard = TempJobDirGuard(Some(job_dir.clone()));

        let effective_video_dir = if !req.inline_samples.is_empty() {
            let ds_dir = job_dir.join("dataset");
            std::fs::create_dir_all(&ds_dir).map_err(|e| {
                Status::internal(format!("Failed creating video dataset staging dir: {e}"))
            })?;
            for (idx, entry) in req.inline_samples.iter().enumerate() {
                let raw_name = Path::new(&entry.file_name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|n| !n.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("clip_{idx:04}.gif"));
                let vid_path = ds_dir.join(format!("{idx:04}_{raw_name}"));
                std::fs::write(&vid_path, &entry.video_bytes)
                    .map_err(|e| Status::internal(format!("Failed writing inline clip: {e}")))?;
                if !entry.caption.trim().is_empty() {
                    let txt_path = vid_path.with_extension("txt");
                    std::fs::write(&txt_path, entry.caption.trim()).map_err(|e| {
                        Status::internal(format!("Failed writing inline caption: {e}"))
                    })?;
                }
            }
            ds_dir
        } else {
            resolve_worker_allowed_dir(&req.video_dir, &self.allowed_model_dirs).ok_or_else(
                || {
                    Status::invalid_argument(format!(
                        "Video directory '{}' not found in allowed worker directories",
                        req.video_dir
                    ))
                },
            )?
        };

        let staged_output_path = if req.stream_artifact || req.output_path.trim().is_empty() {
            job_dir.join("output_video_lora.safetensors")
        } else {
            resolve_worker_output_safetensors_path(&req.output_path, &self.allowed_model_dirs)
                .ok_or_else(|| {
                    Status::invalid_argument(format!(
                        "Output path '{}' must reside inside allowed worker directories",
                        req.output_path
                    ))
                })?
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut jobs = self.active_video_lora_jobs.lock().await;
            if jobs.contains_key(&job_id) {
                return Err(Status::already_exists(format!(
                    "TrainVideoLora job '{job_id}' is already active"
                )));
            }
            jobs.insert(job_id.clone(), Arc::clone(&cancel_flag));
        }

        let cfg = VideoLoraConfig {
            model_path: resolved_model,
            motion_module_path: resolved_motion,
            video_dir: effective_video_dir,
            output_path: staged_output_path,
            train_target,
            default_caption: if req.default_caption.trim().is_empty() {
                "cinematic video motion".into()
            } else {
                req.default_caption.clone()
            },
            resolution: req.resolution as usize,
            num_frames: req.num_frames as usize,
            frame_stride: req.frame_stride.max(1) as usize,
            fps: req.fps.max(1),
            noise_offset_alpha: f64::from(req.noise_offset_alpha),
            micro_batches: req.micro_batches.max(1) as usize,
            steps: req.steps as usize,
            learning_rate: req.learning_rate,
            grad_clip_norm: req.grad_clip_norm,
            warmup_steps: req.warmup_steps as usize,
            rank: req.rank as usize,
            alpha: req.alpha,
            min_snr_gamma: (req.min_snr_gamma > 0.0).then_some(req.min_snr_gamma),
            caption_dropout: req.caption_dropout,
            random_flip: req.random_flip,
            aspect_bucketing: req.aspect_bucketing,
            base_storage_f16: req.base_storage_f16,
            resume_lora: (!req.resume_lora.trim().is_empty())
                .then(|| {
                    resolve_worker_safetensors_path(&req.resume_lora, &self.allowed_model_dirs)
                })
                .flatten(),
            preview_interval: req.preview_interval as usize,
            preview_prompt: (!req.preview_prompt.trim().is_empty()).then_some(req.preview_prompt),
            preview_dir: Some(job_dir.join("previews")),
            prefer_cuda_sdxl: req.allow_cuda_sdxl,
            seed: req.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<TrainVideoLoraEvent, Status>>(64);
        let jobs_map = Arc::clone(&self.active_video_lora_jobs);
        let stream_artifact = req.stream_artifact;
        let requested_output = req.output_path;
        let job_id_task = job_id.clone();

        tokio::task::spawn_blocking(move || {
            let _cleanup = temp_guard.take();
            let job_id_cb = job_id_task.clone();
            let tx_cb = tx.clone();
            let last_tensor_count = Arc::new(AtomicUsize::new(0));
            let last_tensor_count_cb = Arc::clone(&last_tensor_count);

            let callback = Box::new(move |ev: VideoLoraEvent| match ev {
                VideoLoraEvent::Stage { status } => {
                    let _ = tx_cb.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_cb.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventStage as i32,
                        status,
                        ..Default::default()
                    }));
                }
                VideoLoraEvent::DatasetLoaded {
                    clip_count,
                    num_frames,
                } => {
                    let _ = tx_cb.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_cb.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventDatasetLoaded as i32,
                        clip_count: clip_count as u32,
                        num_frames: num_frames as u32,
                        ..Default::default()
                    }));
                }
                VideoLoraEvent::Step {
                    step,
                    total_steps,
                    loss,
                    lr,
                    step_ms,
                    grad_norm,
                } => {
                    let _ = tx_cb.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_cb.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventStep as i32,
                        step: step as u32,
                        total_steps: total_steps as u32,
                        loss,
                        learning_rate: lr,
                        step_ms,
                        grad_norm,
                        ..Default::default()
                    }));
                }
                VideoLoraEvent::Preview {
                    step, gif_bytes, ..
                } => {
                    send_chunked_video_lora_event(
                        &tx_cb,
                        &job_id_cb,
                        VideoLoraEventKind::VideoLoraEventPreviewGif,
                        step as u32,
                        &gif_bytes,
                    );
                }
                VideoLoraEvent::Saved {
                    output_path,
                    tensor_count,
                } => {
                    last_tensor_count_cb.store(tensor_count, Ordering::Relaxed);
                    let _ = tx_cb.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_cb.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventStage as i32,
                        status: format!(
                            "Exported {tensor_count} video LoRA tensors at {}",
                            output_path.display()
                        ),
                        trainable_tensors: tensor_count as u32,
                        ..Default::default()
                    }));
                }
            });

            match run_video_lora_training(&cfg, callback) {
                Ok(summary) => {
                    if stream_artifact {
                        match std::fs::read(&summary.output_path) {
                            Ok(bytes) => {
                                send_chunked_video_lora_event(
                                    &tx,
                                    &job_id_task,
                                    VideoLoraEventKind::VideoLoraEventArtifactChunk,
                                    summary.steps_completed as u32,
                                    &bytes,
                                );
                            }
                            Err(err) => {
                                let _ = tx.blocking_send(Ok(TrainVideoLoraEvent {
                                    job_id: job_id_task.clone(),
                                    kind: VideoLoraEventKind::VideoLoraEventError as i32,
                                    status: format!(
                                        "Failed reading staged video LoRA artifact: {err}"
                                    ),
                                    ..Default::default()
                                }));
                                cleanup_active_job(&jobs_map, &job_id_task);
                                return;
                            }
                        }
                    }
                    let reported_out = if requested_output.trim().is_empty() {
                        summary.output_path.display().to_string()
                    } else {
                        requested_output
                    };
                    let _ = tx.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_task.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventCompleted as i32,
                        step: summary.steps_completed as u32,
                        total_steps: cfg.steps as u32,
                        loss: summary.final_loss,
                        clip_count: summary.clip_count as u32,
                        num_frames: summary.num_frames as u32,
                        output_path: reported_out,
                        trainable_tensors: summary.trainable_tensors as u32,
                        device_label: summary.device_label,
                        status: "completed".into(),
                        ..Default::default()
                    }));
                }
                Err(err) => {
                    let _ = tx.blocking_send(Ok(TrainVideoLoraEvent {
                        job_id: job_id_task.clone(),
                        kind: VideoLoraEventKind::VideoLoraEventError as i32,
                        status: err,
                        ..Default::default()
                    }));
                }
            }
            cleanup_active_job(&jobs_map, &job_id_task);
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn cancel_video_lora(
        &self,
        request: Request<CancelVideoLoraRequest>,
    ) -> Result<Response<CancelVideoLoraResponse>, Status> {
        self.check_auth(&request)?;
        let req = request.into_inner();
        let jobs = self.active_video_lora_jobs.lock().await;
        if let Some(flag) = jobs.get(req.job_id.trim()) {
            flag.store(true, Ordering::SeqCst);
            Ok(Response::new(CancelVideoLoraResponse {
                cancelled: true,
                message: format!("Cancellation signalled for video job '{}'", req.job_id),
            }))
        } else {
            Ok(Response::new(CancelVideoLoraResponse {
                cancelled: false,
                message: format!("No active TrainVideoLora job '{}'", req.job_id),
            }))
        }
    }
}

struct TempJobDirGuard(Option<PathBuf>);

impl TempJobDirGuard {
    fn take(&mut self) -> Self {
        Self(self.0.take())
    }
}

impl Drop for TempJobDirGuard {
    fn drop(&mut self) {
        if let Some(ref dir) = self.0 {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

struct ActiveJobGuard {
    jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    job_id: String,
    cancel_flag: Arc<AtomicBool>,
}

impl ActiveJobGuard {
    fn new(
        jobs: Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
        job_id: String,
        cancel_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            jobs,
            job_id,
            cancel_flag,
        }
    }
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.jobs.try_lock() {
            if guard
                .get(&self.job_id)
                .is_some_and(|existing| Arc::ptr_eq(existing, &self.cancel_flag))
            {
                guard.remove(&self.job_id);
            }
        } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let jobs = Arc::clone(&self.jobs);
            let id = self.job_id.clone();
            let flag = Arc::clone(&self.cancel_flag);
            handle.spawn(async move {
                let mut guard = jobs.lock().await;
                if guard
                    .get(&id)
                    .is_some_and(|existing| Arc::ptr_eq(existing, &flag))
                {
                    guard.remove(&id);
                }
            });
        }
    }
}

fn cleanup_active_job(
    jobs: &Arc<tokio::sync::Mutex<HashMap<String, Arc<AtomicBool>>>>,
    job_id: &str,
) {
    if let Ok(mut guard) = jobs.try_lock() {
        guard.remove(job_id);
    } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let jobs = Arc::clone(jobs);
        let id = job_id.to_string();
        handle.spawn(async move {
            jobs.lock().await.remove(&id);
        });
    }
}

fn send_chunked_lora_event(
    tx: &tokio::sync::mpsc::Sender<Result<TrainImageLoraEvent, Status>>,
    job_id: &str,
    kind: ImageLoraEventKind,
    step: u32,
    bytes: &[u8],
) {
    let total_size = bytes.len() as u64;
    let chunk_count = bytes.len().div_ceil(IMAGE_LORA_STREAM_CHUNK_BYTES).max(1);
    for idx in 0..chunk_count {
        let start = (idx * IMAGE_LORA_STREAM_CHUNK_BYTES).min(bytes.len());
        let end = ((idx + 1) * IMAGE_LORA_STREAM_CHUNK_BYTES).min(bytes.len());
        let _ = tx.blocking_send(Ok(TrainImageLoraEvent {
            job_id: job_id.to_string(),
            kind: kind as i32,
            step,
            chunk_data: bytes[start..end].to_vec(),
            chunk_offset: start as u64,
            chunk_total_size: total_size,
            chunk_eof: idx + 1 == chunk_count,
            ..Default::default()
        }));
    }
}

fn send_chunked_video_lora_event(
    tx: &tokio::sync::mpsc::Sender<Result<TrainVideoLoraEvent, Status>>,
    job_id: &str,
    kind: VideoLoraEventKind,
    step: u32,
    bytes: &[u8],
) {
    let total_size = bytes.len() as u64;
    let chunk_count = bytes.len().div_ceil(IMAGE_LORA_STREAM_CHUNK_BYTES).max(1);
    for idx in 0..chunk_count {
        let start = (idx * IMAGE_LORA_STREAM_CHUNK_BYTES).min(bytes.len());
        let end = ((idx + 1) * IMAGE_LORA_STREAM_CHUNK_BYTES).min(bytes.len());
        let _ = tx.blocking_send(Ok(TrainVideoLoraEvent {
            job_id: job_id.to_string(),
            kind: kind as i32,
            step,
            chunk_data: bytes[start..end].to_vec(),
            chunk_offset: start as u64,
            chunk_total_size: total_size,
            chunk_eof: idx + 1 == chunk_count,
            ..Default::default()
        }));
    }
}

fn resolve_worker_allowed_dir(raw: &str, allowed_dirs: &[PathBuf]) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let raw_path = Path::new(trimmed);
    if raw_path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    let allowed_roots: Vec<PathBuf> = allowed_dirs
        .iter()
        .filter_map(|dir| std::fs::canonicalize(dir).ok().filter(|p| p.is_dir()))
        .collect();
    if allowed_roots.is_empty() {
        return None;
    }
    let validate = |candidate: &Path| -> Option<PathBuf> {
        let canon = std::fs::canonicalize(candidate).ok()?;
        if canon.is_dir() && allowed_roots.iter().any(|root| canon.starts_with(root)) {
            Some(canon)
        } else {
            None
        }
    };
    if raw_path.is_absolute() {
        return validate(raw_path);
    }
    if raw_path.is_dir() {
        if let Some(ok) = validate(raw_path) {
            return Some(ok);
        }
    }
    for root in &allowed_roots {
        if let Some(ok) = validate(&root.join(raw_path)) {
            return Some(ok);
        }
    }
    None
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    std::hint::black_box(diff) == 0
}

fn validate_cli_token(value: &str, field_name: &str) -> Result<(), Status> {
    if value.is_empty()
        || value.len() > 64
        || value.starts_with('-')
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(Status::invalid_argument(format!(
            "Invalid {field_name}: must match [A-Za-z0-9_-] without a leading '-'"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_neural_tts_args(
    script: &Path,
    text: &str,
    out_wav: &Path,
    engine: &str,
    speed: f32,
    exaggeration: f32,
    cfg_weight: f32,
    voice: &str,
    ref_wav_path: Option<&Path>,
    reference_text: &str,
) -> Vec<std::ffi::OsString> {
    let mut args = Vec::with_capacity(18);
    args.push(script.as_os_str().to_os_string());
    args.push(std::ffi::OsString::from(format!("--text={text}")));
    args.push(std::ffi::OsString::from("--out"));
    args.push(out_wav.as_os_str().to_os_string());
    args.push(std::ffi::OsString::from("--engine"));
    args.push(std::ffi::OsString::from(if engine.is_empty() {
        "auto"
    } else {
        engine
    }));
    args.push(std::ffi::OsString::from("--speed"));
    args.push(std::ffi::OsString::from(format!("{speed:.2}")));
    args.push(std::ffi::OsString::from("--exaggeration"));
    args.push(std::ffi::OsString::from(format!("{exaggeration:.2}")));
    args.push(std::ffi::OsString::from("--cfg-weight"));
    args.push(std::ffi::OsString::from(format!("{cfg_weight:.2}")));
    if !voice.is_empty() {
        args.push(std::ffi::OsString::from("--voice"));
        args.push(std::ffi::OsString::from(voice));
    }
    if let Some(rp) = ref_wav_path {
        args.push(std::ffi::OsString::from("--reference-wav"));
        args.push(rp.as_os_str().to_os_string());
    }
    if !reference_text.is_empty() {
        args.push(std::ffi::OsString::from(format!(
            "--reference-text={reference_text}"
        )));
    }
    args
}

fn build_say_args(voice: &str, wpm: u32, out_wav: &Path, text: &str) -> Vec<std::ffi::OsString> {
    let mut args = Vec::with_capacity(9);
    if !voice.is_empty() {
        args.push(std::ffi::OsString::from("-v"));
        args.push(std::ffi::OsString::from(voice));
    }
    args.push(std::ffi::OsString::from("-r"));
    args.push(std::ffi::OsString::from(wpm.to_string()));
    args.push(std::ffi::OsString::from("-o"));
    args.push(out_wav.as_os_str().to_os_string());
    args.push(std::ffi::OsString::from("--data-format=LEI16@24000"));
    args.push(std::ffi::OsString::from("--"));
    args.push(std::ffi::OsString::from(text));
    args
}

fn build_espeak_args(wpm: u32, out_wav: &Path, text: &str) -> Vec<std::ffi::OsString> {
    vec![
        std::ffi::OsString::from("-s"),
        std::ffi::OsString::from(wpm.to_string()),
        std::ffi::OsString::from("-w"),
        out_wav.as_os_str().to_os_string(),
        std::ffi::OsString::from("--"),
        std::ffi::OsString::from(text),
    ]
}

fn normalize_no_parent_dir(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let mut cleaned = PathBuf::new();
    for component in Path::new(trimmed).components() {
        match component {
            std::path::Component::ParentDir => return None,
            std::path::Component::CurDir => {}
            other => cleaned.push(other.as_os_str()),
        }
    }
    if cleaned.as_os_str().is_empty() {
        return None;
    }
    Some(cleaned)
}

fn canonical_allowed_roots(allowed_dirs: &[PathBuf]) -> Vec<PathBuf> {
    allowed_dirs
        .iter()
        .filter_map(|dir| std::fs::canonicalize(dir).ok().filter(|p| p.is_dir()))
        .collect()
}

/// Validates a writable directory path (which may not exist yet) against canonicalized
/// `allowed_roots` without creating any directories. Rejects symlinks at or below the
/// matched allowed root and rejects paths blocked by non-directory entries.
fn validate_writable_dir_within_roots(
    candidate: &Path,
    allowed_roots: &[PathBuf],
) -> Option<PathBuf> {
    if candidate.components().any(|c| {
        matches!(
            c,
            std::path::Component::ParentDir | std::path::Component::CurDir
        )
    }) {
        return None;
    }
    let mut cur = candidate;
    let mut trailing = Vec::new();
    let existing_meta = loop {
        match std::fs::symlink_metadata(cur) {
            Ok(meta) => break meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let name = cur.file_name()?.to_os_string();
                trailing.push(name);
                cur = cur.parent()?;
            }
            Err(_) => return None,
        }
    };
    if existing_meta.file_type().is_symlink() || !existing_meta.file_type().is_dir() {
        return None;
    }
    let canon_existing = std::fs::canonicalize(cur).ok()?;
    if !canon_existing.is_dir() {
        return None;
    }
    let has_clean_root = allowed_roots.iter().any(|root| {
        if !canon_existing.starts_with(root) {
            return false;
        }
        let mut step = Some(cur);
        while let Some(path) = step {
            let Ok(meta) = std::fs::symlink_metadata(path) else {
                return false;
            };
            if meta.file_type().is_symlink() {
                return false;
            }
            let Ok(canon_step) = std::fs::canonicalize(path) else {
                return false;
            };
            if canon_step == *root {
                return true;
            }
            if !canon_step.starts_with(root) {
                return false;
            }
            step = path.parent();
        }
        false
    });
    if !has_clean_root {
        return None;
    }
    let mut resolved = canon_existing;
    for part in trailing.into_iter().rev() {
        resolved.push(part);
    }
    Some(resolved)
}

fn resolve_worker_checkpoint_dir(raw: &str, allowed_dirs: &[PathBuf]) -> Option<PathBuf> {
    let clean_raw = normalize_no_parent_dir(raw)?;
    let allowed_roots = canonical_allowed_roots(allowed_dirs);
    if allowed_roots.is_empty() {
        return None;
    }
    if clean_raw.is_absolute() {
        return validate_writable_dir_within_roots(&clean_raw.join("worker"), &allowed_roots);
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(ok) =
            validate_writable_dir_within_roots(&cwd.join(&clean_raw).join("worker"), &allowed_roots)
        {
            return Some(ok);
        }
    }
    let preferred_root = allowed_roots
        .iter()
        .find(|root| root.file_name() == Some(std::ffi::OsStr::new("checkpoints")))
        .or_else(|| allowed_roots.first())?;
    validate_writable_dir_within_roots(
        &preferred_root.join(&clean_raw).join("worker"),
        &allowed_roots,
    )
}

fn resolve_worker_output_safetensors_path(raw: &str, allowed_dirs: &[PathBuf]) -> Option<PathBuf> {
    let clean_raw = normalize_no_parent_dir(raw)?;
    let is_st = clean_raw
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
    if !is_st {
        return None;
    }
    let file_name = clean_raw.file_name()?.to_os_string();
    let allowed_roots = canonical_allowed_roots(allowed_dirs);
    if allowed_roots.is_empty() {
        return None;
    }
    let preferred_output_root = allowed_roots
        .iter()
        .find(|root| root.file_name() == Some(std::ffi::OsStr::new("checkpoints")))
        .or_else(|| allowed_roots.first())?;
    let target = if clean_raw.is_absolute() {
        clean_raw
    } else if let Ok(cwd) = std::env::current_dir() {
        let cwd_cand = cwd.join(&clean_raw);
        if cwd_cand
            .parent()
            .and_then(|p| validate_writable_dir_within_roots(p, &allowed_roots))
            .is_some()
        {
            cwd_cand
        } else {
            preferred_output_root.join(&clean_raw)
        }
    } else {
        preferred_output_root.join(&clean_raw)
    };
    if let Ok(meta) = std::fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() || meta.file_type().is_dir() {
            return None;
        }
    }
    let parent = target.parent()?;
    let validated_parent = validate_writable_dir_within_roots(parent, &allowed_roots)?;
    std::fs::create_dir_all(&validated_parent).ok()?;
    let canon_parent = std::fs::canonicalize(&validated_parent).ok()?;
    if allowed_roots
        .iter()
        .any(|root| canon_parent.starts_with(root))
    {
        Some(canon_parent.join(file_name))
    } else {
        None
    }
}

// Burn readback, model initialization and JSON checkpoint writes are synchronous.
// Run them on a single dedicated OS thread so:
// 1. Tokio's async runtime keeps acknowledging HTTP/2 keep-alives without blocking.
// 2. Every CubeCL/Burn GPU allocation, kernel launch, and memory_cleanup executes on
//    ONE stable `StreamId::current()` (= OS ThreadId) instead of spawning unbounded
//    per-thread WGPU memory pools across Tokio's rotating `spawn_blocking` pool.
pub(super) async fn blocking_worker_rpc<T: Send + 'static>(
    work: impl std::future::Future<Output = Result<T, Status>> + Send + 'static,
) -> Result<T, Status> {
    type WorkerJob = Box<dyn FnOnce() + Send>;
    static WORKER_TX: std::sync::OnceLock<Result<std::sync::mpsc::Sender<WorkerJob>, String>> =
        std::sync::OnceLock::new();
    let tx = WORKER_TX
        .get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<WorkerJob>();
            std::thread::Builder::new()
                .name("zigma-gpu-worker".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        job();
                    }
                })
                .map_err(|e| format!("Failed to spawn dedicated zigma-gpu-worker thread: {e}"))?;
            Ok(tx)
        })
        .as_ref()
        .map_err(|e| Status::internal(e.clone()))?;
    let handle = tokio::runtime::Handle::current();
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    tx.send(Box::new(move || {
        // Catch unwinds so a panic in any GPU kernel or tensor op never kills the permanent
        // `zigma-gpu-worker` thread and permanently bricks the node daemon.
        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle.block_on(work)
        })) {
            Ok(inner) => inner,
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic payload".to_string());
                tracing::error!(panic = %msg, "Dedicated GPU worker RPC panicked; thread kept alive");
                Err(Status::internal(format!("Worker GPU task panicked: {msg}")))
            }
        };
        let _ = reply_tx.send(res);
    }))
    .map_err(|_| Status::internal("Dedicated GPU worker thread exited"))?;
    reply_rx
        .await
        .map_err(|_| Status::internal("Dedicated GPU worker task dropped"))?
}

fn has_allowed_llm_extension(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("gguf")
            || e.eq_ignore_ascii_case("safetensors")
            || e.eq_ignore_ascii_case("json")
    })
}

fn has_allowed_whisper_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin") || e.eq_ignore_ascii_case("gguf"))
}

fn resolve_worker_file_with_ext(
    requested: &str,
    allowed_model_dirs: &[PathBuf],
    ext_allowed: fn(&Path) -> bool,
) -> Option<PathBuf> {
    let trimmed = requested.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let raw = Path::new(trimmed);
    if raw
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    let allowed_roots = canonical_allowed_roots(allowed_model_dirs);
    if allowed_roots.is_empty() {
        return None;
    }
    let validate = |cand: &Path| -> Option<PathBuf> {
        if !cand.is_file() || !ext_allowed(cand) {
            return None;
        }
        let canon = cand.canonicalize().ok()?;
        if !canon.is_file() || !ext_allowed(&canon) {
            return None;
        }
        allowed_roots
            .iter()
            .any(|root| canon.starts_with(root))
            .then_some(canon)
    };
    if raw.is_absolute() {
        return validate(raw);
    }
    if let Some(ok) = validate(raw) {
        return Some(ok);
    }
    for root in &allowed_roots {
        if let Some(ok) = validate(&root.join(raw)) {
            return Some(ok);
        }
    }
    if raw.components().count() == 1 {
        if let Some(file_name) = raw.file_name() {
            for root in &allowed_roots {
                if let Some(ok) = validate(&root.join(file_name)) {
                    return Some(ok);
                }
            }
        }
    }
    None
}

fn resolve_worker_llm_path(requested: &str, allowed_model_dirs: &[PathBuf]) -> Option<PathBuf> {
    resolve_worker_file_with_ext(requested, allowed_model_dirs, has_allowed_llm_extension)
}

fn resolve_worker_whisper_model_path(
    requested: &str,
    allowed_model_dirs: &[PathBuf],
) -> Option<PathBuf> {
    resolve_worker_file_with_ext(requested, allowed_model_dirs, has_allowed_whisper_extension)
}

fn remote_tokenizer_cache(
) -> &'static std::sync::Mutex<HashMap<String, Arc<dyn crate::training::Tokenizer>>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<String, Arc<dyn crate::training::Tokenizer>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn parse_wav_header_meta(bytes: &[u8]) -> (u32, f64) {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        return (24000, 0.0);
    }
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]).max(1) as f64;
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]).max(8000);
    let bits_per_sample = u16::from_le_bytes([bytes[34], bytes[35]]).max(16) as f64;
    let bytes_per_sec = sample_rate as f64 * channels * (bits_per_sample / 8.0);
    let data_bytes = bytes.len().saturating_sub(44) as f64;
    let dur = if bytes_per_sec > 0.0 {
        data_bytes / bytes_per_sec
    } else {
        0.0
    };
    (sample_rate, dur)
}

#[cfg(test)]
mod security_tests {
    use super::*;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zigma-service-sec-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn constant_time_eq_checks_equality_and_lengths() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"secret-token-123", b"secret-token-123"));
        assert!(!constant_time_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!constant_time_eq(b"secret-token-123", b"secret-token-12"));
        assert!(!constant_time_eq(b"a", b"ab"));
        assert!(!constant_time_eq(b"", b"x"));
    }

    #[test]
    fn validate_cli_token_enforces_allowlist_and_blocks_leading_dash() {
        for valid in [
            "Samantha",
            "af_heart",
            "cora_warm",
            "en-us",
            "espeak-ng",
            "kokoro",
            "voice_clone",
        ] {
            assert!(
                validate_cli_token(valid, "test").is_ok(),
                "should allow {valid}"
            );
        }
        for invalid in [
            "",
            "-f",
            "--version",
            "-v",
            "../evil",
            "a/b",
            "a b",
            "en;id",
            "voice.npy",
            "a\0b",
            &"a".repeat(65),
        ] {
            let err =
                validate_cli_token(invalid, "test").expect_err(&format!("must reject {invalid:?}"));
            assert_eq!(err.code(), tonic::Code::InvalidArgument);
        }
    }

    #[test]
    fn tts_arg_builders_delimit_untrusted_text() {
        let out = Path::new("/tmp/out.wav");
        let payload = "-f /etc/passwd";

        let say_args = build_say_args("Samantha", 190, out, payload);
        let dd_idx = say_args
            .iter()
            .position(|a| a == "--")
            .expect("say args must contain --");
        assert_eq!(
            say_args.get(dd_idx + 1).and_then(|s| s.to_str()),
            Some(payload)
        );

        let espeak_args = build_espeak_args(165, out, payload);
        let espeak_dd = espeak_args
            .iter()
            .position(|a| a == "--")
            .expect("espeak args must contain --");
        assert_eq!(
            espeak_args.get(espeak_dd + 1).and_then(|s| s.to_str()),
            Some(payload)
        );

        let neural_args = build_neural_tts_args(
            Path::new("scripts/tts_worker.py"),
            payload,
            out,
            "kokoro",
            1.0,
            0.75,
            0.30,
            "af_heart",
            None,
            "--evil-ref",
        );
        assert!(neural_args
            .iter()
            .any(|a| a.to_str() == Some("--text=-f /etc/passwd")));
        assert!(neural_args
            .iter()
            .any(|a| a.to_str() == Some("--reference-text=--evil-ref")));
    }

    #[tokio::test]
    async fn synthesize_speech_and_transcribe_audio_reject_injected_flags() {
        let service = DistributedTrainingWorkerService::new("sec-test");

        let bad_voice = service
            .synthesize_speech(Request::new(SynthesizeSpeechRequest {
                text: "hello".into(),
                voice: "-f".into(),
                ..Default::default()
            }))
            .await
            .expect_err("leading dash voice must be rejected");
        assert_eq!(bad_voice.code(), tonic::Code::InvalidArgument);

        let bad_engine = service
            .synthesize_speech(Request::new(SynthesizeSpeechRequest {
                text: "hello".into(),
                engine: "--evil".into(),
                ..Default::default()
            }))
            .await
            .expect_err("leading dash engine must be rejected");
        assert_eq!(bad_engine.code(), tonic::Code::InvalidArgument);

        let bad_lang = service
            .transcribe_audio(Request::new(TranscribeAudioRequest {
                wav_bytes: vec![0u8; 44],
                model_path: String::new(),
                language: "-f".into(),
            }))
            .await
            .expect_err("leading dash language must be rejected");
        assert_eq!(bad_lang.code(), tonic::Code::InvalidArgument);
    }

    #[test]
    fn resolve_worker_checkpoint_dir_blocks_traversal_escape_and_symlinks() {
        let root = make_temp_dir("ckpt-root");
        let outside = make_temp_dir("ckpt-outside");
        let allowed = vec![root.clone()];
        let canon_root = std::fs::canonicalize(&root).expect("canon root");

        // Valid absolute path inside allowed root
        let valid_abs = root.join("run_1");
        let resolved = resolve_worker_checkpoint_dir(valid_abs.to_str().expect("utf8"), &allowed)
            .expect("valid dir inside root");
        assert_eq!(resolved, canon_root.join("run_1").join("worker"));

        // Valid relative path inside allowed root
        let resolved_rel =
            resolve_worker_checkpoint_dir("run_rel", &allowed).expect("valid relative dir");
        assert_eq!(resolved_rel, canon_root.join("run_rel").join("worker"));

        // Reject `..` traversal
        assert!(resolve_worker_checkpoint_dir("../escape", &allowed).is_none());
        let dotted = format!("{}/sub/../../escape", root.display());
        assert!(resolve_worker_checkpoint_dir(&dotted, &allowed).is_none());

        // Reject outside absolute path
        assert!(resolve_worker_checkpoint_dir(outside.to_str().expect("utf8"), &allowed).is_none());

        // Reject existing regular file
        let file_path = root.join("not_a_dir");
        std::fs::write(&file_path, b"data").expect("write file");
        assert!(
            resolve_worker_checkpoint_dir(file_path.to_str().expect("utf8"), &allowed).is_none()
        );

        // Reject symlinks (escape, internal, broken, and pre-planted worker symlink)
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let escape_link = root.join("escape_link");
            symlink(&outside, &escape_link).expect("symlink outside");
            assert!(
                resolve_worker_checkpoint_dir(escape_link.to_str().expect("utf8"), &allowed)
                    .is_none()
            );

            let real_sub = root.join("real_sub");
            std::fs::create_dir_all(&real_sub).expect("create real_sub");
            let internal_link = root.join("internal_link");
            symlink(&real_sub, &internal_link).expect("symlink internal");
            assert!(
                resolve_worker_checkpoint_dir(internal_link.to_str().expect("utf8"), &allowed)
                    .is_none()
            );

            let broken_link = root.join("broken_link");
            symlink(outside.join("does_not_exist"), &broken_link).expect("broken symlink");
            assert!(
                resolve_worker_checkpoint_dir(broken_link.to_str().expect("utf8"), &allowed)
                    .is_none()
            );

            let host_dir = root.join("with_symlink_worker");
            std::fs::create_dir_all(&host_dir).expect("create host_dir");
            symlink(&outside, host_dir.join("worker")).expect("symlink worker");
            assert!(
                resolve_worker_checkpoint_dir(host_dir.to_str().expect("utf8"), &allowed).is_none()
            );
        }

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn resolve_worker_output_safetensors_does_not_create_dirs_outside_allowed_roots() {
        let root = make_temp_dir("st-root");
        let outside = make_temp_dir("st-outside");
        let allowed = vec![root.clone()];

        let forbidden_parent = outside.join("should_never_be_created");
        let forbidden_target = forbidden_parent.join("lora.safetensors");
        assert!(resolve_worker_output_safetensors_path(
            forbidden_target.to_str().expect("utf8"),
            &allowed
        )
        .is_none());
        assert!(
            !forbidden_parent.exists(),
            "rejected output path must not create directories outside allowed roots"
        );

        // Valid nested output inside allowed root succeeds and creates its parent
        let ok_target = root.join("nested/out/model.safetensors");
        let resolved =
            resolve_worker_output_safetensors_path(ok_target.to_str().expect("utf8"), &allowed)
                .expect("allowed safetensors output should succeed");
        assert_eq!(
            resolved,
            std::fs::canonicalize(&root)
                .expect("canon root")
                .join("nested/out/model.safetensors")
        );

        // Symlink parent inside root pointing outside must be rejected without creating dirs
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = root.join("link_out");
            symlink(&outside, &link).expect("symlink outside");
            let escaped_dir = link.join("sneaky_dir");
            let escaped_file = escaped_dir.join("bad.safetensors");
            assert!(resolve_worker_output_safetensors_path(
                escaped_file.to_str().expect("utf8"),
                &allowed
            )
            .is_none());
            assert!(
                !outside.join("sneaky_dir").exists(),
                "symlink escape must not create directories outside allowed roots"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn resolve_worker_whisper_model_path_enforces_allowlist() {
        let root = make_temp_dir("whisper-root");
        let outside = make_temp_dir("whisper-outside");
        let allowed = vec![root.clone()];

        let allowed_model = root.join("ggml-base.en.bin");
        std::fs::write(&allowed_model, b"ggml").expect("write allowed model");
        let outside_model = outside.join("ggml-base.en.bin");
        std::fs::write(&outside_model, b"ggml").expect("write outside model");
        let disallowed_ext = root.join("secret.txt");
        std::fs::write(&disallowed_ext, b"nope").expect("write txt");

        assert!(
            resolve_worker_whisper_model_path(allowed_model.to_str().expect("utf8"), &allowed)
                .is_some()
        );
        assert!(resolve_worker_whisper_model_path("ggml-base.en.bin", &allowed).is_some());
        assert!(
            resolve_worker_whisper_model_path(outside_model.to_str().expect("utf8"), &allowed)
                .is_none(),
            "outside whisper model must be rejected"
        );
        assert!(
            resolve_worker_whisper_model_path(disallowed_ext.to_str().expect("utf8"), &allowed)
                .is_none(),
            "non-model extension must be rejected"
        );
        assert!(resolve_worker_whisper_model_path("../ggml-base.en.bin", &allowed).is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let escape_link = root.join("link.bin");
            symlink(&outside_model, &escape_link).expect("symlink outside model");
            assert!(
                resolve_worker_whisper_model_path(escape_link.to_str().expect("utf8"), &allowed)
                    .is_none(),
                "symlink escaping allowed dir must be rejected"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }
}

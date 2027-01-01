use super::codec::{
    decode_wire_tensor_response, encode_snapshot, encode_wire_tensor, pack_f32_le_bytes,
    pack_weights_bin,
};
use super::{configured_grpc_max_message_bytes, DistributedError};
use crate::training::model::TransformerConfig;
use crate::zgeneration::distributed_training_service_client::DistributedTrainingServiceClient;
use crate::zgeneration::{
    CancelDitImageRequest, CancelDitImageResponse, CancelImageLoraRequest, CancelImageLoraResponse,
    CancelLtxVideoRequest, CancelLtxVideoResponse, CancelMotionVideoRequest,
    CancelMotionVideoResponse, CancelVideoLoraRequest, CancelVideoLoraResponse,
    CommitPipelineGradientsRequest, CommitPipelineGradientsResponse, DecodeDiffusionVaeRequest,
    DecodeDiffusionVaeResponse, DiscardPipelineGradientsRequest, DiscardPipelineGradientsResponse,
    EvaluatePipelineRequest, GenerateDitImageEvent, GenerateDitImageRequest, GenerateLtxVideoEvent,
    GenerateLtxVideoRequest, GenerateMotionVideoEvent, GenerateMotionVideoRequest,
    GenerateTextEvent, GenerateTextRequest, GenerateTextResponse, InitDiffusionWorkerRequest,
    InitDiffusionWorkerResponse, InitSessionRequest, InitSessionResponse, PipelineStepRequest,
    PipelineStepResponse, PreparePipelineCommitRequest, PreparePipelineCommitResponse,
    ProbeWorkerRequest, ProbeWorkerResponse, StepDiffusionUnetRequest, StepDiffusionUnetResponse,
    StreamCheckpointRequest, SynthesizeSpeechRequest, SynthesizeSpeechResponse,
    TensorParallelMatmulRequest, TensorWireDtype, TerminateDiffusionWorkerRequest,
    TerminateSessionRequest, TokenizeBatchRequest, TokenizeBatchResponse, TrainImageLoraEvent,
    TrainImageLoraRequest, TrainVideoLoraEvent, TrainVideoLoraRequest, TranscribeAudioRequest,
    TranscribeAudioResponse, WorkerSaveCheckpointRequest, WorkerSaveCheckpointResponse,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tonic::transport::{Channel, Endpoint};
use tonic::Request;

const MAX_CHECKPOINT_STREAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const CHECKPOINT_STREAM_IO_BUF_BYTES: usize = 4 * 1024 * 1024;

/// Client used by the coordinator to manage remote worker execution over gRPC.
#[derive(Clone)]
pub struct DistributedCoordinatorClient {
    client: DistributedTrainingServiceClient<Channel>,
    auth_token: Option<String>,
    micro_batch_seq: Arc<AtomicU64>,
}

impl DistributedCoordinatorClient {
    pub async fn connect(addr: impl Into<String>) -> Result<Self, DistributedError> {
        let auth_token = std::env::var("ZIGMA_RPC_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let mut candidates: Vec<std::path::PathBuf> = Vec::new();
                if let Some(home) = std::env::var_os("HOME") {
                    let h = std::path::PathBuf::from(home);
                    candidates.push(h.join(".zigma/rpc_token"));
                    candidates.push(h.join(".config/zigma/rpc_token"));
                }
                candidates.push(std::path::PathBuf::from(".zigma/rpc_token"));
                candidates.into_iter().find_map(|p| {
                    std::fs::read_to_string(p)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                })
            });
        Self::connect_with_token(addr, auth_token).await
    }

    pub async fn connect_with_token(
        addr: impl Into<String>,
        auth_token: Option<String>,
    ) -> Result<Self, DistributedError> {
        let addr_str: String = addr.into();
        let is_https = addr_str.trim().to_ascii_lowercase().starts_with("https://");
        let mut endpoint = Endpoint::from_shared(addr_str)
            .map_err(|e| DistributedError::Session(format!("Invalid endpoint URL: {}", e)))?
            .timeout(Duration::from_secs(300))
            .connect_timeout(Duration::from_secs(30))
            // Disable Nagle so small activation/gradient boundary messages do
            // not wait for an unrelated packet on the direct Ethernet link.
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(10)))
            .initial_stream_window_size(16 * 1024 * 1024)
            .initial_connection_window_size(32 * 1024 * 1024)
            .http2_keep_alive_interval(Duration::from_secs(15))
            .keep_alive_timeout(Duration::from_secs(120))
            // Keep the HTTP/2 stream alive while the peer is busy in a long
            // GPU kernel or checkpoint operation.
            .keep_alive_while_idle(true);
        if is_https {
            let mut tls_cfg = tonic::transport::ClientTlsConfig::new();
            if let Some(ca_path) = std::env::var_os("ZIGMA_TLS_CA_CERT")
                .map(std::path::PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty())
            {
                let pem = std::fs::read(&ca_path).map_err(|e| {
                    DistributedError::Session(format!(
                        "Failed to read ZIGMA_TLS_CA_CERT {}: {e}",
                        ca_path.display()
                    ))
                })?;
                tls_cfg = tls_cfg.ca_certificate(tonic::transport::Certificate::from_pem(pem));
            }
            if let Ok(domain) = std::env::var("ZIGMA_TLS_DOMAIN") {
                let trimmed = domain.trim();
                if !trimmed.is_empty() {
                    tls_cfg = tls_cfg.domain_name(trimmed.to_string());
                }
            }
            endpoint = endpoint.tls_config(tls_cfg)?;
        }
        let channel = endpoint.connect().await?;
        let max_bytes = configured_grpc_max_message_bytes();
        let client = DistributedTrainingServiceClient::new(channel)
            .max_decoding_message_size(max_bytes)
            .max_encoding_message_size(max_bytes);
        Ok(Self {
            client,
            auth_token: auth_token
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            micro_batch_seq: Arc::new(AtomicU64::new(1)),
        })
    }

    fn next_micro_batch_id(&self) -> u64 {
        self.micro_batch_seq.fetch_add(1, Ordering::Relaxed).max(1)
    }

    pub fn with_auth_token(mut self, token: Option<String>) -> Self {
        self.auth_token = token
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self
    }

    fn authorized_request<T>(&self, payload: T) -> Result<Request<T>, DistributedError> {
        let mut req = Request::new(payload);
        if let Some(ref token) = self.auth_token {
            let auth_val = format!("Bearer {token}");
            let meta_val =
                tonic::metadata::MetadataValue::try_from(auth_val.as_str()).map_err(|e| {
                    DistributedError::Session(format!("Invalid auth token metadata: {e}"))
                })?;
            req.metadata_mut().insert("authorization", meta_val);
        }
        Ok(req)
    }

    pub async fn probe_worker(&mut self) -> Result<ProbeWorkerResponse, DistributedError> {
        self.probe_worker_payload(&[]).await
    }

    /// Performs a reachability probe and echoes an opaque payload to measure
    /// the effective gRPC link throughput before a plan starts training.
    pub async fn probe_worker_payload(
        &mut self,
        payload: &[u8],
    ) -> Result<ProbeWorkerResponse, DistributedError> {
        let req = self.authorized_request(ProbeWorkerRequest {
            payload: payload.to_vec(),
        })?;
        Ok(self.client.probe_worker(req).await?.into_inner())
    }

    pub async fn init_session(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
    ) -> Result<InitSessionResponse, DistributedError> {
        self.init_session_state(
            session_id,
            config,
            stage_start_layer,
            stage_end_layer,
            learning_rate,
            weight_decay,
            initial_weights,
            None,
            &crate::training::trainer::TrainerConfig {
                learning_rate,
                weight_decay,
                ..Default::default()
            },
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
    pub async fn init_session_state(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
        snapshot: Option<&crate::training::checkpoint::WorkerSnapshot>,
        optimizer: &crate::training::trainer::TrainerConfig,
    ) -> Result<InitSessionResponse, DistributedError> {
        self.init_session_state_with_transport(
            session_id,
            config,
            stage_start_layer,
            stage_end_layer,
            learning_rate,
            weight_decay,
            initial_weights,
            snapshot,
            optimizer,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn init_session_state_with_transport(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
        snapshot: Option<&crate::training::checkpoint::WorkerSnapshot>,
        optimizer: &crate::training::trainer::TrainerConfig,
        use_bf16_boundary: bool,
    ) -> Result<InitSessionResponse, DistributedError> {
        let requested_wire = if use_bf16_boundary {
            TensorWireDtype::TensorWireBf16Le
        } else {
            TensorWireDtype::TensorWireF32Le
        };
        self.init_session_state_with_options(
            session_id,
            config,
            stage_start_layer,
            stage_end_layer,
            learning_rate,
            weight_decay,
            initial_weights,
            snapshot,
            optimizer,
            requested_wire,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn init_session_state_with_options(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
        snapshot: Option<&crate::training::checkpoint::WorkerSnapshot>,
        optimizer: &crate::training::trainer::TrainerConfig,
        requested_wire_dtype: TensorWireDtype,
        freeze_llm: bool,
    ) -> Result<InitSessionResponse, DistributedError> {
        self.init_session_state_with_batch_options(
            session_id,
            config,
            stage_start_layer,
            stage_end_layer,
            learning_rate,
            weight_decay,
            initial_weights,
            snapshot,
            optimizer,
            requested_wire_dtype,
            freeze_llm,
            1,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn init_session_state_with_batch_options(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
        snapshot: Option<&crate::training::checkpoint::WorkerSnapshot>,
        optimizer: &crate::training::trainer::TrainerConfig,
        requested_wire_dtype: TensorWireDtype,
        freeze_llm: bool,
        max_batch_size: usize,
    ) -> Result<InitSessionResponse, DistributedError> {
        let config_json = serde_json::to_string(config)?;
        let optimizer_config_json = serde_json::to_string(optimizer)?;
        let use_bf16_boundary = requested_wire_dtype == TensorWireDtype::TensorWireBf16Le;
        let max_batch_u32 = max_batch_size.clamp(1, 64) as u32;

        if let Some(snap) = snapshot {
            let total_floats: usize = snap
                .weights
                .values()
                .chain(snap.optimizer_m.values())
                .chain(snap.optimizer_v.values())
                .map(Vec::len)
                .sum();
            const CHUNK_THRESHOLD_FLOATS: usize = 16 * 1024 * 1024; // ~64 MiB
            if total_floats > CHUNK_THRESHOLD_FLOATS {
                // Phase 1: Initialize stage worker with model weights only (~345 MiB instead of >1 GiB)
                // and mark `resume_pending = true` so no training steps can execute before Phase 2 finishes.
                let req_weights = self.authorized_request(InitSessionRequest {
                    session_id: session_id.to_string(),
                    config_json: config_json.clone(),
                    stage_start_layer: stage_start_layer as u32,
                    stage_end_layer: stage_end_layer as u32,
                    learning_rate,
                    weight_decay,
                    initial_weights_json: String::new(),
                    initial_weights_bin: pack_weights_bin(&snap.weights),
                    resume_snapshot_json: Vec::new(),
                    optimizer_config_json: optimizer_config_json.clone(),
                    training_backend: optimizer.backend.clone(),
                    use_bf16_boundary,
                    requested_wire_dtype: requested_wire_dtype as i32,
                    freeze_llm,
                    max_batch_size: max_batch_u32,
                    resume_pending: true,
                })?;
                let mut last_resp = self
                    .client
                    .init_training_session(req_weights)
                    .await?
                    .into_inner();

                // Phase 2: Stream optimizer_m and optimizer_v one <= 32 MiB chunk at a time
                // without cloning all optimizer moments into an upfront Vec.
                const MAX_CHUNK_FLOATS: usize = 8 * 1024 * 1024; // ~32 MiB per RPC
                let mut m_keys: Vec<&String> = snap.optimizer_m.keys().collect();
                m_keys.sort();
                let mut v_keys: Vec<&String> = snap.optimizer_v.keys().collect();
                v_keys.sort();

                fn plan_key_ranges(
                    keys: &[&String],
                    map: &HashMap<String, Vec<f32>>,
                ) -> Vec<(usize, usize)> {
                    let mut ranges = Vec::new();
                    let mut start = 0usize;
                    let mut cur_floats = 0usize;
                    for (idx, k) in keys.iter().enumerate() {
                        if let Some(vec) = map.get(*k) {
                            if idx > start && cur_floats + vec.len() > MAX_CHUNK_FLOATS {
                                ranges.push((start, idx));
                                start = idx;
                                cur_floats = 0;
                            }
                            cur_floats += vec.len();
                        }
                    }
                    if start < keys.len() {
                        ranges.push((start, keys.len()));
                    }
                    ranges
                }

                let m_ranges = plan_key_ranges(&m_keys, &snap.optimizer_m);
                let v_ranges = plan_key_ranges(&v_keys, &snap.optimizer_v);
                let mut total_chunks = m_ranges.len() + v_ranges.len();
                let needs_empty_final = total_chunks == 0 && snap.step > 0;
                if needs_empty_final {
                    total_chunks = 1;
                }

                let mut chunk_idx = 0usize;
                for (start, end) in m_ranges {
                    chunk_idx += 1;
                    let is_final = chunk_idx == total_chunks;
                    let mut m_part = HashMap::with_capacity(end - start);
                    for k in &m_keys[start..end] {
                        if let Some(vec) = snap.optimizer_m.get(*k) {
                            m_part.insert((*k).clone(), vec.clone());
                        }
                    }
                    let part_snap = crate::training::checkpoint::WorkerSnapshot {
                        version: snap.version,
                        step: if is_final { snap.step } else { 0 },
                        start_layer: snap.start_layer,
                        end_layer: snap.end_layer,
                        config: snap.config.clone(),
                        weights: HashMap::new(),
                        optimizer_m: m_part,
                        optimizer_v: HashMap::new(),
                        trainer: snap.trainer.clone(),
                    };
                    let req_chunk = self.authorized_request(InitSessionRequest {
                        session_id: session_id.to_string(),
                        config_json: config_json.clone(),
                        stage_start_layer: stage_start_layer as u32,
                        stage_end_layer: stage_end_layer as u32,
                        learning_rate,
                        weight_decay,
                        initial_weights_json: String::new(),
                        initial_weights_bin: Vec::new(),
                        resume_snapshot_json: encode_snapshot(&part_snap)
                            .map_err(DistributedError::Session)?,
                        optimizer_config_json: optimizer_config_json.clone(),
                        training_backend: optimizer.backend.clone(),
                        use_bf16_boundary,
                        requested_wire_dtype: requested_wire_dtype as i32,
                        freeze_llm,
                        max_batch_size: max_batch_u32,
                        resume_pending: !is_final,
                    })?;
                    last_resp = self
                        .client
                        .init_training_session(req_chunk)
                        .await?
                        .into_inner();
                }

                for (start, end) in v_ranges {
                    chunk_idx += 1;
                    let is_final = chunk_idx == total_chunks;
                    let mut v_part = HashMap::with_capacity(end - start);
                    for k in &v_keys[start..end] {
                        if let Some(vec) = snap.optimizer_v.get(*k) {
                            v_part.insert((*k).clone(), vec.clone());
                        }
                    }
                    let part_snap = crate::training::checkpoint::WorkerSnapshot {
                        version: snap.version,
                        step: if is_final { snap.step } else { 0 },
                        start_layer: snap.start_layer,
                        end_layer: snap.end_layer,
                        config: snap.config.clone(),
                        weights: HashMap::new(),
                        optimizer_m: HashMap::new(),
                        optimizer_v: v_part,
                        trainer: snap.trainer.clone(),
                    };
                    let req_chunk = self.authorized_request(InitSessionRequest {
                        session_id: session_id.to_string(),
                        config_json: config_json.clone(),
                        stage_start_layer: stage_start_layer as u32,
                        stage_end_layer: stage_end_layer as u32,
                        learning_rate,
                        weight_decay,
                        initial_weights_json: String::new(),
                        initial_weights_bin: Vec::new(),
                        resume_snapshot_json: encode_snapshot(&part_snap)
                            .map_err(DistributedError::Session)?,
                        optimizer_config_json: optimizer_config_json.clone(),
                        training_backend: optimizer.backend.clone(),
                        use_bf16_boundary,
                        requested_wire_dtype: requested_wire_dtype as i32,
                        freeze_llm,
                        max_batch_size: max_batch_u32,
                        resume_pending: !is_final,
                    })?;
                    last_resp = self
                        .client
                        .init_training_session(req_chunk)
                        .await?
                        .into_inner();
                }

                if needs_empty_final {
                    let part_snap = crate::training::checkpoint::WorkerSnapshot {
                        version: snap.version,
                        step: snap.step,
                        start_layer: snap.start_layer,
                        end_layer: snap.end_layer,
                        config: snap.config.clone(),
                        weights: HashMap::new(),
                        optimizer_m: HashMap::new(),
                        optimizer_v: HashMap::new(),
                        trainer: snap.trainer.clone(),
                    };
                    let req_chunk = self.authorized_request(InitSessionRequest {
                        session_id: session_id.to_string(),
                        config_json: config_json.clone(),
                        stage_start_layer: stage_start_layer as u32,
                        stage_end_layer: stage_end_layer as u32,
                        learning_rate,
                        weight_decay,
                        initial_weights_json: String::new(),
                        initial_weights_bin: Vec::new(),
                        resume_snapshot_json: encode_snapshot(&part_snap)
                            .map_err(DistributedError::Session)?,
                        optimizer_config_json: optimizer_config_json.clone(),
                        training_backend: optimizer.backend.clone(),
                        use_bf16_boundary,
                        requested_wire_dtype: requested_wire_dtype as i32,
                        freeze_llm,
                        max_batch_size: max_batch_u32,
                        resume_pending: false,
                    })?;
                    last_resp = self
                        .client
                        .init_training_session(req_chunk)
                        .await?
                        .into_inner();
                }

                return Ok(last_resp);
            }
        }

        let initial_weights_bin = if snapshot.is_some() {
            Vec::new()
        } else {
            initial_weights.map(pack_weights_bin).unwrap_or_default()
        };
        let req = self.authorized_request(InitSessionRequest {
            session_id: session_id.to_string(),
            config_json,
            stage_start_layer: stage_start_layer as u32,
            stage_end_layer: stage_end_layer as u32,
            learning_rate,
            weight_decay,
            initial_weights_json: String::new(),
            initial_weights_bin,
            resume_snapshot_json: snapshot
                .map(encode_snapshot)
                .transpose()
                .map_err(DistributedError::Session)?
                .unwrap_or_default(),
            optimizer_config_json,
            training_backend: optimizer.backend.clone(),
            use_bf16_boundary,
            requested_wire_dtype: requested_wire_dtype as i32,
            freeze_llm,
            max_batch_size: max_batch_u32,
            resume_pending: false,
        })?;
        let resp = self.client.init_training_session(req).await?.into_inner();
        Ok(resp)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        commit_update: bool,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        let (loss, grad_activations, _, _) = self
            .step_pipeline_with_dtype(
                session_id,
                step,
                seq_len,
                hidden_dim,
                activations,
                target_tokens,
                commit_update,
                false,
            )
            .await?;
        Ok((loss, grad_activations))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_with_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        commit_update: bool,
        use_bf16: bool,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        let wire_dtype = if use_bf16 {
            TensorWireDtype::TensorWireBf16Le
        } else {
            TensorWireDtype::TensorWireF32Le
        };
        self.step_pipeline_with_wire_dtype(
            session_id,
            step,
            seq_len,
            hidden_dim,
            activations,
            target_tokens,
            commit_update,
            wire_dtype,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_with_wire_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        commit_update: bool,
        wire_dtype: TensorWireDtype,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        self.step_pipeline_batched_with_wire_dtype(
            session_id,
            step,
            1,
            seq_len,
            hidden_dim,
            activations,
            target_tokens,
            commit_update,
            wire_dtype,
        )
        .await
    }

    fn is_transient_rpc_error(status: &tonic::Status) -> bool {
        if matches!(
            status.code(),
            tonic::Code::Unavailable | tonic::Code::DeadlineExceeded
        ) {
            return true;
        }
        let msg = status.message().to_lowercase();
        msg.contains("transport error")
            || msg.contains("connection reset")
            || msg.contains("broken pipe")
            || msg.contains("h2 protocol error")
    }

    async fn send_step_pipeline_with_retry(
        &mut self,
        payload: PipelineStepRequest,
    ) -> Result<PipelineStepResponse, DistributedError> {
        const BACKOFF_SECS: [u64; 3] = [2, 5, 10];
        let allow_retry = !payload.commit_update && payload.micro_batch_id > 0;
        let mut attempt = 0usize;
        loop {
            let req = self.authorized_request(payload.clone())?;
            match self.client.step_pipeline(req).await {
                Ok(resp) => return Ok(resp.into_inner()),
                Err(status)
                    if allow_retry
                        && attempt < BACKOFF_SECS.len()
                        && Self::is_transient_rpc_error(&status) =>
                {
                    let wait = BACKOFF_SECS[attempt];
                    attempt += 1;
                    tracing::warn!(
                        attempt,
                        wait_secs = wait,
                        micro_batch_id = payload.micro_batch_id,
                        code = ?status.code(),
                        message = status.message(),
                        "Transient gRPC error on StepPipeline; retrying with idempotency key"
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
                }
                Err(status) => return Err(DistributedError::Status(status)),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_batched_with_wire_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        commit_update: bool,
        wire_dtype: TensorWireDtype,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        let activations_bin =
            encode_wire_tensor(&activations, wire_dtype).map_err(DistributedError::NonFinite)?;
        let sent_wire_bytes = activations_bin.len();
        let micro_batch_id = self.next_micro_batch_id();
        let resp = self
            .send_step_pipeline_with_retry(PipelineStepRequest {
                session_id: session_id.to_string(),
                step,
                seq_len: seq_len as u32,
                hidden_dim: hidden_dim as u32,
                activations: Vec::new(),
                activations_bf16: Vec::new(),
                activations_bin,
                wire_dtype: wire_dtype as i32,
                target_tokens,
                masked_target_tokens: Vec::new(),
                freeze_weights: false,
                commit_update,
                batch_size: batch_size.max(1) as u32,
                prefix_len: 0,
                vlm_grid: 0,
                micro_batch_id,
            })
            .await?;
        let (grad_activations, recv_wire_bytes) = decode_wire_tensor_response(
            &resp.grad_activations_bin,
            resp.wire_dtype,
            &resp.grad_activations_bf16,
            &resp.grad_activations,
            "boundary gradients",
        )?;
        Ok((
            resp.loss,
            grad_activations,
            sent_wire_bytes,
            recv_wire_bytes,
        ))
    }

    /// Executes a pipeline step with `IGNORE_INDEX` (`-100`) masked targets and optional weight freeze.
    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_masked(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        commit_update: bool,
        freeze_weights: bool,
        wire_dtype: TensorWireDtype,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        self.step_pipeline_batched_masked(
            session_id,
            step,
            1,
            seq_len,
            hidden_dim,
            activations,
            masked_target_tokens,
            commit_update,
            freeze_weights,
            wire_dtype,
        )
        .await
    }

    /// Executes a pipeline step with VLM bidirectional visual prefix and 2D spatial RoPE metadata.
    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_vlm_masked(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        commit_update: bool,
        freeze_weights: bool,
        wire_dtype: TensorWireDtype,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        self.step_pipeline_batched_masked_with_vlm(
            session_id,
            step,
            1,
            seq_len,
            hidden_dim,
            activations,
            masked_target_tokens,
            commit_update,
            freeze_weights,
            wire_dtype,
            prefix_len,
            vlm_grid,
        )
        .await
    }

    /// Executes a batched pipeline step with `IGNORE_INDEX` (`-100`) masked targets.
    #[allow(clippy::too_many_arguments)]
    pub async fn step_pipeline_batched_masked(
        &mut self,
        session_id: &str,
        step: u64,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        commit_update: bool,
        freeze_weights: bool,
        wire_dtype: TensorWireDtype,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        self.step_pipeline_batched_masked_with_vlm(
            session_id,
            step,
            batch_size,
            seq_len,
            hidden_dim,
            activations,
            masked_target_tokens,
            commit_update,
            freeze_weights,
            wire_dtype,
            0,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn step_pipeline_batched_masked_with_vlm(
        &mut self,
        session_id: &str,
        step: u64,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        commit_update: bool,
        freeze_weights: bool,
        wire_dtype: TensorWireDtype,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(f32, Vec<f32>, usize, usize), DistributedError> {
        let activations_bin =
            encode_wire_tensor(&activations, wire_dtype).map_err(DistributedError::NonFinite)?;
        let sent_wire_bytes = activations_bin.len();
        let micro_batch_id = self.next_micro_batch_id();
        let resp = self
            .send_step_pipeline_with_retry(PipelineStepRequest {
                session_id: session_id.to_string(),
                step,
                seq_len: seq_len as u32,
                hidden_dim: hidden_dim as u32,
                activations: Vec::new(),
                activations_bf16: Vec::new(),
                activations_bin,
                wire_dtype: wire_dtype as i32,
                target_tokens: Vec::new(),
                masked_target_tokens,
                freeze_weights,
                commit_update,
                batch_size: batch_size.max(1) as u32,
                prefix_len: prefix_len as u32,
                vlm_grid: vlm_grid.unwrap_or(0) as u32,
                micro_batch_id,
            })
            .await?;
        let (grad_activations, recv_wire_bytes) = decode_wire_tensor_response(
            &resp.grad_activations_bin,
            resp.wire_dtype,
            &resp.grad_activations_bf16,
            &resp.grad_activations,
            "boundary gradients",
        )?;
        Ok((
            resp.loss,
            grad_activations,
            sent_wire_bytes,
            recv_wire_bytes,
        ))
    }

    /// Computes one row-sharded GEMM partial on the worker. The coordinator
    /// supplies the contiguous weight rows owned by this worker; the returned
    /// partial is summed with other shards locally or by a future all-reduce.
    pub async fn tensor_parallel_matmul(
        &mut self,
        session_id: &str,
        step: u64,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
        input: Vec<f32>,
        weight_shard: Vec<f32>,
    ) -> Result<Vec<f32>, DistributedError> {
        let input_bin = pack_f32_le_bytes(&input);
        let weight_shard_bin = pack_f32_le_bytes(&weight_shard);
        let req = self.authorized_request(TensorParallelMatmulRequest {
            session_id: session_id.to_string(),
            step,
            m: m as u32,
            k: k as u32,
            n: n as u32,
            row_start: row_start as u32,
            row_end: row_end as u32,
            input: Vec::new(),
            weight_shard: Vec::new(),
            input_bin,
            weight_shard_bin,
            wire_dtype: TensorWireDtype::TensorWireF32Le as i32,
        })?;
        let response = self.client.tensor_parallel_matmul(req).await?.into_inner();
        let (partial_output, _) = decode_wire_tensor_response(
            &response.partial_output_bin,
            response.wire_dtype,
            &[],
            &response.partial_output,
            "tensor-parallel partial output",
        )?;
        Ok(partial_output)
    }

    /// Executes a two-party row-sharded GEMM with one shard on this
    /// coordinator and one shard on the connected worker, then performs the
    /// all-reduce sum locally.  The weight matrix remains in coordinator
    /// memory only long enough to extract the worker's contiguous shard; the
    /// worker receives no unrelated rows.
    pub async fn tensor_parallel_matmul_with_worker_shard(
        &mut self,
        session_id: &str,
        step: u64,
        input: &[f32],
        weight: &[f32],
        m: usize,
        k: usize,
        n: usize,
        shard_fractions: &[f64],
        worker_shard_index: usize,
    ) -> Result<Vec<f32>, DistributedError> {
        if m == 0 || k == 0 || n == 0 {
            return Err(DistributedError::Worker(
                "tensor-parallel dimensions must be positive".into(),
            ));
        }
        let mk = m
            .checked_mul(k)
            .ok_or_else(|| DistributedError::Worker("tensor-parallel M*K overflow".into()))?;
        let kn = k
            .checked_mul(n)
            .ok_or_else(|| DistributedError::Worker("tensor-parallel K*N overflow".into()))?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| DistributedError::Worker("tensor-parallel M*N overflow".into()))?;
        if input.len() != mk || weight.len() != kn {
            return Err(DistributedError::Worker(
                "tensor-parallel input or weight length does not match dimensions".into(),
            ));
        }
        let ranges = crate::compute::shard_ranges(k, shard_fractions)
            .map_err(|error| DistributedError::Worker(error.to_string()))?;
        let (worker_start, worker_end) = *ranges.get(worker_shard_index).ok_or_else(|| {
            DistributedError::Worker("worker shard index is outside the planned ranges".into())
        })?;
        if worker_start >= worker_end {
            return Err(DistributedError::Worker(
                "worker shard range is empty for the requested matrix width".into(),
            ));
        }
        let mut output = vec![0.0f32; mn];
        for (index, &(start, end)) in ranges.iter().enumerate() {
            if index == worker_shard_index {
                continue;
            }
            for row in 0..m {
                for col in 0..n {
                    let mut partial = 0.0f32;
                    for inner in start..end {
                        partial += input[row * k + inner] * weight[inner * n + col];
                    }
                    output[row * n + col] += partial;
                }
            }
        }
        let worker_weight = weight
            .get(worker_start * n..worker_end * n)
            .ok_or_else(|| DistributedError::Worker("worker shard weight range is invalid".into()))?
            .to_vec();
        let worker_partial = self
            .tensor_parallel_matmul(
                session_id,
                step,
                m,
                k,
                n,
                worker_start,
                worker_end,
                input.to_vec(),
                worker_weight,
            )
            .await?;
        if worker_partial.len() != output.len() {
            return Err(DistributedError::Worker(
                "worker tensor-parallel partial has an unexpected size".into(),
            ));
        }
        for (sum, value) in output.iter_mut().zip(worker_partial) {
            *sum += value;
        }
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
    ) -> Result<f32, DistributedError> {
        self.evaluate_pipeline_with_dtype(
            session_id,
            step,
            seq_len,
            hidden_dim,
            activations,
            target_tokens,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline_with_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        use_bf16: bool,
    ) -> Result<f32, DistributedError> {
        let wire_dtype = if use_bf16 {
            TensorWireDtype::TensorWireBf16Le
        } else {
            TensorWireDtype::TensorWireF32Le
        };
        self.evaluate_pipeline_with_wire_dtype(
            session_id,
            step,
            seq_len,
            hidden_dim,
            activations,
            target_tokens,
            wire_dtype,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline_with_wire_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        wire_dtype: TensorWireDtype,
    ) -> Result<f32, DistributedError> {
        self.evaluate_pipeline_batched_with_wire_dtype(
            session_id,
            step,
            1,
            seq_len,
            hidden_dim,
            activations,
            target_tokens,
            wire_dtype,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline_batched_with_wire_dtype(
        &mut self,
        session_id: &str,
        step: u64,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
        wire_dtype: TensorWireDtype,
    ) -> Result<f32, DistributedError> {
        let activations_bin =
            encode_wire_tensor(&activations, wire_dtype).map_err(DistributedError::NonFinite)?;
        let req = self.authorized_request(EvaluatePipelineRequest {
            session_id: session_id.to_string(),
            step,
            seq_len: seq_len as u32,
            hidden_dim: hidden_dim as u32,
            activations: Vec::new(),
            target_tokens,
            masked_target_tokens: Vec::new(),
            activations_bf16: Vec::new(),
            activations_bin,
            wire_dtype: wire_dtype as i32,
            batch_size: batch_size.max(1) as u32,
            prefix_len: 0,
            vlm_grid: 0,
        })?;
        let response = self.client.evaluate_pipeline(req).await?.into_inner();
        Ok(response.loss)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline_masked(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        wire_dtype: TensorWireDtype,
    ) -> Result<f32, DistributedError> {
        self.evaluate_pipeline_vlm_masked(
            session_id,
            step,
            seq_len,
            hidden_dim,
            activations,
            masked_target_tokens,
            wire_dtype,
            0,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_pipeline_vlm_masked(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        masked_target_tokens: Vec<i64>,
        wire_dtype: TensorWireDtype,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, DistributedError> {
        let activations_bin =
            encode_wire_tensor(&activations, wire_dtype).map_err(DistributedError::NonFinite)?;
        let req = self.authorized_request(EvaluatePipelineRequest {
            session_id: session_id.to_string(),
            step,
            seq_len: seq_len as u32,
            hidden_dim: hidden_dim as u32,
            activations: Vec::new(),
            target_tokens: Vec::new(),
            masked_target_tokens,
            activations_bf16: Vec::new(),
            activations_bin,
            wire_dtype: wire_dtype as i32,
            batch_size: 1,
            prefix_len: prefix_len as u32,
            vlm_grid: vlm_grid.unwrap_or(0) as u32,
        })?;
        let response = self.client.evaluate_pipeline(req).await?.into_inner();
        Ok(response.loss)
    }

    pub async fn prepare_pipeline_commit(
        &mut self,
        session_id: &str,
        step: u64,
    ) -> Result<PreparePipelineCommitResponse, DistributedError> {
        let req = self.authorized_request(PreparePipelineCommitRequest {
            session_id: session_id.to_string(),
            step,
        })?;
        Ok(self.client.prepare_pipeline_commit(req).await?.into_inner())
    }

    pub async fn discard_pipeline_gradients(
        &mut self,
        session_id: &str,
        step: u64,
    ) -> Result<DiscardPipelineGradientsResponse, DistributedError> {
        let req = self.authorized_request(DiscardPipelineGradientsRequest {
            session_id: session_id.to_string(),
            step,
        })?;
        Ok(self
            .client
            .discard_pipeline_gradients(req)
            .await?
            .into_inner())
    }

    pub async fn commit_pipeline_gradients(
        &mut self,
        session_id: &str,
        step: u64,
    ) -> Result<CommitPipelineGradientsResponse, DistributedError> {
        self.commit_pipeline_gradients_with_lr(session_id, step, 0.0)
            .await
    }

    pub async fn commit_pipeline_gradients_with_lr(
        &mut self,
        session_id: &str,
        step: u64,
        learning_rate: f64,
    ) -> Result<CommitPipelineGradientsResponse, DistributedError> {
        let req = self.authorized_request(CommitPipelineGradientsRequest {
            session_id: session_id.to_string(),
            step,
            learning_rate,
            grad_scale: 1.0,
            use_external_grad_scale: false,
        })?;
        Ok(self
            .client
            .commit_pipeline_gradients(req)
            .await?
            .into_inner())
    }

    pub async fn commit_pipeline_gradients_with_scale(
        &mut self,
        session_id: &str,
        step: u64,
        learning_rate: f64,
        grad_scale: f32,
    ) -> Result<CommitPipelineGradientsResponse, DistributedError> {
        let req = self.authorized_request(CommitPipelineGradientsRequest {
            session_id: session_id.to_string(),
            step,
            learning_rate,
            grad_scale,
            use_external_grad_scale: true,
        })?;
        Ok(self
            .client
            .commit_pipeline_gradients(req)
            .await?
            .into_inner())
    }

    pub async fn save_checkpoint(
        &mut self,
        session_id: &str,
        step: u64,
        checkpoint_dir: &str,
    ) -> Result<WorkerSaveCheckpointResponse, DistributedError> {
        self.save_checkpoint_with_retention(session_id, step, checkpoint_dir, 3)
            .await
    }

    pub async fn save_checkpoint_with_retention(
        &mut self,
        session_id: &str,
        step: u64,
        checkpoint_dir: &str,
        keep_checkpoints: usize,
    ) -> Result<WorkerSaveCheckpointResponse, DistributedError> {
        let req = self.authorized_request(WorkerSaveCheckpointRequest {
            session_id: session_id.to_string(),
            step,
            checkpoint_dir: checkpoint_dir.to_string(),
            keep_checkpoints: keep_checkpoints.min(u32::MAX as usize) as u32,
        })?;
        let resp = self.client.save_checkpoint(req).await?.into_inner();
        Ok(resp)
    }

    /// Streams the worker's compact snapshot without requiring the worker and
    /// coordinator to share a checkpoint directory.
    pub async fn stream_checkpoint_snapshot(
        &mut self,
        session_id: &str,
        step: u64,
    ) -> Result<Vec<u8>, DistributedError> {
        let request = self.authorized_request(StreamCheckpointRequest {
            session_id: session_id.to_string(),
            step,
        })?;
        let mut stream = self
            .client
            .stream_checkpoint_chunk(request)
            .await?
            .into_inner();
        let mut snapshot = Vec::new();
        let mut expected_offset = 0_u64;
        let mut total_size = None;
        let mut saw_eof = false;
        while let Some(chunk) = stream.message().await? {
            if saw_eof {
                return Err(DistributedError::Session(
                    "checkpoint stream emitted trailing chunk after EOF".into(),
                ));
            }
            if chunk.total_size > MAX_CHECKPOINT_STREAM_BYTES {
                return Err(DistributedError::Session(format!(
                    "checkpoint stream size {} exceeds limit {}",
                    chunk.total_size, MAX_CHECKPOINT_STREAM_BYTES
                )));
            }
            if chunk.offset != expected_offset {
                return Err(DistributedError::Session(format!(
                    "checkpoint stream offset mismatch: expected {}, got {}",
                    expected_offset, chunk.offset
                )));
            }
            if let Some(total) = total_size {
                if total != chunk.total_size {
                    return Err(DistributedError::Session(
                        "checkpoint stream total-size mismatch".into(),
                    ));
                }
            } else {
                total_size = Some(chunk.total_size);
                snapshot.reserve(chunk.total_size.min(256 * 1024 * 1024) as usize);
            }
            let declared_total = total_size.unwrap_or(chunk.total_size);
            expected_offset = expected_offset
                .checked_add(chunk.data.len() as u64)
                .filter(|&off| off <= declared_total && off <= MAX_CHECKPOINT_STREAM_BYTES)
                .ok_or_else(|| {
                    DistributedError::Session("checkpoint stream exceeded declared size limit".into())
                })?;
            snapshot.extend_from_slice(&chunk.data);
            if chunk.eof {
                if expected_offset != declared_total {
                    return Err(DistributedError::Session(
                        "truncated checkpoint stream".into(),
                    ));
                }
                saw_eof = true;
            }
        }
        if !saw_eof || total_size != Some(snapshot.len() as u64) {
            return Err(DistributedError::Session(
                "checkpoint stream ended before EOF".into(),
            ));
        }
        Ok(snapshot)
    }

    /// Streams the worker's compact snapshot directly to `dest_path` while hashing it on the fly,
    /// keeping coordinator memory usage bounded regardless of snapshot size and avoiding blocking
    /// Tokio executor threads on multi-GB disk writes.
    pub async fn stream_checkpoint_snapshot_to_file(
        &mut self,
        session_id: &str,
        step: u64,
        dest_path: &Path,
    ) -> Result<(u64, String), DistributedError> {
        let request = self.authorized_request(StreamCheckpointRequest {
            session_id: session_id.to_string(),
            step,
        })?;
        let mut stream = self
            .client
            .stream_checkpoint_chunk(request)
            .await?
            .into_inner();
        let file = tokio::fs::File::create(dest_path).await.map_err(|e| {
            DistributedError::Session(format!("failed creating snapshot temp file: {e}"))
        })?;
        let mut writer = tokio::io::BufWriter::with_capacity(CHECKPOINT_STREAM_IO_BUF_BYTES, file);
        let mut hasher = Sha256::new();
        let mut expected_offset = 0_u64;
        let mut total_size = None;
        let mut saw_eof = false;

        let stream_result: Result<u64, DistributedError> = async {
            while let Some(chunk) = stream.message().await? {
                if saw_eof {
                    return Err(DistributedError::Session(
                        "checkpoint stream emitted trailing chunk after EOF".into(),
                    ));
                }
                if chunk.total_size > MAX_CHECKPOINT_STREAM_BYTES {
                    return Err(DistributedError::Session(format!(
                        "checkpoint stream size {} exceeds limit {}",
                        chunk.total_size, MAX_CHECKPOINT_STREAM_BYTES
                    )));
                }
                if chunk.offset != expected_offset {
                    return Err(DistributedError::Session(format!(
                        "checkpoint stream offset mismatch: expected {}, got {}",
                        expected_offset, chunk.offset
                    )));
                }
                if let Some(total) = total_size {
                    if total != chunk.total_size {
                        return Err(DistributedError::Session(
                            "checkpoint stream total-size mismatch".into(),
                        ));
                    }
                } else {
                    total_size = Some(chunk.total_size);
                }
                let declared_total = total_size.unwrap_or(chunk.total_size);
                expected_offset = expected_offset
                    .checked_add(chunk.data.len() as u64)
                    .filter(|&off| off <= declared_total && off <= MAX_CHECKPOINT_STREAM_BYTES)
                    .ok_or_else(|| {
                        DistributedError::Session(
                            "checkpoint stream exceeded declared size limit".into(),
                        )
                    })?;
                hasher.update(&chunk.data);
                writer.write_all(&chunk.data).await.map_err(|e| {
                    DistributedError::Session(format!("failed writing snapshot chunk: {e}"))
                })?;
                if chunk.eof {
                    if expected_offset != declared_total {
                        return Err(DistributedError::Session(
                            "truncated checkpoint stream".into(),
                        ));
                    }
                    saw_eof = true;
                }
            }
            if !saw_eof || total_size != Some(expected_offset) {
                return Err(DistributedError::Session(
                    "checkpoint stream ended before EOF".into(),
                ));
            }
            writer.flush().await.map_err(|e| {
                DistributedError::Session(format!("failed flushing snapshot temp file: {e}"))
            })?;
            Ok(expected_offset)
        }
        .await;

        drop(writer);
        match stream_result {
            Ok(bytes_written) => Ok((bytes_written, format!("sha256:{:x}", hasher.finalize()))),
            Err(err) => {
                let _ = tokio::fs::remove_file(dest_path).await;
                Err(err)
            }
        }
    }

    pub async fn terminate_session(&mut self, session_id: &str) -> Result<bool, DistributedError> {
        let req = self.authorized_request(TerminateSessionRequest {
            session_id: session_id.to_string(),
        })?;
        let resp = self.client.terminate_session(req).await?.into_inner();
        Ok(resp.success)
    }

    pub async fn init_diffusion_worker(
        &mut self,
        session_id: &str,
        model_path: &str,
        lora_path: &str,
        lora_scale: f32,
        neg_emb_f32: Vec<u8>,
    ) -> Result<InitDiffusionWorkerResponse, DistributedError> {
        self.init_diffusion_worker_with_conditioning(
            session_id,
            model_path,
            lora_path,
            lora_scale,
            neg_emb_f32,
            77,
            768,
            Vec::new(),
            Vec::new(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn init_diffusion_worker_with_conditioning(
        &mut self,
        session_id: &str,
        model_path: &str,
        lora_path: &str,
        lora_scale: f32,
        neg_emb_f32: Vec<u8>,
        neg_emb_seq_len: u32,
        neg_emb_dim: u32,
        neg_pooled_emb_f32: Vec<u8>,
        time_ids_f32: Vec<u8>,
    ) -> Result<InitDiffusionWorkerResponse, DistributedError> {
        let req = self.authorized_request(InitDiffusionWorkerRequest {
            session_id: session_id.to_string(),
            model_path: model_path.to_string(),
            lora_path: lora_path.to_string(),
            lora_scale,
            neg_emb_f32,
            neg_emb_seq_len,
            neg_emb_dim,
            neg_pooled_emb_f32,
            time_ids_f32,
        })?;
        let resp = self.client.init_diffusion_worker(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn step_diffusion_unet(
        &mut self,
        session_id: &str,
        timestep: f64,
        batch: u32,
        channels: u32,
        height: u32,
        width: u32,
        latent_f32: Vec<u8>,
    ) -> Result<StepDiffusionUnetResponse, DistributedError> {
        let req = self.authorized_request(StepDiffusionUnetRequest {
            session_id: session_id.to_string(),
            timestep,
            batch,
            channels,
            height,
            width,
            latent_f32,
            num_frames: 0,
        })?;
        let resp = self.client.step_diffusion_unet(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn terminate_diffusion_worker(
        &mut self,
        session_id: &str,
    ) -> Result<bool, DistributedError> {
        let req = self.authorized_request(TerminateDiffusionWorkerRequest {
            session_id: session_id.to_string(),
        })?;
        let resp = self
            .client
            .terminate_diffusion_worker(req)
            .await?
            .into_inner();
        Ok(resp.ok)
    }

    pub async fn decode_diffusion_vae(
        &mut self,
        model_path: &str,
        latent_height: u32,
        latent_width: u32,
        latent_f32: Vec<u8>,
    ) -> Result<DecodeDiffusionVaeResponse, DistributedError> {
        let req = self.authorized_request(DecodeDiffusionVaeRequest {
            model_path: model_path.to_string(),
            latent_height,
            latent_width,
            latent_f32,
        })?;
        let resp = self.client.decode_diffusion_vae(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn generate_ltx_video(
        &mut self,
        request: GenerateLtxVideoRequest,
    ) -> Result<tonic::Streaming<GenerateLtxVideoEvent>, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.generate_ltx_video(req).await?.into_inner())
    }

    pub async fn cancel_ltx_video(
        &mut self,
        job_id: &str,
    ) -> Result<CancelLtxVideoResponse, DistributedError> {
        let req = self.authorized_request(CancelLtxVideoRequest {
            job_id: job_id.to_string(),
        })?;
        Ok(self.client.cancel_ltx_video(req).await?.into_inner())
    }

    pub async fn generate_dit_image(
        &mut self,
        request: GenerateDitImageRequest,
    ) -> Result<tonic::Streaming<GenerateDitImageEvent>, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.generate_dit_image(req).await?.into_inner())
    }

    pub async fn cancel_dit_image(
        &mut self,
        job_id: &str,
    ) -> Result<CancelDitImageResponse, DistributedError> {
        let req = self.authorized_request(CancelDitImageRequest {
            job_id: job_id.to_string(),
        })?;
        Ok(self.client.cancel_dit_image(req).await?.into_inner())
    }

    pub async fn generate_motion_video(
        &mut self,
        request: GenerateMotionVideoRequest,
    ) -> Result<tonic::Streaming<GenerateMotionVideoEvent>, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.generate_motion_video(req).await?.into_inner())
    }

    pub async fn cancel_motion_video(
        &mut self,
        job_id: &str,
    ) -> Result<CancelMotionVideoResponse, DistributedError> {
        let req = self.authorized_request(CancelMotionVideoRequest {
            job_id: job_id.to_string(),
        })?;
        Ok(self.client.cancel_motion_video(req).await?.into_inner())
    }

    pub async fn generate_text(
        &mut self,
        payload: GenerateTextRequest,
    ) -> Result<GenerateTextResponse, DistributedError> {
        let req = self.authorized_request(payload)?;
        let resp = self.client.generate_text(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn generate_text_stream(
        &mut self,
        payload: GenerateTextRequest,
    ) -> Result<tonic::Streaming<GenerateTextEvent>, DistributedError> {
        let req = self.authorized_request(payload)?;
        let stream = self.client.generate_text_stream(req).await?.into_inner();
        Ok(stream)
    }

    pub async fn tokenize_batch(
        &mut self,
        payload: TokenizeBatchRequest,
    ) -> Result<TokenizeBatchResponse, DistributedError> {
        let req = self.authorized_request(payload)?;
        let resp = self.client.tokenize_batch(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn synthesize_speech(
        &mut self,
        payload: SynthesizeSpeechRequest,
    ) -> Result<SynthesizeSpeechResponse, DistributedError> {
        let req = self.authorized_request(payload)?;
        let resp = self.client.synthesize_speech(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn transcribe_audio(
        &mut self,
        payload: TranscribeAudioRequest,
    ) -> Result<TranscribeAudioResponse, DistributedError> {
        let req = self.authorized_request(payload)?;
        let resp = self.client.transcribe_audio(req).await?.into_inner();
        Ok(resp)
    }

    pub async fn train_image_lora(
        &mut self,
        request: TrainImageLoraRequest,
    ) -> Result<tonic::Streaming<TrainImageLoraEvent>, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.train_image_lora(req).await?.into_inner())
    }

    pub async fn cancel_image_lora(
        &mut self,
        job_id: &str,
    ) -> Result<CancelImageLoraResponse, DistributedError> {
        let req = self.authorized_request(CancelImageLoraRequest {
            job_id: job_id.to_string(),
        })?;
        Ok(self.client.cancel_image_lora(req).await?.into_inner())
    }

    pub async fn train_video_lora(
        &mut self,
        request: TrainVideoLoraRequest,
    ) -> Result<tonic::Streaming<TrainVideoLoraEvent>, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.train_video_lora(req).await?.into_inner())
    }

    pub async fn cancel_video_lora(
        &mut self,
        job_id: &str,
    ) -> Result<CancelVideoLoraResponse, DistributedError> {
        let req = self.authorized_request(CancelVideoLoraRequest {
            job_id: job_id.to_string(),
        })?;
        Ok(self.client.cancel_video_lora(req).await?.into_inner())
    }

    pub async fn init_scratch_dit(
        &mut self,
        request: crate::zgeneration::InitScratchDitRequest,
    ) -> Result<crate::zgeneration::InitScratchDitResponse, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self.client.init_scratch_dit(req).await?.into_inner())
    }

    pub async fn step_scratch_dit_pipeline(
        &mut self,
        request: crate::zgeneration::ScratchDitPipelineStepRequest,
    ) -> Result<crate::zgeneration::ScratchDitPipelineStepResponse, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self
            .client
            .step_scratch_dit_pipeline(req)
            .await?
            .into_inner())
    }

    pub async fn step_scratch_dit_data_parallel(
        &mut self,
        request: crate::zgeneration::ScratchDitDataParallelStepRequest,
    ) -> Result<crate::zgeneration::ScratchDitDataParallelStepResponse, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self
            .client
            .step_scratch_dit_data_parallel(req)
            .await?
            .into_inner())
    }

    pub async fn export_scratch_dit_weights(
        &mut self,
        request: crate::zgeneration::ExportScratchDitWeightsRequest,
    ) -> Result<crate::zgeneration::ExportScratchDitWeightsResponse, DistributedError> {
        let req = self.authorized_request(request)?;
        Ok(self
            .client
            .export_scratch_dit_weights(req)
            .await?
            .into_inner())
    }
}

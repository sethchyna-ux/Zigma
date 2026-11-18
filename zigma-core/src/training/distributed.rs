use crate::training::model::{ParamMatrix, RmsNorm, TransformerBlock, TransformerConfig};
use crate::zgeneration::distributed_training_service_client::DistributedTrainingServiceClient;
use crate::zgeneration::distributed_training_service_server::DistributedTrainingService;
pub use crate::zgeneration::distributed_training_service_server::DistributedTrainingServiceServer;
use crate::zgeneration::{
    CheckpointChunk, CommitPipelineGradientsRequest, CommitPipelineGradientsResponse,
    EvaluatePipelineRequest, EvaluatePipelineResponse, InitDiffusionWorkerRequest,
    InitDiffusionWorkerResponse, InitSessionRequest, InitSessionResponse, PipelineStepRequest,
    PipelineStepResponse, ProbeWorkerRequest, ProbeWorkerResponse, StepDiffusionUnetRequest,
    StepDiffusionUnetResponse, StreamCheckpointRequest, TensorParallelMatmulRequest,
    TensorParallelMatmulResponse, TerminateDiffusionWorkerRequest,
    TerminateDiffusionWorkerResponse, TerminateSessionRequest, TerminateSessionResponse,
    WorkerSaveCheckpointRequest, WorkerSaveCheckpointResponse,
};
use futures::Stream;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Response, Status};

/// Errors encountered in heterogeneous distributed cluster orchestration.
#[derive(Debug, Error)]
pub enum DistributedError {
    #[error("gRPC transport error: {0}")]
    Transport(#[from] tonic::transport::Error),

    #[error("gRPC status error: {0}")]
    Status(#[from] Status),

    #[error("JSON serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Session protocol error: {0}")]
    Session(String),

    #[error("Worker compute error: {0}")]
    Worker(String),
}

/// Recognized hardware compute backend acceleration types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBackendKind {
    /// Apple Silicon Metal via Burn-WGPU / Metal Shading Language
    AppleSiliconMetal,
    /// Planning-only CUDA target classification; actual execution reports its selected backend.
    NvidiaCudaPtx,
    /// Portable Vulkan SPIR-V compute pipeline
    VulkanSpirv,
    /// Host CPU fallback with AVX-512 / NEON vectorization
    CpuVectorized,
}

/// Node hardware profile describing device compute and memory resources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHardwareProfile {
    pub node_id: String,
    pub hostname: String,
    pub os: String,
    pub backend: ComputeBackendKind,
    pub vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub estimated_tflops: f32,
}

impl NodeHardwareProfile {
    /// Standard profile for an Apple Silicon Mac workstation.
    pub fn mac_apple_silicon(node_id: impl Into<String>, unified_ram_gib: u64) -> Self {
        Self {
            node_id: node_id.into(),
            hostname: "mac-studio.local".into(),
            os: "macOS".into(),
            backend: ComputeBackendKind::AppleSiliconMetal,
            vram_bytes: unified_ram_gib * 1024 * 1024 * 1024,
            host_ram_bytes: unified_ram_gib * 1024 * 1024 * 1024,
            estimated_tflops: 16.0,
        }
    }

    /// Standard profile for an Arch Linux NVIDIA machine.
    pub fn arch_linux_nvidia(node_id: impl Into<String>, vram_gib: u64) -> Self {
        Self {
            node_id: node_id.into(),
            hostname: "arch-rig.internal".into(),
            os: "Arch Linux".into(),
            backend: ComputeBackendKind::NvidiaCudaPtx,
            vram_bytes: vram_gib * 1024 * 1024 * 1024,
            host_ram_bytes: 64 * 1024 * 1024 * 1024,
            estimated_tflops: 35.0,
        }
    }
}

/// Operational role assigned to a node in the distributed training cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingNodeRole {
    /// Coordinator: Manages DataLoader, Tokenizer, Checkpoints, and Stage 1 Transformer layers
    MacCoordinator {
        stage_layers: std::ops::Range<usize>,
    },
    /// Compute Worker: Manages Stage 2 Transformer layers, LM Head, and Cross-Entropy Loss
    ArchComputeWorker {
        stage_layers: std::ops::Range<usize>,
    },
}

/// Specification for heterogeneous distributed training across Mac and Arch Linux.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedTrainingSpec {
    pub coordinator: NodeHardwareProfile,
    pub worker: NodeHardwareProfile,
    pub total_layers: usize,
    pub stage_split_layer: usize,
    pub grpc_transport_addr: String,
}

impl DistributedTrainingSpec {
    /// Formulates an optimal heterogeneous pipeline split based on FLOPS and memory ratios.
    pub fn new_mac_and_arch_nvidia(
        mac_node: NodeHardwareProfile,
        arch_node: NodeHardwareProfile,
        total_layers: usize,
        grpc_addr: impl Into<String>,
    ) -> Self {
        // Distribute layers proportionally based on estimated TFLOPS
        let total_flops = mac_node.estimated_tflops + arch_node.estimated_tflops;
        let mac_fraction = mac_node.estimated_tflops / total_flops;
        let split_layer = ((total_layers as f32) * mac_fraction).round().max(1.0) as usize;

        Self {
            coordinator: mac_node,
            worker: arch_node,
            total_layers,
            stage_split_layer: split_layer,
            grpc_transport_addr: grpc_addr.into(),
        }
    }

    /// Returns the pipeline stages allocated to the Mac coordinator.
    pub fn mac_role(&self) -> TrainingNodeRole {
        TrainingNodeRole::MacCoordinator {
            stage_layers: 0..self.stage_split_layer,
        }
    }

    /// Returns the pipeline stages allocated to the Arch Linux worker.
    pub fn arch_role(&self) -> TrainingNodeRole {
        TrainingNodeRole::ArchComputeWorker {
            stage_layers: self.stage_split_layer..self.total_layers,
        }
    }
}

/// Pipeline stage worker executing forward activation passes, loss calculation,
/// backprop gradients, and AdamW weight updates on worker compute nodes.
pub struct DistributedStageWorker {
    pub session_id: String,
    pub config: TransformerConfig,
    pub stage_start_layer: usize,
    pub stage_end_layer: usize,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: ParamMatrix,
    pub optimizer_m: HashMap<String, Vec<f32>>,
    pub optimizer_v: HashMap<String, Vec<f32>>,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub step: usize,
    pub optimizer_config: super::trainer::TrainerConfig,
    pub training_backend: String,
    pub gpu: Option<Arc<crate::compute::WgpuEngine>>,
    pub pending_gradients: HashMap<String, Vec<f32>>,
    pub pending_loss: f32,
    pub pending_steps: usize,
}

impl DistributedStageWorker {
    pub fn new(
        session_id: impl Into<String>,
        config: TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
    ) -> Self {
        let num_stage_layers = stage_end_layer.saturating_sub(stage_start_layer);
        let mut layers = Vec::with_capacity(num_stage_layers);
        for _ in 0..num_stage_layers {
            layers.push(TransformerBlock::new(&config));
        }

        let final_norm = RmsNorm::new(config.d_model, config.rms_norm_eps);
        let embed_scale = (2.0 / (config.d_model as f32)).sqrt();
        let lm_head = ParamMatrix::new(config.d_model, config.vocab_size, embed_scale);

        Self {
            session_id: session_id.into(),
            config,
            stage_start_layer,
            stage_end_layer,
            layers,
            final_norm,
            lm_head,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            learning_rate,
            weight_decay,
            step: 0,
            optimizer_config: super::trainer::TrainerConfig {
                learning_rate,
                weight_decay,
                ..Default::default()
            },
            training_backend: "cpu".into(),
            gpu: None,
            pending_gradients: HashMap::new(),
            pending_loss: 0.0,
            pending_steps: 0,
        }
    }

    /// Exports worker's stage layer weights and final parameters as a flat map.
    pub fn export_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut map = HashMap::new();
        map.insert(
            "final_norm.gamma".into(),
            self.final_norm.gamma.data.clone(),
        );
        map.insert("lm_head".into(), self.lm_head.data.clone());

        for (idx, layer) in self.layers.iter().enumerate() {
            let global_layer = self.stage_start_layer + idx;
            map.insert(
                format!("layer_{global_layer}.norm1.gamma"),
                layer.norm1.gamma.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.attn.w_q"),
                layer.attn.w_q.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.attn.w_k"),
                layer.attn.w_k.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.attn.w_v"),
                layer.attn.w_v.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.attn.w_out"),
                layer.attn.w_out.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.norm2.gamma"),
                layer.norm2.gamma.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.mlp.w_gate"),
                layer.mlp.w_gate.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.mlp.w_up"),
                layer.mlp.w_up.data.clone(),
            );
            map.insert(
                format!("layer_{global_layer}.mlp.w_down"),
                layer.mlp.w_down.data.clone(),
            );
        }

        map
    }

    /// Loads worker's stage layer weights and final parameters from a flat map.
    pub fn load_weights(&mut self, map: &HashMap<String, Vec<f32>>) {
        if let Some(w) = map.get("final_norm.gamma") {
            self.final_norm.gamma.data.copy_from_slice(w);
        }
        if let Some(w) = map.get("lm_head") {
            self.lm_head.data.copy_from_slice(w);
        }

        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let global_layer = self.stage_start_layer + idx;
            if let Some(w) = map.get(&format!("layer_{global_layer}.norm1.gamma")) {
                layer.norm1.gamma.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_q")) {
                layer.attn.w_q.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_k")) {
                layer.attn.w_k.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_v")) {
                layer.attn.w_v.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_out")) {
                layer.attn.w_out.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.norm2.gamma")) {
                layer.norm2.gamma.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_gate")) {
                layer.mlp.w_gate.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_up")) {
                layer.mlp.w_up.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_down")) {
                layer.mlp.w_down.data.copy_from_slice(w);
            }
        }
    }

    pub async fn step_async(
        &mut self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        self.step_async_with_commit(activations, target_tokens, seq_len, true)
            .await
    }

    pub async fn step_async_with_commit(
        &mut self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        commit_update: bool,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        if seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != seq_len * self.config.d_model
            || target_tokens.len() != seq_len
            || target_tokens
                .iter()
                .any(|&t| t as usize >= self.config.vocab_size)
            || activations.iter().any(|x| !x.is_finite())
        {
            return Err(DistributedError::Worker("invalid training batch".into()));
        }
        let base_device = if self.training_backend == "wgpu" {
            burn::tensor::Device::wgpu(Default::default())
        } else {
            burn::tensor::Device::flex()
        };

        let (loss_value, grad_activations, gradients) = {
            let graph = crate::training::autodiff::DifferentiableModel::new(
                &self.config,
                &self.export_weights(),
                base_device.clone(),
            )
            .map_err(DistributedError::Worker)?;

            let input = graph
                .tensor(activations, seq_len, self.config.d_model)
                .require_grad();
            let hidden = graph.layers(input.clone(), self.stage_start_layer, self.stage_end_layer);
            let logits = graph.head(hidden);
            let loss = graph.loss(logits, target_tokens);

            // Detach scalar loss in a tight scope so the cloned handle is dropped
            // before `.backward()` walks and frees the forward activation tape.
            let loss_value = {
                let loss_probe = loss.clone();
                crate::training::autodiff::values(loss_probe)
                    .map_err(DistributedError::Worker)?
                    .first()
                    .copied()
                    .ok_or_else(|| DistributedError::Worker("Missing scalar loss".into()))?
            };

            let mut grads = loss.backward();
            let grad_activations = crate::training::autodiff::values(
                input
                    .grad_remove(&mut grads)
                    .ok_or_else(|| DistributedError::Worker("Missing boundary gradient".into()))?,
            )
            .map_err(DistributedError::Worker)?;
            drop(input);

            let mut gradients = HashMap::with_capacity(graph.params.len());
            for (name, tensor) in &graph.params {
                if let Some(gradient) = tensor.grad_remove(&mut grads) {
                    gradients.insert(
                        name.clone(),
                        crate::training::autodiff::values(gradient)
                            .map_err(DistributedError::Worker)?,
                    );
                }
            }
            drop(grads);
            drop(graph); // Triggers DifferentiableModel::drop -> sync() + memory_cleanup()

            (loss_value, grad_activations, gradients)
        };

        // Explicitly flush both the base Burn device pool and the raw WgpuEngine queue
        let _ = base_device.sync();
        base_device.memory_cleanup();
        if let Some(ref wgpu_engine) = self.gpu {
            wgpu_engine.flush_and_reclaim();
        }

        for (name, gradient) in gradients {
            let entry = self
                .pending_gradients
                .entry(name)
                .or_insert_with(|| vec![0.0; gradient.len()]);
            for (sum, value) in entry.iter_mut().zip(gradient) {
                *sum += value;
            }
        }
        self.pending_loss += loss_value;
        self.pending_steps += 1;
        if commit_update {
            self.commit_pending_gradients()?;
        }
        Ok((loss_value, grad_activations))
    }

    /// Evaluates a boundary activation batch without constructing an autodiff
    /// graph or mutating optimizer state. This is used by distributed held-out
    /// validation between training updates.
    pub fn evaluate_batch(
        &self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
    ) -> Result<f32, DistributedError> {
        if seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != seq_len * self.config.d_model
            || target_tokens.len() != seq_len
            || target_tokens
                .iter()
                .any(|&token| token as usize >= self.config.vocab_size)
            || activations.iter().any(|value| !value.is_finite())
        {
            return Err(DistributedError::Worker("invalid evaluation batch".into()));
        }
        let mut hidden = activations.to_vec();
        for layer in &self.layers {
            hidden = layer.forward(&hidden, seq_len);
        }
        let normalized = self.final_norm.forward(&hidden, seq_len);
        let mut loss = 0.0f32;
        for (row, &target) in target_tokens.iter().enumerate() {
            let row_start = row * self.config.d_model;
            let mut logits = vec![0.0f32; self.config.vocab_size];
            for (vocab, logit) in logits.iter_mut().enumerate() {
                *logit = (0..self.config.d_model)
                    .map(|dim| {
                        normalized[row_start + dim]
                            * self.lm_head.data[dim * self.config.vocab_size + vocab]
                    })
                    .sum();
            }
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let normalizer = logits
                .iter()
                .map(|&logit| (logit - max_logit).exp())
                .sum::<f32>()
                .ln()
                + max_logit;
            loss += normalizer - logits[target as usize];
        }
        Ok(loss / seq_len as f32)
    }

    /// Commits all gradients accumulated by prior micro-batch RPCs as one
    /// optimizer update. Keeping this separate lets the coordinator overlap
    /// stage-1 forward work with worker RPCs safely.
    pub fn commit_pending_gradients(&mut self) -> Result<f32, DistributedError> {
        if self.pending_steps == 0 {
            return Err(DistributedError::Worker(
                "no pending micro-batch gradients to commit".into(),
            ));
        }
        let divisor = self.pending_steps as f32;
        for gradient in self.pending_gradients.values_mut() {
            for value in gradient {
                *value /= divisor;
            }
        }
        let mut weights = self.export_weights();
        crate::training::autodiff::adamw(
            &mut weights,
            &self.pending_gradients,
            &mut self.optimizer_m,
            &mut self.optimizer_v,
            &self.optimizer_config,
            self.step,
        )
        .map_err(DistributedError::Worker)?;
        self.load_weights(&weights);
        self.step += 1;
        let loss = self.pending_loss / divisor;
        self.pending_gradients.clear();
        self.pending_loss = 0.0;
        self.pending_steps = 0;
        Ok(loss)
    }

    pub fn snapshot(&self) -> super::checkpoint::WorkerSnapshot {
        super::checkpoint::WorkerSnapshot {
            version: 2,
            step: self.step,
            start_layer: self.stage_start_layer,
            end_layer: self.stage_end_layer,
            config: self.config.clone(),
            weights: self.export_weights(),
            optimizer_m: self.optimizer_m.clone(),
            optimizer_v: self.optimizer_v.clone(),
            trainer: self.optimizer_config.clone(),
        }
    }

    pub fn step(
        &mut self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        futures::executor::block_on(self.step_async(activations, target_tokens, seq_len))
    }
}

pub enum DiffusionBackend {
    Candle {
        unet: candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModel,
        neg_emb: candle::Tensor,
        device: candle::Device,
        dtype: candle::DType,
    },
    CudaPythonHelper {
        child: std::process::Child,
        stdin: std::process::ChildStdin,
        stdout: std::process::ChildStdout,
    },
}

pub struct DiffusionWorkerSession {
    pub session_id: String,
    pub backend: DiffusionBackend,
    pub device_label: String,
}

impl Drop for DiffusionWorkerSession {
    fn drop(&mut self) {
        if let DiffusionBackend::CudaPythonHelper { child, stdin, .. } = &mut self.backend {
            let _ = write_worker_frame(stdin, b"QUIT");
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn write_worker_frame<W: std::io::Write>(w: &mut W, payload: &[u8]) -> std::io::Result<()> {
    let len = payload.len() as u32;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

fn read_worker_frame<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    r.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header) as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn try_spawn_cuda_unet_helper(
    model_path: &std::path::Path,
    neg_emb_f32: &[u8],
) -> Option<(DiffusionBackend, String)> {
    let script = [
        std::path::PathBuf::from("scripts/cuda_unet_worker.py"),
        std::path::PathBuf::from("/home/chyna/Zigma/scripts/cuda_unet_worker.py"),
    ]
    .into_iter()
    .find(|p| p.is_file())?;

    let python = [
        std::path::PathBuf::from("/home/chyna/anaconda3/envs/pytorch_3.11/bin/python"),
        std::path::PathBuf::from("python3"),
    ]
    .into_iter()
    .find(|p| p.as_os_str() == "python3" || p.is_file())?;

    let mut child = std::process::Command::new(python)
        .arg("-u")
        .arg(script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .ok()?;

    let mut stdin = child.stdin.take()?;
    let mut stdout = child.stdout.take()?;

    if write_worker_frame(&mut stdin, b"INIT").is_err()
        || write_worker_frame(&mut stdin, model_path.to_string_lossy().as_bytes()).is_err()
        || write_worker_frame(&mut stdin, neg_emb_f32).is_err()
    {
        let _ = child.kill();
        return None;
    }

    let reply = read_worker_frame(&mut stdout).ok()?;
    let reply_str = String::from_utf8_lossy(&reply);
    let dev_name = reply_str.strip_prefix("OK:")?;
    if dev_name == "CPU" {
        let _ = write_worker_frame(&mut stdin, b"QUIT");
        let _ = child.kill();
        return None;
    }

    Some((
        DiffusionBackend::CudaPythonHelper {
            child,
            stdin,
            stdout,
        },
        format!("{dev_name} (CUDA FP16)"),
    ))
}

/// Tonic gRPC service for distributed training compute workers.
#[derive(Clone)]
pub struct DistributedTrainingWorkerService {
    pub node_id: String,
    pub worker: Arc<tokio::sync::Mutex<Option<DistributedStageWorker>>>,
    pub gpu: Option<Arc<crate::compute::WgpuEngine>>,
    pub diffusion_worker: Arc<tokio::sync::Mutex<Option<DiffusionWorkerSession>>>,
}

impl DistributedTrainingWorkerService {
    pub fn new(node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            worker: Arc::new(tokio::sync::Mutex::new(None)),
            gpu: None,
            diffusion_worker: Arc::new(tokio::sync::Mutex::new(None)),
        }
    }

    pub fn with_gpu(mut self, gpu: Option<Arc<crate::compute::WgpuEngine>>) -> Self {
        self.gpu = gpu;
        self
    }
}

/// Packs a dictionary of named tensor arrays into a compact, zero-overhead binary buffer.
/// Layout: [num_tensors: u32] { [name_len: u16][name_bytes][num_floats: u32][floats: 4 * num_floats] }
pub fn pack_weights_bin(map: &HashMap<String, Vec<f32>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(map.len() as u32).to_le_bytes());
    // Stable key ordering makes ZGS2 snapshots byte-identical across processes,
    // which is required for the coordinator's worker-shard manifest hash.
    let mut names: Vec<&String> = map.keys().collect();
    names.sort_unstable();
    for name in names {
        let tensor = &map[name];
        let name_bytes = name.as_bytes();
        bytes.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        bytes.extend_from_slice(name_bytes);
        bytes.extend_from_slice(&(tensor.len() as u32).to_le_bytes());
        let float_bytes: &[u8] = bytemuck::cast_slice(tensor);
        bytes.extend_from_slice(float_bytes);
    }
    bytes
}

/// Unpacks a compact binary buffer into a dictionary of named tensor arrays.
pub fn unpack_weights_bin(data: &[u8]) -> HashMap<String, Vec<f32>> {
    let mut map = HashMap::new();
    if data.len() < 4 {
        return map;
    }
    let num_tensors = u32::from_le_bytes(data[0..4].try_into().unwrap_or([0; 4])) as usize;
    let mut offset = 4;
    for _ in 0..num_tensors {
        if offset + 2 > data.len() {
            break;
        }
        let name_len =
            u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap_or([0; 2])) as usize;
        offset += 2;
        if offset + name_len > data.len() {
            break;
        }
        let name = String::from_utf8_lossy(&data[offset..offset + name_len]).to_string();
        offset += name_len;
        if offset + 4 > data.len() {
            break;
        }
        let num_floats =
            u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4])) as usize;
        offset += 4;
        let byte_len = num_floats * 4;
        if offset + byte_len > data.len() {
            break;
        }
        let slice = &data[offset..offset + byte_len];
        let mut floats = vec![0.0f32; num_floats];
        let float_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut floats);
        float_bytes.copy_from_slice(slice);
        offset += byte_len;
        map.insert(name, floats);
    }
    map
}

#[tonic::async_trait]
impl DistributedTrainingService for DistributedTrainingWorkerService {
    type StreamCheckpointChunkStream =
        Pin<Box<dyn Stream<Item = Result<CheckpointChunk, Status>> + Send + 'static>>;

    async fn probe_worker(
        &self,
        request: Request<ProbeWorkerRequest>,
    ) -> Result<Response<ProbeWorkerResponse>, Status> {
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
            let mut stage_worker = DistributedStageWorker::new(
                req.session_id,
                config,
                req.stage_start_layer as usize,
                req.stage_end_layer as usize,
                req.learning_rate,
                req.weight_decay,
            );
            stage_worker.gpu = service.gpu.clone();
            stage_worker.training_backend = if req.training_backend.is_empty() {
                "cpu".into()
            } else {
                req.training_backend.clone()
            };
            if !matches!(stage_worker.training_backend.as_str(), "cpu" | "wgpu") {
                return Err(Status::invalid_argument("unknown training backend"));
            }
            if !req.optimizer_config_json.is_empty() {
                stage_worker.optimizer_config = serde_json::from_str(&req.optimizer_config_json)
                    .map_err(|e| Status::invalid_argument(e.to_string()))?;
            }
            if !req.resume_snapshot_json.is_empty() {
                let snapshot: super::checkpoint::WorkerSnapshot =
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
                                v.len() != w.len() || v.iter().any(|x| !x.is_finite())
                            }) || snapshot.optimizer_v.get(n).is_none_or(|v| {
                                v.len() != w.len() || v.iter().any(|x| !x.is_finite())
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
                stage_worker.optimizer_config = snapshot.trainer;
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

            let mut validation = stage_worker.export_weights();
            let zeros = validation
                .iter()
                .map(|(n, v)| (n.clone(), vec![0.0; v.len()]))
                .collect();
            let mut m = stage_worker.optimizer_m.clone();
            let mut v = stage_worker.optimizer_v.clone();
            crate::training::autodiff::DifferentiableModel::new(
                &stage_worker.config,
                &validation,
                burn::tensor::Device::flex(),
            )
            .map_err(Status::invalid_argument)?;
            crate::training::autodiff::adamw(
                &mut validation,
                &zeros,
                &mut m,
                &mut v,
                &stage_worker.optimizer_config,
                stage_worker.step,
            )
            .map_err(Status::invalid_argument)?;
            let allocated_layers = req.stage_end_layer.saturating_sub(req.stage_start_layer);

            // 1. Evict any loaded Diffusion UNet / VAE session from worker VRAM
            {
                let mut diff_lock = service.diffusion_worker.lock().await;
                *diff_lock = None;
            }
            // 2. Drop any previous training stage worker and reclaim WGPU memory before installing new session
            let mut lock = service.worker.lock().await;
            let mut should_flush_wgpu =
                stage_worker.training_backend == "wgpu" || service.gpu.is_some();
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
            *lock = Some(stage_worker);

            let backend = format!(
                "Burn autodiff / {}",
                if req.training_backend.is_empty() {
                    "cpu"
                } else {
                    &req.training_backend
                }
            );

            Ok(Response::new(InitSessionResponse {
                ready: true,
                backend,
                allocated_layers,
                message: format!(
                    "Worker '{}' initialized with {} pipeline layers",
                    service.node_id, allocated_layers
                ),
            }))
        })
        .await
    }

    async fn step_pipeline(
        &self,
        request: Request<PipelineStepRequest>,
    ) -> Result<Response<PipelineStepResponse>, Status> {
        let service = self.clone();
        blocking_worker_rpc(async move {
        let req = request.into_inner();
        let mut lock = service.worker.lock().await;
        let worker = lock.as_mut().ok_or_else(|| {
            Status::failed_precondition("Distributed training session uninitialized on worker")
        })?;

        if req.session_id != worker.session_id || req.step != worker.step as u64 {
            return Err(Status::failed_precondition("session/step mismatch; restore the last complete checkpoint after transport failure"));
        }
        let seq = req.seq_len as usize;
        if seq == 0
            || seq > worker.config.max_seq_len
            || req.hidden_dim as usize != worker.config.d_model
            || req.activations.len() != seq * worker.config.d_model
            || req.target_tokens.len() != seq
            || req
                .target_tokens
                .iter()
                .any(|&t| t as usize >= worker.config.vocab_size)
            || req.activations.iter().any(|x| !x.is_finite())
        {
            return Err(Status::invalid_argument(
                "invalid pipeline tensor dimensions, tokens, or values",
            ));
        }
        let (loss, grad_activations) = worker
            .step_async_with_commit(
                &req.activations,
                &req.target_tokens,
                req.seq_len as usize,
                req.commit_update,
            )
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        Ok(Response::new(PipelineStepResponse {
            loss,
            grad_activations,
            step: req.step,
        }))

        }).await
    }

    async fn evaluate_pipeline(
        &self,
        request: Request<EvaluatePipelineRequest>,
    ) -> Result<Response<EvaluatePipelineResponse>, Status> {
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
            if req.hidden_dim as usize != worker.config.d_model {
                return Err(Status::invalid_argument(
                    "invalid evaluation hidden dimension",
                ));
            }
            let loss = worker
                .evaluate_batch(&req.activations, &req.target_tokens, req.seq_len as usize)
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            Ok(Response::new(EvaluatePipelineResponse { loss }))
        })
        .await
    }

    async fn commit_pipeline_gradients(
        &self,
        request: Request<CommitPipelineGradientsRequest>,
    ) -> Result<Response<CommitPipelineGradientsResponse>, Status> {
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
            let loss = worker
                .commit_pending_gradients()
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
            if req.input.len() != m * k {
                return Err(Status::invalid_argument("input length does not match M*K"));
            }
            if req.weight_shard.len() != (row_end - row_start) * n {
                return Err(Status::invalid_argument(
                    "weight shard length does not match row range",
                ));
            }
            let mut partial = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut value = 0.0;
                    for shard_row in row_start..row_end {
                        value += req.input[row * k + shard_row]
                            * req.weight_shard[(shard_row - row_start) * n + col];
                    }
                    partial[row * n + col] = value;
                }
            }
            Ok(Response::new(TensorParallelMatmulResponse {
                partial_output: partial,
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
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let lock = service.worker.lock().await;
            if lock.is_none() {
                return Err(Status::failed_precondition(
                    "No active session to checkpoint",
                ));
            }
            let worker = lock.as_ref().unwrap();
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition(
                    "checkpoint session/step mismatch",
                ));
            }
            let snapshot = worker.snapshot();
            let snapshot_json = encode_snapshot(&snapshot).map_err(Status::internal)?;
            let manager = super::checkpoint::CheckpointManager::new(
                std::path::Path::new(&req.checkpoint_dir).join("worker"),
            )
            .map_err(|e| Status::internal(e.to_string()))?;
            let checkpoint = super::checkpoint::TrainingCheckpoint {
                resume: super::checkpoint::ResumeState {
                    version: 2,
                    trainer: Some(snapshot.trainer.clone()),
                    dataset_identity: None,
                    dataset_path: None,
                    worker_snapshot_hash: None,
                    execution_plan_hash: None,
                    worker: Some(snapshot.clone()),
                },
                step: worker.step,
                epoch: 0,
                loss: 0.0,
                validation_loss: None,
                learning_rate: worker.optimizer_config.learning_rate,
                dataset_cursor: 0,
                config: worker.config.clone(),
                weights: worker.export_weights(),
                optimizer_m: worker.optimizer_m.clone(),
                optimizer_v: worker.optimizer_v.clone(),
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
        const CHUNK_BYTES: usize = 8 * 1024 * 1024;
        let service = self.clone();
        let bytes = blocking_worker_rpc(async move {
            let req = request.into_inner();
            let lock = service.worker.lock().await;
            let worker = lock
                .as_ref()
                .ok_or_else(|| Status::failed_precondition("No active session to stream"))?;
            if req.session_id != worker.session_id || req.step != worker.step as u64 {
                return Err(Status::failed_precondition(
                    "checkpoint session/step mismatch",
                ));
            }
            encode_snapshot(&worker.snapshot()).map_err(Status::internal)
        })
        .await?;
        let total_size = bytes.len() as u64;
        let chunks: Vec<Result<CheckpointChunk, Status>> = bytes
            .chunks(CHUNK_BYTES)
            .enumerate()
            .map(move |(index, data)| {
                Ok(CheckpointChunk {
                    offset: (index * CHUNK_BYTES) as u64,
                    data: data.to_vec(),
                    eof: (index + 1) * CHUNK_BYTES >= total_size as usize,
                    total_size,
                })
            })
            .collect();
        Ok(Response::new(Box::pin(futures::stream::iter(chunks))))
    }

    async fn terminate_session(
        &self,
        request: Request<TerminateSessionRequest>,
    ) -> Result<Response<TerminateSessionResponse>, Status> {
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
        let service = self.clone();
        blocking_worker_rpc(async move {
            let req = request.into_inner();
            let resolved_model = resolve_worker_safetensors_path(&req.model_path).ok_or_else(|| {
                Status::not_found(format!(
                    "Safetensors checkpoint '{}' not found on worker",
                    req.model_path
                ))
            })?;
            let resolved_lora = if req.lora_path.trim().is_empty() {
                None
            } else {
                resolve_worker_safetensors_path(&req.lora_path)
            };

            let (backend, device_label) = if resolved_lora.is_none() {
                if let Some((cuda_backend, cuda_label)) =
                    try_spawn_cuda_unet_helper(&resolved_model, &req.neg_emb_f32)
                {
                    (cuda_backend, cuda_label)
                } else {
                    let (device, dtype, label) = crate::inference::sd_pipeline::select_worker_device();
                    let unet = crate::inference::sd_pipeline::load_unet_from_safetensors(
                        &resolved_model,
                        resolved_lora.as_deref(),
                        req.lora_scale,
                        &device,
                        dtype,
                    )
                    .map_err(Status::internal)?;
                    let neg_emb = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                        &req.neg_emb_f32,
                        &[1, 77, 768],
                        &device,
                        dtype,
                    )
                    .map_err(Status::invalid_argument)?;
                    (
                        DiffusionBackend::Candle {
                            unet,
                            neg_emb,
                            device,
                            dtype,
                        },
                        label.to_string(),
                    )
                }
            } else {
                let (device, dtype, label) = crate::inference::sd_pipeline::select_worker_device();
                let unet = crate::inference::sd_pipeline::load_unet_from_safetensors(
                    &resolved_model,
                    resolved_lora.as_deref(),
                    req.lora_scale,
                    &device,
                    dtype,
                )
                .map_err(Status::internal)?;
                let neg_emb = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                    &req.neg_emb_f32,
                    &[1, 77, 768],
                    &device,
                    dtype,
                )
                .map_err(Status::invalid_argument)?;
                (
                    DiffusionBackend::Candle {
                        unet,
                        neg_emb,
                        device,
                        dtype,
                    },
                    label.to_string(),
                )
            };

            let mut lock = service.diffusion_worker.lock().await;
            *lock = Some(DiffusionWorkerSession {
                session_id: req.session_id,
                backend,
                device_label: device_label.clone(),
            });

            Ok(Response::new(InitDiffusionWorkerResponse {
                ready: true,
                device_label: device_label.clone(),
                message: format!("UNet loaded on {device_label}"),
            }))
        })
        .await
    }

    async fn step_diffusion_unet(
        &self,
        request: Request<StepDiffusionUnetRequest>,
    ) -> Result<Response<StepDiffusionUnetResponse>, Status> {
        let service = self.clone();
        blocking_worker_rpc(async move {
            let t0 = std::time::Instant::now();
            let req = request.into_inner();
            let mut lock = service.diffusion_worker.lock().await;
            let session = lock
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("No active diffusion worker session"))?;
            if req.session_id != session.session_id {
                return Err(Status::failed_precondition("diffusion session mismatch"));
            }

            let noise_pred_f32 = match &mut session.backend {
                DiffusionBackend::CudaPythonHelper { stdin, stdout, .. } => {
                    let mut meta = Vec::with_capacity(24);
                    meta.extend_from_slice(&req.timestep.to_le_bytes());
                    meta.extend_from_slice(&req.batch.to_le_bytes());
                    meta.extend_from_slice(&req.channels.to_le_bytes());
                    meta.extend_from_slice(&req.height.to_le_bytes());
                    meta.extend_from_slice(&req.width.to_le_bytes());
                    write_worker_frame(stdin, b"STEP")
                        .and_then(|_| write_worker_frame(stdin, &meta))
                        .and_then(|_| write_worker_frame(stdin, &req.latent_f32))
                        .map_err(|e| Status::internal(format!("CUDA helper write error: {e}")))?;
                    read_worker_frame(stdout)
                        .map_err(|e| Status::internal(format!("CUDA helper read error: {e}")))?
                }
                DiffusionBackend::Candle {
                    unet,
                    neg_emb,
                    device,
                    dtype,
                } => {
                    let latent = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                        &req.latent_f32,
                        &[
                            req.batch as usize,
                            req.channels as usize,
                            req.height as usize,
                            req.width as usize,
                        ],
                        device,
                        *dtype,
                    )
                    .map_err(Status::invalid_argument)?;

                    let pred = unet
                        .forward(&latent, req.timestep, neg_emb)
                        .map_err(|e| Status::internal(format!("Worker UNet forward failed: {e}")))?;
                    crate::inference::sd_pipeline::tensor_to_f32_le_bytes(&pred)
                        .map_err(Status::internal)?
                }
            };

            Ok(Response::new(StepDiffusionUnetResponse {
                noise_pred_f32,
                step_ms: t0.elapsed().as_secs_f64() * 1000.0,
            }))
        })
        .await
    }

    async fn terminate_diffusion_worker(
        &self,
        request: Request<TerminateDiffusionWorkerRequest>,
    ) -> Result<Response<TerminateDiffusionWorkerResponse>, Status> {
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

fn resolve_worker_safetensors_path(raw: &str) -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(raw.trim());
    if p.is_file() {
        return Some(p);
    }
    let file_name = p.file_name()?;
    for dir in [".", "models", "checkpoints", "data", "../models", "../checkpoints"] {
        let candidate = std::path::Path::new(dir).join(file_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Client used by the Mac coordinator to manage remote worker execution over gRPC.
#[derive(Clone)]
pub struct DistributedCoordinatorClient {
    client: DistributedTrainingServiceClient<Channel>,
}

impl DistributedCoordinatorClient {
    pub async fn connect(addr: impl Into<String>) -> Result<Self, DistributedError> {
        let addr_str: String = addr.into();
        let endpoint = Endpoint::from_shared(addr_str)
            .map_err(|e| DistributedError::Session(format!("Invalid endpoint URL: {}", e)))?
            .timeout(Duration::from_secs(300))
            .connect_timeout(Duration::from_secs(30))
            // Disable Nagle so small activation/gradient boundary messages do
            // not wait for an unrelated packet on the direct Ethernet link.
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(10)))
            .http2_keep_alive_interval(Duration::from_secs(10))
            .keep_alive_timeout(Duration::from_secs(20))
            // Keep the HTTP/2 stream alive while the peer is busy in a long
            // GPU kernel or checkpoint operation.
            .keep_alive_while_idle(true);
        let channel = endpoint.connect().await?;
        let client = DistributedTrainingServiceClient::new(channel)
            // Large optimizer snapshots for the 100M-class model are compact
            // binary envelopes but can exceed 512 MiB. Keep a 1 GiB transport
            // ceiling so checkpoints remain resumable without JSON expansion.
            .max_decoding_message_size(1024 * 1024 * 1024)
            .max_encoding_message_size(1024 * 1024 * 1024);
        Ok(Self { client })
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
        Ok(self
            .client
            .probe_worker(Request::new(ProbeWorkerRequest {
                payload: payload.to_vec(),
            }))
            .await?
            .into_inner())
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
            &super::trainer::TrainerConfig {
                learning_rate,
                weight_decay,
                ..Default::default()
            },
        )
        .await
    }
    pub async fn init_session_state(
        &mut self,
        session_id: &str,
        config: &TransformerConfig,
        stage_start_layer: usize,
        stage_end_layer: usize,
        learning_rate: f64,
        weight_decay: f64,
        initial_weights: Option<&HashMap<String, Vec<f32>>>,
        snapshot: Option<&super::checkpoint::WorkerSnapshot>,
        optimizer: &super::trainer::TrainerConfig,
    ) -> Result<InitSessionResponse, DistributedError> {
        let config_json = serde_json::to_string(config)?;
        let initial_weights_bin = if snapshot.is_some() {
            Vec::new()
        } else {
            initial_weights.map(pack_weights_bin).unwrap_or_default()
        };
        let req = InitSessionRequest {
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
            optimizer_config_json: serde_json::to_string(optimizer)?,
            training_backend: optimizer.backend.clone(),
        };
        let resp = self.client.init_training_session(req).await?.into_inner();
        Ok(resp)
    }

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
        let req = PipelineStepRequest {
            session_id: session_id.to_string(),
            step,
            seq_len: seq_len as u32,
            hidden_dim: hidden_dim as u32,
            activations,
            target_tokens,
            commit_update,
        };
        let resp = self.client.step_pipeline(req).await?.into_inner();
        Ok((resp.loss, resp.grad_activations))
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
        let response = self
            .client
            .tensor_parallel_matmul(TensorParallelMatmulRequest {
                session_id: session_id.to_string(),
                step,
                m: m as u32,
                k: k as u32,
                n: n as u32,
                row_start: row_start as u32,
                row_end: row_end as u32,
                input,
                weight_shard,
            })
            .await?
            .into_inner();
        Ok(response.partial_output)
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
        if input.len() != m * k || weight.len() != k * n {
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
        let mut output = vec![0.0f32; m * n];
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

    pub async fn evaluate_pipeline(
        &mut self,
        session_id: &str,
        step: u64,
        seq_len: usize,
        hidden_dim: usize,
        activations: Vec<f32>,
        target_tokens: Vec<u32>,
    ) -> Result<f32, DistributedError> {
        let response = self
            .client
            .evaluate_pipeline(EvaluatePipelineRequest {
                session_id: session_id.to_string(),
                step,
                seq_len: seq_len as u32,
                hidden_dim: hidden_dim as u32,
                activations,
                target_tokens,
            })
            .await?
            .into_inner();
        Ok(response.loss)
    }

    pub async fn commit_pipeline_gradients(
        &mut self,
        session_id: &str,
        step: u64,
    ) -> Result<CommitPipelineGradientsResponse, DistributedError> {
        self.commit_pipeline_gradients_with_lr(session_id, step, 0.0).await
    }

    pub async fn commit_pipeline_gradients_with_lr(
        &mut self,
        session_id: &str,
        step: u64,
        learning_rate: f64,
    ) -> Result<CommitPipelineGradientsResponse, DistributedError> {
        Ok(self
            .client
            .commit_pipeline_gradients(CommitPipelineGradientsRequest {
                session_id: session_id.to_string(),
                step,
                learning_rate,
            })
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
        let req = WorkerSaveCheckpointRequest {
            session_id: session_id.to_string(),
            step,
            checkpoint_dir: checkpoint_dir.to_string(),
            keep_checkpoints: keep_checkpoints.min(u32::MAX as usize) as u32,
        };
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
        let request = StreamCheckpointRequest {
            session_id: session_id.to_string(),
            step,
        };
        let mut stream = self
            .client
            .stream_checkpoint_chunk(request)
            .await?
            .into_inner();
        let mut snapshot = Vec::new();
        let mut expected_offset = 0_u64;
        let mut total_size = None;
        while let Some(chunk) = stream.message().await? {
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
                snapshot.reserve(chunk.total_size as usize);
            }
            expected_offset += chunk.data.len() as u64;
            snapshot.extend_from_slice(&chunk.data);
            if chunk.eof && expected_offset != chunk.total_size {
                return Err(DistributedError::Session(
                    "truncated checkpoint stream".into(),
                ));
            }
        }
        if total_size != Some(snapshot.len() as u64) {
            return Err(DistributedError::Session(
                "checkpoint stream ended before EOF".into(),
            ));
        }
        Ok(snapshot)
    }

    pub async fn terminate_session(&mut self, session_id: &str) -> Result<bool, DistributedError> {
        let req = TerminateSessionRequest {
            session_id: session_id.to_string(),
        };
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
        let resp = self
            .client
            .init_diffusion_worker(InitDiffusionWorkerRequest {
                session_id: session_id.to_string(),
                model_path: model_path.to_string(),
                lora_path: lora_path.to_string(),
                lora_scale,
                neg_emb_f32,
            })
            .await?
            .into_inner();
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
        let resp = self
            .client
            .step_diffusion_unet(StepDiffusionUnetRequest {
                session_id: session_id.to_string(),
                timestep,
                batch,
                channels,
                height,
                width,
                latent_f32,
            })
            .await?
            .into_inner();
        Ok(resp)
    }

    pub async fn terminate_diffusion_worker(
        &mut self,
        session_id: &str,
    ) -> Result<bool, DistributedError> {
        let resp = self
            .client
            .terminate_diffusion_worker(TerminateDiffusionWorkerRequest {
                session_id: session_id.to_string(),
            })
            .await?
            .into_inner();
        Ok(resp.ok)
    }
}

fn validate_weights(
    expected: &HashMap<String, Vec<f32>>,
    weights: &HashMap<String, Vec<f32>>,
) -> Result<(), Status> {
    for (name, w) in expected {
        if weights
            .get(name)
            .is_none_or(|v| v.len() != w.len() || v.iter().any(|x| !x.is_finite()))
        {
            return Err(Status::invalid_argument(format!(
                "missing/malformed parameter {name}"
            )));
        }
    }
    Ok(())
}

/// Versioned FP32 snapshot envelope; legacy JSON remains readable. Avoids JSON
/// float expansion and redundant weight copies in the checkpoint RPC.
pub fn encode_snapshot(s: &super::checkpoint::WorkerSnapshot) -> Result<Vec<u8>, String> {
    let header = super::checkpoint::WorkerSnapshot {
        version: s.version,
        step: s.step,
        start_layer: s.start_layer,
        end_layer: s.end_layer,
        config: s.config.clone(),
        trainer: s.trainer.clone(),
        weights: HashMap::new(),
        optimizer_m: HashMap::new(),
        optimizer_v: HashMap::new(),
    };
    let header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let mut bytes = b"ZGS2".to_vec();
    for part in [
        header,
        pack_weights_bin(&s.weights),
        pack_weights_bin(&s.optimizer_m),
        pack_weights_bin(&s.optimizer_v),
    ] {
        let size =
            u32::try_from(part.len()).map_err(|_| "snapshot section exceeds u32".to_string())?;
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(&part);
    }
    Ok(bytes)
}
pub fn decode_snapshot(bytes: &[u8]) -> Result<super::checkpoint::WorkerSnapshot, String> {
    if !bytes.starts_with(b"ZGS2") {
        return serde_json::from_slice(bytes).map_err(|e| e.to_string());
    }
    let mut tail = &bytes[4..];
    let mut parts = Vec::new();
    for _ in 0..4 {
        let n = tail.get(..4).ok_or("truncated snapshot section")?;
        let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
        tail = &tail[4..];
        parts.push(tail.get(..n).ok_or("truncated snapshot data")?);
        tail = &tail[n..];
    }
    if !tail.is_empty() {
        return Err("trailing snapshot data".into());
    }
    let mut snapshot: super::checkpoint::WorkerSnapshot =
        serde_json::from_slice(parts[0]).map_err(|e| e.to_string())?;
    let mut maps = Vec::new();
    for data in &parts[1..] {
        let map = unpack_weights_bin(data);
        let expected = 4 + map
            .iter()
            .map(|(n, v)| 2 + n.len() + 4 + v.len() * 4)
            .sum::<usize>();
        if data.len() < 4
            || expected != data.len()
            || u32::from_le_bytes(data[..4].try_into().unwrap()) as usize != map.len()
        {
            return Err("malformed snapshot tensor map".into());
        }
        maps.push(map);
    }
    snapshot.optimizer_v = maps.pop().unwrap();
    snapshot.optimizer_m = maps.pop().unwrap();
    snapshot.weights = maps.pop().unwrap();
    Ok(snapshot)
}

// Burn readback, model initialization and JSON checkpoint writes are synchronous.
// Poll them on a blocking worker so HTTP/2 can continue acknowledging keep-alives.
async fn blocking_worker_rpc<T: Send + 'static>(
    work: impl std::future::Future<Output = Result<T, Status>> + Send + 'static,
) -> Result<T, Status> {
    tokio::task::spawn_blocking(move || tokio::runtime::Handle::current().block_on(work))
        .await
        .map_err(|e| Status::internal(format!("Worker task failed: {e}")))?
}

/// Converts f32 boundary activations/gradients to packed bf16 (u16) before gRPC send,
/// cutting boundary payload from 4096.0 KiB to 2048.0 KiB with zero allocation overhead.
#[inline]
pub fn pack_f32_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &val in src {
        // Round-to-nearest-even bf16 truncation
        let bits = val.to_bits();
        let rounding_bias = 0x0000_7FFF + ((bits >> 16) & 1);
        let bf16_bits = ((bits.wrapping_add(rounding_bias)) >> 16) as u16;
        out.extend_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

/// Unpacks bf16 (u16) bytes back into f32 tensor slice on the receiving node.
#[inline]
pub fn unpack_bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<2>();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let bf16_bits = u16::from_le_bytes(*chunk) as u32;
        out.push(f32::from_bits(bf16_bits << 16));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let server_endpoint = format!("http://{}", local_addr);
        let worker_service = DistributedTrainingWorkerService::new("arch-test-node");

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

        let test_checkpoint_dir =
            std::env::temp_dir().join(format!("zigma-rpc-{}", uuid::Uuid::new_v4()));
        // Checkpoint
        let ckpt_resp = client
            .save_checkpoint("test-session-1", 1, test_checkpoint_dir.to_str().unwrap())
            .await
            .expect("Save checkpoint");
        assert!(ckpt_resp.success);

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
    }

    #[test]
    fn test_bf16_boundary_quantization_roundtrip() {
        let original = vec![0.0f32, 1.0, -1.0, 0.5, std::f32::consts::PI, -0.0078125, 42.0];
        let packed = pack_f32_to_bf16_bytes(&original);
        assert_eq!(packed.len(), original.len() * 2);
        let unpacked = unpack_bf16_bytes_to_f32(&packed);
        assert_eq!(unpacked.len(), original.len());
        for (&orig, &unp) in original.iter().zip(unpacked.iter()) {
            let diff = (orig - unp).abs();
            // bf16 has 8 bits of significand (relative precision ~ 1/256 ≈ 0.0039)
            assert!(diff < 0.05 * orig.abs().max(1.0), "orig={orig}, unp={unp}, diff={diff}");
        }
    }
}

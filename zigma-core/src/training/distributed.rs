use crate::training::model::{ParamMatrix, RmsNorm, TransformerBlock, TransformerConfig};
use crate::zgeneration::distributed_training_service_client::DistributedTrainingServiceClient;
use crate::zgeneration::distributed_training_service_server::DistributedTrainingService;
pub use crate::zgeneration::distributed_training_service_server::DistributedTrainingServiceServer;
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

    #[error("Non-finite worker training state: {0}")]
    NonFinite(String),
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
    pub pending_averaged: bool,
    pub use_bf16_boundary: bool,
    resident: Option<crate::training::autodiff::DeviceResidentStage>,
    force_resident: bool,
    pending_gradients_finite: Option<bool>,
    pending_grad_norm_sq: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct PreparedPipelineGradients {
    pub grad_norm_sq: f64,
    pub gradients_finite: bool,
    pub pending_steps: usize,
    pub mean_loss: f32,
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
            pending_averaged: false,
            use_bf16_boundary: false,
            resident: None,
            force_resident: false,
            pending_gradients_finite: None,
            pending_grad_norm_sq: None,
        }
    }

    pub fn with_device_resident(mut self, enabled: bool) -> Self {
        self.force_resident = enabled;
        if !enabled {
            self.resident = None;
        }
        self
    }

    pub fn is_device_resident(&self) -> bool {
        self.training_backend == "wgpu" || self.force_resident
    }

    fn effective_base_device(&self) -> burn::tensor::Device {
        if self.training_backend == "wgpu" {
            burn::tensor::Device::wgpu(Default::default())
        } else {
            burn::tensor::Device::flex()
        }
    }

    fn flush_device_memory(&self) {
        if let Some(ref resident) = self.resident {
            resident.flush_memory();
        } else if self.training_backend == "wgpu" {
            let dev = burn::tensor::Device::wgpu(Default::default());
            let _ = dev.sync();
            dev.memory_cleanup();
        }
        if let Some(ref wgpu_engine) = self.gpu {
            wgpu_engine.flush_and_reclaim();
        }
    }

    fn ensure_resident(
        &mut self,
    ) -> Result<&mut crate::training::autodiff::DeviceResidentStage, DistributedError> {
        if self.resident.is_none() {
            let host_weights = self.export_host_weights();
            let resident = crate::training::autodiff::DeviceResidentStage::new_for_stage(
                &self.config,
                &host_weights,
                &self.optimizer_m,
                &self.optimizer_v,
                self.effective_base_device(),
                self.stage_start_layer..self.stage_end_layer,
                false,
                true,
            )
            .map_err(DistributedError::Worker)?;
            self.resident = Some(resident);
        }
        self.resident
            .as_mut()
            .ok_or_else(|| DistributedError::Worker("Missing resident stage state".into()))
    }

    fn export_host_weights(&self) -> HashMap<String, Vec<f32>> {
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

    fn apply_host_weights(&mut self, map: &HashMap<String, Vec<f32>>) {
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

    /// Exports worker's stage layer weights and final parameters as a flat map.
    pub fn export_weights(&self) -> HashMap<String, Vec<f32>> {
        if let Some(ref resident) = self.resident {
            if !resident.host_synced {
                if let Ok(weights) = resident.export_weights() {
                    return weights;
                }
            }
        }
        self.export_host_weights()
    }

    /// Loads worker's stage layer weights and final parameters from a flat map.
    pub fn load_weights(&mut self, map: &HashMap<String, Vec<f32>>) {
        self.apply_host_weights(map);
        self.resident = None;
    }

    pub fn sync_host_from_device(&mut self) -> Result<(), DistributedError> {
        let should_sync = self
            .resident
            .as_ref()
            .is_some_and(|resident| !resident.host_synced);
        if !should_sync {
            return Ok(());
        }
        let (weights, (m, v)) = {
            let resident = self
                .resident
                .as_ref()
                .ok_or_else(|| DistributedError::Worker("Missing resident stage state".into()))?;
            (
                resident
                    .export_weights()
                    .map_err(DistributedError::Worker)?,
                resident
                    .export_optimizer_state()
                    .map_err(DistributedError::Worker)?,
            )
        };
        self.apply_host_weights(&weights);
        self.optimizer_m = m;
        self.optimizer_v = v;
        if let Some(ref mut resident) = self.resident {
            resident.host_synced = true;
        }
        Ok(())
    }

    pub fn try_snapshot(&mut self) -> Result<super::checkpoint::WorkerSnapshot, DistributedError> {
        self.sync_host_from_device()?;
        Ok(self.snapshot())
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
        self.step_async_with_commit_inner(activations, target_tokens, seq_len, commit_update, false)
            .await
    }

    async fn step_async_with_commit_inner(
        &mut self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        commit_update: bool,
        activations_prevalidated: bool,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        if self.pending_averaged {
            return Err(DistributedError::Session(
                "cannot accumulate micro-batches after prepare_pending_gradients until committed or discarded"
                    .into(),
            ));
        }
        if seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != seq_len * self.config.d_model
            || target_tokens.len() != seq_len
            || target_tokens
                .iter()
                .any(|&t| t as usize >= self.config.vocab_size)
            || (!activations_prevalidated
                && !crate::compute::zig_kernels::check_finite_f32(activations))
        {
            return Err(DistributedError::Worker("invalid training batch".into()));
        }

        if self.is_device_resident() {
            self.ensure_resident()?;
            let (loss_detached, grad_input_tensor, step_grads) = {
                let resident = self.resident.as_ref().ok_or_else(|| {
                    DistributedError::Worker("Missing resident stage state".into())
                })?;
                let graph = &resident.model;
                let input = graph
                    .tensor(activations, seq_len, self.config.d_model)
                    .require_grad();
                let hidden =
                    graph.layers(input.clone(), self.stage_start_layer, self.stage_end_layer);
                let logits = graph.head(hidden);
                let loss = graph.loss(logits, target_tokens);

                // Queue forward + backward continuously before syncing scalar loss to host.
                let loss_detached = loss.clone().without_autodiff();
                let mut grads = loss.backward();
                drop(loss);

                let grad_input_tensor = input.grad_remove(&mut grads);
                let mut step_grads = HashMap::with_capacity(graph.params.len());
                for (name, tensor) in &graph.params {
                    if let Some(gradient) = tensor.grad_remove(&mut grads) {
                        step_grads.insert(name.clone(), gradient);
                    }
                }
                drop(input);
                drop(grads);
                (loss_detached, grad_input_tensor, step_grads)
            };

            let loss_value = crate::training::autodiff::values(loss_detached)
                .map_err(DistributedError::Worker)?
                .first()
                .copied()
                .ok_or_else(|| DistributedError::Worker("Missing scalar loss".into()))?;
            if !loss_value.is_finite() {
                drop(grad_input_tensor);
                drop(step_grads);
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::NonFinite(format!(
                    "worker computed non-finite loss ({loss_value})"
                )));
            }

            let grad_activations = crate::training::autodiff::values(
                grad_input_tensor
                    .ok_or_else(|| DistributedError::Worker("Missing boundary gradient".into()))?,
            )
            .map_err(DistributedError::Worker)?;

            if !crate::compute::zig_kernels::check_finite_f32(&grad_activations) {
                drop(step_grads);
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::NonFinite(
                    "worker computed non-finite boundary gradient".into(),
                ));
            }

            if let Some(resident) = self.resident.as_mut() {
                resident.accumulate_gradients(step_grads);
            }
            self.pending_loss += loss_value;
            self.pending_steps += 1;
            self.pending_gradients_finite = None;
            self.pending_grad_norm_sq = None;
            if commit_update {
                self.commit_pending_gradients()?;
            }
            return Ok((loss_value, grad_activations));
        }

        let base_device = self.effective_base_device();
        let (loss_value, grad_activations, gradients) = {
            let graph = crate::training::autodiff::DifferentiableModel::new_for_stage(
                &self.config,
                &self.export_host_weights(),
                base_device.clone(),
                self.stage_start_layer..self.stage_end_layer,
                false,
                true,
            )
            .map_err(DistributedError::Worker)?;

            let input = graph
                .tensor(activations, seq_len, self.config.d_model)
                .require_grad();
            let hidden = graph.layers(input.clone(), self.stage_start_layer, self.stage_end_layer);
            let logits = graph.head(hidden);
            let loss = graph.loss(logits, target_tokens);

            // Queue forward + backward continuously before syncing scalar loss back to CPU.
            let loss_detached = loss.clone().without_autodiff();
            let mut grads = loss.backward();
            drop(loss);

            let loss_value = crate::training::autodiff::values(loss_detached)
                .map_err(DistributedError::Worker)?
                .first()
                .copied()
                .ok_or_else(|| DistributedError::Worker("Missing scalar loss".into()))?;
            if !loss_value.is_finite() {
                drop(grads);
                drop(input);
                drop(graph);
                self.flush_device_memory();
                self.discard_pending_gradients();
                return Err(DistributedError::NonFinite(format!(
                    "worker computed non-finite loss ({loss_value})"
                )));
            }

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
            drop(graph);

            (loss_value, grad_activations, gradients)
        };

        if !crate::compute::zig_kernels::check_finite_f32(&grad_activations) {
            self.discard_pending_gradients();
            self.flush_device_memory();
            return Err(DistributedError::NonFinite(
                "worker computed non-finite boundary gradient".into(),
            ));
        }
        if !crate::training::autodiff::check_gradients_finite(&gradients) {
            self.discard_pending_gradients();
            self.flush_device_memory();
            return Err(DistributedError::NonFinite(
                "worker computed non-finite parameter gradients".into(),
            ));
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
        self.pending_gradients_finite = (self.pending_steps == 1).then_some(true);
        self.pending_grad_norm_sq = None;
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
        self.evaluate_batch_inner(activations, target_tokens, seq_len, false)
    }

    fn evaluate_batch_inner(
        &self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        activations_prevalidated: bool,
    ) -> Result<f32, DistributedError> {
        if seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != seq_len * self.config.d_model
            || target_tokens.len() != seq_len
            || target_tokens
                .iter()
                .any(|&token| token as usize >= self.config.vocab_size)
            || (!activations_prevalidated
                && !crate::compute::zig_kernels::check_finite_f32(activations))
        {
            return Err(DistributedError::Worker("invalid evaluation batch".into()));
        }
        if let Some(ref resident) = self.resident {
            return resident
                .evaluate_stage_loss(
                    activations,
                    target_tokens,
                    seq_len,
                    self.stage_start_layer,
                    self.stage_end_layer,
                )
                .map_err(DistributedError::Worker);
        }
        let mut hidden = activations.to_vec();
        for layer in &self.layers {
            hidden = layer.forward(&hidden, seq_len);
        }
        let normalized = self.final_norm.forward(&hidden, seq_len);
        let vocab = self.config.vocab_size;
        let d_model = self.config.d_model;
        let mut logits = vec![0.0f32; vocab];
        let mut loss = 0.0f32;
        for (row, &target) in target_tokens.iter().enumerate() {
            let row_start = row * d_model;
            crate::training::model::matmul_vec_row_major(
                &normalized[row_start..row_start + d_model],
                &self.lm_head.data,
                d_model,
                vocab,
                &mut logits,
            );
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

    /// Averages accumulated micro-batch gradients and returns this stage's squared L2
    /// gradient norm and finiteness status without mutating weights or step counters.
    pub fn prepare_pending_gradients(
        &mut self,
    ) -> Result<PreparedPipelineGradients, DistributedError> {
        if self.pending_steps == 0 {
            return Err(DistributedError::Worker(
                "no pending micro-batch gradients to prepare".into(),
            ));
        }
        let divisor = self.pending_steps as f32;
        if let Some(ref mut resident) = self.resident {
            if !self.pending_averaged {
                if self.pending_steps > 1 {
                    resident.average_pending_gradients(divisor);
                }
                self.pending_averaged = true;
                self.pending_gradients_finite = None;
                self.pending_grad_norm_sq = None;
            }
            let (gradients_finite, grad_norm_sq) =
                match (self.pending_gradients_finite, self.pending_grad_norm_sq) {
                    (Some(finite), Some(norm_sq)) => (finite, norm_sq),
                    _ => {
                        let (finite, norm_sq) = resident
                            .pending_grad_norm_sq_checked()
                            .map_err(DistributedError::Worker)?;
                        self.pending_gradients_finite = Some(finite);
                        self.pending_grad_norm_sq = Some(norm_sq);
                        (finite, norm_sq)
                    }
                };
            let mean_loss = self.pending_loss / divisor;
            return Ok(PreparedPipelineGradients {
                grad_norm_sq,
                gradients_finite,
                pending_steps: self.pending_steps,
                mean_loss,
            });
        }

        if !self.pending_averaged {
            if self.pending_steps > 1 {
                for gradient in self.pending_gradients.values_mut() {
                    for value in gradient {
                        *value /= divisor;
                    }
                }
                self.pending_gradients_finite = None;
                self.pending_grad_norm_sq = None;
            }
            self.pending_averaged = true;
        }
        let (gradients_finite, grad_norm_sq) = if let (Some(finite), Some(norm_sq)) =
            (self.pending_gradients_finite, self.pending_grad_norm_sq)
        {
            (finite, norm_sq)
        } else if self.pending_gradients_finite == Some(true) {
            let norm_sq = crate::training::autodiff::grad_norm_sq(&self.pending_gradients);
            let finite = norm_sq.is_finite();
            let res_sq = if finite { norm_sq } else { f64::NAN };
            self.pending_gradients_finite = Some(finite);
            self.pending_grad_norm_sq = Some(res_sq);
            (finite, res_sq)
        } else {
            let checked = crate::training::autodiff::checked_grad_norm_sq(&self.pending_gradients);
            let (finite, res_sq) = match checked {
                Some(norm_sq) => (true, norm_sq),
                None => (false, f64::NAN),
            };
            self.pending_gradients_finite = Some(finite);
            self.pending_grad_norm_sq = Some(res_sq);
            (finite, res_sq)
        };
        let mean_loss = self.pending_loss / divisor;
        Ok(PreparedPipelineGradients {
            grad_norm_sq,
            gradients_finite,
            pending_steps: self.pending_steps,
            mean_loss,
        })
    }

    /// Discards accumulated micro-batch gradients while leaving model weights,
    /// optimizer moments, and step counter untouched.
    pub fn discard_pending_gradients(&mut self) {
        self.pending_gradients.clear();
        if let Some(ref mut resident) = self.resident {
            resident.clear_pending_gradients();
        }
        self.pending_loss = 0.0;
        self.pending_steps = 0;
        self.pending_averaged = false;
        self.pending_gradients_finite = None;
        self.pending_grad_norm_sq = None;
    }

    /// Commits all gradients accumulated by prior micro-batch RPCs as one
    /// optimizer update using stage-local gradient clipping.
    pub fn commit_pending_gradients(&mut self) -> Result<f32, DistributedError> {
        self.commit_pending_gradients_with_scale(None)
    }

    /// Commits accumulated micro-batch gradients using an optional globally computed
    /// gradient clipping scale factor (`None` preserves local stage clipping).
    pub fn commit_pending_gradients_with_scale(
        &mut self,
        external_scale: Option<f32>,
    ) -> Result<f32, DistributedError> {
        if self.pending_steps == 0 {
            return Err(DistributedError::Worker(
                "no pending micro-batch gradients to commit".into(),
            ));
        }
        let divisor = self.pending_steps as f32;
        if self.resident.is_some() {
            if !self.pending_averaged {
                if self.pending_steps > 1 {
                    if let Some(ref mut resident) = self.resident {
                        resident.average_pending_gradients(divisor);
                    }
                }
                self.pending_averaged = true;
                self.pending_gradients_finite = None;
                self.pending_grad_norm_sq = None;
            }
            let (gradients_finite, grad_norm_sq) =
                match (self.pending_gradients_finite, self.pending_grad_norm_sq) {
                    (Some(finite), Some(norm_sq)) => (finite, norm_sq),
                    _ => {
                        let resident = self.resident.as_ref().ok_or_else(|| {
                            DistributedError::Worker("Missing resident stage state".into())
                        })?;
                        let (finite, norm_sq) = resident
                            .pending_grad_norm_sq_checked()
                            .map_err(DistributedError::Worker)?;
                        self.pending_gradients_finite = Some(finite);
                        self.pending_grad_norm_sq = Some(norm_sq);
                        (finite, norm_sq)
                    }
                };
            if !gradients_finite || !grad_norm_sq.is_finite() {
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::NonFinite(
                    "worker computed non-finite parameter gradients".into(),
                ));
            }
            let scale = match external_scale {
                Some(scale) => {
                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(DistributedError::Worker(format!(
                            "invalid global gradient clip scale {scale}"
                        )));
                    }
                    scale
                }
                None => crate::training::autodiff::compute_grad_clip_scale(
                    grad_norm_sq.sqrt(),
                    self.optimizer_config.grad_clip_norm,
                ),
            };
            {
                let resident = self.resident.as_mut().ok_or_else(|| {
                    DistributedError::Worker("Missing resident stage state".into())
                })?;
                resident
                    .adamw_step(&self.optimizer_config, self.step, scale)
                    .map_err(DistributedError::Worker)?;
            }
            self.step += 1;
            let loss = self.pending_loss / divisor;
            self.discard_pending_gradients();
            return Ok(loss);
        }

        if !self.pending_averaged {
            if self.pending_steps > 1 {
                for gradient in self.pending_gradients.values_mut() {
                    for value in gradient {
                        *value /= divisor;
                    }
                }
            }
            self.pending_averaged = true;
        }
        match external_scale {
            Some(scale) => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(DistributedError::Worker(format!(
                        "invalid global gradient clip scale {scale}"
                    )));
                }
                crate::training::autodiff::scale_gradients(&mut self.pending_gradients, scale);
            }
            None => {
                crate::training::autodiff::clip_grad_norm(
                    &mut self.pending_gradients,
                    self.optimizer_config.grad_clip_norm,
                );
            }
        }
        let mut weights = self.export_host_weights();
        crate::training::autodiff::adamw(
            &mut weights,
            &self.pending_gradients,
            &mut self.optimizer_m,
            &mut self.optimizer_v,
            &self.optimizer_config,
            self.step,
        )
        .map_err(DistributedError::Worker)?;
        self.apply_host_weights(&weights);
        self.step += 1;
        let loss = self.pending_loss / divisor;
        self.discard_pending_gradients();
        Ok(loss)
    }

    pub fn snapshot(&self) -> super::checkpoint::WorkerSnapshot {
        let (weights, optimizer_m, optimizer_v) = if let Some(ref resident) = self.resident {
            if !resident.host_synced {
                match (resident.export_weights(), resident.export_optimizer_state()) {
                    (Ok(w), Ok((m, v))) => (w, m, v),
                    _ => (
                        self.export_host_weights(),
                        self.optimizer_m.clone(),
                        self.optimizer_v.clone(),
                    ),
                }
            } else {
                (
                    self.export_host_weights(),
                    self.optimizer_m.clone(),
                    self.optimizer_v.clone(),
                )
            }
        } else {
            (
                self.export_host_weights(),
                self.optimizer_m.clone(),
                self.optimizer_v.clone(),
            )
        };
        super::checkpoint::WorkerSnapshot {
            version: 2,
            step: self.step,
            start_layer: self.stage_start_layer,
            end_layer: self.stage_end_layer,
            config: self.config.clone(),
            weights,
            optimizer_m,
            optimizer_v,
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

impl Drop for DistributedStageWorker {
    fn drop(&mut self) {
        let had_resident = self.resident.take().is_some();
        if !had_resident && self.training_backend == "wgpu" {
            let wgpu_dev = burn::tensor::Device::wgpu(Default::default());
            let _ = wgpu_dev.sync();
            wgpu_dev.memory_cleanup();
        }
        if let Some(ref gpu) = self.gpu {
            gpu.flush_and_reclaim();
        }
    }
}

pub const DEFAULT_GRPC_MAX_MESSAGE_BYTES: usize = 2000 * 1024 * 1024;
pub const MAX_GRPC_MESSAGE_BYTES: usize = 2000 * 1024 * 1024;
const MAX_WORKER_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHECKPOINT_STREAM_BYTES: u64 = 3 * 1024 * 1024 * 1024;

pub fn configured_grpc_max_message_bytes() -> usize {
    let mib = std::env::var("ZIGMA_RPC_MAX_MESSAGE_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_GRPC_MAX_MESSAGE_BYTES / (1024 * 1024));
    mib.clamp(1, MAX_GRPC_MESSAGE_BYTES / (1024 * 1024)) * 1024 * 1024
}

pub enum DiffusionBackend {
    Candle {
        unet: Box<candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModel>,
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
    let len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "worker frame payload exceeds u32 length",
        )
    })?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

fn read_worker_frame<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    r.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header) as usize;
    if len > MAX_WORKER_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("worker frame length {len} exceeds maximum {MAX_WORKER_FRAME_BYTES}"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn try_spawn_cuda_unet_helper(
    model_path: &std::path::Path,
    lora_path: Option<&std::path::Path>,
    lora_scale: f32,
    neg_emb_f32: &[u8],
) -> Option<(DiffusionBackend, String)> {
    let mut script_candidates = Vec::new();
    if let Some(env_script) = std::env::var_os("ZIGMA_CUDA_HELPER_SCRIPT") {
        script_candidates.push(std::path::PathBuf::from(env_script));
    }
    script_candidates.push(std::path::PathBuf::from("scripts/cuda_unet_worker.py"));
    let script = script_candidates.into_iter().find(|p| p.is_file())?;

    let mut python_candidates = Vec::new();
    if let Some(env_py) = std::env::var_os("ZIGMA_CUDA_PYTHON") {
        python_candidates.push(std::path::PathBuf::from(env_py));
    }
    python_candidates.push(std::path::PathBuf::from("python3"));
    let python = python_candidates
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
    let lora_str = lora_path
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    if write_worker_frame(&mut stdin, b"INIT").is_err()
        || write_worker_frame(&mut stdin, model_path.to_string_lossy().as_bytes()).is_err()
        || write_worker_frame(&mut stdin, lora_str.as_bytes()).is_err()
        || write_worker_frame(&mut stdin, &lora_scale.to_le_bytes()).is_err()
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

fn default_allowed_model_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = vec![
        std::path::PathBuf::from("models"),
        std::path::PathBuf::from("checkpoints"),
        std::path::PathBuf::from("data"),
    ];
    if let Some(raw) = std::env::var_os("ZIGMA_ALLOWED_MODEL_DIRS") {
        dirs.extend(std::env::split_paths(&raw));
    }
    dirs
}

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
                let snapshot: super::checkpoint::WorkerSnapshot =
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
                    for (name, vec) in &snapshot.optimizer_m {
                        let Some(w) = expected.get(name) else {
                            return Err(Status::invalid_argument(format!(
                                "unknown optimizer_m parameter {name}"
                            )));
                        };
                        if vec.len() != w.len()
                            || !crate::compute::zig_kernels::check_finite_f32(vec)
                        {
                            return Err(Status::invalid_argument(format!(
                                "malformed optimizer_m parameter {name}"
                            )));
                        }
                    }
                    for (name, vec) in &snapshot.optimizer_v {
                        let Some(w) = expected.get(name) else {
                            return Err(Status::invalid_argument(format!(
                                "unknown optimizer_v parameter {name}"
                            )));
                        };
                        if vec.len() != w.len()
                            || !crate::compute::zig_kernels::check_finite_f32(vec)
                        {
                            return Err(Status::invalid_argument(format!(
                                "malformed optimizer_v parameter {name}"
                            )));
                        }
                    }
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
            let activations = decode_boundary_activations(
                &req.activations,
                &req.activations_bf16,
                expected_elems,
            )?;
            let target_tokens = req.target_tokens;
            let req_bf16 = !req.activations_bf16.is_empty();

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

            let (grad_activations, grad_activations_bf16) = if respond_bf16 {
                (Vec::new(), pack_f32_to_bf16_bytes(&grad_activations))
            } else {
                (grad_activations, Vec::new())
            };

            Ok(Response::new(PipelineStepResponse {
                loss,
                grad_activations,
                grad_activations_bf16,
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
            let activations = decode_boundary_activations(
                &req.activations,
                &req.activations_bf16,
                expected_elems,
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
            let resolved_model =
                resolve_worker_safetensors_path(&req.model_path, &service.allowed_model_dirs)
                    .ok_or_else(|| {
                        Status::not_found(format!(
                            "Safetensors checkpoint '{}' not found in allowed worker directories",
                            req.model_path
                        ))
                    })?;
            let resolved_lora = if req.lora_path.trim().is_empty() {
                None
            } else {
                Some(
                    resolve_worker_safetensors_path(&req.lora_path, &service.allowed_model_dirs)
                        .ok_or_else(|| {
                            Status::not_found(format!(
                                "Safetensors LoRA '{}' not found in allowed worker directories",
                                req.lora_path
                            ))
                        })?,
                )
            };

            let (backend, device_label) = if let Some((cuda_backend, cuda_label)) =
                try_spawn_cuda_unet_helper(
                    &resolved_model,
                    resolved_lora.as_deref(),
                    req.lora_scale,
                    &req.neg_emb_f32,
                ) {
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
                        unet: Box::new(unet),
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
        self.authorize(&request)?;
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

                    let pred = unet.forward(&latent, req.timestep, neg_emb).map_err(|e| {
                        Status::internal(format!("Worker UNet forward failed: {e}"))
                    })?;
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

fn has_safetensors_extension(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

fn resolve_worker_safetensors_path(
    raw: &str,
    allowed_dirs: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }

    let raw_path = std::path::Path::new(trimmed);
    if raw_path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }

    let allowed_roots: Vec<std::path::PathBuf> = allowed_dirs
        .iter()
        .filter_map(|dir| std::fs::canonicalize(dir).ok().filter(|p| p.is_dir()))
        .collect();
    if allowed_roots.is_empty() {
        return None;
    }

    let validate_allowed = |candidate: &std::path::Path| -> Option<std::path::PathBuf> {
        let canon = std::fs::canonicalize(candidate).ok()?;
        if canon.is_file()
            && has_safetensors_extension(&canon)
            && allowed_roots.iter().any(|root| canon.starts_with(root))
        {
            Some(canon)
        } else {
            None
        }
    };

    if raw_path.is_absolute() {
        return validate_allowed(raw_path);
    }

    if raw_path.is_file() {
        if let Some(accepted) = validate_allowed(raw_path) {
            return Some(accepted);
        }
        return None;
    }

    for root in &allowed_roots {
        if let Some(accepted) = validate_allowed(&root.join(raw_path)) {
            return Some(accepted);
        }
    }

    if raw_path.components().count() == 1 {
        let file_name = raw_path.file_name()?;
        if has_safetensors_extension(std::path::Path::new(file_name)) {
            for root in &allowed_roots {
                if let Some(accepted) = validate_allowed(&root.join(file_name)) {
                    return Some(accepted);
                }
            }
        }
    }

    None
}

/// Client used by the coordinator to manage remote worker execution over gRPC.
#[derive(Clone)]
pub struct DistributedCoordinatorClient {
    client: DistributedTrainingServiceClient<Channel>,
    auth_token: Option<String>,
}

impl DistributedCoordinatorClient {
    pub async fn connect(addr: impl Into<String>) -> Result<Self, DistributedError> {
        let token = std::env::var("ZIGMA_RPC_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self::connect_with_auth(addr, token).await
    }

    pub async fn connect_with_auth(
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
            .http2_keep_alive_interval(Duration::from_secs(10))
            .keep_alive_timeout(Duration::from_secs(20))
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
        let normalized_token = auth_token.and_then(|t| {
            let trimmed = t.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        Ok(Self {
            client,
            auth_token: normalized_token,
        })
    }

    fn authorized_request<T>(&self, payload: T) -> Result<Request<T>, DistributedError> {
        let mut req = Request::new(payload);
        if let Some(ref token) = self.auth_token {
            let header: tonic::metadata::MetadataValue<tonic::metadata::Ascii> =
                format!("Bearer {token}")
                    .parse()
                    .map_err(|_| DistributedError::Session("invalid RPC bearer token".into()))?;
            req.metadata_mut().insert("authorization", header);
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
            &super::trainer::TrainerConfig {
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
        snapshot: Option<&super::checkpoint::WorkerSnapshot>,
        optimizer: &super::trainer::TrainerConfig,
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
        snapshot: Option<&super::checkpoint::WorkerSnapshot>,
        optimizer: &super::trainer::TrainerConfig,
        use_bf16_boundary: bool,
    ) -> Result<InitSessionResponse, DistributedError> {
        let config_json = serde_json::to_string(config)?;
        let optimizer_config_json = serde_json::to_string(optimizer)?;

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
                })?;
                let mut last_resp = self
                    .client
                    .init_training_session(req_weights)
                    .await?
                    .into_inner();

                // Phase 2: Stream optimizer_m and optimizer_v in <= 32 MiB chunks
                const MAX_CHUNK_FLOATS: usize = 8 * 1024 * 1024; // ~32 MiB per RPC
                let mut m_keys: Vec<&String> = snap.optimizer_m.keys().collect();
                m_keys.sort();
                let mut v_keys: Vec<&String> = snap.optimizer_v.keys().collect();
                v_keys.sort();

                type TensorMap = HashMap<String, Vec<f32>>;
                let mut chunks: Vec<(TensorMap, TensorMap)> = Vec::new();
                let mut cur_m = HashMap::new();
                let mut cur_floats = 0usize;
                for k in m_keys {
                    if let Some(vec) = snap.optimizer_m.get(k) {
                        if !cur_m.is_empty() && cur_floats + vec.len() > MAX_CHUNK_FLOATS {
                            chunks.push((std::mem::take(&mut cur_m), HashMap::new()));
                            cur_floats = 0;
                        }
                        cur_floats += vec.len();
                        cur_m.insert(k.clone(), vec.clone());
                    }
                }
                if !cur_m.is_empty() {
                    chunks.push((cur_m, HashMap::new()));
                }

                let mut cur_v = HashMap::new();
                cur_floats = 0;
                for k in v_keys {
                    if let Some(vec) = snap.optimizer_v.get(k) {
                        if !cur_v.is_empty() && cur_floats + vec.len() > MAX_CHUNK_FLOATS {
                            chunks.push((HashMap::new(), std::mem::take(&mut cur_v)));
                            cur_floats = 0;
                        }
                        cur_floats += vec.len();
                        cur_v.insert(k.clone(), vec.clone());
                    }
                }
                if !cur_v.is_empty() {
                    chunks.push((HashMap::new(), cur_v));
                }

                if chunks.is_empty() && snap.step > 0 {
                    chunks.push((HashMap::new(), HashMap::new()));
                }

                let total_chunks = chunks.len();
                for (idx, (m_part, v_part)) in chunks.into_iter().enumerate() {
                    let is_final = idx + 1 == total_chunks;
                    let part_snap = super::checkpoint::WorkerSnapshot {
                        version: snap.version,
                        step: if is_final { snap.step } else { 0 },
                        start_layer: snap.start_layer,
                        end_layer: snap.end_layer,
                        config: snap.config.clone(),
                        weights: HashMap::new(),
                        optimizer_m: m_part,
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
        let (activations_f32, activations_bf16, sent_wire_bytes) = if use_bf16 {
            let packed = pack_f32_to_bf16_bytes(&activations);
            let len = packed.len();
            (Vec::new(), packed, len)
        } else {
            let len = activations.len() * std::mem::size_of::<f32>();
            (activations, Vec::new(), len)
        };
        let req = self.authorized_request(PipelineStepRequest {
            session_id: session_id.to_string(),
            step,
            seq_len: seq_len as u32,
            hidden_dim: hidden_dim as u32,
            activations: activations_f32,
            activations_bf16,
            target_tokens,
            commit_update,
        })?;
        let resp = self.client.step_pipeline(req).await?.into_inner();
        if !resp.grad_activations.is_empty() && !resp.grad_activations_bf16.is_empty() {
            return Err(DistributedError::Session(
                "worker returned both f32 and bf16 boundary gradients".into(),
            ));
        }
        let (grad_activations, recv_wire_bytes) = if !resp.grad_activations_bf16.is_empty() {
            if !resp.grad_activations_bf16.len().is_multiple_of(2) {
                return Err(DistributedError::Session(
                    "worker returned odd-length bf16 boundary gradient buffer".into(),
                ));
            }
            let len = resp.grad_activations_bf16.len();
            (unpack_bf16_bytes_to_f32(&resp.grad_activations_bf16), len)
        } else {
            let len = resp.grad_activations.len() * std::mem::size_of::<f32>();
            (resp.grad_activations, len)
        };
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
        let req = self.authorized_request(TensorParallelMatmulRequest {
            session_id: session_id.to_string(),
            step,
            m: m as u32,
            k: k as u32,
            n: n as u32,
            row_start: row_start as u32,
            row_end: row_end as u32,
            input,
            weight_shard,
        })?;
        let response = self.client.tensor_parallel_matmul(req).await?.into_inner();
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
        let (activations_f32, activations_bf16) = if use_bf16 {
            (Vec::new(), pack_f32_to_bf16_bytes(&activations))
        } else {
            (activations, Vec::new())
        };
        let req = self.authorized_request(EvaluatePipelineRequest {
            session_id: session_id.to_string(),
            step,
            seq_len: seq_len as u32,
            hidden_dim: hidden_dim as u32,
            activations: activations_f32,
            target_tokens,
            activations_bf16,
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
        while let Some(chunk) = stream.message().await? {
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
                snapshot.reserve(chunk.total_size.min(64 * 1024 * 1024) as usize);
            }
            expected_offset = expected_offset
                .checked_add(chunk.data.len() as u64)
                .filter(|&off| off <= MAX_CHECKPOINT_STREAM_BYTES)
                .ok_or_else(|| {
                    DistributedError::Session("checkpoint stream exceeded size limit".into())
                })?;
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
        let req = self.authorized_request(InitDiffusionWorkerRequest {
            session_id: session_id.to_string(),
            model_path: model_path.to_string(),
            lora_path: lora_path.to_string(),
            lora_scale,
            neg_emb_f32,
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
}

fn validate_weights(
    expected: &HashMap<String, Vec<f32>>,
    weights: &HashMap<String, Vec<f32>>,
) -> Result<(), Status> {
    for (name, w) in expected {
        if weights
            .get(name)
            .is_none_or(|v| v.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(v))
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
    crate::compute::zig_kernels::pack_bf16_bytes(src)
}

/// Unpacks bf16 (u16) bytes back into f32 tensor slice on the receiving node.
#[inline]
pub fn unpack_bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    crate::compute::zig_kernels::unpack_bf16_bytes(bytes)
}

fn decode_boundary_activations(
    f32_vals: &[f32],
    bf16_bytes: &[u8],
    expected_elems: usize,
) -> Result<Vec<f32>, Status> {
    if !f32_vals.is_empty() && !bf16_bytes.is_empty() {
        return Err(Status::invalid_argument(
            "pipeline request cannot contain both f32 and bf16 boundary activations",
        ));
    }
    let activations = if !bf16_bytes.is_empty() {
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| Status::invalid_argument("bf16 tensor byte length overflow"))?;
        if bf16_bytes.len() != expected_bytes {
            return Err(Status::invalid_argument(
                "invalid bf16 pipeline activation byte length",
            ));
        }
        unpack_bf16_bytes_to_f32(bf16_bytes)
    } else {
        if f32_vals.len() != expected_elems {
            return Err(Status::invalid_argument(
                "invalid pipeline tensor dimensions, tokens, or values",
            ));
        }
        f32_vals.to_vec()
    };
    if !crate::compute::zig_kernels::check_finite_f32(&activations) {
        return Err(Status::invalid_argument(
            "non-finite pipeline boundary activations",
        ));
    }
    Ok(activations)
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
    async fn worker_bearer_auth_rejects_unauthenticated_and_accepts_valid_token() {
        use tonic::transport::Server;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("Bind ephemeral port");
        let local_addr = listener.local_addr().expect("Get local addr");
        drop(listener);

        let endpoint = format!("http://{local_addr}");
        let service = DistributedTrainingWorkerService::new("auth-test-node")
            .with_auth_token(Some("secret-token".into()));

        tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(DistributedTrainingServiceServer::new(service))
                .serve(local_addr)
                .await;
        });

        let mut unauth_client = None;
        for _ in 0..20 {
            tokio::time::sleep(tokio::time::Duration::from_millis(25)).await;
            if let Ok(c) = DistributedCoordinatorClient::connect_with_auth(&endpoint, None).await {
                unauth_client = Some(c);
                break;
            }
        }
        let mut unauth_client = unauth_client.expect("connect unauth client");
        let err = unauth_client.probe_worker().await.unwrap_err();
        assert!(
            matches!(err, DistributedError::Status(status) if status.code() == tonic::Code::Unauthenticated),
            "expected Unauthenticated without token"
        );

        let mut wrong_client =
            DistributedCoordinatorClient::connect_with_auth(&endpoint, Some("wrong-token".into()))
                .await
                .expect("connect wrong-token client");
        let err = wrong_client.probe_worker().await.unwrap_err();
        assert!(
            matches!(err, DistributedError::Status(status) if status.code() == tonic::Code::Unauthenticated),
            "expected Unauthenticated on wrong token"
        );

        let mut valid_client =
            DistributedCoordinatorClient::connect_with_auth(&endpoint, Some("secret-token".into()))
                .await
                .expect("connect valid-token client");
        let ok = valid_client
            .probe_worker()
            .await
            .expect("authenticated probe succeeds");
        assert_eq!(ok.node_id, "auth-test-node");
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
        assert!(
            resolve_worker_safetensors_path("../outside/escape.safetensors", &allowlist).is_none()
        );
        assert!(
            resolve_worker_safetensors_path(outside_file.to_str().unwrap(), &allowlist).is_none()
        );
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
                    burn::tensor::TensorData::new(
                        vec![1e25f32; norm_len[0] * norm_len[1]],
                        norm_len,
                    ),
                    &dev,
                )
                .require_grad(),
            );
            resident.model.params.insert(
                "lm_head".into(),
                burn::tensor::Tensor::from_data(
                    burn::tensor::TensorData::new(
                        vec![1e25f32; head_len[0] * head_len[1]],
                        head_len,
                    ),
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
}

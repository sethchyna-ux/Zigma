use super::DistributedError;
use crate::training::autodiff::IGNORE_INDEX;
use crate::training::model::{ParamMatrix, RmsNorm, TransformerBlock, TransformerConfig};
use crate::zgeneration::TensorWireDtype;
use std::collections::HashMap;
use std::sync::Arc;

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
    pub optimizer_config: crate::training::trainer::TrainerConfig,
    pub training_backend: String,
    pub gpu: Option<Arc<crate::compute::WgpuEngine>>,
    pub pending_gradients: HashMap<String, Vec<f32>>,
    pub pending_loss: f32,
    pub pending_steps: usize,
    pub pending_averaged: bool,
    pub use_bf16_boundary: bool,
    pub boundary_wire_dtype: TensorWireDtype,
    pub freeze_llm: bool,
    pub max_batch_size: usize,
    /// True after Phase-1 chunked resume weights upload until Phase-2 optimizer chunks finish.
    pub resume_pending: bool,
    /// Session peak learning rate preserved so `learning_rate == 0.0` restores peak rate rather than stale decayed rate.
    pub peak_learning_rate: f64,
    pub(super) resident: Option<crate::training::autodiff::DeviceResidentStage>,
    pub(super) native_resident: Option<crate::training::native_stage::NativeResidentStage>,
    force_resident: bool,
    pending_frozen: bool,
    pending_gradients_finite: Option<bool>,
    pending_grad_norm_sq: Option<f64>,
    seen_micro_batch_ids: std::collections::HashSet<u64>,
    last_micro_batch_id: Option<u64>,
    last_micro_batch_result: Option<(f32, Vec<f32>)>,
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
            optimizer_config: crate::training::trainer::TrainerConfig {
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
            boundary_wire_dtype: TensorWireDtype::TensorWireF32Le,
            freeze_llm: false,
            max_batch_size: 1,
            resume_pending: false,
            peak_learning_rate: learning_rate,
            resident: None,
            native_resident: None,
            force_resident: false,
            pending_frozen: false,
            pending_gradients_finite: None,
            pending_grad_norm_sq: None,
            seen_micro_batch_ids: std::collections::HashSet::new(),
            last_micro_batch_id: None,
            last_micro_batch_result: None,
        }
    }

    /// Checks whether a non-zero `micro_batch_id` was already processed in the current optimizer step.
    /// Returns `Ok(Some((loss, grads)))` if the most recent micro-batch is being idempotently retried,
    /// `Err(...)` if an older duplicate `micro_batch_id` arrived out of order, or `Ok(None)` for a fresh micro-batch.
    pub fn check_micro_batch_idempotency(
        &self,
        micro_batch_id: u64,
    ) -> Result<Option<(f32, Vec<f32>)>, DistributedError> {
        if micro_batch_id == 0 {
            return Ok(None);
        }
        if self.last_micro_batch_id == Some(micro_batch_id) {
            if let Some(ref cached) = self.last_micro_batch_result {
                return Ok(Some(cached.clone()));
            }
        }
        if self.seen_micro_batch_ids.contains(&micro_batch_id) {
            return Err(DistributedError::Session(format!(
                "duplicate micro_batch_id {micro_batch_id} in step {}; discard and replay step",
                self.step
            )));
        }
        Ok(None)
    }

    /// Records the result of a completed non-committed micro-batch for idempotent retry replay.
    pub fn record_micro_batch_result(&mut self, micro_batch_id: u64, loss: f32, grads: &[f32]) {
        if micro_batch_id == 0 {
            return;
        }
        self.seen_micro_batch_ids.insert(micro_batch_id);
        self.last_micro_batch_id = Some(micro_batch_id);
        self.last_micro_batch_result = Some((loss, grads.to_vec()));
    }

    pub fn with_device_resident(mut self, enabled: bool) -> Self {
        self.force_resident = enabled;
        if !enabled {
            self.resident = None;
            self.native_resident = None;
        }
        self
    }

    pub fn use_native_backend(&self) -> bool {
        if !crate::training::native_stage::is_native_gpu_compiled() {
            return false;
        }
        match self.training_backend.as_str() {
            "metal" => cfg!(has_native_metal),
            "native-cuda" => cfg!(has_native_cuda),
            "cuda" => cfg!(has_native_cuda),
            _ => false,
        }
    }

    pub fn is_device_resident(&self) -> bool {
        self.use_native_backend()
            || matches!(
                self.training_backend.as_str(),
                "wgpu" | "cuda" | "native-cuda" | "metal"
            )
            || self.force_resident
    }

    fn effective_base_device(&self) -> burn::tensor::Device {
        #[cfg(feature = "burn-cuda")]
        if self.training_backend == "cuda" {
            return burn::tensor::Device::cuda(0);
        }
        if matches!(self.training_backend.as_str(), "wgpu" | "cuda") {
            burn::tensor::Device::wgpu(Default::default())
        } else {
            burn::tensor::Device::flex()
        }
    }

    fn flush_device_memory(&self) {
        if self.native_resident.is_some() {
            return;
        }
        if let Some(ref resident) = self.resident {
            resident.flush_memory();
        } else if matches!(self.training_backend.as_str(), "wgpu" | "cuda") {
            let dev = self.effective_base_device();
            let _ = dev.sync();
            dev.memory_cleanup();
        }
        if let Some(ref wgpu_engine) = self.gpu {
            wgpu_engine.flush_and_reclaim();
        }
    }

    fn ensure_native_resident(
        &mut self,
    ) -> Result<&mut crate::training::native_stage::NativeResidentStage, DistributedError> {
        if self.native_resident.is_none() {
            let host_weights = self.export_host_weights();
            let native =
                crate::training::native_stage::NativeResidentStage::new_for_stage_with_batch(
                    &self.config,
                    &host_weights,
                    &self.optimizer_m,
                    &self.optimizer_v,
                    self.stage_start_layer..self.stage_end_layer,
                    false,
                    true,
                    self.optimizer_config.amp_fp16,
                    1,
                    self.max_batch_size.max(1),
                )
                .map_err(DistributedError::Worker)?;
            tracing::info!(
                session_id = %self.session_id,
                device = %native.device_info(),
                allocated_mib = native.allocated_bytes() / (1024 * 1024),
                stage_layers = self.stage_end_layer.saturating_sub(self.stage_start_layer),
                "Initialized native GPU Stage 2 worker"
            );
            self.native_resident = Some(native);
        }
        self.native_resident
            .as_mut()
            .ok_or_else(|| DistributedError::Worker("Missing native resident stage state".into()))
    }

    fn ensure_resident(
        &mut self,
    ) -> Result<&mut crate::training::autodiff::DeviceResidentStage, DistributedError> {
        if self.resident.is_none() {
            let host_weights = self.export_host_weights();
            let stage_layers = self.stage_end_layer.saturating_sub(self.stage_start_layer);
            let stage_floats: u64 = host_weights.values().map(|v| v.len() as u64).sum();
            // Reserve 4x FP32 (weights + AdamW m/v + pending grads) + 1.5 GiB driver/pool headroom.
            let weight_opt_mib = stage_floats.saturating_mul(16) / (1024 * 1024);
            let cap = crate::training::distributed::detect_local_worker_capability();
            let remaining_vram_mib = if cap.vram_bytes > 0 {
                let total_mib = cap.vram_bytes / (1024 * 1024);
                Some(total_mib.saturating_sub(1536u64.saturating_add(weight_opt_mib)))
            } else {
                None
            };
            let stage2_ckpt = crate::training::autodiff::should_enable_gradient_checkpointing(
                &self.config,
                stage_layers,
                true,
                remaining_vram_mib,
            );
            let resident =
                crate::training::autodiff::DeviceResidentStage::new_for_stage_with_checkpointing(
                    &self.config,
                    &host_weights,
                    &self.optimizer_m,
                    &self.optimizer_v,
                    self.effective_base_device(),
                    self.stage_start_layer..self.stage_end_layer,
                    false,
                    true,
                    stage2_ckpt,
                )
                .map_err(DistributedError::Worker)?;
            tracing::info!(
                session_id = %self.session_id,
                stage_layers,
                stage2_ckpt,
                remaining_vram_mib = ?remaining_vram_mib,
                "Initialized device-resident Stage 2 worker"
            );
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
        fn copy_checked(dst: &mut [f32], src: &[f32]) {
            if dst.len() == src.len() {
                dst.copy_from_slice(src);
            }
        }
        if let Some(w) = map.get("final_norm.gamma") {
            copy_checked(&mut self.final_norm.gamma.data, w);
        }
        if let Some(w) = map.get("lm_head") {
            copy_checked(&mut self.lm_head.data, w);
        }

        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let global_layer = self.stage_start_layer + idx;
            if let Some(w) = map.get(&format!("layer_{global_layer}.norm1.gamma")) {
                copy_checked(&mut layer.norm1.gamma.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_q")) {
                copy_checked(&mut layer.attn.w_q.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_k")) {
                copy_checked(&mut layer.attn.w_k.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_v")) {
                copy_checked(&mut layer.attn.w_v.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.attn.w_out")) {
                copy_checked(&mut layer.attn.w_out.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.norm2.gamma")) {
                copy_checked(&mut layer.norm2.gamma.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_gate")) {
                copy_checked(&mut layer.mlp.w_gate.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_up")) {
                copy_checked(&mut layer.mlp.w_up.data, w);
            }
            if let Some(w) = map.get(&format!("layer_{global_layer}.mlp.w_down")) {
                copy_checked(&mut layer.mlp.w_down.data, w);
            }
        }
    }

    /// Exports worker's stage layer weights and final parameters as a flat map.
    pub fn export_weights(&self) -> HashMap<String, Vec<f32>> {
        if let Some(ref native) = self.native_resident {
            if !native.host_synced {
                if let Ok(weights) = native.export_weights() {
                    return weights;
                }
            }
        }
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
        self.native_resident = None;
    }

    pub fn sync_host_from_device(&mut self) -> Result<(), DistributedError> {
        if self
            .native_resident
            .as_ref()
            .is_some_and(|native| !native.host_synced)
        {
            let (weights, (m, v)) = {
                let native = self.native_resident.as_ref().ok_or_else(|| {
                    DistributedError::Worker("Missing native resident stage state".into())
                })?;
                (
                    native.export_weights().map_err(DistributedError::Worker)?,
                    native
                        .export_optimizer_state()
                        .map_err(DistributedError::Worker)?,
                )
            };
            self.apply_host_weights(&weights);
            self.optimizer_m = m;
            self.optimizer_v = v;
            if let Some(ref mut native) = self.native_resident {
                native.host_synced = true;
            }
            return Ok(());
        }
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

    pub fn try_snapshot(
        &mut self,
    ) -> Result<crate::training::checkpoint::WorkerSnapshot, DistributedError> {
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

    pub(super) async fn step_async_with_commit_inner(
        &mut self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        commit_update: bool,
        activations_prevalidated: bool,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        let masked: Vec<i64> = target_tokens.iter().map(|&t| i64::from(t)).collect();
        let freeze = self.freeze_llm;
        self.step_async_masked_with_commit_inner(
            activations,
            &masked,
            seq_len,
            commit_update,
            freeze,
            activations_prevalidated,
        )
        .await
    }

    pub(super) async fn step_async_masked_with_commit_inner(
        &mut self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        commit_update: bool,
        freeze_weights: bool,
        activations_prevalidated: bool,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        self.step_async_batched_masked_with_commit_inner(
            activations,
            masked_targets,
            1,
            seq_len,
            commit_update,
            freeze_weights,
            activations_prevalidated,
            0,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn step_async_batched_masked_with_commit_inner(
        &mut self,
        activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        commit_update: bool,
        freeze_weights: bool,
        activations_prevalidated: bool,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(f32, Vec<f32>), DistributedError> {
        if self.pending_averaged {
            return Err(DistributedError::Session(
                "cannot accumulate micro-batches after prepare_pending_gradients until committed or discarded"
                    .into(),
            ));
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| DistributedError::Worker("training batch overflow".into()))?;
        let valid_targets = masked_targets
            .iter()
            .filter(|&&t| t != IGNORE_INDEX)
            .count();
        let bad_target = masked_targets
            .iter()
            .any(|&t| t != IGNORE_INDEX && (t < 0 || (t as usize) >= self.config.vocab_size));
        if batch_size == 0
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != total_tokens * self.config.d_model
            || masked_targets.len() != total_tokens
            || valid_targets == 0
            || bad_target
            || (!activations_prevalidated
                && !crate::compute::zig_kernels::check_finite_f32(activations))
        {
            return Err(DistributedError::Worker("invalid training batch".into()));
        }

        let effective_freeze = self.freeze_llm || freeze_weights;
        if self.pending_steps > 0 && self.pending_frozen != effective_freeze {
            return Err(DistributedError::Worker(
                "invalid training batch: cannot mix freeze_weights=true and false within one optimizer step"
                    .into(),
            ));
        }

        if self.use_native_backend() {
            let (loss_value, grad_activations) = {
                let native = self.ensure_native_resident()?;
                native
                    .forward_backward_stage2_batched(
                        activations,
                        masked_targets,
                        batch_size,
                        seq_len,
                        prefix_len,
                        vlm_grid,
                        !effective_freeze,
                    )
                    .map_err(DistributedError::Worker)?
            };
            if !loss_value.is_finite() {
                self.discard_pending_gradients();
                return Err(DistributedError::NonFinite(format!(
                    "worker computed non-finite loss ({loss_value})"
                )));
            }
            if !crate::compute::zig_kernels::check_finite_f32(&grad_activations) {
                self.discard_pending_gradients();
                return Err(DistributedError::NonFinite(
                    "worker computed non-finite boundary gradient".into(),
                ));
            }
            self.pending_loss += loss_value;
            self.pending_steps += 1;
            self.pending_frozen = effective_freeze;
            self.pending_gradients_finite = None;
            self.pending_grad_norm_sq = None;
            if commit_update {
                self.commit_pending_gradients()?;
            }
            return Ok((loss_value, grad_activations));
        }

        if self.is_device_resident() {
            self.ensure_resident()?;
            let (loss_detached, grad_input_tensor, step_grads) = {
                let resident = self.resident.as_ref().ok_or_else(|| {
                    DistributedError::Worker("Missing resident stage state".into())
                })?;
                let graph = &resident.model;
                let input = graph
                    .tensor(activations, total_tokens, self.config.d_model)
                    .require_grad();
                let hidden = if prefix_len > 0 || vlm_grid.is_some() {
                    if batch_size > 1 {
                        return Err(DistributedError::Worker(
                            "invalid training batch: Burn VLM prefix/2D-RoPE requires batch_size == 1 (use native GPU backend for batched VLM)"
                                .into(),
                        ));
                    }
                    graph.layers_prefix_vlm(
                        input.clone(),
                        self.stage_start_layer,
                        self.stage_end_layer,
                        prefix_len,
                        vlm_grid,
                    )
                } else {
                    graph.layers_batched(
                        input.clone(),
                        batch_size,
                        seq_len,
                        self.stage_start_layer,
                        self.stage_end_layer,
                    )
                };
                let (loss_detached, grad_input_tensor, step_grads) = graph
                    .head_loss_masked_backward_chunked(
                        hidden,
                        &input,
                        masked_targets,
                        !effective_freeze,
                        None,
                    )
                    .map_err(DistributedError::Worker)?;
                drop(input);
                (loss_detached, grad_input_tensor, step_grads)
            };

            // Combine scalar loss + boundary gradient into one GPU->CPU readback to avoid
            // two sequential device sync roundtrips per micro-batch.
            let grad_input_t = grad_input_tensor
                .ok_or_else(|| DistributedError::Worker("Missing boundary gradient".into()))?;
            let grad_elems = total_tokens
                .checked_mul(self.config.d_model)
                .ok_or_else(|| {
                    DistributedError::Worker("Boundary gradient size overflow".into())
                })?;
            let combined_readback = burn::tensor::Tensor::cat(
                vec![loss_detached, grad_input_t.reshape([grad_elems])],
                0,
            );
            let mut host_buf = crate::training::autodiff::values(combined_readback)
                .map_err(DistributedError::Worker)?;
            let Some(loss_value) = host_buf.first().copied() else {
                drop(step_grads);
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::Worker("Missing scalar loss".into()));
            };
            if !loss_value.is_finite() {
                drop(step_grads);
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::NonFinite(format!(
                    "worker computed non-finite loss ({loss_value})"
                )));
            }
            let grad_activations = host_buf.split_off(1);

            if !crate::compute::zig_kernels::check_finite_f32(&grad_activations) {
                drop(step_grads);
                self.discard_pending_gradients();
                self.flush_device_memory();
                return Err(DistributedError::NonFinite(
                    "worker computed non-finite boundary gradient".into(),
                ));
            }

            if !effective_freeze {
                if let Some(resident) = self.resident.as_mut() {
                    resident.accumulate_gradients(step_grads);
                    // Only force a synchronous mid-step pool flush when operating in tight-VRAM
                    // checkpointing mode; otherwise adamw_step reclaims periodically.
                    if resident
                        .model
                        .device
                        .gradient_checkpointing_strategy()
                        .is_some()
                    {
                        resident.flush_memory();
                    }
                }
            } else {
                drop(step_grads);
                if let Some(resident) = self.resident.as_ref() {
                    if resident
                        .model
                        .device
                        .gradient_checkpointing_strategy()
                        .is_some()
                    {
                        resident.flush_memory();
                    }
                }
            }
            self.pending_loss += loss_value;
            self.pending_steps += 1;
            self.pending_frozen = effective_freeze;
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
                .tensor(activations, total_tokens, self.config.d_model)
                .require_grad();
            let hidden = if prefix_len > 0 || vlm_grid.is_some() {
                if batch_size > 1 {
                    return Err(DistributedError::Worker(
                        "invalid training batch: CPU VLM prefix/2D-RoPE requires batch_size == 1"
                            .into(),
                    ));
                }
                graph.layers_prefix_vlm(
                    input.clone(),
                    self.stage_start_layer,
                    self.stage_end_layer,
                    prefix_len,
                    vlm_grid,
                )
            } else {
                graph.layers_batched(
                    input.clone(),
                    batch_size,
                    seq_len,
                    self.stage_start_layer,
                    self.stage_end_layer,
                )
            };
            let logits = graph.head(hidden);
            let loss = graph
                .loss_masked(logits, masked_targets)
                .map_err(DistributedError::Worker)?;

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

            let mut gradients = HashMap::new();
            if !effective_freeze {
                gradients.reserve(graph.params.len());
                for (name, tensor) in &graph.params {
                    if let Some(gradient) = tensor.grad_remove(&mut grads) {
                        gradients.insert(
                            name.clone(),
                            crate::training::autodiff::values(gradient)
                                .map_err(DistributedError::Worker)?,
                        );
                    }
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
        if !effective_freeze {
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
        }
        self.pending_loss += loss_value;
        self.pending_steps += 1;
        self.pending_frozen = effective_freeze;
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

    pub(super) fn evaluate_batch_inner(
        &self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        activations_prevalidated: bool,
    ) -> Result<f32, DistributedError> {
        let masked: Vec<i64> = target_tokens.iter().map(|&t| i64::from(t)).collect();
        self.evaluate_batch_masked_inner(activations, &masked, seq_len, activations_prevalidated)
    }

    pub(super) fn evaluate_batch_masked_inner(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        activations_prevalidated: bool,
    ) -> Result<f32, DistributedError> {
        self.evaluate_batch_batched_masked_inner(
            activations,
            masked_targets,
            1,
            seq_len,
            activations_prevalidated,
            0,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_batch_batched_masked_inner(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        activations_prevalidated: bool,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, DistributedError> {
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| DistributedError::Worker("evaluation batch overflow".into()))?;
        let valid_targets = masked_targets
            .iter()
            .filter(|&&t| t != IGNORE_INDEX)
            .count();
        let bad_target = masked_targets
            .iter()
            .any(|&t| t != IGNORE_INDEX && (t < 0 || (t as usize) >= self.config.vocab_size));
        if batch_size == 0
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != total_tokens * self.config.d_model
            || masked_targets.len() != total_tokens
            || valid_targets == 0
            || bad_target
            || (!activations_prevalidated
                && !crate::compute::zig_kernels::check_finite_f32(activations))
        {
            return Err(DistributedError::Worker("invalid evaluation batch".into()));
        }
        if let Some(ref native) = self.native_resident {
            return native
                .evaluate_stage_loss_masked_prefix_vlm_batched(
                    activations,
                    masked_targets,
                    batch_size,
                    seq_len,
                    prefix_len,
                    vlm_grid,
                )
                .map_err(DistributedError::Worker);
        }
        if let Some(ref resident) = self.resident {
            let res = if prefix_len > 0 || vlm_grid.is_some() {
                if batch_size > 1 {
                    return Err(DistributedError::Worker(
                        "Burn VLM evaluation with prefix/2D-RoPE requires batch_size == 1".into(),
                    ));
                }
                resident
                    .evaluate_stage_loss_masked_prefix_vlm(
                        activations,
                        masked_targets,
                        seq_len,
                        self.stage_start_layer,
                        self.stage_end_layer,
                        prefix_len,
                        vlm_grid,
                    )
                    .map_err(DistributedError::Worker)
            } else {
                resident
                    .evaluate_stage_loss_masked_batched(
                        activations,
                        masked_targets,
                        batch_size,
                        seq_len,
                        self.stage_start_layer,
                        self.stage_end_layer,
                    )
                    .map_err(DistributedError::Worker)
            };
            resident.flush_memory();
            return res;
        }
        if prefix_len > 0 || vlm_grid.is_some() {
            if batch_size > 1 {
                return Err(DistributedError::Worker(
                    "CPU VLM evaluation with prefix/2D-RoPE requires batch_size == 1".into(),
                ));
            }
            // Use DifferentiableModel on CPU Flex so VLM evaluation honors bidirectional prefix
            // attention and 2D spatial RoPE instead of silently falling back to causal 1D RoPE.
            let graph = crate::training::autodiff::DifferentiableModel::new_for_stage(
                &self.config,
                &self.export_host_weights(),
                burn::tensor::Device::flex(),
                self.stage_start_layer..self.stage_end_layer,
                false,
                true,
            )
            .map_err(DistributedError::Worker)?;
            let input = graph.tensor(activations, seq_len, self.config.d_model).detach();
            let hidden = graph
                .layers_prefix_vlm(
                    input,
                    self.stage_start_layer,
                    self.stage_end_layer,
                    prefix_len,
                    vlm_grid,
                )
                .detach();
            let logits = graph.head(hidden).detach();
            let loss = graph
                .loss_masked(logits, masked_targets)
                .map_err(DistributedError::Worker)?;
            let val = crate::training::autodiff::values(loss.detach())
                .map_err(DistributedError::Worker)?
                .first()
                .copied()
                .ok_or_else(|| DistributedError::Worker("Missing scalar eval loss".into()))?;
            if !val.is_finite() {
                return Err(DistributedError::NonFinite(format!(
                    "worker evaluated non-finite VLM loss ({val})"
                )));
            }
            return Ok(val);
        }
        let d_model = self.config.d_model;
        let vocab = self.config.vocab_size;
        let mut hidden = Vec::with_capacity(activations.len());
        let seq_stride = seq_len * d_model;
        for b in 0..batch_size {
            let mut h = activations[b * seq_stride..(b + 1) * seq_stride].to_vec();
            for layer in &self.layers {
                h = layer.forward(&h, seq_len);
            }
            hidden.extend_from_slice(&h);
        }
        let normalized = self.final_norm.forward(&hidden, total_tokens);
        let mut logits = vec![0.0f32; vocab];
        let mut loss = 0.0f32;
        for (row, &target) in masked_targets.iter().enumerate() {
            if target == IGNORE_INDEX {
                continue;
            }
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
        Ok(loss / valid_targets as f32)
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
        if self.freeze_llm || self.pending_frozen {
            self.pending_averaged = true;
            self.pending_gradients_finite = Some(true);
            self.pending_grad_norm_sq = Some(0.0);
            return Ok(PreparedPipelineGradients {
                grad_norm_sq: 0.0,
                gradients_finite: true,
                pending_steps: self.pending_steps,
                mean_loss: self.pending_loss / divisor,
            });
        }
        if let Some(ref mut native) = self.native_resident {
            if !self.pending_averaged {
                if self.pending_steps > 1 {
                    native
                        .average_pending_gradients(divisor)
                        .map_err(DistributedError::Worker)?;
                }
                self.pending_averaged = true;
                self.pending_gradients_finite = None;
                self.pending_grad_norm_sq = None;
            }
            let (gradients_finite, grad_norm_sq) =
                match (self.pending_gradients_finite, self.pending_grad_norm_sq) {
                    (Some(finite), Some(norm_sq)) => (finite, norm_sq),
                    _ => {
                        let (finite, norm_sq) = native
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
        if let Some(ref mut native) = self.native_resident {
            native.clear_pending_gradients();
        }
        if let Some(ref mut resident) = self.resident {
            resident.clear_pending_gradients();
        }
        self.pending_loss = 0.0;
        self.pending_steps = 0;
        self.pending_averaged = false;
        self.pending_frozen = false;
        self.pending_gradients_finite = None;
        self.pending_grad_norm_sq = None;
        self.seen_micro_batch_ids.clear();
        self.last_micro_batch_id = None;
        self.last_micro_batch_result = None;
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
        if let Some(scale) = external_scale {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(DistributedError::Worker(format!(
                    "invalid global gradient clip scale {scale}"
                )));
            }
        }
        let divisor = self.pending_steps as f32;
        if self.freeze_llm || self.pending_frozen {
            self.step += 1;
            let loss = self.pending_loss / divisor;
            self.discard_pending_gradients();
            return Ok(loss);
        }
        if self.native_resident.is_some() {
            if !self.pending_averaged {
                if self.pending_steps > 1 {
                    if let Some(ref mut native) = self.native_resident {
                        native
                            .average_pending_gradients(divisor)
                            .map_err(DistributedError::Worker)?;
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
                        let native = self.native_resident.as_ref().ok_or_else(|| {
                            DistributedError::Worker("Missing native resident stage state".into())
                        })?;
                        let (finite, norm_sq) = native
                            .pending_grad_norm_sq_checked()
                            .map_err(DistributedError::Worker)?;
                        self.pending_gradients_finite = Some(finite);
                        self.pending_grad_norm_sq = Some(norm_sq);
                        (finite, norm_sq)
                    }
                };
            if !gradients_finite || !grad_norm_sq.is_finite() {
                self.discard_pending_gradients();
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
                let native = self.native_resident.as_mut().ok_or_else(|| {
                    DistributedError::Worker("Missing native resident stage state".into())
                })?;
                native
                    .adamw_step(&self.optimizer_config, self.step, scale)
                    .map_err(DistributedError::Worker)?;
            }
            self.step += 1;
            let loss = self.pending_loss / divisor;
            self.discard_pending_gradients();
            return Ok(loss);
        }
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
            self.pending_gradients_finite = None;
            self.pending_grad_norm_sq = None;
        }
        let (gradients_finite, grad_norm_sq) =
            match (self.pending_gradients_finite, self.pending_grad_norm_sq) {
                (Some(finite), Some(norm_sq)) => (finite, norm_sq),
                _ => match crate::training::autodiff::checked_grad_norm_sq(&self.pending_gradients)
                {
                    Some(norm_sq) if norm_sq.is_finite() => {
                        self.pending_gradients_finite = Some(true);
                        self.pending_grad_norm_sq = Some(norm_sq);
                        (true, norm_sq)
                    }
                    _ => {
                        self.pending_gradients_finite = Some(false);
                        self.pending_grad_norm_sq = Some(f64::NAN);
                        (false, f64::NAN)
                    }
                },
            };
        if !gradients_finite || !grad_norm_sq.is_finite() {
            self.discard_pending_gradients();
            return Err(DistributedError::NonFinite(
                "worker computed non-finite parameter gradients".into(),
            ));
        }
        match external_scale {
            Some(scale) => {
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

    pub fn snapshot(&self) -> crate::training::checkpoint::WorkerSnapshot {
        let (weights, optimizer_m, optimizer_v) = if let Some(ref native) = self.native_resident {
            if !native.host_synced {
                match (native.export_weights(), native.export_optimizer_state()) {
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
        } else if let Some(ref resident) = self.resident {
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
        crate::training::checkpoint::WorkerSnapshot {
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
        let had_native = self.native_resident.take().is_some();
        let had_resident = self.resident.take().is_some() || had_native;
        if !had_resident && matches!(self.training_backend.as_str(), "wgpu" | "cuda") {
            let dev = self.effective_base_device();
            let _ = dev.sync();
            dev.memory_cleanup();
        }
        if let Some(ref gpu) = self.gpu {
            gpu.flush_and_reclaim();
        }
    }
}

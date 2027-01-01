use super::{DistributedCoordinatorClient, DistributedError};
use crate::training::autodiff::{
    adamw, checked_grad_norm_sq, compute_grad_clip_scale, scale_gradients, values,
    DeviceResidentStage, DifferentiableModel, Weights,
};
use crate::training::trainer::TrainerConfig;
use crate::training::vision::{
    build_vlm_masked_targets, DeviceResidentVisionEncoder, VisionEncoderModel, VlmMicroBatch,
};
use crate::zgeneration::TensorWireDtype;
use burn::tensor::Tensor;
use std::collections::HashMap;

/// Configuration for one distributed Vision-Language pipeline optimizer step.
pub struct DistributedVlmStepConfig<'a> {
    pub session_id: &'a str,
    pub split_layer: usize,
    pub trainer_cfg: &'a TrainerConfig,
    pub vision_lr: Option<f64>,
    pub llm_lr: Option<f64>,
    pub step: usize,
    pub freeze_llm: bool,
    pub wire_dtype: TensorWireDtype,
}

/// Metrics returned by a completed distributed VLM pipeline step.
#[derive(Debug, Clone, Copy)]
pub struct DistributedVlmStepOutcome {
    pub loss: f32,
    pub global_grad_norm: f64,
    pub sent_wire_bytes: usize,
    pub recv_wire_bytes: usize,
    pub rpc_ms: f64,
}

fn build_lr_cfg(base: &TrainerConfig, lr_override: Option<f64>) -> Result<TrainerConfig, String> {
    let mut cfg = base.clone();
    if let Some(lr) = lr_override {
        if !lr.is_finite() || lr <= 0.0 {
            return Err("Learning rate override must be finite and greater than 0".to_string());
        }
        cfg.learning_rate = lr;
    }
    Ok(cfg)
}

fn accumulate_grad_map(dst: &mut Weights, src: &Weights, label: &str) -> Result<(), String> {
    for (name, grad) in src {
        if !crate::compute::zig_kernels::check_grad_sq_finite_f32(grad) {
            return Err(format!(
                "Non-finite gradient detected in {label} parameter {name}; step aborted"
            ));
        }
        match dst.get_mut(name) {
            Some(acc) => {
                if acc.len() != grad.len() {
                    return Err(format!(
                        "Gradient length mismatch for {label} parameter {name}"
                    ));
                }
                for (a, &g) in acc.iter_mut().zip(grad.iter()) {
                    *a += g;
                }
            }
            None => {
                dst.insert(name.clone(), grad.clone());
            }
        }
    }
    Ok(())
}

/// Executes one gradient-accumulated distributed Vision-Language step across Coordinator
/// (`VisionEncoderModel` + LLM Stage 1) and Worker (LLM Stage 2 + LM head + masked CE loss).
///
/// Even when `cfg.freeze_llm` is `true`, LLM Stage 1 still propagates input gradients
/// (`d_input[0..num_patches]`) backward into `mm_proj_1/2` and `VisionEncoderModel` while
/// leaving Stage 1 and Stage 2 LLM weights & optimizer moments completely untouched.
#[allow(clippy::too_many_arguments)]
pub async fn distributed_vision_train_step_accumulated(
    client: &mut DistributedCoordinatorClient,
    vision_model: &mut VisionEncoderModel,
    llm_stage1: &mut DifferentiableModel,
    vision_weights: &mut Weights,
    vision_m: &mut Weights,
    vision_v: &mut Weights,
    llm_weights: &mut Weights,
    llm_m: &mut Weights,
    llm_v: &mut Weights,
    batches: &[VlmMicroBatch<'_>],
    cfg: &DistributedVlmStepConfig<'_>,
) -> Result<DistributedVlmStepOutcome, String> {
    if batches.is_empty() {
        return Err("Distributed VLM step requires at least one micro-batch".into());
    }
    if cfg.split_layer == 0 || cfg.split_layer >= llm_stage1.config.num_layers {
        return Err(format!(
            "Invalid VLM split_layer {} for {}-layer LLM",
            cfg.split_layer, llm_stage1.config.num_layers
        ));
    }

    let vision_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.vision_lr)?;
    let llm_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.llm_lr)?;
    let n_patches = vision_model.config.num_patches();
    let d_model = llm_stage1.config.d_model;

    let mut acc_v_grads = Weights::with_capacity(vision_model.params.len());
    let mut acc_l_grads = Weights::new();
    let mut loss_sum = 0.0f64;
    let mut sent_wire_bytes = 0usize;
    let mut recv_wire_bytes = 0usize;
    let mut rpc_ms = 0.0f64;

    let rpc_step = cfg.step as u64;

    for batch in batches {
        if batch.caption_tokens.len() < 2 {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err("Caption must tokenize to at least 2 tokens".into());
        }
        let max_text = llm_stage1.config.max_seq_len.saturating_sub(n_patches);
        if max_text < 2 {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(format!(
                "max_seq_len ({}) is too small for {n_patches} visual patches",
                llm_stage1.config.max_seq_len
            ));
        }
        let usable = batch.caption_tokens.len().min(max_text + 1);
        let input_tokens = &batch.caption_tokens[..usable - 1];
        let target_tokens = &batch.caption_tokens[1..usable];
        let total_seq = n_patches + input_tokens.len();

        let visual_embeds = match vision_model.encode_patches(batch.patches) {
            Ok(v) => v,
            Err(err) => {
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err);
            }
        };
        let text_embeds = llm_stage1.embeddings(input_tokens);
        let combined = Tensor::cat(vec![visual_embeds, text_embeds], 0);
        let grid_size = vision_model.config.grid_size();
        let hidden =
            llm_stage1.layers_prefix_vlm(combined, 0, cfg.split_layer, n_patches, Some(grid_size));
        let boundary = match values(hidden.clone()) {
            Ok(b) => b,
            Err(err) => {
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err);
            }
        };

        let masked_targets =
            build_vlm_masked_targets(n_patches, target_tokens, batch.prompt_mask_len);

        let rpc_started = std::time::Instant::now();
        let rpc_res = client
            .step_pipeline_vlm_masked(
                cfg.session_id,
                rpc_step,
                total_seq,
                d_model,
                boundary,
                masked_targets,
                false,
                cfg.freeze_llm,
                cfg.wire_dtype,
                n_patches,
                Some(grid_size),
            )
            .await;
        rpc_ms += rpc_started.elapsed().as_secs_f64() * 1000.0;

        let (loss_val, grad_boundary, sent_b, recv_b) = match rpc_res {
            Ok(tuple) => tuple,
            Err(err) => {
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err.to_string());
            }
        };
        sent_wire_bytes = sent_wire_bytes.saturating_add(sent_b);
        recv_wire_bytes = recv_wire_bytes.saturating_add(recv_b);

        if !loss_val.is_finite()
            || grad_boundary.len() != total_seq * d_model
            || !crate::compute::zig_kernels::check_finite_f32(&grad_boundary)
        {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err("Worker returned non-finite VLM loss or boundary gradient".into());
        }
        loss_sum += f64::from(loss_val);

        let upstream = llm_stage1.tensor(&grad_boundary, total_seq, d_model);
        let mut grads = (hidden * upstream).sum().backward();

        let mut v_grads = Weights::with_capacity(vision_model.params.len());
        for (name, tensor) in &vision_model.params {
            if let Some(g) = tensor.grad_remove(&mut grads) {
                match values(g) {
                    Ok(vec) => {
                        v_grads.insert(name.clone(), vec);
                    }
                    Err(err) => {
                        drop(grads);
                        let _ = client
                            .discard_pipeline_gradients(cfg.session_id, rpc_step)
                            .await;
                        return Err(err);
                    }
                }
            }
        }
        let mut l_grads = Weights::new();
        if !cfg.freeze_llm {
            for (name, tensor) in &llm_stage1.params {
                if let Some(g) = tensor.grad_remove(&mut grads) {
                    match values(g) {
                        Ok(vec) => {
                            l_grads.insert(name.clone(), vec);
                        }
                        Err(err) => {
                            drop(grads);
                            let _ = client
                                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                                .await;
                            return Err(err);
                        }
                    }
                }
            }
        }
        drop(grads);

        if let Err(err) = accumulate_grad_map(&mut acc_v_grads, &v_grads, "vision") {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(err);
        }
        if !cfg.freeze_llm && !l_grads.is_empty() {
            if let Err(err) = accumulate_grad_map(&mut acc_l_grads, &l_grads, "llm_stage1") {
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err);
            }
        }
    }

    let inv_micro = 1.0f32 / batches.len() as f32;
    scale_gradients(&mut acc_v_grads, inv_micro);
    scale_gradients(&mut acc_l_grads, inv_micro);

    let v_norm_sq = match checked_grad_norm_sq(&acc_v_grads) {
        Some(n) => n,
        None => {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(
                "Non-finite VLM vision gradient detected; step aborted without mutating weights"
                    .into(),
            );
        }
    };
    let l1_norm_sq = if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        match checked_grad_norm_sq(&acc_l_grads) {
            Some(n) => n,
            None => {
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err("Non-finite VLM LLM stage-1 gradient detected; step aborted".into());
            }
        }
    } else {
        0.0
    };

    let prep = match client
        .prepare_pipeline_commit(cfg.session_id, rpc_step)
        .await
    {
        Ok(p) => p,
        Err(err) => {
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(err.to_string());
        }
    };
    if prep.pending_steps as usize != batches.len() {
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err(format!(
            "worker pending VLM micro-batch count {} != expected {}",
            prep.pending_steps,
            batches.len()
        ));
    }
    if !prep.gradients_finite || !prep.grad_norm_sq.is_finite() || !prep.mean_loss.is_finite() {
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err("Worker reported non-finite VLM Stage 2 gradients before commit".into());
    }

    let l2_norm_sq = if cfg.freeze_llm {
        0.0
    } else {
        prep.grad_norm_sq
    };
    let global_norm = (v_norm_sq + l1_norm_sq + l2_norm_sq).sqrt();
    if !global_norm.is_finite() {
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err("Non-finite global distributed VLM gradient norm".into());
    }

    let clip_scale = compute_grad_clip_scale(global_norm, cfg.trainer_cfg.grad_clip_norm);
    scale_gradients(&mut acc_v_grads, clip_scale);
    scale_gradients(&mut acc_l_grads, clip_scale);

    let commit_lr = if cfg.freeze_llm {
        cfg.trainer_cfg.learning_rate
    } else {
        llm_cfg.learning_rate
    };
    if let Err(err) = client
        .commit_pipeline_gradients_with_scale(cfg.session_id, rpc_step, commit_lr, clip_scale)
        .await
    {
        return Err(match err {
            DistributedError::NonFinite(msg) => format!("NON_FINITE worker commit: {msg}"),
            other => other.to_string(),
        });
    }

    adamw(
        vision_weights,
        &acc_v_grads,
        vision_m,
        vision_v,
        &vision_cfg,
        cfg.step,
    )?;
    vision_model.update_weights(vision_weights, true)?;

    if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        adamw(llm_weights, &acc_l_grads, llm_m, llm_v, &llm_cfg, cfg.step)?;
        llm_stage1.update_weights(llm_weights)?;
    }

    Ok(DistributedVlmStepOutcome {
        loss: (loss_sum / batches.len() as f64) as f32,
        global_grad_norm: global_norm,
        sent_wire_bytes,
        recv_wire_bytes,
        rpc_ms,
    })
}

/// GPU-resident distributed Vision-Language training step.
///
/// Keeps `VisionEncoderModel` and LLM Stage-1 weights, AdamW moments, and accumulated
/// gradients completely on-device (eliminating ~125 per-step GPU→CPU gradient readbacks,
/// CPU AdamW passes, and CPU→GPU weight re-uploads), and overlaps worker `prepare_pipeline_commit`
/// with local GPU gradient-norm reduction.
#[allow(clippy::too_many_arguments)]
pub async fn distributed_vision_train_step_resident(
    client: &mut DistributedCoordinatorClient,
    vision_stage: &mut DeviceResidentVisionEncoder,
    llm_stage1: &mut DeviceResidentStage,
    batches: &[VlmMicroBatch<'_>],
    cfg: &DistributedVlmStepConfig<'_>,
) -> Result<DistributedVlmStepOutcome, String> {
    if batches.is_empty() {
        return Err("Distributed VLM step requires at least one micro-batch".into());
    }
    if cfg.split_layer == 0 || cfg.split_layer >= llm_stage1.model.config.num_layers {
        return Err(format!(
            "Invalid VLM split_layer {} for {}-layer LLM",
            cfg.split_layer, llm_stage1.model.config.num_layers
        ));
    }

    let vision_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.vision_lr)?;
    let llm_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.llm_lr)?;
    let n_patches = vision_stage.model.config.num_patches();
    let d_model = llm_stage1.model.config.d_model;
    let grid_size = vision_stage.model.config.grid_size();

    vision_stage.clear_pending_gradients();
    llm_stage1.clear_pending_gradients();

    let mut loss_sum = 0.0f64;
    let mut sent_wire_bytes = 0usize;
    let mut recv_wire_bytes = 0usize;
    let mut rpc_ms = 0.0f64;
    let rpc_step = cfg.step as u64;

    for batch in batches {
        if batch.caption_tokens.len() < 2 {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err("Caption must tokenize to at least 2 tokens".into());
        }
        let max_text = llm_stage1
            .model
            .config
            .max_seq_len
            .saturating_sub(n_patches);
        if max_text < 2 {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(format!(
                "max_seq_len ({}) is too small for {n_patches} visual patches",
                llm_stage1.model.config.max_seq_len
            ));
        }
        let usable = batch.caption_tokens.len().min(max_text + 1);
        let input_tokens = &batch.caption_tokens[..usable - 1];
        let target_tokens = &batch.caption_tokens[1..usable];
        let total_seq = n_patches + input_tokens.len();

        let visual_embeds = match vision_stage.model.encode_patches(batch.patches) {
            Ok(v) => v,
            Err(err) => {
                vision_stage.clear_pending_gradients();
                llm_stage1.clear_pending_gradients();
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err);
            }
        };
        let text_embeds = llm_stage1.model.embeddings(input_tokens);
        let combined = Tensor::cat(vec![visual_embeds, text_embeds], 0);
        let hidden = llm_stage1.model.layers_prefix_vlm(
            combined,
            0,
            cfg.split_layer,
            n_patches,
            Some(grid_size),
        );
        let boundary = match values(hidden.clone()) {
            Ok(b) => b,
            Err(err) => {
                vision_stage.clear_pending_gradients();
                llm_stage1.clear_pending_gradients();
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err);
            }
        };

        let masked_targets =
            build_vlm_masked_targets(n_patches, target_tokens, batch.prompt_mask_len);

        let rpc_started = std::time::Instant::now();
        let rpc_res = client
            .step_pipeline_vlm_masked(
                cfg.session_id,
                rpc_step,
                total_seq,
                d_model,
                boundary,
                masked_targets,
                false,
                cfg.freeze_llm,
                cfg.wire_dtype,
                n_patches,
                Some(grid_size),
            )
            .await;
        rpc_ms += rpc_started.elapsed().as_secs_f64() * 1000.0;

        let (loss_val, grad_boundary, sent_b, recv_b) = match rpc_res {
            Ok(tuple) => tuple,
            Err(err) => {
                vision_stage.clear_pending_gradients();
                llm_stage1.clear_pending_gradients();
                let _ = client
                    .discard_pipeline_gradients(cfg.session_id, rpc_step)
                    .await;
                return Err(err.to_string());
            }
        };
        sent_wire_bytes = sent_wire_bytes.saturating_add(sent_b);
        recv_wire_bytes = recv_wire_bytes.saturating_add(recv_b);

        if !loss_val.is_finite()
            || grad_boundary.len() != total_seq * d_model
            || !crate::compute::zig_kernels::check_finite_f32(&grad_boundary)
        {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err("Worker returned non-finite VLM loss or boundary gradient".into());
        }
        loss_sum += f64::from(loss_val);

        let upstream = llm_stage1.model.tensor(&grad_boundary, total_seq, d_model);
        let mut grads = (hidden * upstream).sum().backward();

        let mut v_step_grads = HashMap::with_capacity(vision_stage.model.params.len());
        for (name, tensor) in &vision_stage.model.params {
            if let Some(g) = tensor.grad_remove(&mut grads) {
                v_step_grads.insert(name.clone(), g);
            }
        }
        let mut l_step_grads = HashMap::new();
        if !cfg.freeze_llm {
            l_step_grads.reserve(llm_stage1.model.params.len());
            for (name, tensor) in &llm_stage1.model.params {
                if let Some(g) = tensor.grad_remove(&mut grads) {
                    l_step_grads.insert(name.clone(), g);
                }
            }
        }
        drop(grads);

        vision_stage.accumulate_gradients(v_step_grads);
        if !cfg.freeze_llm && !l_step_grads.is_empty() {
            llm_stage1.accumulate_gradients(l_step_grads);
        }
        if llm_stage1
            .model
            .device
            .gradient_checkpointing_strategy()
            .is_some()
        {
            vision_stage.flush_memory();
        }
    }

    let divisor = batches.len() as f32;
    vision_stage.average_pending_gradients(divisor);
    if !cfg.freeze_llm {
        llm_stage1.average_pending_gradients(divisor);
    }

    // Spawn worker prepare_pipeline_commit RPC on its own task so network I/O truly overlaps
    // synchronous local GPU grad-norm reduction.
    let mut prep_client = client.clone();
    let prep_session_id = cfg.session_id.to_string();
    let prep_handle = tokio::spawn(async move {
        prep_client
            .prepare_pipeline_commit(&prep_session_id, rpc_step)
            .await
    });
    let v_norm_res = vision_stage.pending_grad_norm_sq_checked();
    let l1_norm_res = if !cfg.freeze_llm && !llm_stage1.pending_gradients.is_empty() {
        llm_stage1.pending_grad_norm_sq_checked()
    } else {
        Ok((true, 0.0))
    };
    let prep_res = match prep_handle.await {
        Ok(res) => res,
        Err(err) => {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(format!("worker prepare VLM commit task failed: {err}"));
        }
    };

    let (v_finite, v_norm_sq) = match v_norm_res {
        Ok(pair) => pair,
        Err(err) => {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(err);
        }
    };
    if !v_finite || !v_norm_sq.is_finite() {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err(
            "Non-finite VLM vision gradient detected; step aborted without mutating weights".into(),
        );
    }

    let (l1_finite, l1_norm_sq) = match l1_norm_res {
        Ok(pair) => pair,
        Err(err) => {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(err);
        }
    };
    if !l1_finite || !l1_norm_sq.is_finite() {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err("Non-finite VLM LLM stage-1 gradient detected; step aborted".into());
    }

    let prep = match prep_res {
        Ok(p) => p,
        Err(err) => {
            vision_stage.clear_pending_gradients();
            llm_stage1.clear_pending_gradients();
            let _ = client
                .discard_pipeline_gradients(cfg.session_id, rpc_step)
                .await;
            return Err(err.to_string());
        }
    };
    if prep.pending_steps as usize != batches.len() {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err(format!(
            "worker pending VLM micro-batch count {} != expected {}",
            prep.pending_steps,
            batches.len()
        ));
    }
    if !prep.gradients_finite || !prep.grad_norm_sq.is_finite() || !prep.mean_loss.is_finite() {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err("Worker reported non-finite VLM Stage 2 gradients before commit".into());
    }

    let l2_norm_sq = if cfg.freeze_llm {
        0.0
    } else {
        prep.grad_norm_sq
    };
    let global_norm = (v_norm_sq + l1_norm_sq + l2_norm_sq).sqrt();
    if !global_norm.is_finite() {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err("Non-finite global distributed VLM gradient norm".into());
    }

    let clip_scale = compute_grad_clip_scale(global_norm, cfg.trainer_cfg.grad_clip_norm);
    let commit_lr = if cfg.freeze_llm {
        cfg.trainer_cfg.learning_rate
    } else {
        llm_cfg.learning_rate
    };
    // Validate local optimizer parameters BEFORE committing the remote worker to avoid split-brain updates.
    if !commit_lr.is_finite()
        || commit_lr <= 0.0
        || !vision_cfg.learning_rate.is_finite()
        || vision_cfg.learning_rate <= 0.0
        || !clip_scale.is_finite()
        || clip_scale <= 0.0
    {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        let _ = client
            .discard_pipeline_gradients(cfg.session_id, rpc_step)
            .await;
        return Err(format!(
            "Invalid VLM optimizer commit parameters (vision_lr={}, commit_lr={}, clip_scale={})",
            vision_cfg.learning_rate, commit_lr, clip_scale
        ));
    }
    if let Err(err) = client
        .commit_pipeline_gradients_with_scale(cfg.session_id, rpc_step, commit_lr, clip_scale)
        .await
    {
        vision_stage.clear_pending_gradients();
        llm_stage1.clear_pending_gradients();
        return Err(match err {
            DistributedError::NonFinite(msg) => format!("NON_FINITE worker commit: {msg}"),
            other => other.to_string(),
        });
    }

    vision_stage.adamw_step(&vision_cfg, cfg.step, clip_scale)?;
    if !cfg.freeze_llm && !llm_stage1.pending_gradients.is_empty() {
        llm_stage1.adamw_step(&llm_cfg, cfg.step, clip_scale)?;
    }
    vision_stage.flush_memory();

    Ok(DistributedVlmStepOutcome {
        loss: (loss_sum / batches.len() as f64) as f32,
        global_grad_norm: global_norm,
        sent_wire_bytes,
        recv_wire_bytes,
        rpc_ms,
    })
}

/// Evaluates cross-entropy loss on a distributed VLM stage split without mutating state.
#[allow(clippy::too_many_arguments)]
pub async fn distributed_vision_eval_loss(
    client: &mut DistributedCoordinatorClient,
    session_id: &str,
    step: u64,
    split_layer: usize,
    vision_model: &VisionEncoderModel,
    llm_stage1: &DifferentiableModel,
    patches: &[f32],
    caption_tokens: &[u32],
    prompt_mask_len: usize,
    wire_dtype: TensorWireDtype,
) -> Result<f32, String> {
    if caption_tokens.len() < 2 {
        return Err("Caption must tokenize to at least 2 tokens".into());
    }
    let n_patches = vision_model.config.num_patches();
    let max_text = llm_stage1.config.max_seq_len.saturating_sub(n_patches);
    if max_text < 2 {
        return Err("max_seq_len too small for visual patches".into());
    }
    let usable = caption_tokens.len().min(max_text + 1);
    let input_tokens = &caption_tokens[..usable - 1];
    let target_tokens = &caption_tokens[1..usable];
    let total_seq = n_patches + input_tokens.len();

    let visual_embeds = vision_model.encode_patches(patches)?.detach();
    let text_embeds = llm_stage1.embeddings(input_tokens).detach();
    let combined = Tensor::cat(vec![visual_embeds, text_embeds], 0).detach();
    let grid_size = vision_model.config.grid_size();
    let hidden = llm_stage1
        .layers_prefix_vlm(combined, 0, split_layer, n_patches, Some(grid_size))
        .detach();
    let boundary = values(hidden)?;
    // Explicitly release transient autodiff/WGPU eval buffers between validation samples.
    let _ = llm_stage1.device.sync();
    llm_stage1.device.memory_cleanup();
    let masked_targets = build_vlm_masked_targets(n_patches, target_tokens, prompt_mask_len);

    client
        .evaluate_pipeline_vlm_masked(
            session_id,
            step,
            total_seq,
            llm_stage1.config.d_model,
            boundary,
            masked_targets,
            wire_dtype,
            n_patches,
            Some(grid_size),
        )
        .await
        .map_err(|e| e.to_string())
}

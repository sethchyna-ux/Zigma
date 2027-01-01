use crate::args::Args;
use crate::commands::plan::{planned_layer_split, validate_plan_link_budget};
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use zigma_core::compute::{MultiGpuExecutionPlan, SplitMode};
use zigma_core::training::{
    autodiff, boundary_dtype_label, parse_boundary_dtype, DistributedCoordinatorClient,
    DistributedError, DistributedTrainingSpec, FailureKind, NativeResidentStage,
    NativeStage1Ticket, NodeHardwareProfile, TokenStream, Trainer, TrainerConfig,
    TransformerConfig, Weights,
};
use zigma_core::zgeneration::TensorWireDtype;

enum PendingStage1Handle {
    Burn(Box<zigma_core::burn::tensor::Tensor<2>>),
    Native(NativeStage1Ticket),
}

enum CoordinatorStage {
    Burn(Box<zigma_core::training::DeviceResidentStage>),
    Native(NativeResidentStage),
}

impl CoordinatorStage {
    fn forward_stage1(
        &mut self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
        split_layer: usize,
    ) -> Result<(Vec<f32>, PendingStage1Handle), String> {
        match self {
            Self::Burn(resident) => {
                let hidden = resident.model.layers_batched(
                    resident.model.embeddings(tokens),
                    batch_size,
                    seq_len,
                    0,
                    split_layer,
                );
                let boundary = autodiff::values(hidden.clone())?;
                Ok((boundary, PendingStage1Handle::Burn(Box::new(hidden))))
            }
            Self::Native(native) => {
                let (boundary, ticket) =
                    native.forward_stage1_tokens_batched(tokens, batch_size, seq_len, 0, None)?;
                Ok((boundary, PendingStage1Handle::Native(ticket)))
            }
        }
    }

    fn backward_stage1(
        &mut self,
        handle: PendingStage1Handle,
        grad_activations: &[f32],
        input_len: usize,
        hidden_dim: usize,
    ) -> Result<(), String> {
        match (self, handle) {
            (Self::Burn(resident), PendingStage1Handle::Burn(hidden)) => {
                let upstream = resident
                    .model
                    .tensor(grad_activations, input_len, hidden_dim);
                let loss_tensor = (*hidden * upstream).sum();
                let mut grads = loss_tensor.backward();
                let mut step_grads =
                    std::collections::HashMap::with_capacity(resident.model.params.len());
                for (name, tensor) in &resident.model.params {
                    if let Some(gradient) = tensor.grad_remove(&mut grads) {
                        step_grads.insert(name.clone(), gradient);
                    }
                }
                drop(grads);
                resident.accumulate_gradients(step_grads);
                Ok(())
            }
            (Self::Native(native), PendingStage1Handle::Native(ticket)) => {
                let _ =
                    native.backward_stage1_from_boundary(ticket, grad_activations, true, false)?;
                Ok(())
            }
            _ => Err("Mismatched Stage-1 coordinator backend handle".into()),
        }
    }

    fn release_handle(&mut self, handle: PendingStage1Handle) {
        if let (Self::Native(native), PendingStage1Handle::Native(ticket)) = (self, handle) {
            native.release_stage1_ticket(ticket);
        }
    }

    fn average_pending_gradients(&mut self, divisor: f32) -> Result<(), String> {
        match self {
            Self::Burn(resident) => {
                resident.average_pending_gradients(divisor);
                Ok(())
            }
            Self::Native(native) => native.average_pending_gradients(divisor),
        }
    }

    fn pending_grad_norm_sq_checked(&self) -> Result<(bool, f64), String> {
        match self {
            Self::Burn(resident) => resident.pending_grad_norm_sq_checked(),
            Self::Native(native) => native.pending_grad_norm_sq_checked(),
        }
    }

    fn clear_pending_gradients(&mut self) {
        match self {
            Self::Burn(resident) => resident.clear_pending_gradients(),
            Self::Native(native) => native.clear_pending_gradients(),
        }
    }

    fn flush_memory(&self) {
        if let Self::Burn(resident) = self {
            resident.flush_memory();
        }
    }

    fn adamw_step(
        &mut self,
        config: &TrainerConfig,
        step: usize,
        scale: f32,
    ) -> Result<(), String> {
        match self {
            Self::Burn(resident) => resident.adamw_step(config, step, scale),
            Self::Native(native) => native.adamw_step(config, step, scale),
        }
    }

    fn set_host_synced(&mut self, synced: bool) {
        match self {
            Self::Burn(resident) => resident.host_synced = synced,
            Self::Native(native) => native.host_synced = synced,
        }
    }

    fn export_weights(&self) -> Result<Weights, String> {
        match self {
            Self::Burn(resident) => resident.export_weights(),
            Self::Native(native) => native.export_weights(),
        }
    }

    fn export_optimizer_state(&self) -> Result<(Weights, Weights), String> {
        match self {
            Self::Burn(resident) => resident.export_optimizer_state(),
            Self::Native(native) => native.export_optimizer_state(),
        }
    }

    fn evaluate_stage1_boundary(
        &self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
        split_layer: usize,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Burn(resident) => {
                resident.evaluate_stage1_boundary_batched(tokens, batch_size, seq_len, split_layer)
            }
            Self::Native(native) => {
                native.evaluate_stage1_boundary_batched(tokens, batch_size, seq_len)
            }
        }
    }
}

pub(crate) struct DistributedTrainContext<'a> {
    pub(crate) args: &'a Args,
    pub(crate) trainer: &'a mut Trainer,
    pub(crate) dataset: &'a mut Box<dyn TokenStream>,
    pub(crate) validation: &'a mut Option<Box<dyn TokenStream>>,
    pub(crate) tokenizer: Option<&'a dyn zigma_core::training::tokenizer::Tokenizer>,
    pub(crate) telemetry_sink: &'a mut CliTelemetrySink,
    pub(crate) loaded_plan: Option<&'a MultiGpuExecutionPlan>,
}

fn sync_coordinator_resident_to_trainer(
    resident: &CoordinatorStage,
    trainer: &mut Trainer,
) -> anyhow::Result<()> {
    let stage_weights = resident.export_weights().map_err(anyhow::Error::msg)?;
    trainer.model.load_weights(&stage_weights);
    let (stage_m, stage_v) = resident
        .export_optimizer_state()
        .map_err(anyhow::Error::msg)?;
    for (k, v) in stage_m {
        trainer.optimizer_m.insert(k, v);
    }
    for (k, v) in stage_v {
        trainer.optimizer_v.insert(k, v);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn consume_rpc_step(
    resident: &mut CoordinatorStage,
    current_step_idx: usize,
    hidden_dim: usize,
    hidden: PendingStage1Handle,
    input_len: usize,
    rpc_res: Result<(f32, Vec<f32>, usize, usize, f64), DistributedError>,
    accumulated_loss: &mut f32,
    rpc_elapsed_ms: &mut f64,
    send_boundary_bytes: &mut usize,
    recv_boundary_bytes: &mut usize,
) -> anyhow::Result<Option<(FailureKind, String)>> {
    match rpc_res {
        Ok((loss, grad_activations, sent_wire_bytes, recv_wire_bytes, elapsed_ms)) => {
            *rpc_elapsed_ms += elapsed_ms;
            *send_boundary_bytes = send_boundary_bytes.saturating_add(sent_wire_bytes);
            *recv_boundary_bytes = recv_boundary_bytes.saturating_add(recv_wire_bytes);
            if grad_activations.len() != input_len * hidden_dim {
                resident.release_handle(hidden);
                anyhow::bail!("Invalid worker response; restore the last complete checkpoint");
            }
            if !loss.is_finite() {
                resident.release_handle(hidden);
                return Ok(Some((
                    FailureKind::NonFiniteLoss,
                    format!(
                        "Runtime guard tripped at step {}: worker returned non-finite loss ({loss})",
                        current_step_idx + 1
                    ),
                )));
            }
            if !zigma_core::compute::zig_kernels::check_finite_f32(&grad_activations) {
                resident.release_handle(hidden);
                return Ok(Some((
                    FailureKind::NonFiniteGradient,
                    format!(
                        "Runtime guard tripped at step {}: worker returned non-finite boundary gradient",
                        current_step_idx + 1
                    ),
                )));
            }
            *accumulated_loss += loss;
            resident
                .backward_stage1(hidden, &grad_activations, input_len, hidden_dim)
                .map_err(anyhow::Error::msg)?;
            Ok(None)
        }
        Err(DistributedError::NonFinite(msg)) => {
            resident.release_handle(hidden);
            Ok(Some((
                FailureKind::NonFiniteGradient,
                format!(
                    "Runtime guard tripped at step {}: {msg}",
                    current_step_idx + 1
                ),
            )))
        }
        Err(DistributedError::Status(status)) if status.message().starts_with("NON_FINITE:") => {
            resident.release_handle(hidden);
            let detail = status.message().trim_start_matches("NON_FINITE:").trim();
            Ok(Some((
                FailureKind::NonFiniteGradient,
                format!(
                    "Runtime guard tripped at step {}: {detail}",
                    current_step_idx + 1
                ),
            )))
        }
        Err(err) => {
            resident.release_handle(hidden);
            Err(anyhow::Error::from(err))
        }
    }
}

pub(crate) async fn run(ctx: DistributedTrainContext<'_>, arch_addr: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        ctx.args.split_mode == SplitMode::Layer,
        "distributed pipeline execution currently supports only layer plans; row/tensor plans remain offline planner artifacts"
    );
    anyhow::ensure!(
        (1..=16).contains(&ctx.args.pipeline_depth),
        "--pipeline-depth must be between 1 and 16 (got {})",
        ctx.args.pipeline_depth
    );
    let requested_wire_dtype =
        parse_boundary_dtype(&ctx.args.boundary_dtype).map_err(anyhow::Error::msg)?;
    let _metal_training_guard = if cfg!(target_os = "macos") {
        let label = ctx
            .args
            .checkpoint_dir
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("distributed-train");
        match zigma_core::training::metal_lock::MetalTrainingGuard::acquire(label) {
            Ok(guard) => Some(guard),
            Err(err) => {
                eprintln!("[ZIGMA WARN] Could not write .zigma/metal_training.lock: {err}");
                None
            }
        }
    } else {
        None
    };
    println!("Cluster Topology:       Heterogeneous Distributed Pipeline");
    println!(
        "Coordinator training backend: {}",
        ctx.trainer.config.backend
    );
    println!("Worker endpoint: {}", arch_addr);
    let mac = NodeHardwareProfile::mac_apple_silicon("coordinator", 0);
    let arch = NodeHardwareProfile::arch_linux_nvidia("worker", 0);
    let mut dist_spec = DistributedTrainingSpec::new_mac_and_arch_nvidia(
        mac,
        arch,
        ctx.trainer.model.config.num_layers,
        arch_addr,
    );
    anyhow::ensure!(
        ctx.trainer.model.config.num_layers >= 2,
        "Distributed training requires at least two layers"
    );
    dist_spec.stage_split_layer = ctx
        .args
        .stage_split_layer
        .or_else(|| ctx.trainer.worker_snapshot.as_ref().map(|s| s.start_layer))
        .or_else(|| ctx.loaded_plan.and_then(planned_layer_split))
        .unwrap_or(ctx.trainer.model.config.num_layers / 2);
    anyhow::ensure!(
        dist_spec.stage_split_layer > 0
            && dist_spec.stage_split_layer < ctx.trainer.model.config.num_layers,
        "execution plan produced an invalid coordinator/worker layer split: {} of {}",
        dist_spec.stage_split_layer,
        ctx.trainer.model.config.num_layers
    );
    println!(
        "  Pipeline Partition:   Mac (Layers 0..{}) <---> Arch Linux (Layers {}..{})",
        dist_spec.stage_split_layer, dist_spec.stage_split_layer, dist_spec.total_layers
    );
    println!(
        "  Boundary Transport:   {} (pipeline depth: {})",
        ctx.args.boundary_dtype, ctx.args.pipeline_depth
    );

    if let Some(plan) = ctx.loaded_plan {
        if let Some(spec) = plan.model_spec.as_ref() {
            let cfg = &ctx.trainer.model.config;
            anyhow::ensure!(
                spec.num_layers == cfg.num_layers && spec.hidden_dim == cfg.d_model,
                "Loaded execution plan model geometry (layers={}, hidden={}) does not match training model (layers={}, d_model={})",
                spec.num_layers,
                spec.hidden_dim,
                cfg.num_layers,
                cfg.d_model
            );
        }
    }
    println!("Connecting to Arch Linux NVIDIA worker at {}...", arch_addr);
    let mut client = DistributedCoordinatorClient::connect(arch_addr.to_string()).await?;
    // Warm up the HTTP/2 stream and worker host-stats cache before measuring small-packet RTT.
    let probe = client.probe_worker_payload(&[]).await?;
    let rtt_started = std::time::Instant::now();
    let _ = client.probe_worker_payload(&[]).await?;
    let rtt_elapsed = rtt_started.elapsed();
    let probe_ms = rtt_elapsed.as_secs_f64() * 1_000.0;
    let mut measured_throughput_mbps = None;
    if ctx.loaded_plan.is_none() {
        println!(
            "[ZIGMA PREFLIGHT] Worker {} reachable (backend {}, round trip {:.2} ms)",
            probe.node_id, probe.backend, probe_ms
        );
    } else {
        // Use a 1 MiB echo payload (2 MiB round-trip transfer) to amortize per-RPC latency.
        let bulk_payload = vec![0x5a_u8; 1024 * 1024];
        let bulk_started = std::time::Instant::now();
        let bulk_probe = client.probe_worker_payload(&bulk_payload).await?;
        let bulk_elapsed = bulk_started.elapsed();
        anyhow::ensure!(
            bulk_probe.payload.len() == bulk_payload.len(),
            "worker pre-flight payload echo mismatch: sent {}, received {} bytes",
            bulk_payload.len(),
            bulk_probe.payload.len()
        );
        // Count both directions (send + echo receive) over elapsed wall time.
        let throughput_mbps = (bulk_payload.len() as f64 * 2.0 * 8.0)
            / bulk_elapsed.as_secs_f64().max(f64::MIN_POSITIVE)
            / 1_000_000.0;
        println!(
            "[ZIGMA PREFLIGHT] Worker {} reachable (backend {}, round trip {:.2} ms, gRPC echo {:.1} Mb/s)",
            probe.node_id, probe.backend, probe_ms, throughput_mbps
        );
        anyhow::ensure!(
            throughput_mbps.is_finite() && throughput_mbps > 0.0,
            "worker pre-flight throughput probe returned no usable bandwidth"
        );
        measured_throughput_mbps = Some(throughput_mbps);
    }
    if let (Some(plan), Some(throughput_mbps)) =
        (ctx.loaded_plan.as_ref(), measured_throughput_mbps)
    {
        if let Err(err) = validate_plan_link_budget(plan, throughput_mbps, probe_ms) {
            eprintln!(
                "[ZIGMA PREFLIGHT WARN] {err}; continuing with planned layer partition (set Planner Interconnect BW <= {:.3} GB/s to match measured gRPC echo).",
                throughput_mbps / 8_000.0
            );
        }
    }
    anyhow::ensure!(
        ctx.trainer.step == 0 || ctx.trainer.worker_snapshot.is_some(),
        "Local checkpoints require weights-only warm start when switching to distributed training"
    );
    let initial_weights = ctx.trainer.model.export_weights();
    let mut worker_trainer_cfg = ctx.trainer.config.clone();
    if ctx.args.worker_backend != "auto" {
        worker_trainer_cfg.backend = ctx.args.worker_backend.clone();
    } else if matches!(ctx.trainer.config.backend.as_str(), "metal" | "native-cuda") {
        // Let the remote worker pick its own optimal compiled GPU backend (e.g. native-cuda on Arch).
        worker_trainer_cfg.backend = "auto".into();
    }
    let batch_size = ctx.trainer.config.batch_size.max(1);
    let seq_len = ctx.trainer.config.seq_len;
    let init_resp = client
        .init_session_state_with_batch_options(
            "zigma-training-session",
            &ctx.trainer.model.config,
            dist_spec.stage_split_layer,
            dist_spec.total_layers,
            ctx.trainer.config.learning_rate,
            ctx.trainer.config.weight_decay,
            Some(&initial_weights),
            ctx.trainer.worker_snapshot.as_ref(),
            &worker_trainer_cfg,
            requested_wire_dtype,
            false,
            batch_size,
        )
        .await?;
    // Worker state now lives remotely; release the resumed snapshot from coordinator RAM.
    ctx.trainer.worker_snapshot = None;
    let effective_wire_dtype =
        TensorWireDtype::try_from(init_resp.negotiated_wire_dtype).unwrap_or(requested_wire_dtype);
    if !init_resp.wire_dtype_warning.is_empty() {
        eprintln!("[ZIGMA WIRE WARN] {}", init_resp.wire_dtype_warning);
    }
    println!(
        "[ZIGMA CLUSTER] Worker Handshake: {} (Backend: {}, Allocated Layers: {}, Wire Dtype: {}, GPU Arch: {})",
        init_resp.message,
        init_resp.backend,
        init_resp.allocated_layers,
        boundary_dtype_label(effective_wire_dtype),
        init_resp.gpu_arch
    );

    println!("Starting distributed training loop (Press Ctrl+C to pause)...");
    let identity = ctx.dataset.identity();
    if ctx
        .trainer
        .dataset_identity
        .as_ref()
        .is_some_and(|saved| saved != &identity)
    {
        anyhow::bail!("Dataset differs from checkpoint");
    }
    ctx.trainer.dataset_identity = Some(identity);
    if ctx.trainer.dataset_path.is_none() {
        ctx.trainer.dataset_path = ctx.dataset.source_path().map(|p| p.display().to_string());
    }
    let mut last_loss = ctx.trainer.last_loss;
    let mut last_saved: Option<(usize, PathBuf)> = None;
    let mut loss_history: VecDeque<f64> = VecDeque::with_capacity(20);
    let dist_keep_checkpoints = ctx.trainer.config.keep_checkpoints;
    // Seek ctx.dataset if resuming
    if ctx.trainer.initial_dataset_cursor > 0 && ctx.dataset.cursor() == 0 {
        ctx.dataset.seek(ctx.trainer.initial_dataset_cursor)?;
    }

    let mut resident = if matches!(ctx.trainer.config.backend.as_str(), "metal" | "native-cuda") {
        let compiled = zigma_core::training::compiled_native_backend_name();
        anyhow::ensure!(
            zigma_core::training::is_native_gpu_compiled()
                && ctx.trainer.config.backend == compiled,
            "Requested coordinator backend '{}' is not compiled in this binary (available native backend: '{}')",
            ctx.trainer.config.backend,
            compiled
        );
        let native = NativeResidentStage::new_for_stage_with_batch(
            &ctx.trainer.model.config,
            &initial_weights,
            &ctx.trainer.optimizer_m,
            &ctx.trainer.optimizer_v,
            0..dist_spec.stage_split_layer,
            true,
            false,
            ctx.args.amp == "fp16",
            ctx.args.pipeline_depth.max(1),
            batch_size,
        )
        .map_err(anyhow::Error::msg)?;
        println!(
            "  Stage 1 Native GPU:   {} ({:.1} MiB static arena, {} pipeline slots)",
            native.device_info(),
            native.allocated_bytes() as f64 / (1024.0 * 1024.0),
            ctx.args.pipeline_depth.max(1)
        );
        CoordinatorStage::Native(native)
    } else {
        let device = if ctx.trainer.config.backend == "wgpu" {
            zigma_core::burn::tensor::Device::wgpu(Default::default())
        } else {
            zigma_core::burn::tensor::Device::flex()
        };
        let stage1_checkpointing = match ctx.args.gradient_checkpointing.as_str() {
            "on" => true,
            "off" => false,
            _ => zigma_core::training::should_enable_gradient_checkpointing(
                &ctx.trainer.model.config,
                dist_spec.stage_split_layer,
                false,
                None,
            ),
        };
        println!(
            "  Stage 1 Checkpointing: {} (mode: {})",
            if stage1_checkpointing {
                "enabled"
            } else {
                "disabled (fast VRAM path)"
            },
            ctx.args.gradient_checkpointing
        );
        let mut burn_resident =
            zigma_core::training::DeviceResidentStage::new_for_stage_with_checkpointing(
                &ctx.trainer.model.config,
                &initial_weights,
                &ctx.trainer.optimizer_m,
                &ctx.trainer.optimizer_v,
                device,
                0..dist_spec.stage_split_layer,
                true,
                false,
                stage1_checkpointing,
            )
            .map_err(anyhow::Error::msg)?;
        burn_resident.model.amp_fp16 = ctx.args.amp == "fp16";
        if burn_resident.model.amp_fp16 {
            println!("  Stage 1 Compute AMP:  fp16 mixed precision (FP32 master weights & norms)");
        }
        CoordinatorStage::Burn(Box::new(burn_resident))
    };
    drop(initial_weights);

    // Persist and restore LR schedule settings through TrainerConfig across exact resumes.
    let effective_lr_schedule = if ctx.args.lr_schedule != "constant" {
        ctx.args.lr_schedule.clone()
    } else if !ctx.trainer.config.lr_schedule.is_empty() {
        ctx.trainer.config.lr_schedule.clone()
    } else {
        "constant".to_string()
    };
    let effective_warmup_steps = if ctx.args.warmup_steps > 0 {
        ctx.args.warmup_steps
    } else {
        ctx.trainer.config.warmup_steps
    };
    let effective_min_lr = match ctx.args.min_lr.or(ctx.trainer.config.min_lr) {
        Some(min_lr) => {
            anyhow::ensure!(
                min_lr.is_finite() && min_lr > 0.0 && min_lr <= ctx.trainer.config.learning_rate,
                "--min-lr ({min_lr}) must be finite and strictly positive within (0.0, learning_rate ({})]",
                ctx.trainer.config.learning_rate
            );
            Some(min_lr)
        }
        None => None,
    };
    ctx.trainer.config.lr_schedule = effective_lr_schedule.clone();
    ctx.trainer.config.warmup_steps = effective_warmup_steps;
    ctx.trainer.config.min_lr = effective_min_lr;

    let initial_step_lr = scheduled_learning_rate(
        ctx.trainer.config.learning_rate,
        effective_min_lr,
        effective_lr_schedule.as_str(),
        effective_warmup_steps,
        ctx.trainer.step,
        ctx.trainer.config.max_steps,
    );
    if effective_lr_schedule == "cosine" {
        let floor_lr = effective_min_lr.unwrap_or(ctx.trainer.config.learning_rate * 0.1);
        println!(
            "  LR Schedule:          cosine (peak={:.3e}, min={:.3e}, warmup={} steps, lr@step{}={:.3e})",
            ctx.trainer.config.learning_rate,
            floor_lr,
            effective_warmup_steps,
            ctx.trainer.step,
            initial_step_lr
        );
    } else {
        println!(
            "  LR Schedule:          constant ({:.3e})",
            ctx.trainer.config.learning_rate
        );
    }

    let cached_eval_batches = if ctx.args.eval_interval > 0 {
        if let Some(validation_stream) = ctx.validation.as_deref_mut() {
            let t_scan = std::time::Instant::now();
            let batches = collect_strided_eval_batches(
                validation_stream,
                ctx.trainer.config.seq_len,
                ctx.args.eval_steps,
            )?;
            println!(
                "  Validation Eval:      {} strided batches (seq_len={}) sampled across full stream in {:.0} ms",
                batches.len(),
                ctx.trainer.config.seq_len,
                t_scan.elapsed().as_secs_f64() * 1000.0
            );
            Some(batches)
        } else {
            None
        }
    } else {
        None
    };

    let mut sft_dataset = if let Some(ref sft_path) = ctx.args.sft_jsonl {
        let tok = ctx.tokenizer.ok_or_else(|| {
            anyhow::anyhow!(
                "--sft-jsonl requires a resolved tokenizer (--tokenizer / --tokenizer-path)"
            )
        })?;
        let mut ds = zigma_core::training::sft::SftDataset::from_jsonl_file(
            sft_path,
            tok,
            ctx.trainer.config.seq_len,
            0,
        )
        .map_err(anyhow::Error::msg)?;
        if ctx.trainer.initial_dataset_cursor > 0 {
            ds.seek(ctx.trainer.initial_dataset_cursor as usize);
        }
        println!(
            "  SFT Masked Mode:      {} examples ({} unmasked assistant tokens, cursor={}) from {}",
            ds.len(),
            ds.total_unmasked_tokens(),
            ds.cursor(),
            sft_path.display()
        );
        Some(ds)
    } else {
        None
    };

    while ctx.trainer.step < ctx.trainer.config.max_steps {
        let step_started = std::time::Instant::now();
        let step_start_cursor = sft_dataset
            .as_ref()
            .map(|s| s.cursor() as u64)
            .unwrap_or_else(|| ctx.dataset.cursor());
        if ctx
            .trainer
            .pause_flag
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            if let Err(err) = sync_coordinator_resident_to_trainer(&resident, ctx.trainer) {
                let _ = client.terminate_session("zigma-training-session").await;
                ctx.telemetry_sink
                    .finish("Aborted", "failed", ctx.trainer.step);
                return Err(err);
            }
            let ckpt_path = save_distributed(
                ctx.trainer,
                &mut client,
                step_start_cursor,
                last_loss,
                dist_keep_checkpoints,
            )
            .await?;
            let _ = client.terminate_session("zigma-training-session").await;
            ctx.telemetry_sink
                .finish("Paused", "paused", ctx.trainer.step);
            println!(
                "[ZIGMA] Distributed training paused at step {} (loss: {:.4})",
                ctx.trainer.step, last_loss
            );
            println!(
                "[ZIGMA] State snapshot committed to: {}",
                ckpt_path.display()
            );
            println!(
                "[ZIGMA] Resume with: zigma-cli --train --resume {} --arch-worker {}",
                ckpt_path.display(),
                arch_addr
            );
            println!(
                "================================================================================"
            );
            return Ok(());
        }

        let micro_batches = ctx.trainer.config.gradient_accumulation_steps.max(1);
        let mut accumulated_loss = 0.0f32;
        // Maintain a configurable pipeline window (default 2). After warm-up, coordinator
        // stage-1 forward work and the oldest worker stage-2 backward RPC alternate instead
        // of queuing every forward and creating a full pipeline bubble.
        let mut pending_micro_batches =
            std::collections::VecDeque::with_capacity(ctx.args.pipeline_depth);
        let mut rpc_elapsed_ms = 0.0f64;
        let mut send_boundary_bytes = 0usize;
        let mut recv_boundary_bytes = 0usize;
        let hidden_dim = ctx.trainer.model.config.d_model;
        let mut tripped_guard: Option<(FailureKind, String)> = None;
        let mut loop_error: Option<anyhow::Error> = None;
        let current_step_idx = ctx.trainer.step;

        for _ in 0..micro_batches {
            let mut batch_inputs = Vec::with_capacity(batch_size * seq_len);
            let mut batch_targets = Vec::with_capacity(batch_size * seq_len);
            let mut batch_masked_targets: Option<Vec<i64>> = sft_dataset
                .as_ref()
                .map(|_| Vec::with_capacity(batch_size * seq_len));
            for _ in 0..batch_size {
                if let (Some(sft), Some(masked_buf)) =
                    (sft_dataset.as_mut(), batch_masked_targets.as_mut())
                {
                    let (inputs, masked) = sft.next_example();
                    let vocab = ctx.trainer.model.config.vocab_size;
                    if inputs.iter().any(|&t| (t as usize) >= vocab) {
                        loop_error = Some(anyhow::anyhow!(
                            "SFT example contains token ID >= vocab_size ({vocab})"
                        ));
                        break;
                    }
                    batch_inputs.extend_from_slice(inputs);
                    masked_buf.extend_from_slice(masked);
                } else {
                    let (inputs, targets) = match ctx.dataset.next_batch(seq_len) {
                        Ok(batch) => batch,
                        Err(err) => {
                            loop_error = Some(anyhow::Error::from(err));
                            break;
                        }
                    };
                    if let Err(err) =
                        autodiff::validate_batch(&ctx.trainer.model.config, &inputs, &targets)
                    {
                        loop_error = Some(anyhow::Error::msg(err));
                        break;
                    }
                    batch_inputs.extend_from_slice(&inputs);
                    batch_targets.extend_from_slice(&targets);
                }
            }
            if loop_error.is_some() {
                break;
            }
            let (boundary, hidden) = match resident.forward_stage1(
                &batch_inputs,
                batch_size,
                seq_len,
                dist_spec.stage_split_layer,
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    loop_error = Some(anyhow::Error::msg(err));
                    break;
                }
            };
            // Send forward boundary activations without committing the
            // worker update. Cloned tonic channels let the next
            // coordinator forward pass overlap this RPC's transport
            // and worker execution, while timing inside the spawned
            // task isolates RPC + worker latency from window overlap.
            let mut rpc_client = client.clone();
            let rpc_step = current_step_idx as u64;
            let input_len = batch_inputs.len();
            let rpc_handle = tokio::spawn(async move {
                let rpc_started = std::time::Instant::now();
                let result = if let Some(masked_targets) = batch_masked_targets {
                    rpc_client
                        .step_pipeline_batched_masked(
                            "zigma-training-session",
                            rpc_step,
                            batch_size,
                            seq_len,
                            hidden_dim,
                            boundary,
                            masked_targets,
                            false,
                            false,
                            effective_wire_dtype,
                        )
                        .await
                } else {
                    rpc_client
                        .step_pipeline_batched_with_wire_dtype(
                            "zigma-training-session",
                            rpc_step,
                            batch_size,
                            seq_len,
                            hidden_dim,
                            boundary,
                            batch_targets,
                            false,
                            effective_wire_dtype,
                        )
                        .await
                };
                let elapsed_ms = rpc_started.elapsed().as_secs_f64() * 1000.0;
                result.map(
                    |(loss, grad_activations, sent_wire_bytes, recv_wire_bytes)| {
                        (
                            loss,
                            grad_activations,
                            sent_wire_bytes,
                            recv_wire_bytes,
                            elapsed_ms,
                        )
                    },
                )
            });
            pending_micro_batches.push_back((hidden, input_len, rpc_handle));
            // Throttle pipeline depth if in-flight memory footprint or configured depth is reached
            let max_depth = ctx.args.pipeline_depth.max(1);
            if pending_micro_batches.len() < max_depth {
                continue;
            }

            if let Some((hidden, input_len, rpc_handle)) = pending_micro_batches.pop_front() {
                match rpc_handle.await {
                    Ok(res) => match consume_rpc_step(
                        &mut resident,
                        current_step_idx,
                        hidden_dim,
                        hidden,
                        input_len,
                        res,
                        &mut accumulated_loss,
                        &mut rpc_elapsed_ms,
                        &mut send_boundary_bytes,
                        &mut recv_boundary_bytes,
                    ) {
                        Ok(Some(trip)) => {
                            tripped_guard = Some(trip);
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            loop_error = Some(err);
                            break;
                        }
                    },
                    Err(err) => {
                        resident.release_handle(hidden);
                        loop_error = Some(anyhow::anyhow!("worker RPC task failed: {err}"));
                        break;
                    }
                }
            }
        }

        while let Some((hidden, input_len, rpc_handle)) = pending_micro_batches.pop_front() {
            match rpc_handle.await {
                Ok(res) => {
                    if tripped_guard.is_none() && loop_error.is_none() {
                        match consume_rpc_step(
                            &mut resident,
                            current_step_idx,
                            hidden_dim,
                            hidden,
                            input_len,
                            res,
                            &mut accumulated_loss,
                            &mut rpc_elapsed_ms,
                            &mut send_boundary_bytes,
                            &mut recv_boundary_bytes,
                        ) {
                            Ok(Some(trip)) => tripped_guard = Some(trip),
                            Ok(None) => {}
                            Err(err) => loop_error = Some(err),
                        }
                    } else {
                        resident.release_handle(hidden);
                    }
                }
                Err(err) => {
                    resident.release_handle(hidden);
                    if tripped_guard.is_none() && loop_error.is_none() {
                        loop_error = Some(anyhow::anyhow!("worker RPC task failed: {err}"));
                    }
                }
            }
        }

        if let Some(err) = loop_error {
            let _ = client
                .discard_pipeline_gradients("zigma-training-session", ctx.trainer.step as u64)
                .await;
            ctx.telemetry_sink
                .finish("Aborted", "failed", ctx.trainer.step);
            let _ = client.terminate_session("zigma-training-session").await;
            return Err(err);
        }

        let candidate_loss = accumulated_loss / micro_batches as f32;
        if tripped_guard.is_none() && !candidate_loss.is_finite() {
            tripped_guard = Some((
                FailureKind::NonFiniteLoss,
                format!(
                    "Runtime guard tripped at step {}: non-finite accumulated loss ({candidate_loss})",
                    ctx.trainer.step + 1
                ),
            ));
        }
        if tripped_guard.is_none()
            && ctx.trainer.config.loss_spike_multiplier > 0.0
            && ctx.trainer.config.loss_spike_multiplier.is_finite()
            && loss_history.len() >= 5
        {
            let avg = loss_history.iter().sum::<f64>() / loss_history.len() as f64;
            if avg.is_finite()
                && avg > 0.0
                && f64::from(candidate_loss) > ctx.trainer.config.loss_spike_multiplier * avg
            {
                let reason = format!(
                    "Runtime guard tripped at step {}: loss {candidate_loss:.4} exceeded {:.2}x moving avg ({avg:.4})",
                    ctx.trainer.step + 1,
                    ctx.trainer.config.loss_spike_multiplier
                );
                tripped_guard = Some((
                    FailureKind::LossSpike {
                        loss: candidate_loss,
                        moving_avg: avg,
                        multiplier: ctx.trainer.config.loss_spike_multiplier,
                    },
                    reason,
                ));
            }
        }

        let mut prepared_clip: Option<(f64, f32)> = None;
        if tripped_guard.is_none() {
            // Overlap worker Stage-2 gradient norm reduction (prepare_pipeline_commit RPC)
            // with coordinator Stage-1 gradient averaging & single-pass norm reduction.
            let mut prep_client = client.clone();
            let prep_step = ctx.trainer.step as u64;
            let prep_handle = tokio::spawn(async move {
                prep_client
                    .prepare_pipeline_commit("zigma-training-session", prep_step)
                    .await
            });

            if micro_batches > 1 {
                if let Err(err) = resident.average_pending_gradients(micro_batches as f32) {
                    tripped_guard = Some((
                        FailureKind::NonFiniteGradient,
                        format!(
                            "Runtime guard tripped at step {}: failed averaging coordinator gradients: {err}",
                            ctx.trainer.step + 1
                        ),
                    ));
                }
            }
            let stage1_norm_sq = match resident.pending_grad_norm_sq_checked() {
                Ok((true, norm_sq)) if norm_sq.is_finite() => Some(norm_sq),
                _ => {
                    tripped_guard = Some((
                        FailureKind::NonFiniteGradient,
                        format!(
                            "Runtime guard tripped at step {}: non-finite coordinator gradient before commit",
                            ctx.trainer.step + 1
                        ),
                    ));
                    None
                }
            };

            let prep = match prep_handle.await {
                Ok(Ok(prep)) => Some(prep),
                Ok(Err(err)) => {
                    resident.clear_pending_gradients();
                    resident.flush_memory();
                    let _ = client
                        .discard_pipeline_gradients(
                            "zigma-training-session",
                            ctx.trainer.step as u64,
                        )
                        .await;
                    ctx.telemetry_sink
                        .finish("Aborted", "failed", ctx.trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    return Err(anyhow::Error::from(err));
                }
                Err(err) => {
                    resident.clear_pending_gradients();
                    resident.flush_memory();
                    let _ = client
                        .discard_pipeline_gradients(
                            "zigma-training-session",
                            ctx.trainer.step as u64,
                        )
                        .await;
                    ctx.telemetry_sink
                        .finish("Aborted", "failed", ctx.trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    return Err(anyhow::anyhow!("worker prepare commit task failed: {err}"));
                }
            };

            if let (Some(stage1_norm_sq), Some(prep)) = (stage1_norm_sq, prep) {
                if prep.pending_steps as usize != micro_batches {
                    resident.clear_pending_gradients();
                    resident.flush_memory();
                    let _ = client
                        .discard_pipeline_gradients(
                            "zigma-training-session",
                            ctx.trainer.step as u64,
                        )
                        .await;
                    ctx.telemetry_sink
                        .finish("Aborted", "failed", ctx.trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    anyhow::bail!(
                        "worker pending micro-batch count {} != expected {}",
                        prep.pending_steps,
                        micro_batches
                    );
                }
                if !prep.gradients_finite
                    || !prep.grad_norm_sq.is_finite()
                    || !prep.mean_loss.is_finite()
                {
                    tripped_guard = Some((
                        FailureKind::NonFiniteGradient,
                        format!(
                            "Runtime guard tripped at step {}: non-finite worker gradients before commit",
                            ctx.trainer.step + 1
                        ),
                    ));
                } else {
                    let global_norm_sq = stage1_norm_sq + prep.grad_norm_sq;
                    let global_norm = global_norm_sq.sqrt();
                    let clip_scale = autodiff::compute_grad_clip_scale(
                        global_norm,
                        ctx.trainer.config.grad_clip_norm,
                    );
                    if !global_norm.is_finite() || !clip_scale.is_finite() || clip_scale <= 0.0 {
                        tripped_guard = Some((
                            FailureKind::NonFiniteGradient,
                            format!(
                                "Runtime guard tripped at step {}: non-finite global gradient norm ({global_norm})",
                                ctx.trainer.step + 1
                            ),
                        ));
                    } else {
                        prepared_clip = Some((global_norm, clip_scale));
                    }
                }
            }
        }

        if let Some((_kind, reason)) = tripped_guard {
            resident.clear_pending_gradients();
            resident.flush_memory();
            let _ = client
                .discard_pipeline_gradients("zigma-training-session", ctx.trainer.step as u64)
                .await;
            let sync_ok = sync_coordinator_resident_to_trainer(&resident, ctx.trainer);
            let recovery_path = if !ctx.trainer.config.auto_snapshot_on_failure {
                None
            } else if let Err(sync_err) = sync_ok {
                ctx.telemetry_sink
                    .finish("Aborted", "failed", ctx.trainer.step);
                let _ = client.terminate_session("zigma-training-session").await;
                anyhow::bail!("{reason}; failed syncing coordinator state before recovery snapshot: {sync_err}");
            } else if !ctx.trainer.is_state_finite() {
                ctx.telemetry_sink
                    .finish("Aborted", "failed", ctx.trainer.step);
                let _ = client.terminate_session("zigma-training-session").await;
                anyhow::bail!("{reason}; refusing to save corrupt non-finite in-memory state");
            } else if let Some((_, saved_path)) =
                last_saved.as_ref().filter(|(saved_step, saved_path)| {
                    *saved_step == ctx.trainer.step && saved_path.is_file()
                })
            {
                Some(saved_path.clone())
            } else {
                match save_distributed(
                    ctx.trainer,
                    &mut client,
                    step_start_cursor,
                    last_loss,
                    dist_keep_checkpoints,
                )
                .await
                {
                    Ok(path) => Some(path),
                    Err(save_err) => {
                        ctx.telemetry_sink
                            .finish("Aborted", "failed", ctx.trainer.step);
                        let _ = client.terminate_session("zigma-training-session").await;
                        anyhow::bail!("{reason}; failed to save recovery snapshot: {save_err}");
                    }
                }
            };
            ctx.telemetry_sink
                .finish_tripped(ctx.trainer.step, &reason, recovery_path.as_deref());
            println!(
                "[CIRCUIT BREAKER] {} | last_good_step: {} | recovery_checkpoint: {}",
                reason,
                ctx.trainer.step,
                recovery_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "disabled".into())
            );
            let _ = client.terminate_session("zigma-training-session").await;
            anyhow::bail!("{reason}");
        }

        let Some((gradient_norm, clip_scale)) = prepared_clip else {
            resident.clear_pending_gradients();
            resident.flush_memory();
            ctx.telemetry_sink
                .finish("Aborted", "failed", ctx.trainer.step);
            let _ = client.terminate_session("zigma-training-session").await;
            anyhow::bail!("missing prepared distributed clip state");
        };

        let step_lr = scheduled_learning_rate(
            ctx.trainer.config.learning_rate,
            effective_min_lr,
            effective_lr_schedule.as_str(),
            effective_warmup_steps,
            ctx.trainer.step,
            ctx.trainer.config.max_steps,
        );
        if !step_lr.is_finite() || step_lr <= 0.0 || !clip_scale.is_finite() || clip_scale <= 0.0 {
            resident.clear_pending_gradients();
            resident.flush_memory();
            let _ = client
                .discard_pipeline_gradients("zigma-training-session", ctx.trainer.step as u64)
                .await;
            ctx.telemetry_sink
                .finish("Aborted", "failed", ctx.trainer.step);
            let _ = client.terminate_session("zigma-training-session").await;
            anyhow::bail!(
                "invalid commit parameters before optimizer step (step_lr={step_lr}, clip_scale={clip_scale})"
            );
        }

        let mut step_trainer_config = ctx.trainer.config.clone();
        step_trainer_config.learning_rate = step_lr;
        let mut commit_client = client.clone();
        let commit_step = ctx.trainer.step as u64;
        let commit_lr = step_lr;
        let commit_handle = tokio::spawn(async move {
            commit_client
                .commit_pipeline_gradients_with_scale(
                    "zigma-training-session",
                    commit_step,
                    commit_lr,
                    clip_scale,
                )
                .await
        });

        let local_step_res = resident
            .adamw_step(&step_trainer_config, ctx.trainer.step, clip_scale)
            .map_err(anyhow::Error::msg);
        if !matches!(resident, CoordinatorStage::Native(_)) {
            resident.clear_pending_gradients();
        }

        let commit_res = commit_handle
            .await
            .map_err(|e| anyhow::anyhow!("worker commit task failed: {e}"))
            .and_then(|r| r.map_err(anyhow::Error::from));

        if let Err(local_err) = local_step_res {
            // Await/drain commit_res and terminate session so Stage 1 / Stage 2 cannot continue split-brained.
            let _ = commit_res;
            ctx.telemetry_sink
                .finish("Aborted", "failed", ctx.trainer.step);
            let _ = client.terminate_session("zigma-training-session").await;
            return Err(local_err);
        }
        let commit = match commit_res {
            Ok(commit) if commit.success => commit,
            Ok(_) => {
                ctx.telemetry_sink
                    .finish("Aborted", "failed", ctx.trainer.step);
                let _ = client.terminate_session("zigma-training-session").await;
                anyhow::bail!("worker refused accumulated gradient commit");
            }
            Err(err) => {
                ctx.telemetry_sink
                    .finish("Aborted", "failed", ctx.trainer.step);
                let _ = client.terminate_session("zigma-training-session").await;
                return Err(err);
            }
        };
        let _ = commit;
        resident.set_host_synced(false);
        last_loss = candidate_loss;
        ctx.trainer.last_loss = last_loss;
        ctx.trainer.step += 1;
        if loss_history.len() >= 20 {
            loss_history.pop_front();
        }
        loss_history.push_back(f64::from(last_loss));
        let step_time = step_started.elapsed().as_secs_f64();
        let tok_per_sec = if step_time > 0.0 {
            (micro_batches * batch_size * seq_len) as f64 / step_time
        } else {
            0.0
        };
        let boundary_kib = send_boundary_bytes.saturating_add(recv_boundary_bytes) as f64 / 1024.0;
        let rpc_ms = rpc_elapsed_ms / micro_batches.max(1) as f64;
        let mut step_val_loss = None;
        if ctx.args.eval_interval > 0 && ctx.trainer.step.is_multiple_of(ctx.args.eval_interval) {
            if let Some(eval_batches) = cached_eval_batches.as_deref() {
                println!(
                    "[EVAL] Running distributed strided evaluation at step {} ({} batches)...",
                    ctx.trainer.step,
                    eval_batches.len()
                );
                let t_eval = std::time::Instant::now();
                let validation_loss = match evaluate_distributed_batches(
                    DistributedEvalSpec {
                        resident: &resident,
                        model_config: &ctx.trainer.model.config,
                        seq_len: ctx.trainer.config.seq_len,
                        stage_split_layer: dist_spec.stage_split_layer,
                        step: ctx.trainer.step as u64,
                        wire_dtype: effective_wire_dtype,
                    },
                    eval_batches,
                    &mut client,
                )
                .await
                {
                    Ok(v) => v,
                    Err(err) => {
                        ctx.telemetry_sink
                            .finish("Aborted", "failed", ctx.trainer.step);
                        let _ = client.terminate_session("zigma-training-session").await;
                        return Err(err);
                    }
                };
                ctx.trainer.validation_loss = Some(validation_loss);
                step_val_loss = Some(validation_loss);
                let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[EVAL step {:05}] validation loss: {:.4} | perplexity: {:.4} | elapsed: {:.1} ms",
                    ctx.trainer.step,
                    validation_loss,
                    validation_loss.exp(),
                    eval_ms
                );
            }
        }
        ctx.telemetry_sink.record_step(StepTelemetryInput {
            step: ctx.trainer.step,
            max_steps: ctx.trainer.config.max_steps,
            train_loss: last_loss,
            val_loss: step_val_loss,
            tok_per_sec,
            step_time_ms: step_time * 1000.0,
            learning_rate: step_lr,
            gradient_norm,
            boundary_kib,
            rpc_ms,
        });
        let log_interval = if ctx.trainer.config.max_steps >= 500 {
            50
        } else {
            10
        };
        if ctx.trainer.step.is_multiple_of(log_interval) || ctx.trainer.step == 1 {
            println!(
                "[STEP {:05}/{}] loss: {:.4} | {:.1} tok/s | {:.1} ms | lr {:.3e} | grad {:.4} | boundary {:.1} KiB | rpc {:.1} ms",
                ctx.trainer.step,
                ctx.trainer.config.max_steps,
                last_loss,
                tok_per_sec,
                step_time * 1000.0,
                step_lr,
                gradient_norm,
                boundary_kib,
                rpc_ms
            );
        }
        if ctx
            .trainer
            .step
            .is_multiple_of(ctx.trainer.config.checkpoint_interval_steps)
        {
            sync_coordinator_resident_to_trainer(&resident, ctx.trainer)?;
            resident.set_host_synced(true);
            let save_cursor = sft_dataset
                .as_ref()
                .map(|s| s.cursor() as u64)
                .unwrap_or_else(|| ctx.dataset.cursor());
            let path = match save_distributed(
                ctx.trainer,
                &mut client,
                save_cursor,
                last_loss,
                dist_keep_checkpoints,
            )
            .await
            {
                Ok(path) => path,
                Err(err) => {
                    ctx.telemetry_sink
                        .finish("Aborted", "failed", ctx.trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    return Err(err);
                }
            };
            println!("Checkpoint persisted: {}", path.display());
            last_saved = Some((ctx.trainer.step, path));
        }
    }

    if !last_saved.as_ref().is_some_and(|(saved_step, saved_path)| {
        *saved_step == ctx.trainer.step && saved_path.is_file()
    }) {
        sync_coordinator_resident_to_trainer(&resident, ctx.trainer)?;
        let final_cursor = sft_dataset
            .as_ref()
            .map(|s| s.cursor() as u64)
            .unwrap_or_else(|| ctx.dataset.cursor());
        if let Err(err) = save_distributed(
            ctx.trainer,
            &mut client,
            final_cursor,
            last_loss,
            dist_keep_checkpoints,
        )
        .await
        {
            let _ = client.terminate_session("zigma-training-session").await;
            return Err(err);
        }
    }
    client.terminate_session("zigma-training-session").await?;
    ctx.telemetry_sink
        .finish("Completed", "completed", ctx.trainer.step);
    println!(
        "[ZIGMA] Distributed training completed successfully at step {} (final loss: {:.4})",
        ctx.trainer.step, last_loss
    );
    println!("================================================================================");
    Ok(())
}

struct DistributedEvalSpec<'a> {
    resident: &'a CoordinatorStage,
    model_config: &'a TransformerConfig,
    seq_len: usize,
    stage_split_layer: usize,
    step: u64,
    wire_dtype: TensorWireDtype,
}

pub(crate) fn scheduled_learning_rate(
    base_lr: f64,
    min_lr: Option<f64>,
    schedule: &str,
    warmup_steps: usize,
    step: usize,
    max_steps: usize,
) -> f64 {
    if schedule != "cosine" {
        return base_lr;
    }
    let floor_lr = min_lr.unwrap_or(base_lr * 0.1).clamp(0.0, base_lr);
    if warmup_steps > 0 && step < warmup_steps {
        return base_lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    if max_steps <= warmup_steps {
        return floor_lr;
    }
    let decay_span = (max_steps - warmup_steps) as f64;
    let progress = ((step.saturating_sub(warmup_steps)) as f64 / decay_span).clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    floor_lr + (base_lr - floor_lr) * cosine
}

/// Samples up to `eval_steps` evenly strided validation batches spanning the
/// full validation stream in O(`eval_steps`) RAM and restores the stream cursor.
pub(crate) fn collect_strided_eval_batches(
    validation: &mut dyn TokenStream,
    seq_len: usize,
    eval_steps: usize,
) -> anyhow::Result<Vec<(Vec<u32>, Vec<u32>)>> {
    const MAX_SCAN_BATCHES: usize = 16_384;
    anyhow::ensure!(eval_steps > 0, "evaluation steps must be positive");
    anyhow::ensure!(seq_len > 0, "evaluation seq_len must be positive");

    let saved_cursor = validation.cursor();
    let result = (|| -> anyhow::Result<Vec<(Vec<u32>, Vec<u32>)>> {
        // Fast O(eval_steps) direct-seek path for pre-tokenized u16 `.bin` streams.
        if let Some(source_path) = validation.source_path() {
            let is_bin = source_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
            if is_bin {
                if let Ok(meta) = std::fs::metadata(&source_path) {
                    let total_tokens = (meta.len() / 2) as usize;
                    let required = seq_len.saturating_add(1);
                    if total_tokens >= required {
                        let max_start_tok = total_tokens - required;
                        let mut batches = Vec::with_capacity(eval_steps);
                        for i in 0..eval_steps {
                            let start_tok = if eval_steps == 1 {
                                0
                            } else {
                                ((max_start_tok as u128 * i as u128) / (eval_steps - 1) as u128)
                                    as usize
                            };
                            let byte_offset = (start_tok as u64).saturating_mul(2);
                            validation.seek(byte_offset).map_err(|e| {
                                anyhow::anyhow!("distributed validation seek error: {e}")
                            })?;
                            let batch = validation.next_batch(seq_len).map_err(|e| {
                                anyhow::anyhow!("distributed validation stream error: {e}")
                            })?;
                            batches.push(batch);
                        }
                        return Ok(batches);
                    }
                }
            }
        }

        // Single-pass power-of-two streaming decimation for text/tokenized/synthetic streams.
        // Holds at most `2 * eval_steps` batches in memory while covering `[0%, 100%]`.
        validation
            .seek(0)
            .map_err(|e| anyhow::anyhow!("distributed validation seek(0) error: {e}"))?;
        let cap = eval_steps.saturating_mul(2).max(2);
        let mut buf: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(cap);
        let mut stride: usize = 1;
        let mut seen: usize = 0;
        let mut prev_cursor: Option<u64> = None;

        while seen < MAX_SCAN_BATCHES {
            let batch = validation
                .next_batch(seq_len)
                .map_err(|e| anyhow::anyhow!("distributed validation stream error: {e}"))?;
            let cur = validation.cursor();
            if let Some(prev) = prev_cursor {
                if cur <= prev {
                    break;
                }
            }
            prev_cursor = Some(cur);

            if seen.is_multiple_of(stride) {
                buf.push(batch);
                if buf.len() >= cap {
                    let mut idx = 0usize;
                    buf.retain(|_| {
                        let keep = idx.is_multiple_of(2);
                        idx += 1;
                        keep
                    });
                    stride = stride.saturating_mul(2);
                }
            }
            seen += 1;
        }

        anyhow::ensure!(
            !buf.is_empty(),
            "validation stream produced zero batches for seq_len={seq_len}"
        );
        if buf.len() <= eval_steps {
            return Ok(buf);
        }
        let n = buf.len();
        let mut selected = Vec::with_capacity(eval_steps);
        let mut slots: Vec<Option<(Vec<u32>, Vec<u32>)>> = buf.into_iter().map(Some).collect();
        for i in 0..eval_steps {
            let pick = if eval_steps == 1 {
                0
            } else {
                ((n - 1) * i) / (eval_steps - 1)
            };
            if let Some(item) = slots.get_mut(pick).and_then(Option::take) {
                selected.push(item);
            }
        }
        Ok(selected)
    })();

    let _ = validation.seek(saved_cursor);
    result
}

async fn evaluate_distributed_batches(
    spec: DistributedEvalSpec<'_>,
    eval_batches: &[(Vec<u32>, Vec<u32>)],
    client: &mut DistributedCoordinatorClient,
) -> anyhow::Result<f32> {
    anyhow::ensure!(
        !eval_batches.is_empty(),
        "evaluation steps must be positive"
    );
    let mut total = 0.0f32;
    for (inputs, targets) in eval_batches {
        zigma_core::training::autodiff::validate_batch(spec.model_config, inputs, targets)
            .map_err(anyhow::Error::msg)?;
        let boundary = spec
            .resident
            .evaluate_stage1_boundary(inputs, 1, spec.seq_len, spec.stage_split_layer)
            .map_err(anyhow::Error::msg)?;
        let loss = client
            .evaluate_pipeline_batched_with_wire_dtype(
                "zigma-training-session",
                spec.step,
                1,
                spec.seq_len,
                spec.model_config.d_model,
                boundary,
                targets.clone(),
                spec.wire_dtype,
            )
            .await?;
        anyhow::ensure!(loss.is_finite(), "non-finite distributed validation loss");
        total += loss;
    }
    Ok(total / eval_batches.len() as f32)
}

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

static TEMP_WORKER_SNAP_SEQ: AtomicU64 = AtomicU64::new(0);

async fn save_distributed(
    trainer: &mut Trainer,
    client: &mut DistributedCoordinatorClient,
    cursor: u64,
    loss: f32,
    keep: usize,
) -> anyhow::Result<PathBuf> {
    println!(
        "[CHECKPOINT] Requesting worker checkpoint snapshot for step {}...",
        trainer.step
    );
    let seq = TEMP_WORKER_SNAP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp_snap_path = trainer.checkpoint_base_dir().join(format!(
        ".worker-snap-{}-{}-{}.tmp",
        trainer.step,
        std::process::id(),
        seq
    ));
    let temp_guard = TempFileGuard(temp_snap_path);

    let t_stream = std::time::Instant::now();
    let (snap_bytes, snap_hash) = client
        .stream_checkpoint_snapshot_to_file(
            "zigma-training-session",
            trainer.step as u64,
            temp_guard.path(),
        )
        .await?;
    let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[CHECKPOINT] Streamed worker snapshot to disk in {:.1} ms ({:.2} MB)",
        stream_ms,
        snap_bytes as f64 / (1024.0 * 1024.0)
    );
    let (header, worker_weights) = tokio::task::block_in_place(|| {
        zigma_core::training::distributed::read_snapshot_header_and_weights_from_file(
            temp_guard.path(),
        )
    })
    .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        header.version == 2 && header.step == trainer.step,
        "Worker checkpoint step/version mismatch"
    );
    trainer.model.load_weights(&worker_weights);
    drop(worker_weights);
    trainer.worker_snapshot = None;
    trainer.worker_snapshot_hash = Some(snap_hash);

    println!("[CHECKPOINT] Publishing checkpoint to disk (keep={keep})...");
    let t_disk = std::time::Instant::now();
    let path = tokio::task::block_in_place(|| {
        trainer.save_state_with_worker_file(cursor, loss, keep, temp_guard.path())
    })
    .map_err(anyhow::Error::msg)?;
    let disk_ms = t_disk.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[CHECKPOINT] Persisted step {} to {} in {:.1} ms",
        trainer.step,
        path.display(),
        disk_ms
    );
    Ok(path)
}

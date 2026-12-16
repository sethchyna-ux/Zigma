use crate::args::Args;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use std::io::Write;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use zigma_core::training::{
    collect_image_samples, train_sd15_image_lora, ChunkedBlobAssembler,
    DistributedCoordinatorClient, ImageLoraConfig, ImageLoraEvent,
};
use zigma_core::zgeneration::{ImageLoraDatasetEntry, ImageLoraEventKind, TrainImageLoraRequest};

pub(crate) fn build_image_lora_config(args: &Args) -> anyhow::Result<ImageLoraConfig> {
    let defaults = ImageLoraConfig::default();
    let image_dir = args
        .image_dir
        .clone()
        .ok_or_else(|| anyhow::anyhow!("--train-image-lora requires --image-dir DIR"))?;
    let model_path = args.base_model.clone().unwrap_or(defaults.model_path);
    let output_path = args.lora_output.clone().unwrap_or(defaults.output_path);
    let min_snr_gamma = if args.min_snr_gamma > 0.0 {
        Some(args.min_snr_gamma)
    } else {
        None
    };

    Ok(ImageLoraConfig {
        model_path,
        image_dir,
        output_path,
        default_caption: args.default_caption.clone(),
        resolution: args.resolution,
        micro_batches: args.micro_batches.max(1),
        steps: args.steps,
        learning_rate: args.learning_rate,
        grad_clip_norm: args.grad_clip,
        warmup_steps: args.warmup_steps,
        rank: args.lora_rank,
        alpha: args.lora_alpha,
        min_snr_gamma,
        caption_dropout: args.caption_dropout,
        random_flip: args.random_flip,
        aspect_bucketing: !args.no_aspect_bucketing,
        base_storage_f16: args.base_storage_f16,
        resume_lora: args.resume.clone(),
        preview_interval: args.preview_interval,
        preview_prompt: args.preview_prompt.clone(),
        preview_dir: args.preview_dir.clone(),
        prefer_cuda_sdxl: args.allow_cuda_sdxl,
        seed: args.seed,
        cancel_flag: None,
    })
}

pub(crate) async fn run(args: &Args) -> anyhow::Result<bool> {
    if !args.train_image_lora {
        return Ok(false);
    }

    println!("================================================================================");
    println!("                   ZIGMA SD 1.5 / SDXL LORA TRAINING ENGINE                     ");
    println!("================================================================================");

    let mut cfg = build_image_lora_config(args)?;
    let cancel_flag = Arc::new(AtomicBool::new(false));
    cfg.cancel_flag = Some(Arc::clone(&cancel_flag));

    let ctrl_c_flag = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[ZIGMA] Caught SIGINT (Ctrl+C). Stopping image LoRA training cleanly...");
            ctrl_c_flag.store(true, Ordering::SeqCst);
        }
    });

    println!("Base Checkpoint:        {}", cfg.model_path.display());
    println!("Image Directory:        {}", cfg.image_dir.display());
    println!("LoRA Output:            {}", cfg.output_path.display());
    println!(
        "Config:                 {}x{} | rank={} alpha={:.1} | steps={} micro_batches={} lr={:.3e}",
        cfg.resolution,
        cfg.resolution,
        cfg.rank,
        cfg.alpha,
        cfg.steps,
        cfg.micro_batches,
        cfg.learning_rate
    );

    let ckpt_dir = cfg
        .output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let data_label = cfg.image_dir.display().to_string();
    let mut telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "image_lora",
            backend: &args.training_backend,
            split_mode: if args.arch_worker.is_some() {
                "remote"
            } else {
                "single"
            },
            data_path: &data_label,
            val_data_path: None,
        },
        &ckpt_dir,
        cfg.steps,
        cfg.micro_batches as u64,
    );

    if let Some(ref worker_addr) = args.arch_worker {
        return run_remote_image_lora(&cfg, worker_addr, cancel_flag, telemetry_sink).await;
    }

    let total_target_steps = cfg.steps;
    let stop_check = Arc::clone(&cancel_flag);
    let (result, mut telemetry_sink) = tokio::task::spawn_blocking(move || {
        let mut last_step = 0usize;
        let outcome = train_sd15_image_lora(&cfg, |event| match event {
            ImageLoraEvent::Stage { status } => {
                println!("[IMAGE LORA] {status}");
                let _ = std::io::stdout().flush();
            }
            ImageLoraEvent::DeviceSelected {
                device_label,
                is_cpu_fallback,
                ..
            } => {
                println!("[IMAGE LORA] Device selected: {device_label}");
                if is_cpu_fallback {
                    println!("[IMAGE LORA] ⚠ Training degraded to CPU fallback");
                }
            }
            ImageLoraEvent::DatasetLoaded { image_count } => {
                println!("[IMAGE LORA] Dataset ready: {image_count} training image(s)");
            }
            ImageLoraEvent::Step {
                step,
                total_steps,
                loss,
                lr,
                step_ms,
            } => {
                last_step = step;
                let samples_per_sec = if step_ms > 0.0 { 1000.0 / step_ms } else { 0.0 };
                telemetry_sink.record_step(StepTelemetryInput {
                    step,
                    max_steps: total_steps,
                    train_loss: loss,
                    val_loss: None,
                    tok_per_sec: samples_per_sec,
                    step_time_ms: step_ms,
                    learning_rate: lr,
                    gradient_norm: 0.0,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                });
                if step == 1 || step.is_multiple_of(10) || step == total_steps {
                    println!(
                        "[LORA STEP {:05}/{}] loss: {:.4} | {:.1} ms | lr {:.3e}",
                        step, total_steps, loss, step_ms, lr
                    );
                }
            }
            ImageLoraEvent::Preview { step, png_path, .. } => {
                println!(
                    "[IMAGE LORA] Preview PNG step {step}: {}",
                    png_path.display()
                );
            }
            ImageLoraEvent::Saved {
                output_path,
                tensor_count,
            } => {
                println!(
                    "[IMAGE LORA] Saved {tensor_count} Kohya LoRA tensors to {}",
                    output_path.display()
                );
            }
        });
        (outcome.map_err(|e| (e, last_step)), telemetry_sink)
    })
    .await?;

    match result {
        Ok(summary) => {
            let stopped_early =
                stop_check.load(Ordering::SeqCst) || summary.steps_completed < total_target_steps;
            if stopped_early {
                telemetry_sink.finish("Paused", "paused", summary.steps_completed);
                println!(
                    "[IMAGE LORA] Paused at step {} (final loss: {:.4}, layers={}, device={}) -> {}",
                    summary.steps_completed,
                    summary.final_loss,
                    summary.lora_layers,
                    summary.device_label,
                    summary.output_path.display()
                );
            } else {
                telemetry_sink.finish("Completed", "completed", summary.steps_completed);
                println!(
                    "[IMAGE LORA] Completed {} step(s) over {} image(s) (final loss: {:.4}, layers={}, device={}) -> {}",
                    summary.steps_completed,
                    summary.image_count,
                    summary.final_loss,
                    summary.lora_layers,
                    summary.device_label,
                    summary.output_path.display()
                );
            }
            Ok(true)
        }
        Err((err, last_step)) => {
            telemetry_sink.finish("Failed", "failed", last_step);
            Err(anyhow::anyhow!("{err}"))
        }
    }
}

async fn run_remote_image_lora(
    cfg: &ImageLoraConfig,
    worker_addr: &str,
    cancel_flag: Arc<AtomicBool>,
    mut telemetry_sink: CliTelemetrySink,
) -> anyhow::Result<bool> {
    println!("Connecting to remote diffusion LoRA worker at {worker_addr}...");
    let mut client = DistributedCoordinatorClient::connect(worker_addr.to_string()).await?;
    let probe = client.probe_worker().await?;
    println!(
        "[IMAGE LORA WORKER] {} (arch={}, native_bf16={}, vram={:.2} GiB)",
        probe.node_id,
        probe.gpu_arch,
        probe.supports_native_bf16,
        probe.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let inline_samples = if cfg.image_dir.is_dir() {
        let samples = collect_image_samples(&cfg.image_dir, &cfg.default_caption)
            .map_err(anyhow::Error::msg)?;
        let max_msg_bytes = zigma_core::training::distributed::configured_grpc_max_message_bytes();
        let mut total_dataset_bytes = 0usize;
        let mut entries = Vec::with_capacity(samples.len());
        for s in samples {
            let file_name = s
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("sample.png")
                .to_string();
            let image_bytes = std::fs::read(&s.path)?;
            total_dataset_bytes = total_dataset_bytes.saturating_add(image_bytes.len());
            entries.push(ImageLoraDatasetEntry {
                file_name,
                caption: s.caption,
                image_bytes,
            });
        }
        // Guard against single gRPC payload overflowing configured RPC limits (with safety headroom)
        let safety_limit = max_msg_bytes.saturating_sub(4 * 1024 * 1024);
        if total_dataset_bytes > safety_limit {
            anyhow::bail!(
                "Inline dataset size ({:.2} MiB) exceeds gRPC message limit ({:.2} MiB); set ZIGMA_RPC_MAX_MESSAGE_MIB or place dataset directly on worker directory: {}",
                total_dataset_bytes as f64 / (1024.0 * 1024.0),
                safety_limit as f64 / (1024.0 * 1024.0),
                cfg.image_dir.display()
            );
        }
        entries
    } else {
        Vec::new()
    };

    let job_id = format!("cli-lora-{}", std::process::id());
    let mut cancel_client = client.clone();
    let cancel_job_id = job_id.clone();
    let cancel_watch = Arc::clone(&cancel_flag);
    let cancel_done = Arc::new(AtomicBool::new(false));
    let cancel_done_task = Arc::clone(&cancel_done);
    tokio::spawn(async move {
        while !cancel_done_task.load(Ordering::Relaxed) {
            if cancel_watch.load(Ordering::SeqCst) {
                let _ = cancel_client.cancel_image_lora(&cancel_job_id).await;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
    });

    let mut stream = client
        .train_image_lora(TrainImageLoraRequest {
            job_id: job_id.clone(),
            model_path: cfg.model_path.display().to_string(),
            image_dir: cfg.image_dir.display().to_string(),
            output_path: cfg.output_path.display().to_string(),
            default_caption: cfg.default_caption.clone(),
            resolution: cfg.resolution as u32,
            micro_batches: cfg.micro_batches as u32,
            steps: cfg.steps as u32,
            learning_rate: cfg.learning_rate,
            grad_clip_norm: cfg.grad_clip_norm,
            warmup_steps: cfg.warmup_steps as u32,
            rank: cfg.rank as u32,
            alpha: cfg.alpha,
            min_snr_gamma: cfg.min_snr_gamma.unwrap_or(0.0),
            caption_dropout: cfg.caption_dropout,
            random_flip: cfg.random_flip,
            aspect_bucketing: cfg.aspect_bucketing,
            base_storage_f16: cfg.base_storage_f16,
            resume_lora: cfg
                .resume_lora
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            preview_interval: cfg.preview_interval as u32,
            preview_prompt: cfg.preview_prompt.clone().unwrap_or_default(),
            allow_cuda_sdxl: cfg.prefer_cuda_sdxl,
            seed: cfg.seed,
            inline_samples,
            stream_artifact: true,
        })
        .await?;

    let mut last_step = 0usize;
    let mut final_loss = 0.0f32;
    let mut artifact_asm: Option<ChunkedBlobAssembler> = None;
    let mut preview_asm: Option<(u32, ChunkedBlobAssembler)> = None;
    let mut completed_msg: Option<(u32, u32, String)> = None;

    while let Some(ev) = stream.message().await? {
        let kind = ImageLoraEventKind::try_from(ev.kind)
            .unwrap_or(ImageLoraEventKind::ImageLoraEventStage);
        match kind {
            ImageLoraEventKind::ImageLoraEventStage => {
                println!("[REMOTE LORA] {}", ev.status);
            }
            ImageLoraEventKind::ImageLoraEventDeviceSelected => {
                println!("[REMOTE LORA] Device selected: {}", ev.device_label);
            }
            ImageLoraEventKind::ImageLoraEventDatasetLoaded => {
                println!(
                    "[REMOTE LORA] Dataset ready on worker: {} image(s)",
                    ev.image_count
                );
            }
            ImageLoraEventKind::ImageLoraEventStep => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                let samples_per_sec = if ev.step_ms > 0.0 {
                    1000.0 / ev.step_ms
                } else {
                    0.0
                };
                telemetry_sink.record_step(StepTelemetryInput {
                    step: last_step,
                    max_steps: ev.total_steps as usize,
                    train_loss: ev.loss,
                    val_loss: None,
                    tok_per_sec: samples_per_sec,
                    step_time_ms: ev.step_ms,
                    learning_rate: ev.learning_rate,
                    gradient_norm: 0.0,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                });
                if last_step == 1
                    || last_step.is_multiple_of(10)
                    || last_step == ev.total_steps as usize
                {
                    println!(
                        "[REMOTE LORA STEP {:05}/{}] loss: {:.4} | {:.1} ms | lr {:.3e}",
                        last_step, ev.total_steps, ev.loss, ev.step_ms, ev.learning_rate
                    );
                }
            }
            ImageLoraEventKind::ImageLoraEventPreview => {
                let (_, ref mut asm) = preview_asm
                    .get_or_insert_with(|| (ev.step, ChunkedBlobAssembler::new(64 * 1024 * 1024)));
                asm.push(
                    ev.chunk_offset,
                    ev.chunk_total_size,
                    &ev.chunk_data,
                    ev.chunk_eof,
                )
                .map_err(anyhow::Error::msg)?;
                if ev.chunk_eof {
                    if let Some((p_step, finished)) = preview_asm.take() {
                        let bytes = finished.finish().map_err(anyhow::Error::msg)?;
                        let pdir = cfg.preview_dir.clone().unwrap_or_else(|| {
                            cfg.output_path
                                .parent()
                                .filter(|p| !p.as_os_str().is_empty())
                                .unwrap_or_else(|| Path::new("."))
                                .join("previews")
                        });
                        std::fs::create_dir_all(&pdir)?;
                        let ppath = pdir.join(format!("preview_step_{p_step:05}.png"));
                        std::fs::write(&ppath, bytes)?;
                        println!(
                            "[REMOTE LORA] Saved streamed preview PNG: {}",
                            ppath.display()
                        );
                    }
                }
            }
            ImageLoraEventKind::ImageLoraEventArtifactChunk => {
                let asm = artifact_asm
                    .get_or_insert_with(|| ChunkedBlobAssembler::new(2000 * 1024 * 1024));
                asm.push(
                    ev.chunk_offset,
                    ev.chunk_total_size,
                    &ev.chunk_data,
                    ev.chunk_eof,
                )
                .map_err(anyhow::Error::msg)?;
                if ev.chunk_eof {
                    if let Some(finished) = artifact_asm.take() {
                        let bytes = finished.finish().map_err(anyhow::Error::msg)?;
                        zigma_core::training::write_file_atomic(&cfg.output_path, &bytes)
                            .map_err(anyhow::Error::msg)?;
                        println!(
                            "[REMOTE LORA] Wrote streamed Kohya .safetensors ({} bytes) to {}",
                            bytes.len(),
                            cfg.output_path.display()
                        );
                    }
                }
            }
            ImageLoraEventKind::ImageLoraEventCompleted => {
                completed_msg = Some((ev.step, ev.lora_layers, ev.device_label));
            }
            ImageLoraEventKind::ImageLoraEventError => {
                cancel_done.store(true, Ordering::Relaxed);
                telemetry_sink.finish("Failed", "failed", last_step);
                anyhow::bail!("Remote image LoRA worker error: {}", ev.status);
            }
        }
    }

    cancel_done.store(true, Ordering::Relaxed);
    let stopped_early = cancel_flag.load(Ordering::SeqCst) || last_step < cfg.steps;
    telemetry_sink.finish(
        if stopped_early { "Paused" } else { "Completed" },
        if stopped_early { "paused" } else { "completed" },
        last_step,
    );
    if let Some((steps_done, layers, dev)) = completed_msg {
        println!(
            "[REMOTE IMAGE LORA] Completed {steps_done} step(s) (final loss: {final_loss:.4}, layers={layers}, device={dev}) -> {}",
            cfg.output_path.display()
        );
    }
    Ok(true)
}

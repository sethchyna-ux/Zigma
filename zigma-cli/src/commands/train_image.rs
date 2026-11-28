use crate::args::Args;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use zigma_core::training::{train_sd15_image_lora, ImageLoraConfig, ImageLoraEvent};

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
            split_mode: "single",
            data_path: &data_label,
            val_data_path: None,
        },
        &ckpt_dir,
        cfg.steps,
        cfg.micro_batches as u64,
    );

    let lr = cfg.learning_rate;
    let total_target_steps = cfg.steps;
    let stop_check = Arc::clone(&cancel_flag);
    let (result, mut telemetry_sink) = tokio::task::spawn_blocking(move || {
        let mut last_step = 0usize;
        let outcome = train_sd15_image_lora(&cfg, |event| match event {
            ImageLoraEvent::Stage { status } => {
                println!("[IMAGE LORA] {status}");
            }
            ImageLoraEvent::DatasetLoaded { image_count } => {
                println!("[IMAGE LORA] Dataset ready: {image_count} training image(s)");
            }
            ImageLoraEvent::Step {
                step,
                total_steps,
                loss,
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

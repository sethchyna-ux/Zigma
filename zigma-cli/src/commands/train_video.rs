use crate::args::Args;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use std::io::Write;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use zigma_core::training::{train_video_lora, VideoLoraConfig, VideoLoraEvent, VideoTrainTarget};

pub(crate) fn build_video_lora_config(args: &Args) -> anyhow::Result<VideoLoraConfig> {
    let defaults = VideoLoraConfig::default();
    let video_dir = args
        .video_dir
        .clone()
        .ok_or_else(|| anyhow::anyhow!("--train-video-lora requires --video-dir DIR"))?;
    let train_target =
        VideoTrainTarget::parse(&args.video_train_target).map_err(anyhow::Error::msg)?;
    let default_caption = if args.default_caption == "photo" {
        defaults.default_caption.clone()
    } else {
        args.default_caption.clone()
    };
    // Video training defaults to a lighter 256px bucket unless the user set --resolution explicitly.
    let resolution = if args.resolution == 512 {
        defaults.resolution
    } else {
        args.resolution
    };
    Ok(VideoLoraConfig {
        model_path: args.base_model.clone().unwrap_or(defaults.model_path),
        motion_module_path: args.motion_module.clone(),
        video_dir,
        output_path: args.lora_output.clone().unwrap_or(defaults.output_path),
        train_target,
        default_caption,
        resolution,
        num_frames: args.num_frames,
        frame_stride: args.frame_stride,
        fps: args.video_fps,
        noise_offset_alpha: args.noise_offset_alpha,
        micro_batches: args.micro_batches.max(1),
        steps: args.steps,
        learning_rate: args.learning_rate,
        grad_clip_norm: args.grad_clip,
        warmup_steps: args.warmup_steps,
        rank: args.lora_rank,
        alpha: args.lora_alpha,
        min_snr_gamma: (args.min_snr_gamma > 0.0).then_some(args.min_snr_gamma),
        caption_dropout: args.caption_dropout,
        random_flip: args.random_flip,
        aspect_bucketing: !args.no_aspect_bucketing,
        // Frozen spatial UNet defaults to FP16 storage for video (5D activations are memory heavy).
        base_storage_f16: true,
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
    if !args.train_video_lora {
        return Ok(false);
    }
    anyhow::ensure!(
        args.arch_worker.is_none(),
        "--train-video-lora over --arch-worker is not available in this build; run locally"
    );

    println!("================================================================================");
    println!("             ZIGMA VIDEO / MOTION LORA & TEMPORAL ADAPTER TRAINING              ");
    println!("================================================================================");

    let mut cfg = build_video_lora_config(args)?;
    let cancel_flag = Arc::new(AtomicBool::new(false));
    cfg.cancel_flag = Some(Arc::clone(&cancel_flag));

    let ctrl_c_flag = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[ZIGMA] Caught SIGINT (Ctrl+C). Stopping video training cleanly...");
            ctrl_c_flag.store(true, Ordering::SeqCst);
        }
    });

    println!("Base Checkpoint:        {}", cfg.model_path.display());
    println!("Video Directory:        {}", cfg.video_dir.display());
    println!(
        "Motion Module:          {}",
        cfg.motion_module_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(zero-init temporal adapter)".into())
    );
    println!("Output:                 {}", cfg.output_path.display());
    println!(
        "Config:                 target={} | {}px x {} frames (stride {}) | rank={} alpha={:.1} | steps={} micro_batches={} lr={:.3e}",
        cfg.train_target.as_str(),
        cfg.resolution,
        cfg.num_frames,
        cfg.frame_stride,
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
    let data_label = cfg.video_dir.display().to_string();
    let telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "video_lora",
            backend: &args.training_backend,
            split_mode: "single",
            data_path: &data_label,
            val_data_path: None,
        },
        &ckpt_dir,
        cfg.steps,
        (cfg.micro_batches * cfg.num_frames) as u64,
    );

    let total_target_steps = cfg.steps;
    let stop_check = Arc::clone(&cancel_flag);
    let (result, mut telemetry_sink) = tokio::task::spawn_blocking(move || {
        let mut sink = telemetry_sink;
        let mut last_step = 0usize;
        let outcome = train_video_lora(&cfg, |event| match event {
            VideoLoraEvent::Stage { status } => {
                println!("[VIDEO LORA] {status}");
                let _ = std::io::stdout().flush();
            }
            VideoLoraEvent::DatasetLoaded {
                clip_count,
                num_frames,
            } => {
                println!("[VIDEO LORA] Dataset ready: {clip_count} clip(s) x {num_frames} frames");
            }
            VideoLoraEvent::Step {
                step,
                total_steps,
                loss,
                lr,
                step_ms,
            } => {
                last_step = step;
                let clips_per_sec = if step_ms > 0.0 { 1000.0 / step_ms } else { 0.0 };
                sink.record_step(StepTelemetryInput {
                    step,
                    max_steps: total_steps,
                    train_loss: loss,
                    val_loss: None,
                    tok_per_sec: clips_per_sec,
                    step_time_ms: step_ms,
                    learning_rate: lr,
                    gradient_norm: 0.0,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                });
                if step == 1 || step.is_multiple_of(10) || step == total_steps {
                    println!(
                        "[VIDEO STEP {:05}/{}] loss: {:.4} | {:.1} ms | lr {:.3e}",
                        step, total_steps, loss, step_ms, lr
                    );
                }
            }
            VideoLoraEvent::Preview { step, gif_path, .. } => {
                println!(
                    "[VIDEO LORA] Preview GIF step {step}: {}",
                    gif_path.display()
                );
            }
            VideoLoraEvent::Saved {
                output_path,
                tensor_count,
            } => {
                println!(
                    "[VIDEO LORA] Saved {tensor_count} tensors to {}",
                    output_path.display()
                );
            }
        });
        (outcome.map_err(|e| (e, last_step)), sink)
    })
    .await?;

    match result {
        Ok(summary) => {
            let stopped_early =
                stop_check.load(Ordering::SeqCst) || summary.steps_completed < total_target_steps;
            if stopped_early {
                telemetry_sink.finish("Paused", "paused", summary.steps_completed);
            } else {
                telemetry_sink.finish("Completed", "completed", summary.steps_completed);
            }
            println!(
                "[VIDEO LORA] {} {} step(s) over {} clip(s) x {} frames (final loss: {:.4}, tensors={}, target={}, device={}) -> {}",
                if stopped_early { "Paused after" } else { "Completed" },
                summary.steps_completed,
                summary.clip_count,
                summary.num_frames,
                summary.final_loss,
                summary.trainable_tensors,
                summary.train_target.as_str(),
                summary.device_label,
                summary.output_path.display()
            );
            Ok(true)
        }
        Err((err, last_step)) => {
            telemetry_sink.finish("Failed", "failed", last_step);
            Err(anyhow::anyhow!("{err}"))
        }
    }
}


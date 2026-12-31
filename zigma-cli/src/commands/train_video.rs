use crate::args::Args;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use zigma_core::training::distributed::{
    configured_grpc_max_message_bytes, ChunkedBlobAssembler, DistributedCoordinatorClient,
};
use zigma_core::training::video_dataset::collect_video_samples;
use zigma_core::training::{train_video_lora, VideoLoraConfig, VideoLoraEvent, VideoTrainTarget};
use zigma_core::zgeneration::{TrainVideoLoraRequest, VideoLoraDatasetEntry, VideoLoraEventKind};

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
        // Frozen spatial UNet defaults to FP16 storage for video (5D activations are memory heavy),
        // unless the user explicitly opted into FP32 via --no-base-storage-f16.
        base_storage_f16: if args.no_base_storage_f16 {
            false
        } else {
            defaults.base_storage_f16 || args.base_storage_f16
        },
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
    if let Some(ref gguf_path) = args.inspect_gguf {
        let meta = zigma_core::inference::gguf_loader::inspect_gguf_metadata(gguf_path)
            .map_err(anyhow::Error::msg)?;
        println!("GGUF File:       {}", gguf_path.display());
        println!("Architecture:    {}", meta.architecture);
        if let Some(ref name) = meta.name {
            println!("Model Name:      {name}");
        }
        println!("Tensors:         {}", meta.tensor_count);
        println!("Metadata KVs:    {}", meta.metadata_kv_count);
        if let Some(ctx) = meta.context_length {
            println!("Context Length:  {ctx}");
        }
        if let Some(emb) = meta.embedding_length {
            println!("Embedding Dim:   {emb}");
        }
        if let Some(layers) = meta.block_count {
            println!("Layers:          {layers}");
        }
        if let Some(heads) = meta.head_count {
            println!("Attention Heads: {heads}");
        }
        if let Some(vocab) = meta.vocab_size {
            println!("Vocab Size:      {vocab}");
        }
        println!("Quantization:    {}", meta.quantization_types.join(", "));
        println!("Embedded Vocab:  {}", meta.has_embedded_tokenizer);
        return Ok(true);
    }

    if args.generate_video {
        let model_path = args
            .base_model
            .clone()
            .unwrap_or_else(|| PathBuf::from("models/CyberRealistic_FINAL_FP16.safetensors"));
        let gif_out = args
            .video_out
            .clone()
            .unwrap_or_else(|| PathBuf::from(".zigma/outputs/neural_video_demo.gif"));
        let mp4_out = gif_out.with_extension("mp4");
        let prompt = if args.prompt.trim().is_empty() || args.prompt == "In the beginning" {
            "cinematic slow camera pan over glowing cyberpunk city street at night, neon reflections, smooth motion"
                .to_string()
        } else {
            args.prompt.clone()
        };
        let resolution = if args.resolution == 512 {
            256
        } else {
            args.resolution
        };
        let steps = if args.steps == 100 { 12 } else { args.steps };
        let params = zigma_core::inference::video_pipeline::VideoGenerationParams {
            model_path,
            motion_module_path: args.motion_module.clone(),
            lora_path: args.lora.as_deref().map(PathBuf::from),
            lora_scale: 0.85,
            i2v_source_image: args.image.clone(),
            i2v_noise_aug: 0.18,
            prompt: prompt.clone(),
            negative_prompt: "blurry, static, distorted, low quality".into(),
            width: resolution,
            height: resolution,
            num_frames: args.num_frames.clamp(2, 64),
            fps: args.video_fps.clamp(1, 30),
            motion_scale: 1.0,
            temporal_noise_alpha: args.noise_offset_alpha,
            steps: steps.max(1),
            cfg_scale: 6.5,
            sampler: "euler_ancestral".into(),
            scheduler: "normal".into(),
            seed: args.seed,
            cancel_flag: None,
        };
        println!(
            "[NEURAL VIDEO] Generating {}x{} x {} frames ({} steps) on {}...",
            params.width,
            params.height,
            params.num_frames,
            params.steps,
            params.model_path.display()
        );
        let out =
            zigma_core::inference::video_pipeline::run_safetensors_video_pipeline_with_events(
                &params,
                |ev| {
                    use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                    match ev {
                        SdPipelineEvent::StageStarted { status, .. } => {
                            println!("[NEURAL VIDEO] {status}");
                        }
                        SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps,
                            step_ms,
                            ..
                        } => {
                            println!(
                            "[NEURAL VIDEO] Denoise step {step}/{total_steps} ({step_ms:.1} ms)"
                        );
                        }
                        _ => {}
                    }
                },
            )
            .map_err(anyhow::Error::msg)?;
        if let Some(parent) = gif_out.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        zigma_core::inference::video_pipeline::export_video_frames_to_disk(
            &out.frames,
            params.fps,
            &gif_out,
            Some(&mp4_out),
        )
        .map_err(anyhow::Error::msg)?;
        println!(
            "[NEURAL VIDEO] Exported {} frames ({}) -> {} (+ {})",
            out.frames.len(),
            out.device_label,
            gif_out.display(),
            mp4_out.display()
        );
        return Ok(true);
    }

    if args.generate_ltx {
        let model_path = args
            .base_model
            .clone()
            .unwrap_or_else(|| PathBuf::from("models/ltx-video-2b-v0.9.5.safetensors"));
        let gif_out = args
            .video_out
            .clone()
            .unwrap_or_else(|| PathBuf::from(".zigma/outputs/ltx_video_demo.gif"));
        let mp4_out = gif_out.with_extension("mp4");
        let prompt = if args.prompt.trim().is_empty() || args.prompt == "In the beginning" {
            "cinematic tracking shot of a sunlit alpine river winding through pine forests, crisp 35mm film grain, natural motion"
                .to_string()
        } else {
            args.prompt.clone()
        };
        let width = if args.resolution == 512 {
            512
        } else {
            args.resolution
        };
        let height = if args.resolution == 512 {
            320
        } else {
            args.resolution
        };
        let steps = if args.steps == 100 { 20 } else { args.steps };
        let params = zigma_core::inference::ltx_pipeline::LtxGenerationParams {
            model_path,
            vae_path: args.ltx_vae.clone(),
            t5_path: args.ltx_t5.clone(),
            t5_tokenizer_path: args.tokenizer_path.clone(),
            i2v_source_image: args.image.clone(),
            prompt,
            negative_prompt: "low quality, worst quality, deformed, jittery, watermark".into(),
            width,
            height,
            num_frames: args.num_frames.max(9),
            fps: args.video_fps.clamp(1, 60),
            steps: steps.max(1),
            cfg_scale: 3.0,
            stg_scale: args.ltx_stg.max(0.0),
            seed: args.seed,
            cancel_flag: None,
        };
        println!(
            "[LTX-VIDEO 2B] Generating {}x{} x {}f ({} FlowMatch steps, STG={:.2}) from {}...",
            params.width,
            params.height,
            params.num_frames,
            params.steps,
            params.stg_scale,
            params.model_path.display()
        );
        let out = zigma_core::inference::ltx_pipeline::run_ltx_video_pipeline_with_events(
            &params,
            |ev| {
                use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                match ev {
                    SdPipelineEvent::StageStarted { status, .. } => {
                        println!("[LTX-VIDEO 2B] {status}");
                    }
                    SdPipelineEvent::DenoiseStep {
                        step,
                        total_steps,
                        step_ms,
                        ..
                    } => {
                        println!(
                            "[LTX-VIDEO 2B] FlowMatch step {step}/{total_steps} ({step_ms:.1} ms)"
                        );
                    }
                    _ => {}
                }
            },
        )
        .map_err(anyhow::Error::msg)?;
        if let Some(parent) = gif_out.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        zigma_core::inference::video_pipeline::export_video_frames_to_disk(
            &out.frames,
            params.fps,
            &gif_out,
            Some(&mp4_out),
        )
        .map_err(anyhow::Error::msg)?;
        println!(
            "[LTX-VIDEO 2B] Exported {} frames ({}) -> {} (+ {})",
            out.frames.len(),
            out.architecture,
            gif_out.display(),
            mp4_out.display()
        );
        return Ok(true);
    }

    if !args.train_video_lora {
        return Ok(false);
    }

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

    if let Some(worker_addr) = args.arch_worker.as_deref() {
        return run_remote_video_lora(args, worker_addr, cfg, cancel_flag).await;
    }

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
                grad_norm,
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
                    gradient_norm: grad_norm,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                });
                if step == 1 || step.is_multiple_of(10) || step == total_steps {
                    println!(
                        "[VIDEO STEP {:05}/{}] loss: {:.4} | {:.1} ms | lr {:.3e} | grad {:.4}",
                        step, total_steps, loss, step_ms, lr, grad_norm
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

async fn run_remote_video_lora(
    args: &Args,
    worker_addr: &str,
    cfg: VideoLoraConfig,
    cancel_flag: Arc<AtomicBool>,
) -> anyhow::Result<bool> {
    println!("Remote Worker:          {worker_addr}");
    println!("Base Checkpoint:        {}", cfg.model_path.display());
    println!("Video Directory:        {}", cfg.video_dir.display());
    println!("Output:                 {}", cfg.output_path.display());

    let ckpt_dir = cfg
        .output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let data_label = cfg.video_dir.display().to_string();
    let mut telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "video_lora_remote",
            backend: "remote_worker",
            split_mode: "remote",
            data_path: &data_label,
            val_data_path: None,
        },
        &ckpt_dir,
        cfg.steps,
        (cfg.micro_batches * cfg.num_frames) as u64,
    );

    let rpc_token = crate::commands::discover_rpc_token(args.rpc_token.as_deref());
    let mut client =
        DistributedCoordinatorClient::connect_with_token(worker_addr, rpc_token).await?;

    let max_msg_bytes = configured_grpc_max_message_bytes();
    let inline_samples = if cfg.video_dir.is_dir() {
        let samples = collect_video_samples(&cfg.video_dir, &cfg.default_caption)
            .map_err(anyhow::Error::msg)?;
        let mut entries = Vec::with_capacity(samples.len());
        let mut total_bytes = 0usize;
        for s in samples {
            let clip_path = s.source.display_path();
            if clip_path.is_file() {
                let file_name = clip_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("clip.gif")
                    .to_string();
                let video_bytes = std::fs::read(clip_path)?;
                total_bytes = total_bytes.saturating_add(video_bytes.len());
                entries.push(VideoLoraDatasetEntry {
                    file_name,
                    caption: s.caption,
                    video_bytes,
                });
            }
        }
        let safety_limit = max_msg_bytes.saturating_sub(4 * 1024 * 1024);
        if total_bytes > safety_limit {
            anyhow::bail!(
                "Inline video dataset size ({:.2} MiB) exceeds gRPC message limit ({:.2} MiB); place clips directly on worker directory",
                total_bytes as f64 / (1024.0 * 1024.0),
                safety_limit as f64 / (1024.0 * 1024.0),
            );
        }
        entries
    } else {
        Vec::new()
    };

    let job_id = format!("cli-vlora-{}", std::process::id());
    let mut cancel_client = client.clone();
    let cancel_job_id = job_id.clone();
    let cancel_watch = Arc::clone(&cancel_flag);
    let cancel_done = Arc::new(AtomicBool::new(false));
    let cancel_done_task = Arc::clone(&cancel_done);
    tokio::spawn(async move {
        while !cancel_done_task.load(Ordering::Relaxed) {
            if cancel_watch.load(Ordering::SeqCst) {
                let _ = cancel_client.cancel_video_lora(&cancel_job_id).await;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
    });

    let mut stream = client
        .train_video_lora(TrainVideoLoraRequest {
            job_id: job_id.clone(),
            model_path: cfg.model_path.display().to_string(),
            motion_module_path: cfg
                .motion_module_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            video_dir: cfg.video_dir.display().to_string(),
            output_path: cfg.output_path.display().to_string(),
            train_target: cfg.train_target.as_str().to_string(),
            default_caption: cfg.default_caption.clone(),
            resolution: cfg.resolution as u32,
            num_frames: cfg.num_frames as u32,
            frame_stride: cfg.frame_stride as u32,
            fps: cfg.fps,
            noise_offset_alpha: cfg.noise_offset_alpha as f32,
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

    while let Some(ev) = stream.message().await? {
        let kind = VideoLoraEventKind::try_from(ev.kind)
            .unwrap_or(VideoLoraEventKind::VideoLoraEventStage);
        match kind {
            VideoLoraEventKind::VideoLoraEventStage => {
                println!("[REMOTE VIDEO LORA] {}", ev.status);
            }
            VideoLoraEventKind::VideoLoraEventDatasetLoaded => {
                println!(
                    "[REMOTE VIDEO LORA] Dataset ready on worker: {} clip(s) x {} frames",
                    ev.clip_count, ev.num_frames
                );
            }
            VideoLoraEventKind::VideoLoraEventStep => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                let clips_per_sec = if ev.step_ms > 0.0 {
                    1000.0 / ev.step_ms
                } else {
                    0.0
                };
                telemetry_sink.record_step(StepTelemetryInput {
                    step: last_step,
                    max_steps: ev.total_steps as usize,
                    train_loss: ev.loss,
                    val_loss: None,
                    tok_per_sec: clips_per_sec,
                    step_time_ms: ev.step_ms,
                    learning_rate: ev.learning_rate,
                    gradient_norm: ev.grad_norm,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                });
                if last_step == 1
                    || last_step.is_multiple_of(10)
                    || last_step == ev.total_steps as usize
                {
                    println!(
                        "[REMOTE VIDEO STEP {:05}/{}] loss: {:.4} | {:.1} ms | lr {:.3e} | grad {:.4}",
                        last_step, ev.total_steps, ev.loss, ev.step_ms, ev.learning_rate, ev.grad_norm
                    );
                }
            }
            VideoLoraEventKind::VideoLoraEventPreviewGif => {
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
                        let ppath = pdir.join(format!("video_preview_step_{p_step:05}.gif"));
                        zigma_core::training::write_file_atomic(&ppath, &bytes)
                            .map_err(anyhow::Error::msg)?;
                        println!(
                            "[REMOTE VIDEO LORA] Preview GIF step {p_step}: {}",
                            ppath.display()
                        );
                    }
                }
            }
            VideoLoraEventKind::VideoLoraEventArtifactChunk => {
                let asm = artifact_asm
                    .get_or_insert_with(|| ChunkedBlobAssembler::new(2 * 1024 * 1024 * 1024));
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
                        if let Some(parent) = cfg.output_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                std::fs::create_dir_all(parent)?;
                            }
                        }
                        zigma_core::training::write_file_atomic(&cfg.output_path, &bytes)
                            .map_err(anyhow::Error::msg)?;
                        println!(
                            "[REMOTE VIDEO LORA] Saved streamed artifact to {}",
                            cfg.output_path.display()
                        );
                    }
                }
            }
            VideoLoraEventKind::VideoLoraEventCompleted => {
                cancel_done.store(true, Ordering::Relaxed);
                let stopped_early =
                    cancel_flag.load(Ordering::SeqCst) || (ev.step as usize) < cfg.steps;
                telemetry_sink.finish(
                    if stopped_early { "Paused" } else { "Completed" },
                    if stopped_early { "paused" } else { "completed" },
                    ev.step as usize,
                );
                println!(
                    "[REMOTE VIDEO LORA] Completed {} step(s) (final loss: {:.4}, tensors={}, device={}) -> {}",
                    ev.step,
                    ev.loss,
                    ev.trainable_tensors,
                    ev.device_label,
                    cfg.output_path.display()
                );
                return Ok(true);
            }
            VideoLoraEventKind::VideoLoraEventError => {
                cancel_done.store(true, Ordering::Relaxed);
                telemetry_sink.finish("Failed", "failed", last_step);
                anyhow::bail!("Remote video LoRA training failed: {}", ev.status);
            }
        }
    }

    cancel_done.store(true, Ordering::Relaxed);
    telemetry_sink.finish("Completed", "completed", last_step);
    println!(
        "[REMOTE VIDEO LORA] Stream ended at step {} (last loss: {:.4})",
        last_step, final_loss
    );
    Ok(true)
}

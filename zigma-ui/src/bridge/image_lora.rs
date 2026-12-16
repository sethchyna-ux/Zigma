use super::paths::resolve_workspace_path;
use super::{ImageLoraLaunch, UiEvent};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use zigma_core::db::{now_ms, MetricPoint, RunRow, ZirconDb};
use zigma_core::training::video_dataset::collect_video_samples;
use zigma_core::training::{
    collect_image_samples, logical_worker_asset_reference, train_sd15_image_lora, train_video_lora,
    ChunkedBlobAssembler, DistributedCoordinatorClient, ImageLoraConfig, ImageLoraEvent,
    VideoLoraConfig, VideoLoraEvent, VideoTrainTarget,
};
use zigma_core::zgeneration::{
    ImageLoraDatasetEntry, ImageLoraEventKind, TrainImageLoraRequest, TrainVideoLoraRequest,
    VideoLoraDatasetEntry, VideoLoraEventKind,
};

pub(super) fn handle_start_image_lora(
    launch: Box<ImageLoraLaunch>,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    cancel_flag.store(false, Ordering::SeqCst);
    let _ = std::thread::Builder::new()
        .name("zigma-image-lora".into())
        .spawn(move || run_image_lora_job(*launch, tx, cancel_flag));
}

fn run_image_lora_job(
    launch: ImageLoraLaunch,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    let model_path = resolve_workspace_path(&launch.model_path);
    let image_dir = resolve_workspace_path(&launch.image_dir);
    let output_path = resolve_workspace_path(&launch.output_path);

    let db = ZirconDb::open_default().ok();
    let run_id = format!("ui-lora-{}", now_ms());
    if let Some(ref db) = db {
        let _ = db.register_run(&RunRow {
            run_id: run_id.clone(),
            pid: std::process::id(),
            source: "zigma-ui".into(),
            status: "running".into(),
            preset: if launch.is_video {
                "video_lora".into()
            } else {
                "image_lora".into()
            },
            backend: if launch.worker_endpoint.is_some() {
                "remote-cuda".into()
            } else {
                "local".into()
            },
            split_mode: if launch.worker_endpoint.is_some() {
                "remote".into()
            } else {
                "single".into()
            },
            worker_endpoint: launch.worker_endpoint.clone(),
            data_path: image_dir.display().to_string(),
            val_data_path: None,
            checkpoint_dir: output_path
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| ".".into()),
            plan_path: None,
            argv_json: "[]".into(),
            max_steps: launch.steps as u64,
            started_at_ms: now_ms(),
            heartbeat_ms: now_ms(),
        });
    }

    if let Some(ref worker_addr) = launch.worker_endpoint {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(err) => {
                if let Some(ref db) = db {
                    let _ = db.update_run_status(&run_id, "failed");
                }
                let _ = tx.send(UiEvent::ImageLoraError(format!(
                    "Failed starting Tokio runtime for remote LoRA: {err}"
                )));
                return;
            }
        };
        let res = if launch.is_video {
            rt.block_on(run_remote_video_lora(
                &launch,
                &model_path,
                &image_dir,
                &output_path,
                worker_addr,
                &tx,
                &cancel_flag,
                db.as_ref(),
                &run_id,
            ))
        } else {
            rt.block_on(run_remote_lora(
                &launch,
                &model_path,
                &image_dir,
                &output_path,
                worker_addr,
                &tx,
                &cancel_flag,
                db.as_ref(),
                &run_id,
            ))
        };
        if let Err(err) = res {
            if let Some(ref db) = db {
                let _ = db.update_run_status(&run_id, "failed");
            }
            let _ = tx.send(UiEvent::ImageLoraError(err));
        } else if let Some(ref db) = db {
            let status = if cancel_flag.load(Ordering::SeqCst) {
                "paused"
            } else {
                "completed"
            };
            let _ = db.update_run_status(&run_id, status);
        }
        return;
    }

    if launch.is_video {
        let target = match VideoTrainTarget::parse(&launch.video_train_target) {
            Ok(t) => t,
            Err(err) => {
                if let Some(ref db) = db {
                    let _ = db.update_run_status(&run_id, "failed");
                }
                let _ = tx.send(UiEvent::ImageLoraError(err));
                return;
            }
        };
        let motion_module_path = launch
            .motion_module_path
            .as_ref()
            .map(|p| resolve_workspace_path(p))
            .filter(|p| p.is_file());
        let cfg = VideoLoraConfig {
            model_path,
            motion_module_path,
            video_dir: image_dir,
            output_path: output_path.clone(),
            train_target: target,
            default_caption: launch.default_caption,
            resolution: launch.resolution,
            num_frames: launch.num_frames.max(2),
            frame_stride: launch.frame_stride.max(1),
            fps: 8,
            noise_offset_alpha: 0.1,
            micro_batches: launch.micro_batches.max(1),
            steps: launch.steps,
            learning_rate: launch.learning_rate,
            grad_clip_norm: launch.grad_clip_norm,
            warmup_steps: launch.warmup_steps,
            rank: launch.rank,
            alpha: launch.alpha,
            min_snr_gamma: launch.min_snr_gamma,
            caption_dropout: 0.0,
            random_flip: false,
            aspect_bucketing: true,
            base_storage_f16: true,
            resume_lora: None,
            preview_interval: launch.preview_interval,
            preview_prompt: launch.preview_prompt,
            preview_dir: None,
            prefer_cuda_sdxl: launch.allow_cuda_sdxl,
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
        };
        let total_steps = cfg.steps;
        let outcome = train_video_lora(&cfg, |event| match event {
            VideoLoraEvent::Stage { status } => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: 0,
                    total_steps,
                    loss: None,
                    lr: None,
                    status,
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEvent::DatasetLoaded {
                clip_count,
                num_frames,
            } => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: 0,
                    total_steps,
                    loss: None,
                    lr: None,
                    status: format!(
                        "Video dataset ready: {clip_count} clip(s) x {num_frames} frames"
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEvent::Step {
                step,
                total_steps,
                loss,
                lr,
                step_ms,
                grad_norm,
            } => {
                if let Some(ref db) = db {
                    let _ = db.insert_metric(
                        &run_id,
                        &MetricPoint {
                            step: step as u64,
                            tokens_seen: (step * cfg.num_frames) as u64,
                            train_loss: f64::from(loss),
                            val_loss: None,
                            tok_per_sec: if step_ms > 0.0 { 1000.0 / step_ms } else { 0.0 },
                            step_ms,
                            lr,
                            grad_norm,
                            boundary_kib: 0.0,
                            rpc_ms: 0.0,
                            vram_gib: None,
                        },
                    );
                }
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step,
                    total_steps,
                    loss: Some(loss),
                    lr: Some(lr),
                    status: format!(
                        "Video step {step}/{total_steps} · loss {loss:.4} · {step_ms:.1} ms"
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEvent::Preview {
                step,
                first_frame_png,
                ..
            } => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step,
                    total_steps,
                    loss: None,
                    lr: None,
                    status: format!("Generated animated GIF preview at step {step}"),
                    preview_png: (!first_frame_png.is_empty()).then_some(first_frame_png),
                    preview_step: Some(step),
                });
            }
            VideoLoraEvent::Saved {
                output_path,
                tensor_count,
            } => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: total_steps,
                    total_steps,
                    loss: None,
                    lr: None,
                    status: format!(
                        "Saved {tensor_count} video tensors to {}",
                        output_path.display()
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
        });
        match outcome {
            Ok(summary) => {
                if let Some(ref db) = db {
                    let status = if cancel_flag.load(Ordering::SeqCst)
                        || summary.steps_completed < total_steps
                    {
                        "paused"
                    } else {
                        "completed"
                    };
                    let _ = db.update_run_status(&run_id, status);
                }
                let _ = tx.send(UiEvent::ImageLoraFinished {
                    output_path: summary.output_path.display().to_string(),
                    steps_completed: summary.steps_completed,
                    final_loss: summary.final_loss,
                    lora_layers: summary.trainable_tensors,
                    device_label: summary.device_label,
                });
            }
            Err(err) => {
                if let Some(ref db) = db {
                    let _ = db.update_run_status(&run_id, "failed");
                }
                let _ = tx.send(UiEvent::ImageLoraError(err));
            }
        }
        return;
    }

    let cfg = ImageLoraConfig {
        model_path,
        image_dir,
        output_path: output_path.clone(),
        default_caption: launch.default_caption,
        resolution: launch.resolution,
        micro_batches: launch.micro_batches.max(1),
        steps: launch.steps,
        learning_rate: launch.learning_rate,
        grad_clip_norm: launch.grad_clip_norm,
        warmup_steps: launch.warmup_steps,
        rank: launch.rank,
        alpha: launch.alpha,
        min_snr_gamma: launch.min_snr_gamma,
        caption_dropout: 0.0,
        random_flip: false,
        aspect_bucketing: true,
        base_storage_f16: launch.base_storage_f16,
        resume_lora: None,
        preview_interval: launch.preview_interval,
        preview_prompt: launch.preview_prompt,
        preview_dir: None,
        prefer_cuda_sdxl: launch.allow_cuda_sdxl,
        seed: launch.seed,
        cancel_flag: Some(Arc::clone(&cancel_flag)),
    };

    let total_steps = cfg.steps;
    let outcome = train_sd15_image_lora(&cfg, |event| match event {
        ImageLoraEvent::Stage { status } => {
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step: 0,
                total_steps,
                loss: None,
                lr: None,
                status,
                preview_png: None,
                preview_step: None,
            });
        }
        ImageLoraEvent::DeviceSelected {
            device_label,
            is_cpu_fallback,
            ..
        } => {
            let mut status = format!("Device selected: {device_label}");
            if is_cpu_fallback {
                status.push_str(" (CPU fallback)");
            }
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step: 0,
                total_steps,
                loss: None,
                lr: None,
                status,
                preview_png: None,
                preview_step: None,
            });
        }
        ImageLoraEvent::DatasetLoaded { image_count } => {
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step: 0,
                total_steps,
                loss: None,
                lr: None,
                status: format!("Dataset ready: {image_count} image(s)"),
                preview_png: None,
                preview_step: None,
            });
        }
        ImageLoraEvent::Step {
            step,
            total_steps,
            loss,
            lr,
            step_ms,
        } => {
            if let Some(ref db) = db {
                let _ = db.insert_metric(
                    &run_id,
                    &MetricPoint {
                        step: step as u64,
                        tokens_seen: step as u64,
                        train_loss: f64::from(loss),
                        val_loss: None,
                        tok_per_sec: if step_ms > 0.0 { 1000.0 / step_ms } else { 0.0 },
                        step_ms,
                        lr,
                        grad_norm: 0.0,
                        boundary_kib: 0.0,
                        rpc_ms: 0.0,
                        vram_gib: None,
                    },
                );
            }
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step,
                total_steps,
                loss: Some(loss),
                lr: Some(lr),
                status: format!("Step {step}/{total_steps} · loss {loss:.4} · {step_ms:.1} ms"),
                preview_png: None,
                preview_step: None,
            });
        }
        ImageLoraEvent::Preview {
            step, png_bytes, ..
        } => {
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step,
                total_steps,
                loss: None,
                lr: None,
                status: format!("Generated preview at step {step}"),
                preview_png: Some(png_bytes),
                preview_step: Some(step),
            });
        }
        ImageLoraEvent::Saved {
            output_path,
            tensor_count,
        } => {
            let _ = tx.send(UiEvent::ImageLoraProgress {
                step: total_steps,
                total_steps,
                loss: None,
                lr: None,
                status: format!("Saved {tensor_count} tensors to {}", output_path.display()),
                preview_png: None,
                preview_step: None,
            });
        }
    });

    match outcome {
        Ok(summary) => {
            if let Some(ref db) = db {
                let status = if cancel_flag.load(Ordering::SeqCst) {
                    "paused"
                } else {
                    "completed"
                };
                let _ = db.update_run_status(&run_id, status);
            }
            let _ = tx.send(UiEvent::ImageLoraFinished {
                output_path: summary.output_path.display().to_string(),
                steps_completed: summary.steps_completed,
                final_loss: summary.final_loss,
                lora_layers: summary.lora_layers,
                device_label: summary.device_label,
            });
        }
        Err(err) => {
            if let Some(ref db) = db {
                let _ = db.update_run_status(&run_id, "failed");
            }
            let _ = tx.send(UiEvent::ImageLoraError(err));
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_remote_lora(
    launch: &ImageLoraLaunch,
    model_path: &Path,
    image_dir: &Path,
    output_path: &Path,
    worker_addr: &str,
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
    db: Option<&ZirconDb>,
    run_id: &str,
) -> Result<(), String> {
    let mut client = DistributedCoordinatorClient::connect_with_token(
        worker_addr.to_string(),
        crate::rpc_token::get(),
    )
        .await
        .map_err(|e| e.to_string())?;

    let inline_samples = if image_dir.is_dir() {
        let samples = collect_image_samples(image_dir, &launch.default_caption)?;
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            let file_name = s
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("sample.png")
                .to_string();
            let image_bytes = std::fs::read(&s.path)
                .map_err(|e| format!("Failed reading {}: {e}", s.path.display()))?;
            out.push(ImageLoraDatasetEntry {
                file_name,
                caption: s.caption,
                image_bytes,
            });
        }
        out
    } else {
        Vec::new()
    };

    let job_id = format!("ui-lora-{}", now_ms());
    let mut cancel_client = client.clone();
    let cancel_job_id = job_id.clone();
    let cancel_watch = Arc::clone(cancel_flag);
    let done_flag = Arc::new(AtomicBool::new(false));
    let done_task = Arc::clone(&done_flag);
    tokio::spawn(async move {
        while !done_task.load(Ordering::Relaxed) {
            if cancel_watch.load(Ordering::SeqCst) {
                let _ = cancel_client.cancel_image_lora(&cancel_job_id).await;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
    });

    let mut stream = client
        .train_image_lora(TrainImageLoraRequest {
            job_id,
            model_path: logical_worker_asset_reference(model_path),
            image_dir: logical_worker_asset_reference(image_dir),
            output_path: logical_worker_asset_reference(output_path),
            default_caption: launch.default_caption.clone(),
            resolution: launch.resolution as u32,
            micro_batches: launch.micro_batches.max(1) as u32,
            steps: launch.steps as u32,
            learning_rate: launch.learning_rate,
            grad_clip_norm: launch.grad_clip_norm,
            warmup_steps: launch.warmup_steps as u32,
            rank: launch.rank as u32,
            alpha: launch.alpha,
            min_snr_gamma: launch.min_snr_gamma.unwrap_or(0.0),
            caption_dropout: 0.0,
            random_flip: false,
            aspect_bucketing: true,
            base_storage_f16: launch.base_storage_f16,
            resume_lora: String::new(),
            preview_interval: launch.preview_interval as u32,
            preview_prompt: launch.preview_prompt.clone().unwrap_or_default(),
            allow_cuda_sdxl: launch.allow_cuda_sdxl,
            seed: launch.seed,
            inline_samples,
            stream_artifact: true,
        })
        .await
        .map_err(|e| e.to_string())?;

    let mut artifact_asm: Option<ChunkedBlobAssembler> = None;
    let mut preview_asm: Option<(u32, ChunkedBlobAssembler)> = None;
    let mut last_step = 0usize;
    let mut final_loss = 0.0f32;
    let mut lora_layers = 0usize;
    let mut device_label = "remote-worker".to_string();

    while let Some(ev) = stream.message().await.map_err(|e| e.to_string())? {
        let kind = ImageLoraEventKind::try_from(ev.kind)
            .unwrap_or(ImageLoraEventKind::ImageLoraEventStage);
        match kind {
            ImageLoraEventKind::ImageLoraEventStage => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: last_step,
                    total_steps: launch.steps,
                    loss: None,
                    lr: None,
                    status: ev.status,
                    preview_png: None,
                    preview_step: None,
                });
            }
            ImageLoraEventKind::ImageLoraEventDeviceSelected => {
                let status = if ev.device_label.is_empty() {
                    ev.status.clone()
                } else {
                    format!("Device selected: {}", ev.device_label)
                };
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: last_step,
                    total_steps: launch.steps,
                    loss: None,
                    lr: None,
                    status,
                    preview_png: None,
                    preview_step: None,
                });
            }
            ImageLoraEventKind::ImageLoraEventDatasetLoaded => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: 0,
                    total_steps: launch.steps,
                    loss: None,
                    lr: None,
                    status: format!("Worker loaded {} image(s)", ev.image_count),
                    preview_png: None,
                    preview_step: None,
                });
            }
            ImageLoraEventKind::ImageLoraEventStep => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                if let Some(db) = db {
                    let _ = db.insert_metric(
                        run_id,
                        &MetricPoint {
                            step: ev.step as u64,
                            tokens_seen: ev.step as u64,
                            train_loss: f64::from(ev.loss),
                            val_loss: None,
                            tok_per_sec: if ev.step_ms > 0.0 {
                                1000.0 / ev.step_ms
                            } else {
                                0.0
                            },
                            step_ms: ev.step_ms,
                            lr: ev.learning_rate,
                            grad_norm: 0.0,
                            boundary_kib: 0.0,
                            rpc_ms: 0.0,
                            vram_gib: None,
                        },
                    );
                }
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: last_step,
                    total_steps: ev.total_steps as usize,
                    loss: Some(ev.loss),
                    lr: Some(ev.learning_rate),
                    status: format!(
                        "Remote step {}/{} · loss {:.4} · {:.1} ms",
                        ev.step, ev.total_steps, ev.loss, ev.step_ms
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
            ImageLoraEventKind::ImageLoraEventPreview => {
                let (_, ref mut asm) = preview_asm
                    .get_or_insert_with(|| (ev.step, ChunkedBlobAssembler::new(64 * 1024 * 1024)));
                asm.push(
                    ev.chunk_offset,
                    ev.chunk_total_size,
                    &ev.chunk_data,
                    ev.chunk_eof,
                )?;
                if ev.chunk_eof {
                    if let Some((p_step, finished)) = preview_asm.take() {
                        let png_bytes = finished.finish()?;
                        let _ = tx.send(UiEvent::ImageLoraProgress {
                            step: p_step as usize,
                            total_steps: launch.steps,
                            loss: None,
                            lr: None,
                            status: format!("Received remote preview at step {p_step}"),
                            preview_png: Some(png_bytes),
                            preview_step: Some(p_step as usize),
                        });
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
                )?;
                if ev.chunk_eof {
                    if let Some(finished) = artifact_asm.take() {
                        let bytes = finished.finish()?;
                        zigma_core::training::write_file_atomic(output_path, &bytes)
                            .map_err(|e| format!("Failed atomically writing LoRA artifact: {e}"))?;
                    }
                }
            }
            ImageLoraEventKind::ImageLoraEventCompleted => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                lora_layers = ev.lora_layers as usize;
                if !ev.device_label.is_empty() {
                    device_label = ev.device_label;
                }
            }
            ImageLoraEventKind::ImageLoraEventError => {
                done_flag.store(true, Ordering::Relaxed);
                return Err(ev.status);
            }
        }
    }

    done_flag.store(true, Ordering::Relaxed);
    let _ = tx.send(UiEvent::ImageLoraFinished {
        output_path: output_path.display().to_string(),
        steps_completed: last_step,
        final_loss,
        lora_layers,
        device_label,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_remote_video_lora(
    launch: &ImageLoraLaunch,
    model_path: &Path,
    video_dir: &Path,
    output_path: &Path,
    worker_addr: &str,
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
    db: Option<&ZirconDb>,
    run_id: &str,
) -> Result<(), String> {
    let endpoint = if worker_addr.starts_with("http://") || worker_addr.starts_with("https://") {
        worker_addr.to_string()
    } else {
        format!("http://{worker_addr}")
    };
    let token = crate::rpc_token::get();
    let mut client = DistributedCoordinatorClient::connect_with_token(&endpoint, token)
        .await
        .map_err(|e| format!("Failed connecting to worker {endpoint}: {e}"))?;

    let inline_samples = if video_dir.is_dir() {
        let samples = collect_video_samples(video_dir, &launch.default_caption)?;
        let mut entries = Vec::with_capacity(samples.len());
        for s in samples {
            let p = s.source.display_path();
            if p.is_file() {
                let file_name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("clip.gif")
                    .to_string();
                let video_bytes = std::fs::read(p)
                    .map_err(|e| format!("Failed reading video clip {}: {e}", p.display()))?;
                entries.push(VideoLoraDatasetEntry {
                    file_name,
                    caption: s.caption,
                    video_bytes,
                });
            }
        }
        entries
    } else {
        Vec::new()
    };

    let job_id = format!("ui-vlora-{}", now_ms());
    let mut cancel_client = client.clone();
    let cancel_job_id = job_id.clone();
    let cancel_watch = Arc::clone(cancel_flag);
    let done_flag = Arc::new(AtomicBool::new(false));
    let done_task = Arc::clone(&done_flag);
    tokio::spawn(async move {
        while !done_task.load(Ordering::Relaxed) {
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
            model_path: logical_worker_asset_reference(model_path),
            motion_module_path: launch
                .motion_module_path
                .as_ref()
                .map(|path| logical_worker_asset_reference(path))
                .unwrap_or_default(),
            video_dir: logical_worker_asset_reference(video_dir),
            output_path: logical_worker_asset_reference(output_path),
            train_target: launch.video_train_target.clone(),
            default_caption: launch.default_caption.clone(),
            resolution: launch.resolution as u32,
            num_frames: launch.num_frames.max(2) as u32,
            frame_stride: launch.frame_stride.max(1) as u32,
            fps: 8,
            noise_offset_alpha: 0.1,
            micro_batches: launch.micro_batches.max(1) as u32,
            steps: launch.steps as u32,
            learning_rate: launch.learning_rate,
            grad_clip_norm: launch.grad_clip_norm,
            warmup_steps: launch.warmup_steps as u32,
            rank: launch.rank as u32,
            alpha: launch.alpha,
            min_snr_gamma: launch.min_snr_gamma.unwrap_or(0.0),
            caption_dropout: 0.0,
            random_flip: false,
            aspect_bucketing: true,
            base_storage_f16: true,
            resume_lora: String::new(),
            preview_interval: launch.preview_interval as u32,
            preview_prompt: launch.preview_prompt.clone().unwrap_or_default(),
            allow_cuda_sdxl: launch.allow_cuda_sdxl,
            seed: launch.seed,
            inline_samples,
            stream_artifact: true,
        })
        .await
        .map_err(|e| format!("TrainVideoLora RPC failed: {e}"))?;

    let mut last_step = 0usize;
    let mut final_loss = 0.0f32;
    let mut trainable_tensors = 0usize;
    let mut device_label = "remote-worker".to_string();
    let mut preview_gif_asm: Option<(u32, ChunkedBlobAssembler)> = None;
    let mut artifact_asm: Option<ChunkedBlobAssembler> = None;

    while let Some(ev) = stream
        .message()
        .await
        .map_err(|e| format!("TrainVideoLora stream error: {e}"))?
    {
        let kind = VideoLoraEventKind::try_from(ev.kind)
            .unwrap_or(VideoLoraEventKind::VideoLoraEventStage);
        match kind {
            VideoLoraEventKind::VideoLoraEventStage => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: last_step,
                    total_steps: launch.steps,
                    loss: None,
                    lr: None,
                    status: ev.status,
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEventKind::VideoLoraEventDatasetLoaded => {
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: 0,
                    total_steps: launch.steps,
                    loss: None,
                    lr: None,
                    status: format!(
                        "Remote video dataset ready: {} clip(s) x {} frames",
                        ev.clip_count, ev.num_frames
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEventKind::VideoLoraEventStep => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                if let Some(db) = db {
                    let _ = db.insert_metric(
                        run_id,
                        &MetricPoint {
                            step: ev.step as u64,
                            tokens_seen: (ev.step as usize * launch.num_frames.max(2)) as u64,
                            train_loss: f64::from(ev.loss),
                            val_loss: None,
                            tok_per_sec: if ev.step_ms > 0.0 {
                                1000.0 / ev.step_ms
                            } else {
                                0.0
                            },
                            step_ms: ev.step_ms,
                            lr: ev.learning_rate,
                            grad_norm: ev.grad_norm,
                            boundary_kib: 0.0,
                            rpc_ms: 0.0,
                            vram_gib: None,
                        },
                    );
                }
                let _ = tx.send(UiEvent::ImageLoraProgress {
                    step: last_step,
                    total_steps: ev.total_steps as usize,
                    loss: Some(ev.loss),
                    lr: Some(ev.learning_rate),
                    status: format!(
                        "Remote video step {}/{} · loss {:.4} · {:.1} ms",
                        ev.step, ev.total_steps, ev.loss, ev.step_ms
                    ),
                    preview_png: None,
                    preview_step: None,
                });
            }
            VideoLoraEventKind::VideoLoraEventPreviewGif => {
                let (_, ref mut asm) = preview_gif_asm
                    .get_or_insert_with(|| (ev.step, ChunkedBlobAssembler::new(64 * 1024 * 1024)));
                asm.push(
                    ev.chunk_offset,
                    ev.chunk_total_size,
                    &ev.chunk_data,
                    ev.chunk_eof,
                )?;
                if ev.chunk_eof {
                    if let Some((p_step, finished)) = preview_gif_asm.take() {
                        let gif_bytes = finished.finish()?;
                        let mut first_frame_png = None;
                        if let Ok(img) = image::load_from_memory(&gif_bytes) {
                            let mut cursor = std::io::Cursor::new(Vec::new());
                            if img.write_to(&mut cursor, image::ImageFormat::Png).is_ok() {
                                first_frame_png = Some(cursor.into_inner());
                            }
                        }
                        let _ = tx.send(UiEvent::ImageLoraProgress {
                            step: p_step as usize,
                            total_steps: launch.steps,
                            loss: None,
                            lr: None,
                            status: format!("Received remote video preview GIF at step {p_step}"),
                            preview_png: first_frame_png,
                            preview_step: Some(p_step as usize),
                        });
                    }
                }
            }
            VideoLoraEventKind::VideoLoraEventArtifactChunk => {
                let asm = artifact_asm
                    .get_or_insert_with(|| ChunkedBlobAssembler::new(2000 * 1024 * 1024));
                asm.push(
                    ev.chunk_offset,
                    ev.chunk_total_size,
                    &ev.chunk_data,
                    ev.chunk_eof,
                )?;
                if ev.chunk_eof {
                    if let Some(finished) = artifact_asm.take() {
                        let bytes = finished.finish()?;
                        zigma_core::training::write_file_atomic(output_path, &bytes).map_err(
                            |e| format!("Failed atomically writing video LoRA artifact: {e}"),
                        )?;
                    }
                }
            }
            VideoLoraEventKind::VideoLoraEventCompleted => {
                last_step = ev.step as usize;
                final_loss = ev.loss;
                trainable_tensors = ev.trainable_tensors as usize;
                if !ev.device_label.is_empty() {
                    device_label = ev.device_label;
                }
            }
            VideoLoraEventKind::VideoLoraEventError => {
                done_flag.store(true, Ordering::Relaxed);
                return Err(ev.status);
            }
        }
    }

    done_flag.store(true, Ordering::Relaxed);
    let _ = tx.send(UiEvent::ImageLoraFinished {
        output_path: output_path.display().to_string(),
        steps_completed: last_step,
        final_loss,
        lora_layers: trainable_tensors,
        device_label,
    });
    Ok(())
}

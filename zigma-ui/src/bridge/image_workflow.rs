use super::inference::{execute_model_generation, SamplingParams};
use super::{ImageWorkflowLaunch, UiEvent};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;
use zigma_core::db::ZirconDb;
use zigma_core::security::SecretGuardrail;
use zigma_core::training::{
    resolve_inference_tokenizer, CheckpointManager, InferenceTokenizerSpec, TransformerLm,
};

pub(super) fn handle_queue_image_workflow(
    launch: Box<ImageWorkflowLaunch>,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    let tx_clone = tx.clone();
    let _ = thread::Builder::new()
        .name("zigma-image-gen".into())
        .spawn(move || {
            let total_batch = launch.batch_count.clamp(1, 4);
            let base_seed = launch.seed;
            for b_idx in 0..total_batch {
                if b_idx > 0 && cancel_flag.load(Ordering::SeqCst) {
                    break;
                }
                let mut item = (*launch).clone();
                item.seed = base_seed.wrapping_add(b_idx as u64);
                let batch_done = b_idx + 1 == total_batch;
                let ok = run_image_workflow(
                    item,
                    tx_clone.clone(),
                    Arc::clone(&cancel_flag),
                    batch_done,
                );
                if !ok {
                    break;
                }
            }
        });
}

pub(super) fn run_image_workflow(
    launch: ImageWorkflowLaunch,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
    batch_done: bool,
) -> bool {
    let started = Instant::now();
    let guardrail = SecretGuardrail::new();
    if let Err(violation) = guardrail.validate_prompt_template(&launch.prompt) {
        let _ = tx.send(UiEvent::Error(format!(
            "Day-Zero Security Guardrail blocked prompt: {violation}"
        )));
        return false;
    }

    let compiled = launch.compiled.clone();
    let mut node_timings: Vec<(usize, f64)> = Vec::new();
    let mut record_node_timing = |node_id: usize, ms: f64| {
        if let Some((_, existing)) = node_timings.iter_mut().find(|(id, _)| *id == node_id) {
            *existing += ms;
        } else {
            node_timings.push((node_id, ms));
        }
    };

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    // Optional Zigma / Cora LLM Prompt Expander node (only when wired & active in graph)
    let mut final_prompt = launch.prompt.clone();
    let mut prompt_was_expanded = false;
    let model_is_cora_llm = zigma_core::inference::model_loader::is_llm_safetensors(Path::new(
        launch.model_path.trim(),
    ));
    let effective_llm_ckpt = if model_is_cora_llm {
        Some(PathBuf::from(launch.model_path.trim()))
    } else {
        launch.llm_checkpoint.clone()
    };
    if let Some(llm_node_id) = compiled.llm_expander_node_id {
        if launch.use_llm_expander {
            let t_llm = Instant::now();
            let _ = tx.send(UiEvent::ImageNodeProgress {
                node_id: Some(llm_node_id),
                step: 0,
                total_steps: launch.steps,
                ms_per_step: 0.0,
                status: "Expanding prompt with Cora / Zigma LLM checkpoint...".into(),
                expanded_prompt: None,
                preview_png: None,
            });
            if let Some(ref ckpt_path) = effective_llm_ckpt {
                if zigma_core::inference::model_loader::is_llm_safetensors(ckpt_path) {
                    let director_sys = "You are Cora's Visual Photography Director. Convert the user's idea into a single comma-separated 35mm photography prompt featuring Cora (18yo female, neon purple hair, hazel eyes, East Tennessee cyberpunk systems engineer, playful knowing smirk), describing her pose, outfit, setting, and lighting. Output ONLY comma-separated visual tags.";
                    let llm_params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                        model_path: ckpt_path.clone(),
                        tokenizer_path: None,
                        prompt: format!("Scene idea: {}\nVisual photography tags:", launch.prompt),
                        system_prompt: Some(director_sys.to_string()),
                        max_new_tokens: 48,
                        temperature: launch.temperature,
                        top_k: 40,
                        top_p: 0.9,
                        seed: launch.seed,
                        stop_sequence: Some("\n".to_string()),
                    };
                    if let Ok(out) =
                        zigma_core::inference::model_loader::run_safetensors_llm_generation(
                            &llm_params,
                            |_| {},
                        )
                    {
                        let cleaned = out.text.trim();
                        if !cleaned.is_empty() {
                            final_prompt = format!(
                                "cora persona, {cleaned}, candid raw 35mm photography, volumetric lighting, sharp focus"
                            );
                        }
                    }
                } else if let Ok(ckpt) = CheckpointManager::load(ckpt_path) {
                    let mut model = TransformerLm::new(ckpt.config);
                    model.load_weights(&ckpt.weights);
                    let ckpt_trainer = ckpt.resume.trainer.as_ref();
                    if let Ok(tok) = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                        explicit_path: None,
                        explicit_strategy: None,
                        checkpoint_path: Some(ckpt_path),
                        model_vocab_size: model.config.vocab_size,
                        checkpoint_tokenizer_id: ckpt_trainer
                            .and_then(|t| t.tokenizer_id.as_deref()),
                        checkpoint_tokenizer_sha256: ckpt_trainer
                            .and_then(|t| t.tokenizer_sha256.as_deref()),
                    }) {
                        let params = SamplingParams {
                            prompt: &launch.prompt,
                            tokens: 18,
                            temperature: launch.temperature,
                            top_k: 30,
                            top_p: 0.9,
                            seed: launch.seed,
                        };
                        if let Ok(out) = execute_model_generation(
                            &model,
                            &params,
                            None,
                            None,
                            false,
                            tok.as_ref(),
                            None,
                            |_| {},
                        ) {
                            final_prompt = format!(
                                "{}, volumetric lighting, ultra-detailed, sharp focus",
                                out.text.trim()
                            );
                        }
                    }
                }
            }
            if final_prompt == launch.prompt {
                final_prompt = format!(
                    "{}, volumetric lighting, subsurface scattering, 8k masterwork",
                    launch.prompt.trim()
                );
            }
            prompt_was_expanded = true;
            record_node_timing(llm_node_id, t_llm.elapsed().as_secs_f64() * 1000.0);
        }
    }

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    let total_steps = launch.steps.max(1);
    let t_sampler = Instant::now();
    let mut neural_video_frames_png: Option<Vec<Vec<u8>>> = None;
    let mut neural_video_rgba_frames: Option<
        Vec<zigma_core::inference::sd_pipeline::SdImageBuffer>,
    > = None;
    let (base_rgba, sampler_ms, device_label) = if launch.workflow_mode == "ltx" {
        let model_file = PathBuf::from(launch.model_path.trim());
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "LTX-Video 2B checkpoint not found: {}. Use Browse… to pick an LTX .safetensors or .gguf file.",
                model_file.display()
            )));
            return false;
        }
        let ltx_params = zigma_core::inference::ltx_pipeline::LtxGenerationParams {
            model_path: model_file,
            vae_path: launch.ltx_vae_path.clone(),
            t5_path: launch.ltx_t5_path.clone(),
            t5_tokenizer_path: None,
            i2v_source_image: launch.i2v_source_image_path.clone(),
            prompt: final_prompt.clone(),
            negative_prompt: launch.negative_prompt.clone(),
            width: launch.width as usize,
            height: launch.height as usize,
            num_frames: (launch.num_frames as usize).clamp(9, 65),
            fps: launch.fps.clamp(1, 60),
            steps: total_steps,
            cfg_scale: f64::from(launch.cfg_scale),
            stg_scale: launch.ltx_stg_scale.max(0.0),
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
        };
        let mut step_times = Vec::new();
        let ltx_out = match zigma_core::inference::ltx_pipeline::run_ltx_video_pipeline_with_events(
            &ltx_params,
            |event| {
                use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                match event {
                    SdPipelineEvent::StageStarted { status, .. } => {
                        let _ = tx.send(UiEvent::ImageNodeProgress {
                            node_id: Some(compiled.sampler_node_id),
                            step: 0,
                            total_steps,
                            ms_per_step: 0.0,
                            status,
                            expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                            preview_png: None,
                        });
                    }
                    SdPipelineEvent::DenoiseStep {
                        step,
                        total_steps: tot,
                        step_ms,
                        ..
                    } => {
                        step_times.push(step_ms);
                        let _ = tx.send(UiEvent::ImageNodeProgress {
                            node_id: Some(compiled.sampler_node_id),
                            step,
                            total_steps: tot,
                            ms_per_step: step_ms,
                            status: format!(
                                "LTX-Video 2B FlowMatch step {step}/{tot} ({step_ms:.1} ms/step)"
                            ),
                            expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                            preview_png: None,
                        });
                    }
                    _ => {}
                }
            },
        ) {
            Ok(out) => out,
            Err(err) => {
                let _ = tx.send(UiEvent::Error(err));
                return false;
            }
        };
        let first_frame = match ltx_out.frames.first() {
            Some(buf) => {
                match image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba.clone()) {
                    Some(img) => img,
                    None => {
                        let _ = tx.send(UiEvent::Error(
                            "Failed to assemble LTX-Video first frame RGBA".into(),
                        ));
                        return false;
                    }
                }
            }
            None => {
                let _ = tx.send(UiEvent::Error("LTX-Video produced zero frames".into()));
                return false;
            }
        };
        neural_video_frames_png = Some(ltx_out.frames_png);
        neural_video_rgba_frames = Some(ltx_out.frames);
        let denoise_ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum()
        };
        (
            first_frame,
            denoise_ms,
            format!("{} — {}", ltx_out.architecture, ltx_out.device_label),
        )
    } else if compiled.motion_module_node_id.is_some() {
        let mut model_file = PathBuf::from(launch.model_path.trim());
        if zigma_core::inference::model_loader::is_llm_safetensors(&model_file) {
            let fallback = PathBuf::from("models/CyberRealistic_FINAL_FP16.safetensors");
            if fallback.is_file() {
                model_file = fallback;
            }
        }
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "Model checkpoint not found: {}. Use Browse… to pick a .safetensors SD checkpoint.",
                model_file.display()
            )));
            return false;
        }
        let motion_module_path = launch
            .motion_module_path
            .as_ref()
            .filter(|p| p.is_file())
            .cloned();
        let vid_params = zigma_core::inference::video_pipeline::VideoGenerationParams {
            model_path: model_file,
            motion_module_path,
            lora_path: compiled
                .lora_node_id
                .and(launch.lora_path.as_ref())
                .map(PathBuf::from),
            lora_scale: launch.lora_scale,
            i2v_source_image: compiled
                .i2v_anchor_mode
                .then(|| launch.i2v_source_image_path.clone())
                .flatten(),
            i2v_noise_aug: launch.i2v_noise_aug,
            prompt: final_prompt.clone(),
            negative_prompt: launch.negative_prompt.clone(),
            width: launch.width as usize,
            height: launch.height as usize,
            num_frames: (launch.num_frames as usize).clamp(2, 64),
            fps: launch.fps.clamp(1, 30),
            motion_scale: launch.motion_scale,
            temporal_noise_alpha: 0.1,
            steps: total_steps,
            cfg_scale: f64::from(launch.cfg_scale),
            sampler: launch.sampler.clone(),
            scheduler: launch.scheduler.clone(),
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
        };
        let mut step_times = Vec::new();
        let vid_out =
            match zigma_core::inference::video_pipeline::run_safetensors_video_pipeline_with_events(
                &vid_params,
                |event| {
                    if cancel_flag.load(Ordering::SeqCst) {
                        return;
                    }
                    use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                    match event {
                        SdPipelineEvent::StageStarted { status, .. } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: compiled.motion_module_node_id,
                                step: 0,
                                total_steps,
                                ms_per_step: 0.0,
                                status,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                        SdPipelineEvent::StageCompleted { elapsed_ms, .. } => {
                            if let Some(nid) = compiled.motion_module_node_id {
                                record_node_timing(nid, elapsed_ms);
                            }
                        }
                        SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps: tot,
                            step_ms,
                            preview,
                        } => {
                            step_times.push(step_ms);
                            let preview_png = preview.and_then(|buf| {
                                let img =
                                    image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba)?;
                                let mut bytes = Vec::new();
                                let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                                image::ImageEncoder::write_image(
                                    encoder,
                                    img.as_raw(),
                                    img.width(),
                                    img.height(),
                                    image::ExtendedColorType::Rgba8,
                                )
                                .ok()?;
                                Some(bytes)
                            });
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step,
                                total_steps: tot,
                                ms_per_step: step_ms,
                                status: format!(
                                    "Neural Video Diffusion ({}f) — step {}/{} ({:.1} ms/step)",
                                    vid_params.num_frames, step, tot, step_ms
                                ),
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png,
                            });
                        }
                        SdPipelineEvent::RemoteFallback { reason, .. } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step: step_times.len(),
                                total_steps,
                                ms_per_step: 0.0,
                                status: reason,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                    }
                },
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(format!(
                        "Neural Video Diffusion pipeline error: {err}"
                    )));
                    return false;
                }
            };
        let first = match vid_out.frames.first() {
            Some(f) => match image::RgbaImage::from_raw(f.width, f.height, f.rgba.clone()) {
                Some(img) => img,
                None => {
                    let _ = tx.send(UiEvent::Error(
                        "Failed to construct RGBA buffer from neural video frame 0".into(),
                    ));
                    return false;
                }
            },
            None => {
                let _ = tx.send(UiEvent::Error(
                    "Neural video pipeline produced zero frames".into(),
                ));
                return false;
            }
        };
        let ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum::<f64>()
        };
        neural_video_frames_png = Some(vid_out.frames_png);
        neural_video_rgba_frames = Some(vid_out.frames);
        (first, ms, vid_out.device_label)
    } else if compiled.i2v_anchor_mode {
        let Some(ref anchor_path) = launch.i2v_source_image_path else {
            let _ = tx.send(UiEvent::Error(
                "LoadI2vImage node is active but no anchor image path was supplied".into(),
            ));
            return false;
        };
        let t_anchor = Instant::now();
        let anchor_rgba = match image::open(anchor_path) {
            Ok(img) => img.to_rgba8(),
            Err(err) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "Failed to open I2V source image {}: {err}",
                    anchor_path.display()
                )));
                return false;
            }
        };
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        record_node_timing(compiled.latent_node_id, anchor_ms);
        let _ = tx.send(UiEvent::ImageNodeProgress {
            node_id: Some(compiled.latent_node_id),
            step: total_steps,
            total_steps,
            ms_per_step: anchor_ms / total_steps as f64,
            status: format!(
                "Loaded 2D motion anchor ({}x{}) — skipping diffusion and applying {} bilinear camera frames...",
                anchor_rgba.width(),
                anchor_rgba.height(),
                launch.num_frames.clamp(4, 64)
            ),
            expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
            preview_png: None,
        });
        (anchor_rgba, anchor_ms.max(0.01), "2D-Anchor".to_string())
    } else {
        let mut model_file = PathBuf::from(launch.model_path.trim());
        if zigma_core::inference::model_loader::is_llm_safetensors(&model_file) {
            let mut sd_fallbacks = Vec::new();
            if let Some(explicit) = std::env::var_os("ZIGMA_DEFAULT_SD_MODEL") {
                if !explicit.is_empty() {
                    sd_fallbacks.push(PathBuf::from(explicit));
                }
            }
            sd_fallbacks.push(PathBuf::from(
                "models/CyberRealistic_FINAL_FP16.safetensors",
            ));
            if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
                if !ws.is_empty() {
                    sd_fallbacks.push(
                        PathBuf::from(ws).join("models/CyberRealistic_FINAL_FP16.safetensors"),
                    );
                }
            }
            for env_var in ["HOME", "USERPROFILE"] {
                if let Some(home) = std::env::var_os(env_var) {
                    if !home.is_empty() {
                        sd_fallbacks.push(
                            PathBuf::from(home)
                                .join("Zigma/models/CyberRealistic_FINAL_FP16.safetensors"),
                        );
                    }
                }
            }
            for sd_fallback in sd_fallbacks {
                if sd_fallback.is_file() {
                    model_file = sd_fallback;
                    break;
                }
            }
        }
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "Model checkpoint not found: {}. Use Browse… to pick a .safetensors or .gguf checkpoint.",
                model_file.display()
            )));
            return false;
        }

        let is_gguf_model = model_file
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));

        let sd_params = zigma_core::inference::sd_pipeline::SdGenerationParams {
            model_path: model_file,
            lora_path: compiled
                .lora_node_id
                .and(launch.lora_path.as_ref())
                .map(PathBuf::from),
            lora_scale: launch.lora_scale,
            extra_loras: if compiled.lora_node_id.is_some() {
                launch.extra_loras.clone()
            } else {
                Vec::new()
            },
            init_image: launch.init_image_path.clone(),
            inpaint_mask: launch.inpaint_mask.clone(),
            control_image: launch.control_image_path.clone(),
            control_mode: launch.control_mode.clone(),
            control_strength: launch.control_strength,
            denoise: launch.denoise,
            prompt: final_prompt.clone(),
            negative_prompt: launch.negative_prompt.clone(),
            width: launch.width as usize,
            height: launch.height as usize,
            steps: total_steps,
            cfg_scale: f64::from(launch.cfg_scale),
            sampler: launch.sampler.clone(),
            scheduler: launch.scheduler.clone(),
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            worker_endpoint: launch.worker_endpoint.clone(),
        };

        let stage_to_node =
            |stage: zigma_core::inference::sd_pipeline::SdPipelineStage| -> Option<usize> {
                use zigma_core::inference::sd_pipeline::SdPipelineStage;
                match stage {
                    SdPipelineStage::CheckpointLoad | SdPipelineStage::UnetLoad => {
                        compiled.checkpoint_node_id
                    }
                    SdPipelineStage::LoraApply => compiled.lora_node_id,
                    SdPipelineStage::ClipPositive => compiled.clip_pos_node_id,
                    SdPipelineStage::ClipNegative => compiled.clip_neg_node_id,
                    SdPipelineStage::LatentInit => Some(compiled.latent_node_id),
                    SdPipelineStage::Denoise => Some(compiled.sampler_node_id),
                    SdPipelineStage::VaeDecode => Some(compiled.vae_node_id),
                }
            };

        let mut step_times = Vec::new();
        let mut active_device_banner = launch.backend.clone();
        let mut dispatch_event = |event: zigma_core::inference::sd_pipeline::SdPipelineEvent| {
            if cancel_flag.load(Ordering::SeqCst) {
                return;
            }
            use zigma_core::inference::sd_pipeline::SdPipelineEvent;
            match event {
                SdPipelineEvent::StageStarted { stage, status } => {
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: stage_to_node(stage),
                        step: 0,
                        total_steps,
                        ms_per_step: 0.0,
                        status,
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png: None,
                    });
                }
                SdPipelineEvent::StageCompleted { stage, elapsed_ms } => {
                    if let Some(nid) = stage_to_node(stage) {
                        record_node_timing(nid, elapsed_ms);
                    }
                }
                SdPipelineEvent::DenoiseStep {
                    step,
                    total_steps: tot,
                    step_ms,
                    preview,
                } => {
                    step_times.push(step_ms);
                    let preview_png = preview.and_then(|buf| {
                        let preview_w = (launch.width / 4).clamp(128, 320);
                        let preview_h = (launch.height / 4).clamp(128, 320);
                        let img = image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba)?;
                        let resized = image::imageops::resize(
                            &img,
                            preview_w,
                            preview_h,
                            image::imageops::FilterType::Triangle,
                        );
                        let mut bytes = Vec::new();
                        let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                        image::ImageEncoder::write_image(
                            encoder,
                            resized.as_raw(),
                            preview_w,
                            preview_h,
                            image::ExtendedColorType::Rgba8,
                        )
                        .ok()?;
                        Some(bytes)
                    });
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: Some(compiled.sampler_node_id),
                        step,
                        total_steps: tot,
                        ms_per_step: step_ms,
                        status: format!(
                            "KSampler ({} / {}) on {} — step {}/{} ({:.1} ms/step)",
                            launch.sampler,
                            launch.scheduler,
                            active_device_banner,
                            step,
                            tot,
                            step_ms
                        ),
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png,
                    });
                }
                SdPipelineEvent::RemoteFallback {
                    reason,
                    device_label,
                } => {
                    active_device_banner = device_label;
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: Some(compiled.sampler_node_id),
                        step: step_times.len(),
                        total_steps,
                        ms_per_step: 0.0,
                        status: format!("Worker fallback -> {active_device_banner}: {reason}"),
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png: None,
                    });
                }
            }
        };

        let pipeline_result = if is_gguf_model {
            let dit_params = zigma_core::inference::dit_gguf_pipeline::DitGgufParams {
                model_path: sd_params.model_path.clone(),
                text_encoder_path: launch.ltx_t5_path.clone(),
                vae_path: launch.ltx_vae_path.clone(),
                prompt: sd_params.prompt.clone(),
                negative_prompt: sd_params.negative_prompt.clone(),
                width: sd_params.width,
                height: sd_params.height,
                steps: sd_params.steps,
                cfg_scale: sd_params.cfg_scale,
                seed: sd_params.seed,
                cancel_flag: sd_params.cancel_flag.clone(),
            };
            zigma_core::inference::dit_gguf_pipeline::run_dit_gguf_pipeline(
                &dit_params,
                &mut dispatch_event,
            )
        } else {
            zigma_core::inference::sd_pipeline::run_safetensors_sd_pipeline_with_events(
                &sd_params,
                &mut dispatch_event,
            )
        };

        let sd_out = match pipeline_result {
                Ok(out) => out,
                Err(err) => {
                    if !cancel_flag.load(Ordering::SeqCst) {
                        let _ = tx.send(UiEvent::Error(format!(
                            "Stable Diffusion pipeline error: {err}"
                        )));
                    }
                    return false;
                }
            };

        let ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum::<f64>()
        };
        let Some(rgba) =
            image::RgbaImage::from_raw(sd_out.image.width, sd_out.image.height, sd_out.image.rgba)
        else {
            let _ = tx.send(UiEvent::Error(
                "Failed to construct RGBA buffer from SD output".into(),
            ));
            return false;
        };
        (rgba, ms, sd_out.device_label)
    };

    let t_encode = Instant::now();
    let mut final_png = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut final_png);
    if let Err(err) = image::ImageEncoder::write_image(
        encoder,
        base_rgba.as_raw(),
        base_rgba.width(),
        base_rgba.height(),
        image::ExtendedColorType::Rgba8,
    ) {
        let _ = tx.send(UiEvent::Error(format!("Failed to encode final PNG: {err}")));
        return false;
    }

    let is_video = compiled.export_2d_camera_motion || compiled.motion_module_node_id.is_some();
    let out_dir = PathBuf::from(".zigma/outputs");
    if compiled.save_to_disk {
        if let Err(err) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to create output directory {}: {err}",
                out_dir.display()
            )));
            return false;
        }
    }
    let prefix = if is_video { "vid" } else { "img" };
    let job_id = format!(
        "{prefix}_{}_{}",
        zigma_core::db::now_ms(),
        launch.seed % 10000
    );
    let (out_path_display, video_frames_png) = if let (Some(frames_png), Some(rgba_frames)) =
        (neural_video_frames_png, neural_video_rgba_frames)
    {
        let gif_path = out_dir.join(format!("{job_id}.gif"));
        let mp4_path = out_dir.join(format!("{job_id}.mp4"));
        if compiled.save_to_disk {
            let _ = zigma_core::inference::video_pipeline::export_video_frames_to_disk(
                &rgba_frames,
                launch.fps.clamp(1, 30),
                &gif_path,
                Some(&mp4_path),
            );
        }
        if let Some(first_frame) = frames_png.first() {
            final_png = first_frame.clone();
        }
        let path_str = if compiled.save_to_disk {
            gif_path.display().to_string()
        } else {
            "(preview only — save node bypassed)".into()
        };
        (path_str, frames_png)
    } else if is_video {
        let gif_path = out_dir.join(format!("{job_id}.gif"));
        let frames = build_temporal_video_frames_and_gif(
            &base_rgba,
            launch.num_frames,
            launch.fps,
            launch.motion_scale,
            launch.i2v_noise_aug,
            &launch.camera_motion,
            launch.seed,
            compiled.save_to_disk.then_some(gif_path.as_path()),
        );
        if compiled.save_to_disk {
            let mp4_path = out_dir.join(format!("{job_id}.mp4"));
            let _ = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    &gif_path.to_string_lossy(),
                    "-movflags",
                    "faststart",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    &mp4_path.to_string_lossy(),
                ])
                .output();
        }
        if let Some(first_frame) = frames.first() {
            final_png = first_frame.clone();
        }
        let path_str = if compiled.save_to_disk {
            gif_path.display().to_string()
        } else {
            "(preview only — save node bypassed)".into()
        };
        (path_str, frames)
    } else if compiled.save_to_disk {
        let png_path = out_dir.join(format!("{job_id}.png"));
        if let Err(err) = std::fs::write(&png_path, &final_png) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to save PNG {}: {err}",
                png_path.display()
            )));
            return false;
        }
        (png_path.display().to_string(), Vec::new())
    } else {
        ("(preview only — save node bypassed)".into(), Vec::new())
    };
    record_node_timing(
        compiled.output_node_id,
        t_encode.elapsed().as_secs_f64() * 1000.0,
    );

    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = sampler_ms / total_steps as f64;

    let row = zigma_core::db::ImageGenerationRow {
        job_id,
        prompt: launch.prompt,
        expanded_prompt: if prompt_was_expanded {
            final_prompt
        } else {
            String::new()
        },
        negative_prompt: launch.negative_prompt,
        model_path: launch.model_path,
        lora_path: compiled.lora_node_id.and(launch.lora_path),
        lora_scale: f64::from(launch.lora_scale),
        width: base_rgba.width(),
        height: base_rgba.height(),
        steps: total_steps as u32,
        cfg_scale: f64::from(launch.cfg_scale),
        seed: launch.seed,
        sampler: format!("{}_{}", launch.sampler, launch.scheduler),
        backend: device_label,
        total_ms,
        ms_per_step,
        output_png_path: out_path_display,
        workflow_json: launch.workflow_json,
        created_at_ms: zigma_core::db::now_ms(),
    };

    if compiled.save_to_disk {
        if let Ok(db) = ZirconDb::open_default() {
            let _ = db.insert_image_generation(&row);
        }
    }

    let _ = tx.send(UiEvent::ImageWorkflowFinished {
        row: Box::new(row),
        png_bytes: final_png,
        video_frames_png,
        node_timings,
        batch_done,
    });
    true
}

/// Generates an N-frame coherent 2D camera pan/zoom sequence from a base image using bilinear
/// sampling and saves an animated `.gif` when `out_gif_path` is provided.
#[allow(clippy::too_many_arguments)]
fn build_temporal_video_frames_and_gif(
    base_rgba: &image::RgbaImage,
    num_frames: u32,
    fps: u32,
    motion_scale: f32,
    i2v_noise_aug: f32,
    camera_motion: &str,
    seed: u64,
    out_gif_path: Option<&std::path::Path>,
) -> Vec<Vec<u8>> {
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::codecs::png::PngEncoder;
    use image::{Delay, Frame, ImageEncoder};

    let (w, h) = base_rgba.dimensions();
    let total_f = num_frames.clamp(4, 64);
    let mut frames_png = Vec::with_capacity(total_f as usize);
    let mut gif_frames = Vec::with_capacity(total_f as usize);
    let delay_ms = (1000 / fps.max(1)).max(20);

    for f_idx in 0..total_f {
        let t = f_idx as f32 / (total_f.max(1) as f32);
        let phase = t * std::f32::consts::TAU;
        let mut frame_img = image::RgbaImage::new(w, h);

        let (zoom, pan_x, pan_y) = match camera_motion {
            "zoom_in" => (1.0 + 0.14 * t * motion_scale, 0.0, -0.02 * t * motion_scale),
            "pan_left" => (1.06, -0.08 * (t - 0.5) * motion_scale, 0.0),
            "pan_right" => (1.06, 0.08 * (t - 0.5) * motion_scale, 0.0),
            "orbit" => (
                1.08,
                0.045 * phase.sin() * motion_scale,
                0.025 * phase.cos() * motion_scale,
            ),
            _ => (1.0 + 0.04 * (phase * 0.5).sin() * motion_scale, 0.0, 0.0),
        };

        for y in 0..h {
            let yn = (y as f32 / h.max(1) as f32) - 0.5;
            for x in 0..w {
                let xn = (x as f32 / w.max(1) as f32) - 0.5;

                let ripple_x = if yn > 0.05 {
                    (yn * 28.0 + phase).sin() * 0.0045 * motion_scale
                } else {
                    (yn * 10.0 + phase).cos() * 0.0015 * motion_scale
                };
                let ripple_y = if yn > 0.05 {
                    (xn * 24.0 - phase).cos() * 0.0035 * motion_scale
                } else {
                    0.0
                };

                let src_xf = ((xn / zoom) + pan_x + ripple_x + 0.5) * (w.saturating_sub(1) as f32);
                let src_yf = ((yn / zoom) + pan_y + ripple_y + 0.5) * (h.saturating_sub(1) as f32);

                let px =
                    bilinear_sample_rgba(base_rgba, src_xf, src_yf, phase, i2v_noise_aug, seed);
                frame_img.put_pixel(x, y, px);
            }
        }

        let mut png_buf = Vec::new();
        let encoder = PngEncoder::new(&mut png_buf);
        let _ = encoder.write_image(frame_img.as_raw(), w, h, image::ExtendedColorType::Rgba8);
        frames_png.push(png_buf);

        if out_gif_path.is_some() {
            let delay = Delay::from_numer_denom_ms(delay_ms, 1);
            gif_frames.push(Frame::from_parts(frame_img, 0, 0, delay));
        }
    }

    if let Some(gif_path) = out_gif_path {
        if let Ok(file) = std::fs::File::create(gif_path) {
            let mut gif_enc = GifEncoder::new_with_speed(file, 10);
            let _ = gif_enc.set_repeat(Repeat::Infinite);
            let _ = gif_enc.encode_frames(gif_frames);
        }
    }

    frames_png
}

fn bilinear_sample_rgba(
    img: &image::RgbaImage,
    x: f32,
    y: f32,
    phase: f32,
    i2v_noise_aug: f32,
    _seed: u64,
) -> image::Rgba<u8> {
    let (w, h) = img.dimensions();
    let x_clamped = x.clamp(0.0, (w.saturating_sub(1)) as f32);
    let y_clamped = y.clamp(0.0, (h.saturating_sub(1)) as f32);

    let x0 = x_clamped.floor() as u32;
    let y0 = y_clamped.floor() as u32;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));

    let fx = x_clamped - x0 as f32;
    let fy = y_clamped - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let shimmer_amp = (0.015 + 0.05 * i2v_noise_aug).clamp(0.005, 0.08);
    let shimmer = 1.0 + shimmer_amp * (phase + (x_clamped + y_clamped) * 0.03).sin();
    let mut out = [0u8; 4];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        let val = (top * (1.0 - fy) + bot * fy) * shimmer;
        out[c] = val.clamp(0.0, 255.0) as u8;
    }
    out[3] = 255;
    image::Rgba(out)
}

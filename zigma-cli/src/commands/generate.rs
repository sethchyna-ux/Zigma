use crate::args::Args;
use crate::commands::{cli_provided, plan::LoadedPlanContext, validate_and_resolve_plan_lora};
use clap::ArgMatches;
use std::path::{Path, PathBuf};
use zigma_core::compute::{PagedTensorStore, SplitMode};
use zigma_core::training::{
    generate_audio_response, generate_vision_caption, load_audio_checkpoint_state,
    load_vision_checkpoint, resolve_inference_tokenizer, select_vision_device,
    AudioGenerateRequest, CheckpointManager, GenerationConfig, InferenceTokenizerSpec,
    TextGenerator, Tokenizer, TransformerLm, VisionCaptionRequest,
};

pub(crate) async fn run(
    args: &Args,
    matches: &ArgMatches,
    plan_ctx: &LoadedPlanContext,
) -> anyhow::Result<bool> {
    if !args.generate {
        return Ok(false);
    }
    println!("================================================================================");
    println!("                   ZIGMA AUTOREGRESSIVE TEXT GENERATION ENGINE                  ");
    println!("================================================================================");

    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("./checkpoints"));
    let ckpt_path = match args.checkpoint {
        Some(ref p) => p.clone(),
        None => {
            let mgr = CheckpointManager::new(&ckpt_dir)?;
            let latest_dir = mgr
                .latest_dir()?
                .ok_or_else(|| anyhow::anyhow!("No checkpoints found in {}", ckpt_dir.display()))?;
            if let Ok(meta) = CheckpointManager::load_metadata(&latest_dir) {
                println!(
                    "Auto-detected latest checkpoint: step {} (loss: {:.4})",
                    meta.step, meta.loss
                );
            }
            latest_dir
        }
    };

    println!("Loading checkpoint snapshot from: {}", ckpt_path.display());
    if let Some(ref worker_url) = args.inference_worker {
        anyhow::ensure!(
            args.image.is_none() && args.audio.is_none(),
            "--inference-worker currently offloads text LLM generation; omit --image/--audio"
        );
        println!("Remote Worker Endpoint: {}", worker_url.trim());
        println!("Source Model/Checkpoint: {}", ckpt_path.display());
        println!(
            "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, Max-Tokens={}, Seed={}",
            args.temperature, args.top_k, args.top_p, args.max_new_tokens, args.seed
        );
        println!("Prompt:                 \"{}\"", args.prompt);
        println!(
            "--------------------------------------------------------------------------------"
        );
        let params = zigma_core::inference::remote_llm::RemoteLlmParams {
            endpoint: worker_url.trim().to_string(),
            model_or_checkpoint_path: ckpt_path.clone(),
            tokenizer_path: args.effective_tokenizer_path().map(PathBuf::from),
            prompt: args.prompt.clone(),
            system_prompt: None,
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            seed: args.seed,
            stop_sequence: None,
            repeat_penalty: args.repeat_penalty,
            adb_auto_stage: true,
        };
        use std::io::Write;
        let outcome = zigma_core::inference::remote_llm::run_remote_llm_generation(
            &params,
            |status| {
                eprintln!("[REMOTE STAGE] {status}");
            },
            |piece| {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            },
        )
        .await
        .map_err(anyhow::Error::msg)?;
        println!(
            "\n--------------------------------------------------------------------------------"
        );
        println!(
            "[{} on {} ({}) | {} tok | TTFT {:.1} ms | {:.1} tok/s{}]",
            outcome.model_label,
            outcome.node_id,
            outcome.device_label,
            outcome.tokens_generated,
            outcome.ttft_ms,
            outcome.tok_per_sec,
            outcome
                .stop_reason
                .as_deref()
                .map(|r| format!(" | {r}"))
                .unwrap_or_default()
        );
        println!(
            "================================================================================"
        );
        return Ok(true);
    }
    if let Some(ref image_path) = args.image {
        let output = run_multimodal_generate(args, matches, &ckpt_dir, &ckpt_path, image_path)?;
        println!("\nGenerated Output:\n{output}");
        println!(
            "================================================================================"
        );
        return Ok(true);
    }
    if let Some(ref audio_path) = args.audio {
        let output = run_audio_generate(args, matches, &ckpt_dir, &ckpt_path, audio_path)?;
        println!("\nGenerated Output:\n{output}");
        println!(
            "================================================================================"
        );
        return Ok(true);
    }
    if ckpt_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    {
        println!(
            "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, RepPen={:.2} (last {}), Max-Tokens={}",
            args.temperature, args.top_k, args.top_p, args.repeat_penalty, args.repeat_last_n, args.max_new_tokens
        );
        println!("Prompt:                 \"{}\"", args.prompt);
        println!(
            "--------------------------------------------------------------------------------"
        );
        let params = zigma_core::inference::model_loader::SafetensorsLlmParams {
            model_path: ckpt_path.clone(),
            tokenizer_path: args.effective_tokenizer_path().map(PathBuf::from),
            prompt: args.prompt.clone(),
            system_prompt: None,
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            seed: args.seed,
            stop_sequence: None,
            repeat_penalty: args.repeat_penalty,
        };
        use std::io::Write;
        let outcome =
            zigma_core::inference::model_loader::run_safetensors_llm_generation(&params, |chunk| {
                print!("{chunk}");
                let _ = std::io::stdout().flush();
            })
            .map_err(anyhow::Error::msg)?;
        println!(
            "\n--------------------------------------------------------------------------------"
        );
        println!(
            "[{} on {} | TTFT {:.1} ms ({:.0} tok/s prefill) | TPOT {:.2} ms/tok | {:.1} tok/s]",
            outcome.model_label,
            outcome.device_label,
            outcome.ttft_ms,
            outcome.prefill_tok_per_sec,
            outcome.tpot_ms,
            outcome.tok_per_sec
        );
        println!(
            "================================================================================"
        );
        return Ok(true);
    }

    let (static_lora, runtime_lora, lora_warnings) = validate_and_resolve_plan_lora(
        plan_ctx.loaded_plan.as_ref(),
        args.lora_patches.as_ref(),
        false,
    )?;
    for warning in &lora_warnings {
        eprintln!("[ZIGMA LORA WARN] {warning}");
    }

    let explicit_strategy = cli_provided(matches, "tokenizer").then_some(args.tokenizer.as_str());
    let gen_cfg = GenerationConfig {
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
        repeat_last_n: args.repeat_last_n,
    };

    let effective_paged_dir = args
        .paged_weights_dir
        .clone()
        .or_else(|| plan_ctx.plan_offload_dir.clone());
    if let Some(ref dir) = effective_paged_dir {
        anyhow::ensure!(
                runtime_lora.is_empty(),
                "Paged generation supports static LoRA patches (--lora-apply-mode immediately), not runtime LoRA activation deltas"
            );
        let meta = CheckpointManager::load_metadata(&ckpt_path)?;
        meta.config.validate().map_err(anyhow::Error::msg)?;
        let ckpt_trainer = meta.trainer.as_ref();
        let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: args.effective_tokenizer_path(),
            explicit_strategy,
            checkpoint_path: Some(&ckpt_path),
            model_vocab_size: meta.config.vocab_size,
            checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
            checkpoint_tokenizer_sha256: ckpt_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
        })
        .map_err(anyhow::Error::msg)?;
        println!("Model Parameters:       {}", meta.config.parameter_count());
        println!(
            "Tokenizer:              {} (vocab_size={})",
            tokenizer.identity(),
            tokenizer.vocab_size()
        );
        println!(
            "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, RepPen={:.2} (last {}), Max-Tokens={}",
            args.temperature, args.top_k, args.top_p, args.repeat_penalty, args.repeat_last_n, args.max_new_tokens
        );
        println!("Prompt:                 \"{}\"", args.prompt);
        println!(
            "--------------------------------------------------------------------------------"
        );
        let page_size_bytes = plan_ctx
            .loaded_plan
            .as_ref()
            .and_then(|p| p.auto_fit_plan.as_ref())
            .and_then(|af| af.disk_offload_allocation.as_ref())
            .map(|d| d.page_size_bytes)
            .filter(|&sz| sz > 0 && sz.is_multiple_of(4))
            .unwrap_or(64 * 1024 * 1024);
        let ckpt_source_digest = zigma_core::training::try_file_identity(&ckpt_path)
            .ok()
            .or_else(|| Some(ckpt_path.display().to_string()));
        let manifest = dir.join("manifest.json");
        let existing_store = if manifest.is_file() && static_lora.is_empty() {
            PagedTensorStore::open(dir)
                .ok()
                .filter(|s| {
                    s.page_size_bytes() == page_size_bytes
                        && s.source_digest().is_some()
                        && s.source_digest() == ckpt_source_digest.as_deref()
                })
        } else {
            None
        };
        let store = if let Some(valid_store) = existing_store {
            valid_store
        } else {
            println!(
                "Materializing checkpoint weights into verified pages at {}",
                dir.display()
            );
            let ckpt = CheckpointManager::load(&ckpt_path)?;
            if static_lora.is_empty() {
                let s = PagedTensorStore::materialize_with_source_digest(
                    &ckpt.weights,
                    dir,
                    page_size_bytes,
                    ckpt_source_digest,
                )?;
                drop(ckpt);
                s
            } else {
                let mut tmp = TransformerLm::new(ckpt.config.clone());
                tmp.load_weights(&ckpt.weights);
                drop(ckpt);
                tmp.apply_lora_patches(&static_lora)
                    .map_err(anyhow::Error::msg)?;
                PagedTensorStore::materialize_with_source_digest(
                    &tmp.export_weights(),
                    dir,
                    page_size_bytes,
                    None,
                )?
            }
        };
        let prompt_tokens = tokenizer
            .encode_checked(&args.prompt)
            .map_err(anyhow::Error::msg)?;
        let generated = TextGenerator::generate_tokens_paged_from_store(
            &meta.config,
            &store,
            &prompt_tokens,
            &gen_cfg,
        )
        .map_err(anyhow::Error::msg)?;
        println!(
            "Execution Engine:       Verified single-layer paged KV-cache executor ({})",
            dir.display()
        );
        println!("\nGenerated Output:\n{}", tokenizer.decode(&generated));
        return Ok(true);
    }

    let (mut model, tokenizer) = {
        let ckpt = CheckpointManager::load(&ckpt_path)?;
        let mut model = TransformerLm::new(ckpt.config);
        model.load_weights(&ckpt.weights);
        let ckpt_trainer = ckpt.resume.trainer.as_ref();
        let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: args.effective_tokenizer_path(),
            explicit_strategy,
            checkpoint_path: Some(&ckpt_path),
            model_vocab_size: model.config.vocab_size,
            checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
            checkpoint_tokenizer_sha256: ckpt_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
        })
        .map_err(anyhow::Error::msg)?;
        (model, tokenizer)
    };

    if !static_lora.is_empty() {
        model
            .apply_lora_patches(&static_lora)
            .map_err(anyhow::Error::msg)?;
        println!(
            "Applied {} static LoRA patch(es) to generation model.",
            static_lora.len()
        );
    }

    println!("Model Parameters:       {}", model.config.parameter_count());
    println!(
        "Tokenizer:              {} (vocab_size={})",
        tokenizer.identity(),
        tokenizer.vocab_size()
    );
    println!(
        "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, Max-Tokens={}",
        args.temperature, args.top_k, args.top_p, args.max_new_tokens
    );
    println!("Prompt:                 \"{}\"", args.prompt);
    println!("--------------------------------------------------------------------------------");

    if args.split_mode == SplitMode::Row {
        anyhow::ensure!(
            tokenizer.kind() == "byte",
            "row-parallel generation currently supports byte tokenization (resolved '{}')",
            tokenizer.identity()
        );
        anyhow::ensure!(
                runtime_lora.is_empty(),
                "Runtime LoRA patches are not yet supported on row-parallel generation; use standard CPU generation or static patching"
            );
        let raw = args.tensor_split.clone().unwrap_or_else(|| vec![1.0, 1.0]);
        anyhow::ensure!(
            raw.len() >= 2,
            "row-parallel generation needs at least two shards"
        );
        anyhow::ensure!(
            raw.iter()
                .all(|fraction| fraction.is_finite() && *fraction > 0.0),
            "--tensor-split values must be finite and positive"
        );
        let total = raw.iter().sum::<f64>();
        let fractions = raw
            .into_iter()
            .map(|fraction| fraction / total)
            .collect::<Vec<_>>();
        let prompt_tokens = tokenizer
            .encode_checked(&args.prompt)
            .map_err(anyhow::Error::msg)?;
        let generated = TextGenerator::generate_tokens_row_parallel(
            &model,
            &fractions,
            &prompt_tokens,
            &gen_cfg,
        )
        .map_err(anyhow::Error::msg)?;
        println!("Execution Engine:       Row-parallel CPU all-reduce ({fractions:?})");
        println!("\nGenerated Output:\n{}", tokenizer.decode(&generated));
        return Ok(true);
    }

    let prompt_tokens = tokenizer
        .encode_checked(&args.prompt)
        .map_err(anyhow::Error::msg)?;
    let generator = TextGenerator::new(&model);

    if !runtime_lora.is_empty() {
        anyhow::ensure!(
            !args.compare_kernels,
            "--compare-kernels is incompatible with dynamic runtime LoRA evaluation"
        );
        println!(
            "Execution Engine:       CPU KV-Cache + Runtime LoRA ({} patches)",
            runtime_lora.len()
        );
        println!(
            "--------------------------------------------------------------------------------"
        );
        let generated = generator
            .generate_tokens_with_runtime_lora(&prompt_tokens, &gen_cfg, &runtime_lora)
            .map_err(anyhow::Error::msg)?;
        println!("\nGenerated Output:\n{}", tokenizer.decode(&generated));
        println!(
            "================================================================================"
        );
        return Ok(true);
    }

    // Probe for local GPU compute engine unless explicit CPU requested or Metal training holds the lock.
    let metal_lock_owner = zigma_core::training::metal_lock::active_metal_training_owner();
    let gpu_opt = if args.kernel_backend == "cpu" {
        anyhow::ensure!(
            !args.compare_kernels,
            "--compare-kernels requires GPU execution (omit --kernel-backend cpu)"
        );
        println!("Execution Engine:       CPU SIMD + KV-Cache");
        None
    } else if let Some(owner) = metal_lock_owner {
        println!(
            "Execution Engine:       CPU SIMD + KV-Cache (Metal guard: PID {} '{}' is actively training)",
            owner.pid, owner.run_label
        );
        None
    } else {
        match if args.main_gpu == 0 {
            zigma_core::compute::WgpuEngine::new().await
        } else {
            zigma_core::compute::WgpuEngine::new_with_adapter_index(args.main_gpu).await
        } {
            Ok(mut engine) => {
                engine.gemm_tile = args.kernel_tile;
                engine.compare_kernels = args.compare_kernels;
                println!(
                        "Execution Engine:       Unified Custom WGSL ({}, Backend: {}, GEMM tile {}x{}) + KV-Cache",
                        engine.adapter_info.name,
                        engine.adapter_info.backend,
                        engine.effective_gemm_tile(engine.gemm_tile),
                        engine.effective_gemm_tile(engine.gemm_tile)
                    );
                Some(engine)
            }
            Err(e) => {
                if args.compare_kernels {
                    anyhow::bail!("GPU parity verification requires a working GPU: {e}");
                }
                println!(
                    "Execution Engine:       CPU SIMD + KV-Cache (GPU fallback: {})",
                    e
                );
                None
            }
        }
    };

    println!("--------------------------------------------------------------------------------");

    let custom_req = args.compare_kernels;
    let generated_text = run_generation_with_fallback(
        &generator,
        &args.prompt,
        tokenizer.as_ref(),
        &gen_cfg,
        gpu_opt.as_ref(),
        custom_req,
        args.stream_generation,
    )
    .await?;
    println!("\nGenerated Output:\n{}", generated_text);
    println!("================================================================================");
    Ok(true)
}

async fn run_generation_with_fallback<T: Tokenizer + ?Sized>(
    generator: &TextGenerator<'_>,
    prompt: &str,
    tokenizer: &T,
    config: &GenerationConfig,
    gpu_opt: Option<&zigma_core::compute::WgpuEngine>,
    custom_required: bool,
    stream: bool,
) -> anyhow::Result<String> {
    if let Some(gpu) = gpu_opt {
        match generate_gpu_text(generator, prompt, tokenizer, config, gpu, stream).await {
            Ok(text) => Ok(text),
            Err(e) => {
                if custom_required {
                    return Err(e.into());
                }
                eprintln!(
                    "[GPU INFERENCE WARNING] GPU error: {}. Falling back to CPU KV-Cache.",
                    e
                );
                Ok(generate_cpu_text(
                    generator, prompt, tokenizer, config, stream,
                ))
            }
        }
    } else {
        Ok(generate_cpu_text(
            generator, prompt, tokenizer, config, stream,
        ))
    }
}

fn generate_cpu_text<T: Tokenizer + ?Sized>(
    generator: &TextGenerator<'_>,
    prompt: &str,
    tokenizer: &T,
    config: &GenerationConfig,
    stream: bool,
) -> String {
    if !stream {
        return generator.generate_with_tokenizer_kv(prompt, tokenizer, config);
    }
    generator.generate_with_tokenizer_kv_streaming(prompt, tokenizer, config, |token| {
        let chunk = tokenizer.decode(&[token]).replace('\n', "\\n");
        println!("[TOKEN] {chunk}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
    })
}

async fn generate_gpu_text<T: Tokenizer + ?Sized>(
    generator: &TextGenerator<'_>,
    prompt: &str,
    tokenizer: &T,
    config: &GenerationConfig,
    gpu: &zigma_core::compute::WgpuEngine,
    stream: bool,
) -> Result<String, zigma_core::compute::WgpuComputeError> {
    if !stream {
        return generator
            .generate_with_tokenizer_kv_gpu(prompt, tokenizer, config, gpu)
            .await;
    }
    generator
        .generate_with_tokenizer_kv_gpu_streaming(prompt, tokenizer, config, gpu, |token| {
            let chunk = tokenizer.decode(&[token]).replace('\n', "\\n");
            println!("[TOKEN] {chunk}");
            use std::io::Write;
            let _ = std::io::stdout().flush();
        })
        .await
}

fn discover_vision_checkpoint_dir(
    args: &Args,
    ckpt_dir: &Path,
    ckpt_path: &Path,
) -> anyhow::Result<PathBuf> {
    if let Some(ref explicit) = args.vision_checkpoint {
        anyhow::ensure!(
            explicit.join("vision_meta.json").is_file(),
            "Vision checkpoint directory {} is missing vision_meta.json",
            explicit.display()
        );
        return Ok(explicit.clone());
    }
    let mut candidates = vec![ckpt_path.join("vision")];
    if let Some(parent) = ckpt_path.parent() {
        candidates.push(parent.join("vision"));
    }
    candidates.push(ckpt_dir.join("vision"));
    candidates
        .into_iter()
        .find(|dir| dir.join("vision_meta.json").is_file())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Could not locate a sibling vision checkpoint for {}; pass --vision-checkpoint DIR",
                ckpt_path.display()
            )
        })
}

pub(crate) fn run_multimodal_generate(
    args: &Args,
    matches: &ArgMatches,
    ckpt_dir: &Path,
    ckpt_path: &Path,
    image_path: &Path,
) -> anyhow::Result<String> {
    anyhow::ensure!(
        image_path.is_file(),
        "Input image not found: {}",
        image_path.display()
    );
    anyhow::ensure!(
        !ckpt_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors")),
        "--generate --image requires a Zigma LLM checkpoint (plus --vision-checkpoint), not a standalone .safetensors file"
    );

    let vision_dir = discover_vision_checkpoint_dir(args, ckpt_dir, ckpt_path)?;
    let (vision_config, vision_weights, v_step, _) =
        load_vision_checkpoint(&vision_dir).map_err(anyhow::Error::msg)?;

    let ckpt = CheckpointManager::load(ckpt_path)?;
    anyhow::ensure!(
        vision_config.llm_d_model == ckpt.config.d_model,
        "Vision checkpoint llm_d_model ({}) does not match LLM checkpoint d_model ({})",
        vision_config.llm_d_model,
        ckpt.config.d_model
    );

    let explicit_strategy = cli_provided(matches, "tokenizer").then_some(args.tokenizer.as_str());
    let ckpt_trainer = ckpt.resume.trainer.as_ref();
    let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
        explicit_path: args.effective_tokenizer_path(),
        explicit_strategy,
        checkpoint_path: Some(ckpt_path),
        model_vocab_size: ckpt.config.vocab_size,
        checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
        checkpoint_tokenizer_sha256: ckpt_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
    })
    .map_err(anyhow::Error::msg)?;

    println!(
        "Vision Checkpoint:      {} (step {v_step}, {}x{} image, {} patches)",
        vision_dir.display(),
        vision_config.image_size,
        vision_config.image_size,
        vision_config.num_patches()
    );
    println!("Input Image:            {}", image_path.display());
    println!("Prompt:                 \"{}\"", args.prompt);
    println!("--------------------------------------------------------------------------------");

    let device = select_vision_device(&args.training_backend).map_err(anyhow::Error::msg)?;
    generate_vision_caption(&VisionCaptionRequest {
        vision_config: &vision_config,
        vision_weights: &vision_weights,
        llm_config: &ckpt.config,
        llm_weights: &ckpt.weights,
        tokenizer: tokenizer.as_ref(),
        image_path,
        prompt: &args.prompt,
        max_new_tokens: args.max_new_tokens,
        device,
    })
    .map_err(anyhow::Error::msg)
}

fn discover_audio_checkpoint_dir(
    args: &Args,
    ckpt_dir: &Path,
    ckpt_path: &Path,
) -> anyhow::Result<PathBuf> {
    if let Some(ref explicit) = args.audio_checkpoint {
        anyhow::ensure!(
            explicit.join("audio_meta.json").is_file(),
            "Audio checkpoint directory {} is missing audio_meta.json",
            explicit.display()
        );
        return Ok(explicit.clone());
    }
    let mut candidates = vec![ckpt_path.join("audio")];
    if let Some(parent) = ckpt_path.parent() {
        candidates.push(parent.join("audio"));
    }
    candidates.push(ckpt_dir.join("audio"));
    candidates
        .into_iter()
        .find(|dir| dir.join("audio_meta.json").is_file())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Could not locate a sibling audio checkpoint for {}; pass --audio-checkpoint DIR",
                ckpt_path.display()
            )
        })
}

fn run_audio_generate(
    args: &Args,
    matches: &ArgMatches,
    ckpt_dir: &Path,
    ckpt_path: &Path,
    audio_path: &Path,
) -> anyhow::Result<String> {
    anyhow::ensure!(
        audio_path.is_file(),
        "Input audio file not found: {}",
        audio_path.display()
    );
    let audio_dir = discover_audio_checkpoint_dir(args, ckpt_dir, ckpt_path)?;
    let audio_state = load_audio_checkpoint_state(&audio_dir).map_err(anyhow::Error::msg)?;
    let ckpt = CheckpointManager::load(ckpt_path)?;
    anyhow::ensure!(
        audio_state.config.llm_d_model == ckpt.config.d_model,
        "Audio checkpoint llm_d_model ({}) does not match LLM checkpoint d_model ({})",
        audio_state.config.llm_d_model,
        ckpt.config.d_model
    );
    let explicit_strategy = cli_provided(matches, "tokenizer").then_some(args.tokenizer.as_str());
    let ckpt_trainer = ckpt.resume.trainer.as_ref();
    let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
        explicit_path: args.effective_tokenizer_path(),
        explicit_strategy,
        checkpoint_path: Some(ckpt_path),
        model_vocab_size: ckpt.config.vocab_size,
        checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
        checkpoint_tokenizer_sha256: ckpt_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
    })
    .map_err(anyhow::Error::msg)?;

    println!(
        "Audio Checkpoint:       {} (step {}, whisper_dim={}, stride={})",
        audio_dir.display(),
        audio_state.step,
        audio_state.config.audio_dim,
        audio_state.config.downsample_stride
    );
    println!("Input Audio:            {}", audio_path.display());
    println!("Prompt:                 \"{}\"", args.prompt);
    println!("--------------------------------------------------------------------------------");

    let device = select_vision_device(&args.training_backend).map_err(anyhow::Error::msg)?;
    generate_audio_response(&AudioGenerateRequest {
        audio_config: &audio_state.config,
        audio_weights: &audio_state.weights,
        llm_config: &ckpt.config,
        llm_weights: &ckpt.weights,
        tokenizer: tokenizer.as_ref(),
        audio_path,
        prompt: &args.prompt,
        max_new_tokens: args.max_new_tokens,
        device,
    })
    .map_err(anyhow::Error::msg)
}

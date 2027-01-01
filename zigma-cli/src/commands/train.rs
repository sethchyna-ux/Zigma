use crate::args::Args;
use crate::commands::{
    cli_provided, open_token_stream, plan::LoadedPlanContext, validate_and_resolve_plan_lora,
};
use crate::telemetry::{verify_dataset_sha256, CliTelemetrySink, StepTelemetryInput};
use clap::ArgMatches;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use zigma_core::training::{
    resolve_training_tokenizer, BinaryDatasetMeta, CheckpointManager, ResumeOverridePolicy,
    SyntheticTokenDataset, TokenStream, TrainExitStatus, Trainer, TrainerConfig, TransformerConfig,
    TransformerLm,
};
use zigma_core::training::{
    BuildLineage, ByteModeConfig, DenoiseConfig, DenoiseMode, InputCodec, PatcherConfig,
    PatcherKind, SequenceLayout,
};

pub(crate) async fn run(
    args: &mut Args,
    matches: &ArgMatches,
    plan_ctx: &LoadedPlanContext,
) -> anyhow::Result<bool> {
    if !args.train {
        return Ok(false);
    }
    println!("================================================================================");
    println!("                   ZIGMA FROM-SCRATCH MODEL TRAINING ENGINE                     ");
    println!("================================================================================");

    anyhow::ensure!(
        args.grad_clip.is_finite() && args.grad_clip >= 0.0,
        "--grad-clip must be finite and non-negative"
    );
    anyhow::ensure!(
        args.loss_spike_multiplier.is_finite() && args.loss_spike_multiplier >= 0.0,
        "--loss-spike-multiplier must be finite and non-negative"
    );
    let tokenizer_sha256 = args
        .effective_tokenizer_path()
        .map(|path| {
            std::fs::read(path)
                .map(|bytes| format!("sha256:{:x}", Sha256::digest(bytes)))
                .map_err(|e| anyhow::anyhow!("Failed to read tokenizer {}: {e}", path.display()))
        })
        .transpose()?;
    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("./checkpoints"));
    anyhow::ensure!(
        args.resume.is_none() || args.lora_patches.is_none(),
        "--lora-patches cannot be combined with exact --resume; use --warm-start"
    );
    let lora_patches = if args.resume.is_some() {
        None
    } else {
        let (static_lora, _, lora_warnings) = validate_and_resolve_plan_lora(
            plan_ctx.loaded_plan.as_ref(),
            args.lora_patches.as_ref(),
            true,
        )?;
        for warning in &lora_warnings {
            eprintln!("[ZIGMA LORA WARN] {warning}");
        }
        (!static_lora.is_empty()).then_some(static_lora)
    };

    let mut loaded_resume = args
        .resume
        .as_ref()
        .map(CheckpointManager::load)
        .transpose()?;

    if args.data.is_none() {
        if let Some(ref checkpoint) = loaded_resume {
            if let Some(dataset_path) = checkpoint.resume.dataset_path.as_deref() {
                let path = PathBuf::from(dataset_path);
                anyhow::ensure!(
                    path.exists(),
                    "Checkpoint dataset path no longer exists: {}",
                    path.display()
                );
                println!("Auto-selected dataset from checkpoint: {}", path.display());
                args.data = Some(path);
            }
        }
    }

    if let Some(ref expected_sha) = args.expected_data_sha256 {
        let data_path = args.data.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "--expected-data-sha256 requires --data FILE (or a resume checkpoint with dataset_path)"
                )
            })?;
        let verified = verify_dataset_sha256(data_path, expected_sha)?;
        println!("Dataset SHA-256:        VERIFIED ({verified})");
    }

    if let Some(ref snapshot) = loaded_resume {
        if cli_provided(matches, "d_model") {
            if let Some(d) = args.d_model {
                anyhow::ensure!(
                    d == snapshot.config.d_model,
                    "--d-model ({d}) conflicts with checkpoint d_model ({}); use --warm-start to change model architecture",
                    snapshot.config.d_model
                );
            }
        }
        if cli_provided(matches, "num_layers") {
            if let Some(l) = args.num_layers {
                anyhow::ensure!(
                    l == snapshot.config.num_layers,
                    "--num-layers ({l}) conflicts with checkpoint num_layers ({}); use --warm-start to change model architecture",
                    snapshot.config.num_layers
                );
            }
        }
        if cli_provided(matches, "num_heads") {
            if let Some(h) = args.num_heads {
                anyhow::ensure!(
                    h == snapshot.config.num_heads,
                    "--num-heads ({h}) conflicts with checkpoint num_heads ({}); use --warm-start to change model architecture",
                    snapshot.config.num_heads
                );
            }
        }
        if cli_provided(matches, "d_ff") {
            if let Some(ff) = args.d_ff {
                anyhow::ensure!(
                    ff == snapshot.config.d_ff,
                    "--d-ff ({ff}) conflicts with checkpoint d_ff ({}); use --warm-start to change model architecture",
                    snapshot.config.d_ff
                );
            }
        }
        if cli_provided(matches, "vocab_size") {
            if let Some(v) = args.vocab_size {
                anyhow::ensure!(
                    v == snapshot.config.vocab_size,
                    "--vocab-size ({v}) conflicts with checkpoint vocab_size ({}); use --warm-start to change vocabulary",
                    snapshot.config.vocab_size
                );
            }
        }
        if cli_provided(matches, "stage_split_layer") {
            if let (Some(split), Some(worker)) =
                (args.stage_split_layer, snapshot.resume.worker.as_ref())
            {
                anyhow::ensure!(
                    split == worker.start_layer,
                    "--stage-split-layer ({split}) conflicts with checkpoint worker split ({}); use --warm-start to change pipeline split",
                    worker.start_layer
                );
            }
        }
        if cli_provided(matches, "model_size") {
            let preset_cfg = match args.model_size.to_lowercase().as_str() {
                "fast-300ms" => TransformerConfig::config_fast_300ms(snapshot.config.vocab_size),
                "50m" => TransformerConfig::config_50m(snapshot.config.vocab_size),
                "15m" => TransformerConfig::config_15m_char(snapshot.config.vocab_size),
                "15m-bpe" => TransformerConfig::config_15m_bpe(),
                "default" => TransformerConfig {
                    vocab_size: snapshot.config.vocab_size,
                    ..Default::default()
                },
                _ => {
                    let mut cfg = TransformerConfig::micro_config();
                    cfg.vocab_size = snapshot.config.vocab_size;
                    cfg
                }
            };
            anyhow::ensure!(
                preset_cfg.d_model == snapshot.config.d_model
                    && preset_cfg.num_layers == snapshot.config.num_layers
                    && preset_cfg.num_heads == snapshot.config.num_heads
                    && preset_cfg.d_ff == snapshot.config.d_ff
                    && preset_cfg.vocab_size == snapshot.config.vocab_size,
                "--model-size '{}' conflicts with checkpoint architecture; use --warm-start to change model architecture",
                args.model_size
            );
        }
    }

    let is_text_path = |p: &std::path::Path| p.extension().and_then(|e| e.to_str()) != Some("bin");
    let data_bin_meta = match args.data.as_deref() {
        Some(path) if !is_text_path(path) => {
            BinaryDatasetMeta::load_for(path).map_err(anyhow::Error::msg)?
        }
        _ => None,
    };
    let val_bin_meta = match args.val_data.as_deref() {
        Some(path) if !is_text_path(path) => {
            BinaryDatasetMeta::load_for(path).map_err(anyhow::Error::msg)?
        }
        _ => None,
    };
    if let (Some(train_meta), Some(val_meta)) = (data_bin_meta.as_ref(), val_bin_meta.as_ref()) {
        anyhow::ensure!(
            train_meta.tokenizer_id == val_meta.tokenizer_id
                && train_meta.vocab_size == val_meta.vocab_size,
            "Training dataset tokenizer ('{}', vocab={}) does not match validation dataset tokenizer ('{}', vocab={})",
            train_meta.tokenizer_id,
            train_meta.vocab_size,
            val_meta.tokenizer_id,
            val_meta.vocab_size
        );
    }
    let active_bin_meta = data_bin_meta.as_ref().or(val_bin_meta.as_ref());
    if args.tokenizer.eq_ignore_ascii_case("byte-patch") {
        for meta in data_bin_meta.iter().chain(val_bin_meta.iter()) {
            meta.validate_for_byte_patch().map_err(anyhow::Error::msg)?;
        }
    }

    let needs_text_tokenizer = args.data.as_deref().is_some_and(is_text_path)
        || args.val_data.as_deref().is_some_and(is_text_path);
    let explicit_tok_choice = cli_provided(matches, "tokenizer")
        || args.effective_tokenizer_path().is_some()
        || args.model_size == "15m-bpe";

    let saved_trainer_ref = loaded_resume
        .as_ref()
        .and_then(|s| s.resume.trainer.as_ref());
    let saved_tok_id = saved_trainer_ref.and_then(|t| t.tokenizer_id.as_deref());
    let should_resolve_tokenizer = needs_text_tokenizer
        || args.sft_jsonl.is_some()
        || explicit_tok_choice
        || saved_trainer_ref
            .is_some_and(|t| t.tokenizer_id.is_some() || t.tokenizer_sha256.is_some())
        || loaded_resume.as_ref().is_some_and(|s| {
            s.config.vocab_size == 50257
                && args.effective_tokenizer_path().is_none()
                && !cli_provided(matches, "tokenizer")
        });

    let resolved_tokenizer = if should_resolve_tokenizer {
        let inferred_strategy = if let Some(ref snapshot) = loaded_resume {
            if !cli_provided(matches, "tokenizer") && args.effective_tokenizer_path().is_none() {
                if let Some(id) = saved_tok_id {
                    if id.starts_with("hf:") {
                        anyhow::bail!(
                            "Checkpoint requires tokenizer '{id}'; pass matching --tokenizer-path / --vocab-file"
                        );
                    } else if id.starts_with("char:") {
                        "char"
                    } else if id.starts_with("gpt2-bpe:") {
                        "bpe"
                    } else if id.starts_with("byte:") {
                        "byte"
                    } else if id.starts_with("byte-patch:") {
                        "byte-patch"
                    } else {
                        args.tokenizer.as_str()
                    }
                } else if saved_trainer_ref.is_none_or(|t| t.tokenizer_sha256.is_none())
                    && snapshot.config.vocab_size == 50257
                {
                    "bpe"
                } else {
                    args.tokenizer.as_str()
                }
            } else {
                args.tokenizer.as_str()
            }
        } else if !cli_provided(matches, "tokenizer")
            && args.effective_tokenizer_path().is_none()
            && args.model_size == "15m-bpe"
        {
            "bpe"
        } else {
            args.tokenizer.as_str()
        };
        Some(
            resolve_training_tokenizer(
                inferred_strategy,
                args.effective_tokenizer_path(),
                cli_provided(matches, "tokenizer"),
            )
            .map_err(anyhow::Error::msg)?,
        )
    } else {
        None
    };

    let defaults = TrainerConfig::default();
    let saved_byte_mode = loaded_resume
        .as_ref()
        .and_then(|s| s.resume.trainer.as_ref())
        .map(|t| &t.byte_patch);
    let codec = if args.tokenizer.eq_ignore_ascii_case("byte-patch")
        || (!cli_provided(matches, "tokenizer")
            && saved_byte_mode.is_some_and(|mode| mode.codec == InputCodec::BytePatch))
    {
        InputCodec::BytePatch
    } else {
        InputCodec::Bpe
    };
    let layout = if codec == InputCodec::BytePatch {
        if loaded_resume.is_some() && !cli_provided(matches, "patch_layout") {
            saved_byte_mode
                .and_then(|mode| mode.layout)
                .or(Some(SequenceLayout::ByteGrid))
        } else {
            Some(args.patch_layout.parse().map_err(anyhow::Error::msg)?)
        }
    } else {
        None
    };
    let denoise_cli_touched = [
        "denoise",
        "denoise_mask_ratio",
        "denoise_swap_prob",
        "denoise_drop_prob",
        "denoise_typo_prob",
        "denoise_latent_sigma",
        "denoise_latent_dropout",
        "denoise_masked_loss_only",
        "denoise_seed",
    ]
    .iter()
    .any(|name| cli_provided(matches, name));
    let saved_denoise = saved_byte_mode
        .map(|mode| mode.denoise.clone())
        .unwrap_or_default();
    let denoise_mode: DenoiseMode = if loaded_resume.is_some() && !cli_provided(matches, "denoise")
    {
        saved_denoise.mode
    } else {
        args.denoise.parse().map_err(anyhow::Error::msg)?
    };
    anyhow::ensure!(
        denoise_mode == DenoiseMode::Off || codec == InputCodec::BytePatch,
        "--denoise requires --tokenizer byte-patch"
    );
    let patcher_cli_touched = [
        "patch_stride",
        "patch_utf8_safe",
        "patcher",
        "patch_threshold",
        "patch_min",
        "patch_max",
    ]
    .iter()
    .any(|name| cli_provided(matches, name));
    let patcher = if loaded_resume.is_some() && !patcher_cli_touched {
        saved_byte_mode
            .map(|mode| mode.patcher.clone())
            .unwrap_or_default()
    } else {
        PatcherConfig {
            kind: args
                .patcher
                .parse::<PatcherKind>()
                .map_err(anyhow::Error::msg)?,
            stride: args.patch_stride,
            utf8_safe: args.patch_utf8_safe,
            threshold: args.patch_threshold,
            min_patch: args.patch_min,
            max_patch: args.patch_max,
        }
    };
    let denoise = if loaded_resume.is_some() && !denoise_cli_touched {
        saved_denoise
    } else {
        let base = if loaded_resume.is_some() {
            saved_denoise
        } else {
            DenoiseConfig::default()
        };
        let pick = |touched: bool, value: f32, saved: f32| if touched { value } else { saved };
        let pick_u64 = |touched: bool, value: u64, saved: u64| if touched { value } else { saved };
        let pick_bool =
            |touched: bool, value: bool, saved: bool| if touched { value } else { saved };
        DenoiseConfig {
            mode: denoise_mode,
            mask_ratio: pick(
                cli_provided(matches, "denoise_mask_ratio"),
                args.denoise_mask_ratio,
                base.mask_ratio,
            ),
            swap_prob: pick(
                cli_provided(matches, "denoise_swap_prob"),
                args.denoise_swap_prob,
                base.swap_prob,
            ),
            drop_prob: pick(
                cli_provided(matches, "denoise_drop_prob"),
                args.denoise_drop_prob,
                base.drop_prob,
            ),
            typo_prob: pick(
                cli_provided(matches, "denoise_typo_prob"),
                args.denoise_typo_prob,
                base.typo_prob,
            ),
            latent_sigma: pick(
                cli_provided(matches, "denoise_latent_sigma"),
                args.denoise_latent_sigma,
                base.latent_sigma,
            ),
            latent_dropout: pick(
                cli_provided(matches, "denoise_latent_dropout"),
                args.denoise_latent_dropout,
                base.latent_dropout,
            ),
            masked_loss_only: pick_bool(
                cli_provided(matches, "denoise_masked_loss_only"),
                args.denoise_masked_loss_only,
                base.masked_loss_only,
            ),
            seed: pick_u64(
                cli_provided(matches, "denoise_seed"),
                args.denoise_seed,
                base.seed,
            ),
        }
    };
    let byte_patch = ByteModeConfig {
        codec,
        layout,
        patcher,
        denoise,
    };
    byte_patch.denoise.validate().map_err(anyhow::Error::msg)?;
    byte_patch
        .patcher
        .validate()
        .map_err(|e| anyhow::Error::msg(e.to_string()))?;
    let build_lineage = BuildLineage::resolve(args.git_sha.as_deref());
    let saved_trainer = loaded_resume
        .as_ref()
        .and_then(|s| s.resume.trainer.as_ref());
    let effective_backend = if loaded_resume.is_some() && !cli_provided(matches, "training_backend")
    {
        saved_trainer
            .map(|t| t.backend.clone())
            .filter(|b| !b.trim().is_empty())
            .unwrap_or_else(|| args.training_backend.clone())
    } else {
        args.training_backend.clone()
    };
    let effective_seq_len = if loaded_resume.is_some() && !cli_provided(matches, "seq_len") {
        saved_trainer.map(|t| t.seq_len).unwrap_or(args.seq_len)
    } else {
        args.seq_len
    };
    let effective_batch_size = if args.arch_worker.is_some() {
        if cli_provided(matches, "batch_size") {
            args.batch_size.max(1)
        } else if loaded_resume.is_some() {
            saved_trainer.map(|t| t.batch_size.max(1)).unwrap_or(1)
        } else {
            1
        }
    } else if loaded_resume.is_some() && !cli_provided(matches, "batch_size") {
        saved_trainer
            .map(|t| t.batch_size.max(1))
            .unwrap_or_else(|| args.batch_size.max(1))
    } else {
        args.batch_size.max(1)
    };
    let effective_micro_batches =
        if loaded_resume.is_some() && !cli_provided(matches, "micro_batches") {
            saved_trainer
                .map(|t| t.gradient_accumulation_steps.max(1))
                .unwrap_or_else(|| args.micro_batches.max(1))
        } else {
            args.micro_batches.max(1)
        };
    anyhow::ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0.0,
        "--learning-rate must be finite and positive"
    );
    let effective_learning_rate =
        if loaded_resume.is_some() && !cli_provided(matches, "learning_rate") {
            saved_trainer
                .map(|t| t.learning_rate)
                .unwrap_or(defaults.learning_rate)
        } else {
            args.learning_rate
        };
    let effective_grad_clip = if loaded_resume.is_some() && !cli_provided(matches, "grad_clip") {
        saved_trainer
            .map(|t| t.grad_clip_norm)
            .unwrap_or(args.grad_clip)
    } else {
        args.grad_clip
    };
    let effective_steps = if loaded_resume.is_some() && !cli_provided(matches, "steps") {
        saved_trainer
            .map(|t| t.max_steps)
            .filter(|&s| s > 0)
            .unwrap_or(args.steps)
    } else {
        args.steps
    };
    let effective_checkpoint_interval =
        if loaded_resume.is_some() && !cli_provided(matches, "checkpoint_interval") {
            saved_trainer
                .map(|t| t.checkpoint_interval_steps.max(1))
                .unwrap_or(args.checkpoint_interval)
        } else {
            args.checkpoint_interval
        };
    let effective_keep_checkpoints =
        if loaded_resume.is_some() && !cli_provided(matches, "keep_checkpoints") {
            saved_trainer
                .map(|t| t.keep_checkpoints)
                .unwrap_or(args.keep_checkpoints)
        } else {
            args.keep_checkpoints
        };
    let effective_loss_spike_multiplier =
        if loaded_resume.is_some() && !cli_provided(matches, "loss_spike_multiplier") {
            saved_trainer
                .map(|t| t.loss_spike_multiplier)
                .unwrap_or(args.loss_spike_multiplier)
        } else {
            args.loss_spike_multiplier
        };
    let effective_auto_snapshot = if args.no_auto_snapshot_on_failure {
        false
    } else if loaded_resume.is_some() {
        saved_trainer
            .map(|t| t.auto_snapshot_on_failure)
            .unwrap_or(true)
    } else {
        true
    };

    let train_cfg = TrainerConfig {
        backend: effective_backend,
        learning_rate: effective_learning_rate,
        weight_decay: saved_trainer
            .map(|t| t.weight_decay)
            .unwrap_or(defaults.weight_decay),
        beta1: saved_trainer.map(|t| t.beta1).unwrap_or(defaults.beta1),
        beta2: saved_trainer.map(|t| t.beta2).unwrap_or(defaults.beta2),
        eps: saved_trainer.map(|t| t.eps).unwrap_or(defaults.eps),
        max_steps: effective_steps,
        checkpoint_interval_steps: effective_checkpoint_interval,
        seq_len: effective_seq_len,
        gradient_accumulation_steps: effective_micro_batches,
        batch_size: effective_batch_size,
        grad_clip_norm: effective_grad_clip,
        keep_checkpoints: effective_keep_checkpoints,
        tokenizer_sha256,
        tokenizer_id: resolved_tokenizer
            .as_ref()
            .map(|t| t.identity())
            .or_else(|| active_bin_meta.map(|m| m.tokenizer_id.clone())),
        auto_snapshot_on_failure: effective_auto_snapshot,
        loss_spike_multiplier: effective_loss_spike_multiplier,
        amp_fp16: args.amp == "fp16",
        lr_schedule: if cli_provided(matches, "lr_schedule") {
            args.lr_schedule.clone()
        } else {
            saved_trainer
                .map(|t| t.lr_schedule.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| args.lr_schedule.clone())
        },
        warmup_steps: if cli_provided(matches, "warmup_steps") {
            args.warmup_steps
        } else {
            saved_trainer
                .map(|t| t.warmup_steps)
                .unwrap_or(args.warmup_steps)
        },
        min_lr: if cli_provided(matches, "min_lr") {
            args.min_lr
        } else {
            saved_trainer.and_then(|t| t.min_lr).or(args.min_lr)
        },
        byte_patch,
        build_lineage,
    };

    // Determine vocabulary size
    let vocab_size = if let Some(ref snapshot) = loaded_resume {
        if let Some(ref tok) = resolved_tokenizer {
            anyhow::ensure!(
                tok.vocab_size() <= snapshot.config.vocab_size,
                "Selected tokenizer '{}' (vocab_size={}) exceeds checkpoint vocab_size ({})",
                tok.identity(),
                tok.vocab_size(),
                snapshot.config.vocab_size
            );
        }
        if let Some(meta) = active_bin_meta {
            anyhow::ensure!(
                meta.vocab_size <= snapshot.config.vocab_size,
                "Binary dataset tokenizer '{}' (vocab_size={}) exceeds checkpoint vocab_size ({})",
                meta.tokenizer_id,
                meta.vocab_size,
                snapshot.config.vocab_size
            );
            if let Some(saved_id) = saved_tok_id {
                anyhow::ensure!(
                    saved_id == meta.tokenizer_id,
                    "Binary dataset tokenizer '{}' conflicts with checkpoint tokenizer '{}'",
                    meta.tokenizer_id,
                    saved_id
                );
            }
        }
        snapshot.config.vocab_size
    } else if let Some(meta) = active_bin_meta {
        if let Some(ref tok) = resolved_tokenizer {
            anyhow::ensure!(
                tok.identity() == meta.tokenizer_id,
                "Selected tokenizer '{}' conflicts with binary dataset metadata '{}' (vocab_size={})",
                tok.identity(),
                meta.tokenizer_id,
                meta.vocab_size
            );
        }
        if let Some(explicit) = args.vocab_size {
            anyhow::ensure!(
                explicit >= meta.vocab_size,
                "--vocab-size ({explicit}) is smaller than binary dataset metadata '{}' vocabulary ({})",
                meta.tokenizer_id,
                meta.vocab_size
            );
            if explicit > meta.vocab_size && meta.tokenizer_kind != "byte" {
                eprintln!(
                    "Note: using binary dataset metadata vocabulary ({}) instead of --vocab-size ({explicit}).",
                    meta.vocab_size
                );
                meta.vocab_size
            } else {
                explicit
            }
        } else {
            meta.vocab_size
        }
    } else if let Some(ref tok) = resolved_tokenizer {
        if let Some(explicit) = args.vocab_size {
            anyhow::ensure!(
                explicit >= tok.vocab_size(),
                "--vocab-size ({explicit}) is smaller than tokenizer '{}' vocabulary ({})",
                tok.identity(),
                tok.vocab_size()
            );
            if explicit > tok.vocab_size() && tok.kind() != "byte" {
                eprintln!(
                    "Note: using tokenizer vocabulary ({}) instead of --vocab-size ({explicit}).",
                    tok.vocab_size()
                );
                tok.vocab_size()
            } else {
                explicit
            }
        } else {
            tok.vocab_size()
        }
    } else if let Some(v) = args.vocab_size {
        v
    } else if args.data.is_some() || args.val_data.is_some() {
        anyhow::bail!(
            "Binary dataset lacks metadata sidecar (.bin.meta.json); pass --vocab-size N (or --tokenizer / --tokenizer-path) explicitly instead of guessing vocab_size=256"
        );
    } else {
        1000
    };

    let mut dataset: Box<dyn TokenStream> = if let Some(ref data_path) = args.data {
        let metadata = std::fs::metadata(data_path)?;
        let file_size_bytes = metadata.len();
        let file_size_mb = (file_size_bytes as f64) / 1_000_000.0;
        let file_size_mib = (file_size_bytes as f64) / (1024.0 * 1024.0);
        let (source_label, mut scheme_label, stream) =
            open_token_stream(data_path, resolved_tokenizer.as_ref(), vocab_size)?;
        if let Some(ref meta) = data_bin_meta {
            if resolved_tokenizer.is_none() {
                scheme_label = format!("Pre-tokenized binary [{}]", meta.tokenizer_id);
            }
        }
        println!(
            "Dataset Source:         {source_label} ({})",
            data_path.display()
        );
        println!(
            "Dataset Size:           {} bytes ({:.2} MB / {:.2} MiB)",
            file_size_bytes, file_size_mb, file_size_mib
        );
        println!("Tokenization Scheme:    {scheme_label} (vocab_size: {vocab_size})");
        stream
    } else {
        println!(
            "Dataset Source:         SyntheticTokenDataset (in-memory deterministic sequence)"
        );
        println!(
            "Total Tokens:           10,000 (vocab_size: {})",
            vocab_size
        );
        Box::new(SyntheticTokenDataset::new(10000, vocab_size))
    };

    anyhow::ensure!(
        args.eval_interval == 0 || args.val_data.is_some(),
        "--eval-interval requires --val-data"
    );
    anyhow::ensure!(args.eval_steps > 0, "--eval-steps must be positive");
    let mut validation: Option<Box<dyn TokenStream>> = if let Some(val_path) =
        args.val_data.as_ref()
    {
        let (_, _, stream) = open_token_stream(val_path, resolved_tokenizer.as_ref(), vocab_size)?;
        Some(stream)
    } else {
        None
    };

    let mut trainer = if let Some(ckpt) = loaded_resume.take() {
        println!(
            "Resuming from checkpoint: {}",
            args.resume
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
        let policy = if args.allow_resume_overrides {
            ResumeOverridePolicy::allow_all_safe()
        } else {
            ResumeOverridePolicy::exact()
        };
        let (restored, report) =
            Trainer::resume_from_loaded_with_policy(ckpt, train_cfg, &ckpt_dir, policy)?;
        println!(
            "[ZIGMA RESUME] Restored step={} cursor={} | backend={} seq_len={} batch_size={} micro_batches={} grad_clip={} max_steps={}",
            report.checkpoint_step,
            report.dataset_cursor,
            report.effective_config.backend,
            report.effective_config.seq_len,
            report.effective_config.batch_size,
            report.effective_config.gradient_accumulation_steps,
            report.effective_config.grad_clip_norm,
            report.effective_config.max_steps
        );
        if !report.preserved_fields.is_empty() {
            println!(
                "[ZIGMA RESUME] Preserved checkpoint fields: {}",
                report.preserved_fields.join(", ")
            );
        }
        if !report.applied_overrides.is_empty() {
            let summary = report
                .applied_overrides
                .iter()
                .map(|rec| format!("{}: {} -> {}", rec.field, rec.saved, rec.effective))
                .collect::<Vec<_>>()
                .join(", ");
            println!("[ZIGMA RESUME] Applied overrides: {summary}");
        }
        restored
    } else {
        let mut model_cfg = match args.model_size.to_lowercase().as_str() {
            "fast-300ms" => TransformerConfig::config_fast_300ms(vocab_size),
            "50m" => TransformerConfig::config_50m(vocab_size),
            "15m" => TransformerConfig::config_15m_char(vocab_size),
            "15m-bpe" => TransformerConfig::config_15m_bpe(),
            "default" => TransformerConfig {
                vocab_size,
                ..Default::default()
            },
            _ => {
                let mut cfg = TransformerConfig::micro_config();
                cfg.vocab_size = vocab_size;
                cfg
            }
        };

        if let Some(d) = args.d_model {
            model_cfg.d_model = d;
        }
        if let Some(l) = args.num_layers {
            model_cfg.num_layers = l;
        }
        if let Some(h) = args.num_heads {
            model_cfg.num_heads = h;
            model_cfg.num_kv_heads = h;
        }
        if let Some(ff) = args.d_ff {
            model_cfg.d_ff = ff;
        }
        model_cfg.max_seq_len = train_cfg.seq_len;

        println!(
            "Initializing Transformer from scratch ({} parameters, {} layers, d_model {})...",
            model_cfg.parameter_count(),
            model_cfg.num_layers,
            model_cfg.d_model
        );
        model_cfg.validate().map_err(anyhow::Error::msg)?;
        let mut model = TransformerLm::new_seeded(model_cfg, args.seed);
        if let Some(ref path) = args.warm_start {
            let mut snapshot = CheckpointManager::load(path)?;
            if let Some(ref tok) = resolved_tokenizer {
                anyhow::ensure!(
                    tok.vocab_size() <= snapshot.config.vocab_size,
                    "Selected tokenizer '{}' (vocab_size={}) exceeds warm-start checkpoint vocab_size ({})",
                    tok.identity(),
                    tok.vocab_size(),
                    snapshot.config.vocab_size
                );
            }
            // RoPE has no learned position table to resize when extending context.
            snapshot.config.max_seq_len = snapshot.config.max_seq_len.max(train_cfg.seq_len);
            snapshot.config.validate().map_err(anyhow::Error::msg)?;
            model = TransformerLm::new_seeded(snapshot.config, args.seed);
            model.load_weights(&snapshot.weights);
        }
        if let Some(ref patches) = lora_patches {
            model
                .apply_lora_patches(patches)
                .map_err(anyhow::Error::msg)?;
        }
        Trainer::new(model, train_cfg, &ckpt_dir)?
    };

    if trainer.step > 0 {
        if let Some(plan_hash) = plan_ctx.loaded_plan_hash.as_deref() {
            anyhow::ensure!(
                trainer.execution_plan_hash.as_deref() == Some(plan_hash),
                "Exact resume plan hash mismatch; use --warm-start to change execution plans"
            );
        } else {
            anyhow::ensure!(
                trainer.execution_plan_hash.is_none(),
                "Exact resume requires the original --from-plan artifact; use --warm-start to omit it"
            );
        }
    }
    trainer.execution_plan_hash = plan_ctx.loaded_plan_hash.clone();

    // Trap SIGINT (Ctrl+C) and SIGTERM (Unix) to trigger graceful pause and commit state snapshot
    let pause_flag = trainer.pause_flag.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                res = tokio::signal::ctrl_c() => {
                    if res.is_ok() {
                        println!(
                            "\n[ZIGMA] Caught SIGINT (Ctrl+C). Initiating graceful pause & state snapshot..."
                        );
                        pause_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    println!(
                        "\n[ZIGMA] Caught SIGTERM. Initiating graceful pause & state snapshot..."
                    );
                    pause_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_ok() {
                println!(
                    "\n[ZIGMA] Caught SIGINT (Ctrl+C). Initiating graceful pause & state snapshot..."
                );
                pause_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
    });

    let tokens_per_step = trainer
        .config
        .batch_size
        .max(1)
        .saturating_mul(trainer.config.gradient_accumulation_steps.max(1))
        .saturating_mul(trainer.config.seq_len) as u64;
    if args.arch_worker.is_some() && effective_batch_size > 1 {
        println!(
            "[ZIGMA NOTE] Distributed pipeline processes {} sequences per micro-batch RPC ({} tokens/step across {} micro-batches).",
            effective_batch_size,
            tokens_per_step,
            trainer.config.gradient_accumulation_steps.max(1),
        );
    }
    let mut telemetry_sink = CliTelemetrySink::start(
        args,
        &trainer.config.backend,
        &ckpt_dir,
        trainer.config.max_steps,
        tokens_per_step,
    );
    telemetry_sink.record_run_lineage(
        &trainer.config.byte_patch,
        trainer.config.build_lineage.as_ref(),
    );

    if let Some(ref arch_addr) = args.arch_worker {
        crate::commands::train_distributed::run(
            crate::commands::train_distributed::DistributedTrainContext {
                args,
                trainer: &mut trainer,
                dataset: &mut dataset,
                validation: &mut validation,
                tokenizer: resolved_tokenizer.as_deref(),
                telemetry_sink: &mut telemetry_sink,
                loaded_plan: plan_ctx.loaded_plan.as_ref(),
            },
            arch_addr,
        )
        .await?;
        return Ok(true);
    }
    println!("Execution Target:       Local Node (Accelerated Native)");
    println!("Starting training loop (Press Ctrl+C at any time to pause)...");
    let local_max_steps = trainer.config.max_steps;
    let exit_status = trainer.train_with_validation_and_telemetry(
        &mut dataset,
        validation.as_deref_mut(),
        args.eval_interval,
        args.eval_steps,
        |telemetry| {
            telemetry_sink.record_step(StepTelemetryInput {
                step: telemetry.step,
                max_steps: local_max_steps,
                train_loss: telemetry.loss,
                val_loss: telemetry.validation_loss,
                tok_per_sec: telemetry.tokens_per_second,
                step_time_ms: telemetry.step_time_ms,
                learning_rate: telemetry.learning_rate,
                gradient_norm: telemetry.gradient_norm,
                boundary_kib: 0.0,
                rpc_ms: 0.0,
            });
            if let Some(val_loss) = telemetry.validation_loss {
                println!(
                    "[EVAL step {:05}] validation loss: {:.4} perplexity: {:.4}",
                    telemetry.step,
                    val_loss,
                    val_loss.exp()
                );
            }
            if telemetry.step % 10 == 0 || telemetry.step == 1 {
                println!(
                    "[STEP {:05}/{}] loss: {:.4} | {:.1} tok/s | {:.1} ms | lr {:.3e} | grad {:.4}",
                    telemetry.step,
                    local_max_steps,
                    telemetry.loss,
                    telemetry.tokens_per_second,
                    telemetry.step_time_ms,
                    telemetry.learning_rate,
                    telemetry.gradient_norm
                );
            }
        },
    );

    match exit_status {
        TrainExitStatus::Completed {
            final_step,
            final_loss,
        } => {
            telemetry_sink.finish("Completed", "completed", final_step);
            println!(
                "[ZIGMA] Training completed successfully at step {} (final loss: {:.4})",
                final_step, final_loss
            );
            if let Some(validation_loss) = trainer.validation_loss {
                println!(
                    "[ZIGMA] Validation loss: {:.4} (perplexity: {:.4})",
                    validation_loss,
                    validation_loss.exp()
                );
            }
        }
        TrainExitStatus::Paused {
            checkpoint_path,
            step,
            loss,
        } => {
            telemetry_sink.finish("Paused", "paused", step);
            println!(
                "[ZIGMA] Training paused gracefully at step {} (loss: {:.4}).",
                step, loss
            );
            println!(
                "[ZIGMA] State snapshot committed to: {}",
                checkpoint_path.display()
            );
            println!(
                "[ZIGMA] Resume with: zigma-cli --train --resume {}",
                checkpoint_path.display()
            );
        }
        TrainExitStatus::Tripped {
            reason,
            step,
            recovery_checkpoint,
            ..
        } => {
            telemetry_sink.finish_tripped(step, &reason, recovery_checkpoint.as_deref());
            println!(
                "[CIRCUIT BREAKER] {} | last_good_step: {} | recovery_checkpoint: {}",
                reason,
                step,
                recovery_checkpoint
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "disabled".into())
            );
            anyhow::bail!("{reason}");
        }
        TrainExitStatus::Aborted(reason) => {
            telemetry_sink.finish("Aborted", "failed", trainer.step);
            anyhow::bail!("Training aborted: {}", reason);
        }
    }
    println!("================================================================================");
    Ok(true)
}

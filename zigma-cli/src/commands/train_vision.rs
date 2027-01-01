use crate::args::Args;
use crate::commands::cli_provided;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use clap::ArgMatches;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::Instant;
use zigma_core::training::distributed::read_snapshot_header_and_weights_from_file;
use zigma_core::training::{
    boundary_dtype_label, distributed_vision_eval_loss, distributed_vision_train_step_resident,
    init_vision_weights, load_and_patchify_image, load_vision_checkpoint_state,
    parse_boundary_dtype, resolve_training_tokenizer, save_vision_checkpoint_state,
    select_vision_device, vision_eval_loss, vision_train_step_accumulated, CheckpointManager,
    ChunkedBlobAssembler, DeviceResidentStage, DeviceResidentVisionEncoder, DifferentiableModel,
    DistributedCoordinatorClient, DistributedVlmStepConfig, PretrainedClipVisionTower,
    ResumeOverridePolicy, Tokenizer, Trainer, TrainerConfig, TransformerConfig, TransformerLm,
    VisionCaptionDataset, VisionCheckpointState, VisionConfig, VisionEncoderModel,
    VlmAccumulatedStepConfig, VlmMicroBatch, VlmTrainState, Weights,
};
use zigma_core::zgeneration::TensorWireDtype;

pub(crate) struct VlmRunReport {
    pub(crate) final_step: usize,
    pub(crate) final_loss: f32,
    pub(crate) val_loss: Option<f32>,
    pub(crate) vision_checkpoint_dir: PathBuf,
    pub(crate) telemetry_path: Option<PathBuf>,
    pub(crate) manifest_path: Option<PathBuf>,
}

type PrefetchedBatch = (Vec<(Vec<f32>, Vec<u32>)>, usize, usize);

/// Spawns a background worker thread that asynchronously reads, crops, and patchifies
/// images and tokenizes captions ahead of the GPU training loop.
#[allow(clippy::too_many_arguments)]
fn spawn_vlm_prefetch_queue(
    mut dataset: VisionCaptionDataset,
    v_cfg: VisionConfig,
    clip_tower: Option<Arc<PretrainedClipVisionTower>>,
    tokenizer: Arc<dyn Tokenizer>,
    max_text_len: usize,
    micro_batches: usize,
    cancel_flag: Arc<AtomicBool>,
    buffer_depth: usize,
) -> std::sync::mpsc::Receiver<Result<PrefetchedBatch, String>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(buffer_depth.max(1));
    std::thread::spawn(move || {
        while !cancel_flag.load(Ordering::SeqCst) {
            let mut owned_samples = Vec::with_capacity(micro_batches);
            let mut step_text_tokens = 0usize;
            let mut failed = false;

            for _ in 0..micro_batches {
                let sample = dataset.next_sample().clone();
                let patches_res = if let Some(ref tower) = clip_tower {
                    tower.encode_image_path(&sample.image_path)
                } else {
                    load_and_patchify_image(&sample.image_path, &v_cfg)
                };
                let patches = match patches_res {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        failed = true;
                        break;
                    }
                };
                let tokens = match tokenizer.encode_checked(&sample.caption) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        failed = true;
                        break;
                    }
                };
                let used_tokens = tokens.len().min(max_text_len.saturating_add(1));
                step_text_tokens += used_tokens.saturating_sub(1);
                owned_samples.push((patches, tokens));
            }
            if failed {
                break;
            }
            let cursor = dataset.cursor();
            if tx
                .send(Ok((owned_samples, step_text_tokens, cursor)))
                .is_err()
            {
                break;
            }
        }
    });
    rx
}

fn infer_tokenizer_strategy<'a>(
    args: &'a Args,
    matches: &ArgMatches,
    saved_tok_id: Option<&str>,
    saved_vocab_size: Option<usize>,
) -> anyhow::Result<&'a str> {
    if cli_provided(matches, "tokenizer") || args.effective_tokenizer_path().is_some() {
        return Ok(args.tokenizer.as_str());
    }
    if let Some(id) = saved_tok_id {
        if id.starts_with("hf:") {
            anyhow::bail!(
                "Checkpoint requires tokenizer '{id}'; pass matching --tokenizer-path / --vocab-file"
            );
        }
        if id.starts_with("char:") {
            return Ok("char");
        }
        if id.starts_with("gpt2-bpe:") {
            return Ok("bpe");
        }
        if id.starts_with("byte:") {
            return Ok("byte");
        }
    }
    if saved_vocab_size == Some(50257) || args.model_size == "15m-bpe" {
        return Ok("bpe");
    }
    Ok(args.tokenizer.as_str())
}

fn build_llm_config(args: &Args, vocab_size: usize) -> TransformerConfig {
    let mut cfg = match args.model_size.to_lowercase().as_str() {
        "50m" => TransformerConfig::config_50m(vocab_size),
        "15m" => TransformerConfig::config_15m_char(vocab_size),
        "15m-bpe" => TransformerConfig::config_15m_bpe(),
        "default" => TransformerConfig {
            vocab_size,
            ..Default::default()
        },
        _ => {
            let mut micro = TransformerConfig::micro_config();
            micro.vocab_size = vocab_size;
            micro
        }
    };
    if let Some(d) = args.d_model {
        cfg.d_model = d;
    }
    if let Some(l) = args.num_layers {
        cfg.num_layers = l;
    }
    if let Some(h) = args.num_heads {
        cfg.num_heads = h;
        cfg.num_kv_heads = h;
    }
    if let Some(ff) = args.d_ff {
        cfg.d_ff = ff;
    }
    cfg.max_seq_len = args.seq_len.max(cfg.max_seq_len);
    cfg
}

fn build_vision_config(
    args: &Args,
    llm_d_model: usize,
    rms_norm_eps: f32,
    clip_tower: Option<&PretrainedClipVisionTower>,
) -> VisionConfig {
    if let Some(tower) = clip_tower {
        VisionConfig {
            image_size: tower.image_size(),
            patch_size: tower.patch_size(),
            in_channels: 3,
            vision_dim: tower.embed_dim(),
            vision_layers: 1,
            vision_heads: tower.num_heads(),
            llm_d_model,
            rms_norm_eps,
            pretrained_clip_path: args
                .clip_vision_model
                .as_deref()
                .map(PretrainedClipVisionTower::resolve_clip_safetensors_path)
                .map(|p| p.display().to_string()),
        }
    } else {
        VisionConfig {
            image_size: args.vision_image_size,
            patch_size: args.vision_patch_size,
            in_channels: 3,
            vision_dim: args.vision_dim,
            vision_layers: args.vision_layers,
            vision_heads: args.vision_heads,
            llm_d_model,
            rms_norm_eps,
            pretrained_clip_path: None,
        }
    }
}

fn resolve_existing_vision_dir(
    args: &Args,
    ckpt_dir: &Path,
    llm_ckpt_path: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(ref explicit) = args.vision_checkpoint {
        return Some(explicit.clone());
    }
    let mut candidates = Vec::new();
    if let Some(llm_path) = llm_ckpt_path {
        candidates.push(llm_path.join("vision"));
        if let Some(parent) = llm_path.parent() {
            candidates.push(parent.join("vision"));
        }
    }
    candidates.push(ckpt_dir.join("vision"));
    candidates
        .into_iter()
        .find(|dir| dir.join("vision_meta.json").is_file())
}

fn evaluate_vlm_validation(
    val_ds: &VisionCaptionDataset,
    vision_model: &VisionEncoderModel,
    clip_tower: Option<&PretrainedClipVisionTower>,
    llm_graph: &DifferentiableModel,
    tokenizer: &dyn Tokenizer,
    eval_steps: usize,
) -> anyhow::Result<f32> {
    let count = eval_steps.max(1).min(val_ds.len());
    let mut sum = 0.0f64;
    for idx in 0..count {
        let sample = val_ds
            .sample_at(idx)
            .ok_or_else(|| anyhow::anyhow!("Missing validation sample at index {idx}"))?;
        let patches = if let Some(tower) = clip_tower {
            tower
                .encode_image_path(&sample.image_path)
                .map_err(anyhow::Error::msg)?
        } else {
            load_and_patchify_image(&sample.image_path, &vision_model.config)
                .map_err(anyhow::Error::msg)?
        };
        let tokens = tokenizer
            .encode_checked(&sample.caption)
            .map_err(anyhow::Error::msg)?;
        let loss = vision_eval_loss(vision_model, llm_graph, &patches, &tokens)
            .map_err(anyhow::Error::msg)?;
        sum += f64::from(loss);
    }
    Ok((sum / count as f64) as f32)
}

struct PreparedVlmRun {
    dataset: VisionCaptionDataset,
    val_dataset: Option<VisionCaptionDataset>,
    ckpt_dir: PathBuf,
    vision_output_dir: PathBuf,
    tokenizer: Arc<dyn Tokenizer>,
    trainer: Trainer,
    v_cfg: VisionConfig,
    clip_tower: Option<Arc<PretrainedClipVisionTower>>,
    v_weights: Weights,
    vm: Weights,
    vv: Weights,
    start_step: usize,
    total_steps: usize,
}

fn prepare_vlm_run(args: &Args, matches: &ArgMatches) -> anyhow::Result<PreparedVlmRun> {
    let vision_data_path = args
        .vision_data
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--train-vision requires --vision-data DIR"))?;
    let mut dataset =
        VisionCaptionDataset::from_path(vision_data_path).map_err(anyhow::Error::msg)?;
    let val_dataset = args
        .val_vision_data
        .as_deref()
        .map(VisionCaptionDataset::from_path)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    if let Some(ref val_ds) = val_dataset {
        let train_images = dataset.image_fingerprints().map_err(anyhow::Error::msg)?;
        let val_overlap = val_ds
            .image_fingerprints()
            .map_err(anyhow::Error::msg)?
            .intersection(&train_images)
            .count();
        anyhow::ensure!(
            val_overlap == 0,
            "Vision train/validation split contains {val_overlap} overlapping image(s)"
        );
    }

    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("./checkpoints"));
    let vision_output_dir = args
        .vision_checkpoint
        .clone()
        .unwrap_or_else(|| ckpt_dir.join("vision"));

    let loaded_resume = args
        .resume
        .as_ref()
        .map(CheckpointManager::load)
        .transpose()?;
    let loaded_warm_start = args
        .warm_start
        .as_ref()
        .map(CheckpointManager::load)
        .transpose()?;

    let active_snapshot = loaded_resume.as_ref().or(loaded_warm_start.as_ref());
    let saved_trainer = active_snapshot.and_then(|s| s.resume.trainer.as_ref());
    let saved_tok_id = saved_trainer.and_then(|t| t.tokenizer_id.as_deref());
    let saved_vocab = active_snapshot.map(|s| s.config.vocab_size);
    let strategy = infer_tokenizer_strategy(args, matches, saved_tok_id, saved_vocab)?;
    let tokenizer = resolve_training_tokenizer(
        strategy,
        args.effective_tokenizer_path(),
        cli_provided(matches, "tokenizer"),
    )
    .map_err(anyhow::Error::msg)?;
    let tokenizer_sha256 = args
        .effective_tokenizer_path()
        .map(|path| {
            std::fs::read(path)
                .map(|bytes| format!("sha256:{:x}", Sha256::digest(bytes)))
                .map_err(|e| anyhow::anyhow!("Failed to read tokenizer {}: {e}", path.display()))
        })
        .transpose()?;

    let is_resume = loaded_resume.is_some();
    let mut trainer = if let Some(snapshot) = loaded_resume {
        anyhow::ensure!(
            tokenizer.vocab_size() <= snapshot.config.vocab_size,
            "Tokenizer '{}' (vocab_size={}) exceeds checkpoint vocab_size ({})",
            tokenizer.identity(),
            tokenizer.vocab_size(),
            snapshot.config.vocab_size
        );
        let mut train_cfg = TrainerConfig {
            backend: args.training_backend.clone(),
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            max_steps: args.steps,
            checkpoint_interval_steps: args.checkpoint_interval.max(1),
            seq_len: args.seq_len,
            gradient_accumulation_steps: args.micro_batches.max(1),
            grad_clip_norm: args.grad_clip,
            keep_checkpoints: args.keep_checkpoints,
            tokenizer_sha256,
            tokenizer_id: Some(tokenizer.identity()),
            ..TrainerConfig::default()
        };
        if let Some(ref saved) = snapshot.resume.trainer {
            train_cfg.weight_decay = saved.weight_decay;
            train_cfg.beta1 = saved.beta1;
            train_cfg.beta2 = saved.beta2;
            train_cfg.eps = saved.eps;
            if !cli_provided(matches, "seq_len") {
                train_cfg.seq_len = saved.seq_len;
            }
        }
        let policy = if args.allow_resume_overrides {
            ResumeOverridePolicy::allow_all_safe()
        } else {
            ResumeOverridePolicy::exact()
        };
        let (restored, _) =
            Trainer::resume_from_loaded_with_policy(snapshot, train_cfg, &ckpt_dir, policy)?;
        restored
    } else if let Some(mut snapshot) = loaded_warm_start {
        anyhow::ensure!(
            tokenizer.vocab_size() <= snapshot.config.vocab_size,
            "Tokenizer '{}' (vocab_size={}) exceeds warm-start vocab_size ({})",
            tokenizer.identity(),
            tokenizer.vocab_size(),
            snapshot.config.vocab_size
        );
        snapshot.config.max_seq_len = snapshot.config.max_seq_len.max(args.seq_len);
        snapshot.config.validate().map_err(anyhow::Error::msg)?;
        let mut model = TransformerLm::new_seeded(snapshot.config, args.seed);
        model.load_weights(&snapshot.weights);
        let train_cfg = TrainerConfig {
            backend: args.training_backend.clone(),
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            max_steps: args.steps,
            checkpoint_interval_steps: args.checkpoint_interval.max(1),
            seq_len: model.config.max_seq_len,
            gradient_accumulation_steps: args.micro_batches.max(1),
            grad_clip_norm: args.grad_clip,
            keep_checkpoints: args.keep_checkpoints,
            tokenizer_sha256,
            tokenizer_id: Some(tokenizer.identity()),
            ..TrainerConfig::default()
        };
        Trainer::new(model, train_cfg, &ckpt_dir)?
    } else {
        let vocab_size = match args.vocab_size {
            Some(v) => {
                anyhow::ensure!(
                    v >= tokenizer.vocab_size(),
                    "--vocab-size ({v}) is smaller than tokenizer '{}' vocabulary ({})",
                    tokenizer.identity(),
                    tokenizer.vocab_size()
                );
                v
            }
            None => tokenizer.vocab_size(),
        };
        let llm_cfg = build_llm_config(args, vocab_size);
        llm_cfg.validate().map_err(anyhow::Error::msg)?;
        let model = TransformerLm::new_seeded(llm_cfg.clone(), args.seed);
        let train_cfg = TrainerConfig {
            backend: args.training_backend.clone(),
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            max_steps: args.steps,
            checkpoint_interval_steps: args.checkpoint_interval.max(1),
            seq_len: llm_cfg.max_seq_len,
            gradient_accumulation_steps: args.micro_batches.max(1),
            grad_clip_norm: args.grad_clip,
            keep_checkpoints: args.keep_checkpoints,
            tokenizer_sha256,
            tokenizer_id: Some(tokenizer.identity()),
            ..TrainerConfig::default()
        };
        Trainer::new(model, train_cfg, &ckpt_dir)?
    };

    trainer.dataset_identity = Some(dataset.identity().to_string());
    trainer.dataset_path = Some(vision_data_path.display().to_string());

    let existing_vision_dir = resolve_existing_vision_dir(
        args,
        &ckpt_dir,
        args.resume.as_deref().or(args.warm_start.as_deref()),
    );
    let (v_cfg, v_weights, vm, vv, preloaded_clip_tower) = match existing_vision_dir {
        Some(ref dir) if dir.join("vision_meta.json").is_file() => {
            let loaded_v = load_vision_checkpoint_state(dir).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                loaded_v.config.llm_d_model == trainer.model.config.d_model,
                "Vision checkpoint llm_d_model ({}) does not match LLM d_model ({})",
                loaded_v.config.llm_d_model,
                trainer.model.config.d_model
            );
            if is_resume {
                if cli_provided(matches, "vision_image_size") {
                    anyhow::ensure!(
                        args.vision_image_size == loaded_v.config.image_size,
                        "--vision-image-size ({}) conflicts with vision checkpoint image_size ({})",
                        args.vision_image_size,
                        loaded_v.config.image_size
                    );
                }
                if cli_provided(matches, "vision_patch_size") {
                    anyhow::ensure!(
                        args.vision_patch_size == loaded_v.config.patch_size,
                        "--vision-patch-size ({}) conflicts with vision checkpoint patch_size ({})",
                        args.vision_patch_size,
                        loaded_v.config.patch_size
                    );
                }
                if cli_provided(matches, "vision_dim") {
                    anyhow::ensure!(
                        args.vision_dim == loaded_v.config.vision_dim,
                        "--vision-dim ({}) conflicts with vision checkpoint vision_dim ({})",
                        args.vision_dim,
                        loaded_v.config.vision_dim
                    );
                }
                if cli_provided(matches, "vision_layers") {
                    anyhow::ensure!(
                        args.vision_layers == loaded_v.config.vision_layers,
                        "--vision-layers ({}) conflicts with vision checkpoint vision_layers ({})",
                        args.vision_layers,
                        loaded_v.config.vision_layers
                    );
                }
                if cli_provided(matches, "vision_heads") {
                    anyhow::ensure!(
                        args.vision_heads == loaded_v.config.vision_heads,
                        "--vision-heads ({}) conflicts with vision checkpoint vision_heads ({})",
                        args.vision_heads,
                        loaded_v.config.vision_heads
                    );
                }
                let Some(saved_identity) = loaded_v.dataset_identity.as_deref() else {
                    anyhow::bail!(
                        "Vision checkpoint {} is legacy and has no dataset identity or vision optimizer state; use --warm-start for weights-only recovery, or create a new checkpoint",
                        dir.display()
                    );
                };
                anyhow::ensure!(
                    !loaded_v.optimizer_m.is_empty() && !loaded_v.optimizer_v.is_empty(),
                    "Vision checkpoint {} is missing optimizer state; use --warm-start for weights-only recovery",
                    dir.display()
                );
                anyhow::ensure!(
                    saved_identity == dataset.identity(),
                    "Vision checkpoint dataset identity does not match --vision-data; refusing to resume with a changed dataset"
                );
                dataset.set_cursor(loaded_v.dataset_cursor);
                println!(
                    "Resumed vision checkpoint: {} (step {}, cursor {}, loss {:.4})",
                    dir.display(),
                    loaded_v.step,
                    loaded_v.dataset_cursor,
                    loaded_v.loss
                );
                (
                    loaded_v.config,
                    loaded_v.weights,
                    loaded_v.optimizer_m,
                    loaded_v.optimizer_v,
                    None,
                )
            } else {
                println!(
                    "Warm-started vision checkpoint: {} (step {}, loss {:.4})",
                    dir.display(),
                    loaded_v.step,
                    loaded_v.loss
                );
                (
                    loaded_v.config,
                    loaded_v.weights,
                    Weights::new(),
                    Weights::new(),
                    None,
                )
            }
        }
        Some(ref explicit) if args.vision_checkpoint.is_some() && is_resume => {
            anyhow::bail!(
                "Specified --vision-checkpoint {} does not contain vision_meta.json",
                explicit.display()
            );
        }
        _ => {
            let cli_clip_tower = args
                .clip_vision_model
                .as_deref()
                .map(|p| PretrainedClipVisionTower::load(p).map(Arc::new))
                .transpose()
                .map_err(anyhow::Error::msg)?;
            let cfg = build_vision_config(
                args,
                trainer.model.config.d_model,
                trainer.model.config.rms_norm_eps,
                cli_clip_tower.as_deref(),
            );
            let weights = init_vision_weights(&cfg, args.seed).map_err(anyhow::Error::msg)?;
            (cfg, weights, Weights::new(), Weights::new(), cli_clip_tower)
        }
    };
    v_cfg.validate().map_err(anyhow::Error::msg)?;
    let clip_tower = match preloaded_clip_tower {
        Some(tower) => Some(tower),
        None => match v_cfg.pretrained_clip_path.as_deref() {
            Some(path) => Some(Arc::new(
                PretrainedClipVisionTower::load(Path::new(path)).map_err(anyhow::Error::msg)?,
            )),
            None => None,
        },
    };
    anyhow::ensure!(
        trainer.model.config.max_seq_len >= v_cfg.num_patches() + 2,
        "LLM max_seq_len ({}) must exceed visual patch count ({}) + 2; pass a larger --seq-len",
        trainer.model.config.max_seq_len,
        v_cfg.num_patches()
    );

    let start_step = trainer.step;
    let total_steps = if start_step > 0 && args.steps <= start_step {
        anyhow::bail!(
            "Checkpoint is already at step {start_step} >= --steps ({}); pass a larger --steps",
            args.steps
        );
    } else {
        args.steps
    };

    Ok(PreparedVlmRun {
        dataset,
        val_dataset,
        ckpt_dir,
        vision_output_dir,
        tokenizer,
        trainer,
        v_cfg,
        clip_tower,
        v_weights,
        vm,
        vv,
        start_step,
        total_steps,
    })
}

pub(crate) fn execute_vlm_training(
    args: &Args,
    matches: &ArgMatches,
    cancel_flag: Arc<AtomicBool>,
) -> anyhow::Result<VlmRunReport> {
    let vision_data_path = args
        .vision_data
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--train-vision requires --vision-data DIR"))?;
    let PreparedVlmRun {
        dataset,
        val_dataset,
        ckpt_dir,
        vision_output_dir,
        tokenizer,
        mut trainer,
        v_cfg,
        clip_tower,
        mut v_weights,
        mut vm,
        mut vv,
        start_step,
        total_steps,
    } = prepare_vlm_run(args, matches)?;

    let device = select_vision_device(&args.training_backend).map_err(anyhow::Error::msg)?;
    let local_checkpointing = match args.gradient_checkpointing.as_str() {
        "on" => true,
        "off" => false,
        _ => zigma_core::training::should_enable_gradient_checkpointing(
            &trainer.model.config,
            trainer.model.config.num_layers,
            false,
            None,
        ),
    };
    let mut vision_model = VisionEncoderModel::new_with_checkpointing(
        &v_cfg,
        &v_weights,
        device.clone(),
        true,
        local_checkpointing,
    )
    .map_err(anyhow::Error::msg)?;
    let mut l_weights = trainer.model.export_weights();
    let mut llm_graph = DifferentiableModel::new_for_stage_with_checkpointing(
        &trainer.model.config,
        &l_weights,
        device,
        0..trainer.model.config.num_layers,
        true,
        true,
        local_checkpointing,
    )
    .map_err(anyhow::Error::msg)?;
    let mut lm = std::mem::take(&mut trainer.optimizer_m);
    let mut lv = std::mem::take(&mut trainer.optimizer_v);

    let data_label = vision_data_path.display().to_string();
    let val_label = args
        .val_vision_data
        .as_ref()
        .map(|p| p.display().to_string());
    let mut telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "vlm",
            backend: &args.training_backend,
            split_mode: "single",
            data_path: &data_label,
            val_data_path: val_label.as_deref(),
        },
        &ckpt_dir,
        total_steps,
        (v_cfg.num_patches() + args.seq_len) as u64,
    );
    let telemetry_path = telemetry_sink.telemetry_path().map(Path::to_path_buf);
    let manifest_path = telemetry_sink.manifest_path().map(Path::to_path_buf);

    println!(
        "VLM Dataset:            {} ({} train pair(s))",
        vision_data_path.display(),
        dataset.len()
    );
    if let Some(ref val_ds) = val_dataset {
        println!("VLM Validation Set:     {} pair(s)", val_ds.len());
    }
    println!(
        "Vision Encoder:         {}x{} image, {}x{} patches ({} tokens), dim={}, layers={}, heads={}",
        v_cfg.image_size,
        v_cfg.image_size,
        v_cfg.patch_size,
        v_cfg.patch_size,
        v_cfg.num_patches(),
        v_cfg.vision_dim,
        v_cfg.vision_layers,
        v_cfg.vision_heads
    );
    println!(
        "LLM Backbone:           d_model={}, layers={}, seq_len={}, freeze_llm={}",
        trainer.model.config.d_model,
        trainer.model.config.num_layers,
        trainer.model.config.max_seq_len,
        args.freeze_llm
    );

    let mut final_loss = trainer.last_loss;
    let mut latest_val_loss = trainer.validation_loss;
    let mut completed_step = start_step;
    let mut paused = false;
    let mut loss_tracker =
        zigma_core::training::LossTracker::new(20, trainer.config.loss_spike_multiplier);

    let micro_batches = args.micro_batches.max(1);
    let dataset_identity = dataset.identity().to_string();
    let max_text_len = trainer
        .model
        .config
        .max_seq_len
        .saturating_sub(v_cfg.num_patches());
    let prefetch_rx = spawn_vlm_prefetch_queue(
        dataset,
        v_cfg.clone(),
        clip_tower.clone(),
        Arc::clone(&tokenizer),
        max_text_len,
        micro_batches,
        Arc::clone(&cancel_flag),
        2,
    );
    let mut last_dataset_cursor;

    for step in start_step..total_steps {
        if cancel_flag.load(Ordering::SeqCst) {
            paused = true;
            break;
        }
        let t0 = Instant::now();
        let (owned_samples, step_text_tokens, cursor) = match prefetch_rx.recv() {
            Ok(Ok(data)) => data,
            Ok(Err(e)) => anyhow::bail!("VLM batch prefetch failed: {e}"),
            Err(_) => break,
        };
        last_dataset_cursor = cursor;

        let step_result = {
            let batch_views: Vec<VlmMicroBatch<'_>> = owned_samples
                .iter()
                .map(|(patches, tokens)| VlmMicroBatch {
                    patches,
                    caption_tokens: tokens,
                    prompt_mask_len: 0,
                })
                .collect();
            let mut state = VlmTrainState {
                vision_model: &mut vision_model,
                llm_graph: &mut llm_graph,
                vision_weights: &mut v_weights,
                vision_m: &mut vm,
                vision_v: &mut vv,
                llm_weights: &mut l_weights,
                llm_m: &mut lm,
                llm_v: &mut lv,
            };
            vision_train_step_accumulated(
                &mut state,
                &batch_views,
                &VlmAccumulatedStepConfig {
                    trainer_cfg: &trainer.config,
                    vision_lr: args.vision_lr,
                    llm_lr: args.llm_lr,
                    step,
                    freeze_llm: args.freeze_llm,
                },
            )
        };
        let (loss, grad_norm) = match step_result {
            Ok(pair) => pair,
            Err(err) => {
                telemetry_sink.finish("Failed", "failed", completed_step);
                return Err(anyhow::anyhow!("{err}"));
            }
        };

        if let Err(trip) = loss_tracker.check_and_update(loss) {
            let reason = match trip {
                zigma_core::training::FailureKind::NonFiniteLoss => {
                    format!(
                        "Circuit breaker tripped at step {}: non-finite loss ({loss})",
                        step + 1
                    )
                }
                zigma_core::training::FailureKind::LossSpike {
                    loss: l,
                    moving_avg: avg,
                    multiplier: m,
                } => {
                    format!("Circuit breaker tripped at step {}: loss {l:.4} exceeded {m:.2}x moving avg ({avg:.4})", step + 1)
                }
                zigma_core::training::FailureKind::NonFiniteGradient => {
                    format!(
                        "Circuit breaker tripped at step {}: non-finite gradient",
                        step + 1
                    )
                }
            };
            eprintln!("[CIRCUIT BREAKER] {reason}");
            telemetry_sink.finish("Tripped", "tripped", completed_step);
            return Err(anyhow::anyhow!("{reason}"));
        }

        completed_step = step + 1;
        final_loss = loss;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_count = (micro_batches * v_cfg.num_patches() + step_text_tokens) as f64;
        let tok_per_sec = if step_ms > 0.0 {
            tok_count * 1000.0 / step_ms
        } else {
            0.0
        };

        let eval_due = args.eval_interval > 0 && completed_step.is_multiple_of(args.eval_interval);
        let val_loss = if eval_due {
            if let Some(ref val_ds) = val_dataset {
                let eval = evaluate_vlm_validation(
                    val_ds,
                    &vision_model,
                    clip_tower.as_deref(),
                    &llm_graph,
                    tokenizer.as_ref(),
                    args.eval_steps,
                )?;
                latest_val_loss = Some(eval);
                Some(eval)
            } else {
                None
            }
        } else {
            None
        };

        let reported_lr = args.vision_lr.unwrap_or(trainer.config.learning_rate);
        telemetry_sink.record_step(StepTelemetryInput {
            step: completed_step,
            max_steps: total_steps,
            train_loss: loss,
            val_loss,
            tok_per_sec,
            step_time_ms: step_ms,
            learning_rate: reported_lr,
            gradient_norm: grad_norm,
            boundary_kib: 0.0,
            rpc_ms: 0.0,
        });

        if let Some(eval) = val_loss {
            println!("[VLM EVAL step {completed_step:05}] val_loss: {eval:.4}");
        }
        if completed_step == 1 || completed_step.is_multiple_of(10) || completed_step == total_steps
        {
            println!(
                "[VLM STEP {completed_step:05}/{total_steps}] loss: {loss:.4} | {tok_per_sec:.1} tok/s | {step_ms:.1} ms | lr {reported_lr:.3e} | grad {grad_norm:.4}"
            );
        }

        let ckpt_due = (args.checkpoint_interval > 0
            && completed_step.is_multiple_of(args.checkpoint_interval))
            || completed_step == total_steps
            || cancel_flag.load(Ordering::SeqCst);
        if ckpt_due {
            trainer.model.load_weights(&l_weights);
            trainer.optimizer_m = lm.clone();
            trainer.optimizer_v = lv.clone();
            trainer.step = completed_step;
            trainer.last_loss = final_loss;
            trainer.validation_loss = latest_val_loss;
            trainer.save_state_with_retention(
                last_dataset_cursor as u64,
                final_loss,
                args.keep_checkpoints,
            )?;
            save_vision_checkpoint_state(
                &vision_output_dir,
                &VisionCheckpointState {
                    config: v_cfg.clone(),
                    weights: v_weights.clone(),
                    optimizer_m: vm.clone(),
                    optimizer_v: vv.clone(),
                    step: completed_step,
                    dataset_cursor: last_dataset_cursor,
                    dataset_identity: Some(dataset_identity.clone()),
                    loss: final_loss,
                },
            )
            .map_err(anyhow::Error::msg)?;
        }
    }

    if paused {
        telemetry_sink.finish("Paused", "paused", completed_step);
    } else {
        telemetry_sink.finish("Completed", "completed", completed_step);
    }

    println!(
        "[ZIGMA VLM] {} at step {} (loss: {:.4}) | vision ckpt: {}",
        if paused { "Paused" } else { "Completed" },
        completed_step,
        final_loss,
        vision_output_dir.display()
    );

    Ok(VlmRunReport {
        final_step: completed_step,
        final_loss,
        val_loss: latest_val_loss,
        vision_checkpoint_dir: vision_output_dir,
        telemetry_path,
        manifest_path,
    })
}

pub(crate) async fn execute_vlm_training_distributed(
    args: &Args,
    matches: &ArgMatches,
    arch_addr: &str,
    cancel_flag: Arc<AtomicBool>,
) -> anyhow::Result<VlmRunReport> {
    let _ = ChunkedBlobAssembler::new(0);
    let vision_data_path = args
        .vision_data
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--train-vision requires --vision-data DIR"))?;
    let PreparedVlmRun {
        dataset,
        val_dataset,
        ckpt_dir,
        vision_output_dir,
        tokenizer,
        mut trainer,
        v_cfg,
        clip_tower,
        v_weights,
        vm,
        vv,
        start_step,
        total_steps,
    } = prepare_vlm_run(args, matches)?;

    let num_layers = trainer.model.config.num_layers;
    anyhow::ensure!(
        num_layers >= 2,
        "Distributed VLM training requires at least 2 LLM layers"
    );
    let split_layer = args
        .stage_split_layer
        .or_else(|| trainer.worker_snapshot.as_ref().map(|s| s.start_layer))
        .unwrap_or(num_layers / 2);
    anyhow::ensure!(
        split_layer > 0 && split_layer < num_layers,
        "Invalid VLM --stage-split-layer {split_layer} for {num_layers}-layer LLM"
    );

    let requested_wire = parse_boundary_dtype(&args.boundary_dtype).map_err(anyhow::Error::msg)?;
    let mut client = DistributedCoordinatorClient::connect(arch_addr.to_string()).await?;
    let probe = client.probe_worker().await?;
    println!(
        "[ZIGMA VLM PREFLIGHT] Worker {} reachable (arch={}, native_bf16={})",
        probe.node_id, probe.gpu_arch, probe.supports_native_bf16
    );

    let session_id = "zigma-vision-session";
    let init_weights = trainer.model.export_weights();
    let mut worker_trainer_cfg = trainer.config.clone();
    if args.worker_backend != "auto" {
        worker_trainer_cfg.backend = args.worker_backend.clone();
    } else if matches!(trainer.config.backend.as_str(), "metal" | "native-cuda") {
        // Let remote Linux/CUDA workers pick their own optimal compiled backend instead of rejecting "metal".
        worker_trainer_cfg.backend = "auto".into();
    }
    let init_resp = client
        .init_session_state_with_options(
            session_id,
            &trainer.model.config,
            split_layer,
            num_layers,
            args.llm_lr.unwrap_or(trainer.config.learning_rate),
            trainer.config.weight_decay,
            Some(&init_weights),
            trainer.worker_snapshot.as_ref(),
            &worker_trainer_cfg,
            requested_wire,
            args.freeze_llm,
        )
        .await?;
    trainer.worker_snapshot = None;
    let effective_wire =
        TensorWireDtype::try_from(init_resp.negotiated_wire_dtype).unwrap_or(requested_wire);
    if !init_resp.wire_dtype_warning.is_empty() {
        eprintln!("[ZIGMA WIRE WARN] {}", init_resp.wire_dtype_warning);
    }
    println!(
        "[ZIGMA VLM CLUSTER] {} | Stage 1 (0..{split_layer}) <-> Stage 2 ({split_layer}..{num_layers}) | wire={} | freeze_llm={}",
        init_resp.message,
        boundary_dtype_label(effective_wire),
        args.freeze_llm
    );

    let device = select_vision_device(&args.training_backend).map_err(anyhow::Error::msg)?;
    let stage1_checkpointing = match args.gradient_checkpointing.as_str() {
        "on" => true,
        "off" => false,
        _ => zigma_core::training::should_enable_gradient_checkpointing(
            &trainer.model.config,
            split_layer,
            false,
            None,
        ),
    };
    let mut vision_stage = DeviceResidentVisionEncoder::new_with_checkpointing(
        &v_cfg,
        &v_weights,
        &vm,
        &vv,
        device.clone(),
        stage1_checkpointing,
    )
    .map_err(anyhow::Error::msg)?;
    let mut llm_stage1 = DeviceResidentStage::new_for_stage_with_checkpointing(
        &trainer.model.config,
        &init_weights,
        &trainer.optimizer_m,
        &trainer.optimizer_v,
        device,
        0..split_layer,
        true,
        false,
        stage1_checkpointing,
    )
    .map_err(anyhow::Error::msg)?;
    llm_stage1.model.amp_fp16 = args.amp == "fp16";
    drop(v_weights);
    drop(vm);
    drop(vv);
    drop(init_weights);

    let data_label = vision_data_path.display().to_string();
    let val_label = args
        .val_vision_data
        .as_ref()
        .map(|p| p.display().to_string());
    let mut telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "vlm",
            backend: &args.training_backend,
            split_mode: "layer",
            data_path: &data_label,
            val_data_path: val_label.as_deref(),
        },
        &ckpt_dir,
        total_steps,
        (v_cfg.num_patches() + args.seq_len) as u64,
    );
    let telemetry_path = telemetry_sink.telemetry_path().map(Path::to_path_buf);
    let manifest_path = telemetry_sink.manifest_path().map(Path::to_path_buf);

    let mut final_loss = trainer.last_loss;
    let mut latest_val_loss = trainer.validation_loss;
    let mut completed_step = start_step;
    let mut paused = false;
    let mut loss_tracker =
        zigma_core::training::LossTracker::new(20, trainer.config.loss_spike_multiplier);
    let micro_batches = args.micro_batches.max(1);

    let dataset_identity = dataset.identity().to_string();
    let max_text_len = trainer
        .model
        .config
        .max_seq_len
        .saturating_sub(v_cfg.num_patches());
    let mut prefetch_rx = Some(spawn_vlm_prefetch_queue(
        dataset,
        v_cfg.clone(),
        clip_tower.clone(),
        Arc::clone(&tokenizer),
        max_text_len,
        micro_batches,
        Arc::clone(&cancel_flag),
        2,
    ));
    let mut last_dataset_cursor;

    for step in start_step..total_steps {
        if cancel_flag.load(Ordering::SeqCst) {
            paused = true;
            break;
        }
        let t0 = Instant::now();
        let Some(rx) = prefetch_rx.take() else {
            break;
        };
        let (rx, recv_res) = tokio::task::spawn_blocking(move || {
            let item = rx.recv();
            (rx, item)
        })
        .await
        .map_err(|e| anyhow::anyhow!("VLM prefetch recv task failed: {e}"))?;
        prefetch_rx = Some(rx);
        let (owned_samples, step_text_tokens, cursor) = match recv_res {
            Ok(Ok(data)) => data,
            Ok(Err(e)) => anyhow::bail!("VLM batch prefetch failed: {e}"),
            Err(_) => break,
        };
        last_dataset_cursor = cursor;

        let batch_views: Vec<VlmMicroBatch<'_>> = owned_samples
            .iter()
            .map(|(patches, tokens)| VlmMicroBatch {
                patches,
                caption_tokens: tokens,
                prompt_mask_len: 0,
            })
            .collect();

        let outcome = match distributed_vision_train_step_resident(
            &mut client,
            &mut vision_stage,
            &mut llm_stage1,
            &batch_views,
            &DistributedVlmStepConfig {
                session_id,
                split_layer,
                trainer_cfg: &trainer.config,
                vision_lr: args.vision_lr,
                llm_lr: args.llm_lr,
                step,
                freeze_llm: args.freeze_llm,
                wire_dtype: effective_wire,
            },
        )
        .await
        {
            Ok(outcome) => outcome,
            Err(err) => {
                telemetry_sink.finish("Failed", "failed", completed_step);
                let _ = client.terminate_session(session_id).await;
                return Err(anyhow::anyhow!("{err}"));
            }
        };

        completed_step = step + 1;
        final_loss = outcome.loss;

        if let Err(trip) = loss_tracker.check_and_update(final_loss) {
            let reason = match trip {
                zigma_core::training::FailureKind::NonFiniteLoss => {
                    format!("Distributed circuit breaker tripped at step {completed_step}: non-finite loss ({final_loss})")
                }
                zigma_core::training::FailureKind::LossSpike {
                    loss: l,
                    moving_avg: avg,
                    multiplier: m,
                } => {
                    format!("Distributed circuit breaker tripped at step {completed_step}: loss {l:.4} exceeded {m:.2}x moving avg ({avg:.4})")
                }
                zigma_core::training::FailureKind::NonFiniteGradient => {
                    format!("Distributed circuit breaker tripped at step {completed_step}: non-finite gradient")
                }
            };
            eprintln!("[CIRCUIT BREAKER] {reason}");
            telemetry_sink.finish("Tripped", "tripped", completed_step);
            let _ = client.terminate_session(session_id).await;
            return Err(anyhow::anyhow!("{reason}"));
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_count = (micro_batches * v_cfg.num_patches() + step_text_tokens) as f64;
        let tok_per_sec = if step_ms > 0.0 {
            tok_count * 1000.0 / step_ms
        } else {
            0.0
        };
        let boundary_kib = outcome
            .sent_wire_bytes
            .saturating_add(outcome.recv_wire_bytes) as f64
            / 1024.0;
        let rpc_ms = outcome.rpc_ms / micro_batches.max(1) as f64;

        let eval_due = args.eval_interval > 0 && completed_step.is_multiple_of(args.eval_interval);
        let val_loss = if eval_due {
            if let Some(ref val_ds) = val_dataset {
                let count = args.eval_steps.max(1).min(val_ds.len());
                let mut sum = 0.0f64;
                for idx in 0..count {
                    let sample = val_ds
                        .sample_at(idx)
                        .ok_or_else(|| anyhow::anyhow!("Missing validation sample at {idx}"))?;
                    let patches = if let Some(ref tower) = clip_tower {
                        tower
                            .encode_image_path(&sample.image_path)
                            .map_err(anyhow::Error::msg)?
                    } else {
                        load_and_patchify_image(&sample.image_path, &v_cfg)
                            .map_err(anyhow::Error::msg)?
                    };
                    let tokens = tokenizer
                        .encode_checked(&sample.caption)
                        .map_err(anyhow::Error::msg)?;
                    let l = distributed_vision_eval_loss(
                        &mut client,
                        session_id,
                        completed_step as u64,
                        split_layer,
                        &vision_stage.model,
                        &llm_stage1.model,
                        &patches,
                        &tokens,
                        0,
                        effective_wire,
                    )
                    .await
                    .map_err(anyhow::Error::msg)?;
                    sum += f64::from(l);
                }
                llm_stage1.flush_memory();
                let mean = (sum / count as f64) as f32;
                latest_val_loss = Some(mean);
                Some(mean)
            } else {
                None
            }
        } else {
            None
        };

        let reported_lr = args.vision_lr.unwrap_or(trainer.config.learning_rate);
        telemetry_sink.record_step(StepTelemetryInput {
            step: completed_step,
            max_steps: total_steps,
            train_loss: outcome.loss,
            val_loss,
            tok_per_sec,
            step_time_ms: step_ms,
            learning_rate: reported_lr,
            gradient_norm: outcome.global_grad_norm,
            boundary_kib,
            rpc_ms,
        });

        if let Some(eval) = val_loss {
            println!("[VLM EVAL step {completed_step:05}] val_loss: {eval:.4}");
        }
        if completed_step == 1 || completed_step.is_multiple_of(10) || completed_step == total_steps
        {
            println!(
                "[VLM STEP {completed_step:05}/{total_steps}] loss: {:.4} | {tok_per_sec:.1} tok/s | {step_ms:.1} ms | lr {reported_lr:.3e} | grad {:.4} | boundary {boundary_kib:.1} KiB | rpc {rpc_ms:.1} ms",
                outcome.loss, outcome.global_grad_norm
            );
        }

        let ckpt_due = (args.checkpoint_interval > 0
            && completed_step.is_multiple_of(args.checkpoint_interval))
            || completed_step == total_steps
            || cancel_flag.load(Ordering::SeqCst);
        if ckpt_due {
            static VLM_TEMP_SNAP_SEQ: AtomicU64 = AtomicU64::new(0);
            struct VlmTempFileGuard(PathBuf);
            impl Drop for VlmTempFileGuard {
                fn drop(&mut self) {
                    let _ = std::fs::remove_file(&self.0);
                }
            }
            let seq = VLM_TEMP_SNAP_SEQ.fetch_add(1, Ordering::Relaxed);
            let temp_snap_path = trainer.checkpoint_base_dir().join(format!(
                ".worker-vlm-snap-{}-{}-{}.tmp",
                completed_step,
                std::process::id(),
                seq
            ));
            let temp_guard = VlmTempFileGuard(temp_snap_path);
            let (_snap_bytes, snap_hash) = client
                .stream_checkpoint_snapshot_to_file(
                    session_id,
                    completed_step as u64,
                    &temp_guard.0,
                )
                .await?;
            let (header, worker_weights) = tokio::task::block_in_place(|| {
                read_snapshot_header_and_weights_from_file(&temp_guard.0)
            })
            .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                header.version == 2 && header.step == completed_step,
                "Worker checkpoint step/version mismatch"
            );
            let stage1_weights = llm_stage1.export_weights().map_err(anyhow::Error::msg)?;
            let (stage1_m, stage1_v) = llm_stage1
                .export_optimizer_state()
                .map_err(anyhow::Error::msg)?;
            trainer.model.load_weights(&stage1_weights);
            drop(stage1_weights);
            trainer.model.load_weights(&worker_weights);
            drop(worker_weights);
            trainer.worker_snapshot = None;
            trainer.worker_snapshot_hash = Some(snap_hash);
            for (k, v) in stage1_m {
                trainer.optimizer_m.insert(k, v);
            }
            for (k, v) in stage1_v {
                trainer.optimizer_v.insert(k, v);
            }
            trainer.step = completed_step;
            trainer.last_loss = final_loss;
            trainer.validation_loss = latest_val_loss;
            tokio::task::block_in_place(|| {
                trainer.save_state_with_worker_file(
                    last_dataset_cursor as u64,
                    final_loss,
                    args.keep_checkpoints,
                    &temp_guard.0,
                )
            })?;
            drop(temp_guard);
            let v_weights_now = vision_stage.export_weights().map_err(anyhow::Error::msg)?;
            let (vm_now, vv_now) = vision_stage
                .export_optimizer_state()
                .map_err(anyhow::Error::msg)?;
            save_vision_checkpoint_state(
                &vision_output_dir,
                &VisionCheckpointState {
                    config: v_cfg.clone(),
                    weights: v_weights_now,
                    optimizer_m: vm_now,
                    optimizer_v: vv_now,
                    step: completed_step,
                    dataset_cursor: last_dataset_cursor,
                    dataset_identity: Some(dataset_identity.clone()),
                    loss: final_loss,
                },
            )
            .map_err(anyhow::Error::msg)?;
        }
    }

    let _ = client.terminate_session(session_id).await;
    if paused {
        telemetry_sink.finish("Paused", "paused", completed_step);
    } else {
        telemetry_sink.finish("Completed", "completed", completed_step);
    }

    Ok(VlmRunReport {
        final_step: completed_step,
        final_loss,
        val_loss: latest_val_loss,
        vision_checkpoint_dir: vision_output_dir,
        telemetry_path,
        manifest_path,
    })
}

pub(crate) async fn run(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if !args.train_vision {
        return Ok(false);
    }

    println!("================================================================================");
    println!("                   ZIGMA VISION-LANGUAGE (VLM) TRAINING ENGINE                  ");
    println!("================================================================================");

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let ctrl_c_flag = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[ZIGMA] Caught SIGINT (Ctrl+C). Saving VLM checkpoint and pausing...");
            ctrl_c_flag.store(true, Ordering::SeqCst);
        }
    });

    let paused_flag = Arc::clone(&cancel_flag);
    let report = if let Some(ref worker_addr) = args.arch_worker {
        execute_vlm_training_distributed(args, matches, worker_addr, cancel_flag).await?
    } else {
        execute_vlm_training(args, matches, cancel_flag)?
    };
    println!(
        "[ZIGMA VLM] {} at step {} (loss: {:.4}) | vision ckpt: {}",
        if paused_flag.load(Ordering::SeqCst) {
            "Paused"
        } else {
            "Completed"
        },
        report.final_step,
        report.final_loss,
        report.vision_checkpoint_dir.display()
    );
    if let Some(val_loss) = report.val_loss {
        println!("[ZIGMA VLM] Latest validation loss: {val_loss:.4}");
    }
    if let (Some(manifest), Some(stream)) = (&report.manifest_path, &report.telemetry_path) {
        println!(
            "[ZIGMA VLM] Telemetry manifest: {} | stream: {}",
            manifest.display(),
            stream.display()
        );
    }
    Ok(true)
}

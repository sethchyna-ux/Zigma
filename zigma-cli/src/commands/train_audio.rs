use crate::args::Args;
use crate::commands::cli_provided;
use crate::telemetry::{CliTelemetrySink, StepTelemetryInput, TelemetryRunMeta};
use clap::ArgMatches;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;
use zigma_core::training::{
    audio_eval_loss, audio_train_step_accumulated, init_audio_weights, load_audio_checkpoint_state,
    resolve_training_tokenizer, save_audio_checkpoint_state, select_vision_device,
    AlmAccumulatedStepConfig, AlmMicroBatch, AlmTrainState, AudioCaptionDataset,
    AudioCheckpointState, AudioConfig, AudioEncoderModel, CheckpointManager, DifferentiableModel,
    PretrainedWhisperAudioTower, Tokenizer, Trainer, TrainerConfig,
    TransformerConfig, TransformerLm, Weights,
};

fn default_whisper_model_path() -> PathBuf {
    PathBuf::from("models/whisper/whisper-base.en/model.safetensors")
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

fn resolve_existing_audio_dir(
    args: &Args,
    ckpt_dir: &Path,
    llm_ckpt_path: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(ref explicit) = args.audio_checkpoint {
        return Some(explicit.clone());
    }
    let mut candidates = Vec::new();
    if let Some(llm_path) = llm_ckpt_path {
        candidates.push(llm_path.join("audio"));
        if let Some(parent) = llm_path.parent() {
            candidates.push(parent.join("audio"));
        }
    }
    candidates.push(ckpt_dir.join("audio"));
    candidates
        .into_iter()
        .find(|dir| dir.join("audio_meta.json").is_file())
}

fn evaluate_alm_validation(
    val_ds: &AudioCaptionDataset,
    audio_model: &AudioEncoderModel,
    whisper_tower: &PretrainedWhisperAudioTower,
    llm_graph: &DifferentiableModel,
    tokenizer: &dyn Tokenizer,
    eval_steps: usize,
) -> anyhow::Result<f32> {
    let count = eval_steps.max(1).min(val_ds.len());
    let mut sum = 0.0f64;
    for idx in 0..count {
        let sample = val_ds
            .sample_at(idx)
            .ok_or_else(|| anyhow::anyhow!("Missing audio validation sample at index {idx}"))?;
        let (feats, n_tok) = whisper_tower
            .encode_audio_path(
                &sample.audio_path,
                audio_model.config.downsample_stride,
                audio_model.config.max_audio_tokens,
            )
            .map_err(anyhow::Error::msg)?;
        let tokens = tokenizer
            .encode_checked(&sample.text)
            .map_err(anyhow::Error::msg)?;
        let loss = audio_eval_loss(audio_model, llm_graph, &feats, n_tok, &tokens)
            .map_err(anyhow::Error::msg)?;
        sum += f64::from(loss);
    }
    Ok((sum / count as f64) as f32)
}

pub(crate) async fn run(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if !args.train_audio {
        return Ok(false);
    }
    println!("================================================================================");
    println!("                   ZIGMA AUDIO-LANGUAGE (ALM) TRAINING ENGINE                   ");
    println!("================================================================================");

    let audio_data_path = args
        .audio_data
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--train-audio requires --audio-data PATH"))?;
    let mut dataset =
        AudioCaptionDataset::from_path(audio_data_path).map_err(anyhow::Error::msg)?;
    let val_dataset = args
        .val_audio_data
        .as_deref()
        .map(AudioCaptionDataset::from_path)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    if let Some(ref val_ds) = val_dataset {
        let train_fps = dataset.audio_fingerprints().map_err(anyhow::Error::msg)?;
        let overlap = val_ds
            .audio_fingerprints()
            .map_err(anyhow::Error::msg)?
            .intersection(&train_fps)
            .count();
        anyhow::ensure!(
            overlap == 0,
            "Audio train/validation split contains {overlap} overlapping clip(s)"
        );
    }

    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("./checkpoints"));
    let audio_output_dir = args
        .audio_checkpoint
        .clone()
        .unwrap_or_else(|| ckpt_dir.join("audio"));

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
                .map_err(|e| anyhow::anyhow!("Failed reading tokenizer {}: {e}", path.display()))
        })
        .transpose()?;

    let is_resume = loaded_resume.is_some();
    let mut trainer = if let Some(snapshot) = loaded_resume {
        let resume_cfg = TrainerConfig {
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            batch_size: 1,
            seq_len: args.seq_len,
            grad_clip_norm: args.grad_clip,
            loss_spike_multiplier: args.loss_spike_multiplier,
            backend: args.training_backend.clone(),
            tokenizer_id: Some(tokenizer.identity().to_string()),
            tokenizer_sha256: tokenizer_sha256.clone(),
            ..Default::default()
        };
        let mut t = Trainer::resume_from_loaded(snapshot, resume_cfg, &ckpt_dir)?;
        if cli_provided(matches, "seq_len") {
            t.model.config.max_seq_len = args.seq_len.max(t.model.config.max_seq_len);
        }
        if cli_provided(matches, "grad_clip") {
            t.config.grad_clip_norm = args.grad_clip;
        }
        t
    } else if let Some(snapshot) = loaded_warm_start {
        let mut llm_cfg = snapshot.config.clone();
        llm_cfg.max_seq_len = args.seq_len.max(llm_cfg.max_seq_len);
        let mut model = TransformerLm::new(llm_cfg);
        model.load_weights(&snapshot.weights);
        let train_cfg = TrainerConfig {
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            batch_size: 1,
            seq_len: args.seq_len,
            grad_clip_norm: args.grad_clip,
            loss_spike_multiplier: args.loss_spike_multiplier,
            backend: args.training_backend.clone(),
            tokenizer_id: Some(tokenizer.identity().to_string()),
            tokenizer_sha256: tokenizer_sha256.clone(),
            ..Default::default()
        };
        Trainer::new(model, train_cfg, &ckpt_dir)?
    } else {
        let llm_cfg = build_llm_config(args, tokenizer.vocab_size());
        let model = TransformerLm::new_seeded(llm_cfg, args.seed);
        let train_cfg = TrainerConfig {
            learning_rate: args.llm_lr.unwrap_or(args.learning_rate),
            batch_size: 1,
            seq_len: args.seq_len,
            grad_clip_norm: args.grad_clip,
            loss_spike_multiplier: args.loss_spike_multiplier,
            backend: args.training_backend.clone(),
            tokenizer_id: Some(tokenizer.identity().to_string()),
            tokenizer_sha256: tokenizer_sha256.clone(),
            ..Default::default()
        };
        Trainer::new(model, train_cfg, &ckpt_dir)?
    };

    trainer.dataset_identity = Some(dataset.identity().to_string());
    trainer.dataset_path = Some(audio_data_path.display().to_string());

    let existing_audio_dir = resolve_existing_audio_dir(
        args,
        &ckpt_dir,
        args.resume.as_deref().or(args.warm_start.as_deref()),
    );
    let (a_cfg, mut a_weights, mut am, mut av, preloaded_tower) = match existing_audio_dir {
        Some(ref dir) if dir.join("audio_meta.json").is_file() => {
            let loaded_a = load_audio_checkpoint_state(dir).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                loaded_a.config.llm_d_model == trainer.model.config.d_model,
                "Audio checkpoint llm_d_model ({}) does not match LLM d_model ({})",
                loaded_a.config.llm_d_model,
                trainer.model.config.d_model
            );
            if is_resume {
                dataset.set_cursor(loaded_a.dataset_cursor);
                println!(
                    "Resumed audio checkpoint: {} (step {}, cursor {}, loss {:.4})",
                    dir.display(),
                    loaded_a.step,
                    loaded_a.dataset_cursor,
                    loaded_a.loss
                );
                (
                    loaded_a.config,
                    loaded_a.weights,
                    loaded_a.optimizer_m,
                    loaded_a.optimizer_v,
                    None,
                )
            } else {
                println!(
                    "Warm-started audio checkpoint: {} (step {}, loss {:.4})",
                    dir.display(),
                    loaded_a.step,
                    loaded_a.loss
                );
                (
                    loaded_a.config,
                    loaded_a.weights,
                    Weights::new(),
                    Weights::new(),
                    None,
                )
            }
        }
        _ => {
            let whisper_path = args
                .whisper_audio_model
                .clone()
                .unwrap_or_else(default_whisper_model_path);
            let tower = Arc::new(
                PretrainedWhisperAudioTower::load(&whisper_path).map_err(anyhow::Error::msg)?,
            );
            let stride = args.audio_stride.max(1);
            let max_audio_tokens = 1500usize.div_ceil(stride).min(args.seq_len / 2).max(16);
            let cfg = AudioConfig {
                sample_rate: 16000,
                n_mels: tower.n_mels(),
                audio_dim: tower.audio_dim(),
                downsample_stride: stride,
                max_audio_tokens,
                llm_d_model: trainer.model.config.d_model,
                rms_norm_eps: trainer.model.config.rms_norm_eps,
                pretrained_whisper_path: Some(whisper_path.display().to_string()),
            };
            let weights = init_audio_weights(&cfg, args.seed).map_err(anyhow::Error::msg)?;
            (cfg, weights, Weights::new(), Weights::new(), Some(tower))
        }
    };
    a_cfg.validate().map_err(anyhow::Error::msg)?;

    let whisper_tower = match preloaded_tower {
        Some(t) => t,
        None => {
            let p = a_cfg
                .pretrained_whisper_path
                .as_deref()
                .map(PathBuf::from)
                .or_else(|| args.whisper_audio_model.clone())
                .unwrap_or_else(default_whisper_model_path);
            Arc::new(PretrainedWhisperAudioTower::load(&p).map_err(anyhow::Error::msg)?)
        }
    };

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
    let mut audio_model = AudioEncoderModel::new_with_checkpointing(
        &a_cfg,
        &a_weights,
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

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_for_signal = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\n[ZIGMA ALM] Ctrl+C received; saving checkpoint after current step...");
            cancel_for_signal.store(true, Ordering::SeqCst);
        }
    });

    let start_step = trainer.step;
    let total_steps = args.steps;
    anyhow::ensure!(
        total_steps > start_step,
        "Checkpoint is already at step {start_step} >= --steps ({total_steps})"
    );

    let data_label = audio_data_path.display().to_string();
    let val_label = args
        .val_audio_data
        .as_ref()
        .map(|p| p.display().to_string());
    let mut telemetry_sink = CliTelemetrySink::start_with_meta(
        args,
        &TelemetryRunMeta {
            preset: "alm",
            backend: &args.training_backend,
            split_mode: "single",
            data_path: &data_label,
            val_data_path: val_label.as_deref(),
        },
        &ckpt_dir,
        total_steps,
        args.seq_len as u64,
    );

    println!(
        "ALM Dataset:            {} ({} train clip(s))",
        audio_data_path.display(),
        dataset.len()
    );
    println!(
        "Audio Projector:        whisper_dim={} -> llm_d_model={}, stride={}, max_tokens={}",
        a_cfg.audio_dim, a_cfg.llm_d_model, a_cfg.downsample_stride, a_cfg.max_audio_tokens
    );
    println!(
        "LLM Backbone:           d_model={}, layers={}, seq_len={}, freeze_llm={}",
        trainer.model.config.d_model,
        trainer.model.config.num_layers,
        trainer.model.config.max_seq_len,
        args.freeze_llm
    );

    let micro_batches = args.micro_batches.max(1);
    let dataset_identity = dataset.identity().to_string();
    let mut final_loss = trainer.last_loss;
    let mut latest_val_loss = trainer.validation_loss;
    let mut completed_step = start_step;
    let mut paused = false;

    for step in start_step..total_steps {
        if cancel_flag.load(Ordering::SeqCst) {
            paused = true;
            break;
        }
        let t0 = Instant::now();
        let mut owned_samples = Vec::with_capacity(micro_batches);
        let mut total_tokens = 0usize;
        for _ in 0..micro_batches {
            let sample = dataset.next_sample().clone();
            let (feats, n_tok) = whisper_tower
                .encode_audio_path(
                    &sample.audio_path,
                    a_cfg.downsample_stride,
                    a_cfg.max_audio_tokens,
                )
                .map_err(anyhow::Error::msg)?;
            let tokens = tokenizer
                .encode_checked(&sample.text)
                .map_err(anyhow::Error::msg)?;
            total_tokens += n_tok + tokens.len();
            owned_samples.push((feats, n_tok, tokens));
        }
        let cursor = dataset.cursor();

        let batch_views: Vec<AlmMicroBatch<'_>> = owned_samples
            .iter()
            .map(|(feats, n_tok, tokens)| AlmMicroBatch {
                audio_features: feats,
                num_audio_tokens: *n_tok,
                text_tokens: tokens,
                prompt_mask_len: 0,
            })
            .collect();

        let mut state = AlmTrainState {
            audio_model: &mut audio_model,
            llm_graph: &mut llm_graph,
            audio_weights: &mut a_weights,
            audio_m: &mut am,
            audio_v: &mut av,
            llm_weights: &mut l_weights,
            llm_m: &mut lm,
            llm_v: &mut lv,
        };
        let (loss, grad_norm) = audio_train_step_accumulated(
            &mut state,
            &batch_views,
            &AlmAccumulatedStepConfig {
                trainer_cfg: &trainer.config,
                audio_lr: args.audio_lr,
                llm_lr: args.llm_lr,
                step,
                freeze_llm: args.freeze_llm,
            },
        )
        .map_err(anyhow::Error::msg)?;

        completed_step = step + 1;
        final_loss = loss;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if step_ms > 0.0 {
            (total_tokens as f64) * 1000.0 / step_ms
        } else {
            0.0
        };

        let eval_due = args.eval_interval > 0 && completed_step.is_multiple_of(args.eval_interval);
        let val_loss = if eval_due {
            if let Some(ref val_ds) = val_dataset {
                let eval = evaluate_alm_validation(
                    val_ds,
                    &audio_model,
                    &whisper_tower,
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

        let reported_lr = args.audio_lr.unwrap_or(trainer.config.learning_rate);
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
            println!("[ALM EVAL step {completed_step:05}] val_loss: {eval:.4}");
        }
        if completed_step == 1 || completed_step.is_multiple_of(10) || completed_step == total_steps
        {
            println!(
                "[ALM STEP {completed_step:05}/{total_steps}] loss: {loss:.4} | {tok_per_sec:.1} tok/s | {step_ms:.1} ms | lr {reported_lr:.3e} | grad {grad_norm:.4}"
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
                cursor as u64,
                final_loss,
                args.keep_checkpoints,
            )?;
            save_audio_checkpoint_state(
                &audio_output_dir,
                &AudioCheckpointState {
                    config: a_cfg.clone(),
                    weights: a_weights.clone(),
                    optimizer_m: am.clone(),
                    optimizer_v: av.clone(),
                    step: completed_step,
                    dataset_cursor: cursor,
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
        "[ZIGMA ALM] {} at step {} (loss: {:.4}) | audio ckpt: {}",
        if paused { "Paused" } else { "Completed" },
        completed_step,
        final_loss,
        audio_output_dir.display()
    );
    Ok(true)
}

//! `--grow-model`: offline function-preserving checkpoint growth.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use clap::ArgMatches;

use crate::args::Args;
use crate::commands::open_token_stream;
use zigma_core::training::{
    grow_checkpoint, merged_checkpoint_weights, resolve_target_config, DepthMode, GrowOptions,
    TokenStream, TransformerConfig, TransformerLm,
};
use zigma_core::training::{CheckpointManager, TrainingCheckpoint};

/// Result of comparing source and grown logits/losses on real batches.
#[derive(Debug, Clone)]
pub(crate) struct VerifyReport {
    pub batches: usize,
    pub max_logit_diff: f32,
    pub source_loss: f32,
    pub grown_loss: f32,
}

pub(crate) fn run(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if !args.grow_model {
        return Ok(false);
    }

    let from = args
        .grow_from
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--grow-model requires --from <checkpoint dir|file>"))?;
    let out = args
        .grow_out
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--grow-model requires --out <dir>"))?;

    let checkpoint = CheckpointManager::load(from)?;
    let source_config = checkpoint.config.clone();
    let options = GrowOptions {
        target_layers: args.target_layers,
        target_d_model: args.target_d_model,
        target_d_ff: args.target_d_ff,
        target_heads: args.target_heads,
        depth_mode: DepthMode::parse(&args.grow_depth_mode).map_err(anyhow::Error::msg)?,
        noise_std: args.noise_std,
        seed: args.seed,
    };
    let target_config =
        resolve_target_config(&source_config, &options).map_err(anyhow::Error::msg)?;

    println!("================================================================================");
    println!("            ZIGMA FUNCTION-PRESERVING MODEL GROWTH (WIDER + DEEPER)             ");
    println!("================================================================================");
    println!("Source checkpoint:      {}", from.display());
    println!(
        "Source architecture:    d_model {} | {} layers | {} heads | d_ff {} | vocab {}",
        source_config.d_model,
        source_config.num_layers,
        source_config.num_heads,
        source_config.d_ff,
        source_config.vocab_size
    );
    println!(
        "Target architecture:    d_model {} | {} layers | {} heads | d_ff {} | vocab {}",
        target_config.d_model,
        target_config.num_layers,
        target_config.num_heads,
        target_config.d_ff,
        target_config.vocab_size
    );
    println!(
        "Parameters:             {:.2}M -> {:.2}M",
        source_config.parameter_count() as f64 / 1e6,
        target_config.parameter_count() as f64 / 1e6
    );
    println!(
        "Depth mode:             {:?} (new blocks are identity: attn.w_out / mlp.w_down = 0)",
        options.depth_mode
    );

    let source_weights = merged_checkpoint_weights(&checkpoint).map_err(anyhow::Error::msg)?;
    let grown = grow_checkpoint(&checkpoint, &options).map_err(anyhow::Error::msg)?;

    let manager = CheckpointManager::new(out)?;
    let saved = manager.save_with_retention(&grown, 0)?;
    println!("\nGrown checkpoint written to {}", saved.display());
    println!(
        "  step 0, fresh optimizer, resume.version 0 (load with --warm-start {}).",
        out.display()
    );

    if args.verify {
        let data_path = args
            .data
            .clone()
            .or_else(|| checkpoint.resume.dataset_path.clone().map(PathBuf::from))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--verify requires --data <file> (or a checkpoint with a saved dataset_path)"
                )
            })?;
        let batches = load_verify_batches(args, matches, &checkpoint, &data_path)?;
        let report = verify_logit_parity(
            &source_config,
            &source_weights,
            &grown.config,
            &grown.weights,
            &batches,
            args.seed,
        )?;
        println!(
            "\nVerification ({} real batches from {}):",
            report.batches,
            data_path.display()
        );
        println!("  source loss:     {:.6}", report.source_loss);
        println!("  grown loss:      {:.6}", report.grown_loss);
        println!("  max |logit diff| {:.3e}", report.max_logit_diff);
        anyhow::ensure!(
            report.max_logit_diff <= args.verify_tolerance,
            "grown model is not function-preserving: max |logit diff| {:.3e} exceeds tolerance {:.3e}",
            report.max_logit_diff,
            args.verify_tolerance
        );
        println!("  PASS (tolerance {:.1e})", args.verify_tolerance);
    }

    Ok(true)
}

fn load_verify_batches(
    args: &Args,
    matches: &ArgMatches,
    checkpoint: &TrainingCheckpoint,
    data_path: &Path,
) -> anyhow::Result<Vec<(Vec<u32>, Vec<u32>)>> {
    let seq_len = args.seq_len.clamp(2, checkpoint.config.max_seq_len);
    let is_binary = data_path.extension().and_then(|ext| ext.to_str()) == Some("bin");
    let tokenizer = if is_binary {
        None
    } else {
        let saved_id = checkpoint
            .resume
            .trainer
            .as_ref()
            .and_then(|trainer| trainer.tokenizer_id.as_deref());
        let strategy = match saved_id {
            Some(id) if id.starts_with("byte:") => "byte",
            Some(id) if id.starts_with("char:") => "char",
            Some(id) if id.starts_with("gpt2-bpe:") => "bpe",
            Some(id) if id.starts_with("hf:") => "hf",
            _ => args.tokenizer.as_str(),
        };
        let explicit = crate::commands::cli_provided(matches, "tokenizer")
            || args.effective_tokenizer_path().is_some();
        Some(
            zigma_core::training::resolve_training_tokenizer(
                strategy,
                args.effective_tokenizer_path(),
                explicit,
            )
            .map_err(anyhow::Error::msg)?,
        )
    };

    let (_, _, mut stream) =
        open_token_stream(data_path, tokenizer.as_ref(), checkpoint.config.vocab_size)?;
    let mut batches = Vec::with_capacity(args.verify_batches);
    for _ in 0..args.verify_batches {
        let batch = stream.next_batch(seq_len).map_err(anyhow::Error::msg)?;
        batches.push(batch);
    }
    Ok(batches)
}

/// Runs the source and grown models on the same batches and reports logit/loss parity.
pub(crate) fn verify_logit_parity(
    source_config: &TransformerConfig,
    source_weights: &HashMap<String, Vec<f32>>,
    grown_config: &TransformerConfig,
    grown_weights: &HashMap<String, Vec<f32>>,
    batches: &[(Vec<u32>, Vec<u32>)],
    seed: u64,
) -> anyhow::Result<VerifyReport> {
    anyhow::ensure!(
        !batches.is_empty(),
        "verification requires at least one batch"
    );
    let mut source = TransformerLm::new_seeded(source_config.clone(), seed);
    source.load_weights(source_weights);
    let mut grown = TransformerLm::new_seeded(grown_config.clone(), seed);
    grown.load_weights(grown_weights);

    let mut max_logit_diff = 0.0f32;
    let mut source_total = 0.0f32;
    let mut grown_total = 0.0f32;
    for (inputs, targets) in batches {
        anyhow::ensure!(
            inputs.len() == targets.len() && !inputs.is_empty(),
            "malformed verification batch"
        );
        anyhow::ensure!(
            inputs.len() <= source_config.max_seq_len && inputs.len() <= grown_config.max_seq_len,
            "verification batch length {} exceeds max_seq_len",
            inputs.len()
        );
        let source_logits = source.forward(inputs);
        let grown_logits = grown.forward(inputs);
        anyhow::ensure!(
            source_logits.len() == grown_logits.len(),
            "logit shape mismatch between source and grown model"
        );
        for (left, right) in source_logits.iter().zip(&grown_logits) {
            max_logit_diff = max_logit_diff.max((left - right).abs());
        }
        // `compute_loss_and_grad` returns (mean cross-entropy, d_logits).
        let (source_loss, _) = source.compute_loss_and_grad(&source_logits, targets);
        let (grown_loss, _) = grown.compute_loss_and_grad(&grown_logits, targets);
        source_total += source_loss;
        grown_total += grown_loss;
    }
    let count = batches.len() as f32;
    Ok(VerifyReport {
        batches: batches.len(),
        max_logit_diff,
        source_loss: source_total / count,
        grown_loss: grown_total / count,
    })
}

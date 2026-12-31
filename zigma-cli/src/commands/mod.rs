use clap::{parser::ValueSource, ArgMatches};
use std::path::PathBuf;
use std::sync::Arc;
use zigma_core::{
    compute::{LoraPatch, MultiGpuExecutionPlan},
    training::{
        BinaryTokenStream, CheckpointManager, FileTokenStream, TokenStream, TokenizedTextStream,
        Tokenizer,
    },
};

pub(crate) mod agent;
pub(crate) mod dataset;
pub(crate) mod generate;
pub(crate) mod growth;
pub(crate) mod plan;
pub(crate) mod probe;
pub(crate) mod schedule;
pub(crate) mod train;
pub(crate) mod train_audio;
pub(crate) mod train_distributed;
pub(crate) mod train_image;
pub(crate) mod train_image_scratch;
pub(crate) mod train_video;
pub(crate) mod train_vision;

pub(crate) fn cli_provided(matches: &ArgMatches, id: &str) -> bool {
    matches.value_source(id) == Some(ValueSource::CommandLine)
}

/// Discovers the RPC bearer token using the same fallback order as
/// `zigma_core::training::distributed::DistributedCoordinatorClient::connect`:
/// 1. Explicit CLI `--rpc-token` (when non-empty)
/// 2. `ZIGMA_RPC_TOKEN` environment variable
/// 3. `$HOME/.zigma/rpc_token`
/// 4. `$HOME/.config/zigma/rpc_token`
/// 5. `.zigma/rpc_token` (current working directory)
pub(crate) fn discover_rpc_token(explicit: Option<&str>) -> Option<String> {
    let env_token = std::env::var("ZIGMA_RPC_TOKEN").ok();
    let home_dir = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    discover_rpc_token_from(
        explicit,
        env_token.as_deref(),
        home_dir.as_deref(),
        std::path::Path::new("."),
    )
}

pub(crate) fn discover_rpc_token_from(
    explicit: Option<&str>,
    env_token: Option<&str>,
    home_dir: Option<&std::path::Path>,
    cwd: &std::path::Path,
) -> Option<String> {
    let clean = |s: &str| {
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    };

    if let Some(token) = explicit.and_then(clean) {
        return Some(token);
    }
    if let Some(token) = env_token.and_then(clean) {
        return Some(token);
    }

    let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
    if let Some(home) = home_dir.filter(|h| !h.as_os_str().is_empty()) {
        candidates.push(home.join(".zigma/rpc_token"));
        candidates.push(home.join(".config/zigma/rpc_token"));
    }
    candidates.push(cwd.join(".zigma/rpc_token"));

    candidates.into_iter().find_map(|path| {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|contents| clean(&contents))
    })
}

pub(crate) fn open_token_stream(
    path: &std::path::Path,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
    vocab_size: usize,
) -> anyhow::Result<(&'static str, String, Box<dyn TokenStream>)> {
    let is_binary = path.extension().and_then(|e| e.to_str()) == Some("bin");
    if is_binary {
        let scheme = match tokenizer {
            Some(tok) => format!("Pre-tokenized binary [{}]", tok.identity()),
            None => "Pre-tokenized binary".to_string(),
        };
        Ok((
            "BinaryTokenStream",
            scheme,
            Box::new(BinaryTokenStream::open(path, vocab_size)?),
        ))
    } else {
        let tok = tokenizer.ok_or_else(|| {
            anyhow::anyhow!(
                "Raw text dataset {} requires an active tokenizer",
                path.display()
            )
        })?;
        if tok.kind() == "byte" || tok.kind() == "byte-patch" {
            // `byte` and the tokenizer-free `byte-patch` codec both stream raw
            // bytes; the byte-patch vocabulary is 0..=255 + specials (261).
            Ok((
                "FileTokenStream",
                format!("Byte-level streaming [{}]", tok.identity()),
                Box::new(FileTokenStream::open(path, vocab_size)?),
            ))
        } else {
            Ok((
                "TokenizedTextStream",
                format!("Streaming {} tokenizer [{}]", tok.kind(), tok.identity()),
                Box::new(TokenizedTextStream::open(
                    path,
                    Arc::clone(tok),
                    vocab_size,
                )?),
            ))
        }
    }
}

pub(crate) fn reshard_distributed_to_local(
    input: &std::path::Path,
    output_dir: &std::path::Path,
) -> anyhow::Result<PathBuf> {
    let mut checkpoint = CheckpointManager::load(input)?;
    let worker = checkpoint.resume.worker.take().ok_or_else(|| {
        anyhow::anyhow!(
            "Checkpoint {} has no worker shard; it is already local",
            input.display()
        )
    })?;
    anyhow::ensure!(
        worker.version == 2 && worker.step == checkpoint.step,
        "Worker shard is incompatible with coordinator checkpoint"
    );
    anyhow::ensure!(
        worker.config == checkpoint.config,
        "Worker model config differs from checkpoint"
    );
    for (name, values) in worker.weights {
        checkpoint.weights.insert(name, values);
    }
    for (name, values) in worker.optimizer_m {
        checkpoint.optimizer_m.insert(name, values);
    }
    for (name, values) in worker.optimizer_v {
        checkpoint.optimizer_v.insert(name, values);
    }
    checkpoint.resume.worker_snapshot_hash = None;
    if checkpoint.step > 0 {
        anyhow::ensure!(
            checkpoint.weights.len() == checkpoint.optimizer_m.len()
                && checkpoint.weights.len() == checkpoint.optimizer_v.len(),
            "Resharded checkpoint has incomplete optimizer state"
        );
    }
    let manager = CheckpointManager::new(output_dir)?;
    Ok(manager.save_with_retention(&checkpoint, 1)?)
}

pub(crate) fn load_lora_patches(path: &PathBuf) -> anyhow::Result<Vec<LoraPatch>> {
    let bytes = std::fs::read(path)
        .map_err(|error| anyhow::anyhow!("read LoRA patch file {}: {error}", path.display()))?;
    let patches = serde_json::from_slice::<Vec<LoraPatch>>(&bytes).map_err(|error| {
        anyhow::anyhow!(
            "decode LoRA patch JSON {} (expected an array of LoraPatch entries): {error}",
            path.display()
        )
    })?;
    anyhow::ensure!(
        !patches.is_empty(),
        "LoRA patch file is empty: {}",
        path.display()
    );
    Ok(patches)
}

pub(crate) fn validate_and_resolve_plan_lora(
    loaded_plan: Option<&MultiGpuExecutionPlan>,
    lora_patches_path: Option<&PathBuf>,
    is_training: bool,
) -> anyhow::Result<(Vec<LoraPatch>, Vec<LoraPatch>, Vec<String>)> {
    if let Some(lp) = loaded_plan.and_then(|plan| plan.lora_plan.as_ref()) {
        let Some(path) = lora_patches_path else {
            if is_training && lp.adapter_name == "zircon-planner-lora" {
                return Ok((
                    Vec::new(),
                    Vec::new(),
                    vec![format!(
                        "Execution plan budgeted synthetic UI planner LoRA '{}' (mode {}), but no --lora-patches FILE was supplied; continuing full-parameter training with the plan's device/layer partition.",
                        lp.adapter_name, lp.requested_mode
                    )],
                ));
            }
            anyhow::bail!(
                "Execution plan specifies LoRA adapter '{}' (--lora-apply-mode {}), but --lora-patches FILE was not provided",
                lp.adapter_name,
                lp.requested_mode
            );
        };
        let patches = load_lora_patches(path)?;
        let resolved = lp.resolve_patches(&patches).map_err(anyhow::Error::msg)?;
        if is_training && !resolved.runtime_patches.is_empty() {
            anyhow::bail!(
                "Execution plan specifies runtime LoRA evaluation ({} patches), which is supported for --generate; regenerate plan with --lora-apply-mode immediately for static --train patching",
                resolved.runtime_patches.len()
            );
        }
        return Ok((
            resolved.static_patches,
            resolved.runtime_patches,
            resolved.skipped_warnings,
        ));
    }

    if let Some(path) = lora_patches_path {
        return Ok((load_lora_patches(path)?, Vec::new(), Vec::new()));
    }

    Ok((Vec::new(), Vec::new(), Vec::new()))
}

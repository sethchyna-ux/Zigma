use clap::{parser::ValueSource, CommandFactory, FromArgMatches, Parser};

use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use zigma_core::{
    compute::{
        DiffusionPipelineSpec, DiskOffloadSpec, GpuDevice, HostRamSpec, InterconnectTopology,
        InterconnectType, LoraAdapter, LoraApplyMode, LoraPatch, ModelSpec, MultiGpuExecutionPlan,
        MultiGpuPlanner, PagedTensorStore, SplitMode,
    },
    db::{MetricPoint, RunRow, ZirconDb},
    training::{
        autodiff, resolve_converter_tokenizer, resolve_inference_tokenizer,
        resolve_training_tokenizer, BinaryDatasetMeta, BinaryTokenStream, CheckpointManager,
        CorpusBpeTokenizer, DistributedCoordinatorClient, DistributedError,
        DistributedTrainingSpec, FailureKind, FileTokenStream, GenerationConfig,
        InferenceTokenizerSpec, NodeHardwareProfile, ResumeOverridePolicy, RunRegistryWriter,
        SyntheticTokenDataset, TelemetryRecord, TextGenerator, TokenStream, TokenizedTextStream,
        Tokenizer, TrainExitStatus, Trainer, TrainerConfig, TransformerConfig, TransformerLm,
    },
};

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Zigma Native AI Execution Engine & Scheduler"
)]
struct Args {
    /// Inference execution backend: unified custom WGSL IR (default) or CPU fallback.
    #[arg(long, default_value="custom", value_parser=["custom","wgsl","cpu","existing"])]
    kernel_backend: String,
    /// Compare GPU inference outputs against the CPU reference.
    #[arg(long)]
    compare_kernels: bool,
    /// Workgroup tile edge for custom GEMM probes (16 or 32).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    kernel_tile: u32,
    /// Workgroup tile edge for --cubecl-probe FlashAttention score probes (16 or 32; unused by --generate).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    attention_tile: u32,
    /// Include the validated generated WGSL source in `--cubecl-probe` output.
    #[arg(long)]
    dump_wgsl: bool,
    /// Burn training backend (custom inference kernels do not enter autodiff).
    #[arg(long, default_value="cpu", value_parser=["cpu","wgpu"])]
    training_backend: String,
    /// Reproducible initialization seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Explicitly labeled two-GPU planning example.
    #[arg(long)]
    example_plan: bool,
    /// JSON model metadata, adapter memory budgets, and optional topology/offload assumptions.
    #[arg(long)]
    plan_input: Option<PathBuf>,

    /// Load a previously generated executable planner artifact before training.
    #[arg(long, value_name = "PLAN")]
    from_plan: Option<PathBuf>,

    /// Persist the computed planner artifact as JSON.
    #[arg(long, value_name = "PLAN")]
    plan_output: Option<PathBuf>,
    /// Start a new optimizer from checkpoint weights (including legacy checkpoints).
    #[arg(long)]
    warm_start: Option<PathBuf>,

    /// Optional path to a TOML config file
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,

    /// Multi-GPU execution partitioning mode: 'layer' (sequential blocks across VRAM)
    /// or 'row' (tensor-parallel matmul slices over high-speed interconnects).
    #[arg(long, value_enum, default_value_t = SplitMode::Layer)]
    split_mode: SplitMode,

    /// Explicit coordinator/worker boundary for distributed layer execution.
    /// For a 12-layer model, `--stage-split-layer 3` assigns layers 0..3 to
    /// the coordinator and layers 3..12 to the worker. Use with --warm-start
    /// when changing an existing checkpoint's topology.
    #[arg(long, value_name = "LAYER")]
    stage_split_layer: Option<usize>,

    /// LoRA weight application mode: 'immediately' (in-place static patching)
    /// or 'runtime' (dynamic activation addition). Under '--split-mode row',
    /// defaults to runtime evaluation; immediate mode emits a warning and skips split tensors.
    #[arg(long, value_enum)]
    lora_apply_mode: Option<LoraApplyMode>,

    /// Comma-separated proportional fractions for tensor-split sharding across GPUs (e.g. "1,1" or "3,1").
    #[arg(long, value_delimiter = ',')]
    tensor_split: Option<Vec<f64>>,

    /// Primary GPU device index for non-layer parameter storage (default: 0).
    #[arg(long, default_value_t = 0)]
    main_gpu: usize,

    /// Path to a LoRA adapter safetensors file to inspect or apply.
    #[arg(long, value_name = "LORA_FILE")]
    lora: Option<String>,

    /// JSON file containing materialized LoraPatch entries to apply to model weights.
    #[arg(long, value_name = "PATCHES_JSON")]
    lora_patches: Option<PathBuf>,

    /// Automatically determine parameter placement across GPU VRAM, Host RAM, and Disk Offload
    /// following strict allocation priority (diffusion -> te -> vae) and memory reserve buffers.
    #[arg(long)]
    auto_fit: bool,

    /// Directory for disk offload paging when parameters exceed VRAM and Host RAM capacity.
    #[arg(long, value_name = "DIR")]
    offload_dir: Option<PathBuf>,

    /// Use a verified page-backed tensor store for byte-token CPU generation.
    #[arg(long, value_name = "DIR")]
    paged_weights_dir: Option<PathBuf>,

    /// Dry-run multi-GPU memory buffer accounting and execution plan formulation, then exit.
    #[arg(long)]
    dry_run_plan: bool,

    /// Probe and verify the CubeCL polymorphic compute pipeline (PTX & SPIR-V), then exit.
    #[arg(long)]
    cubecl_probe: bool,

    /// Path to a text corpus or binary token file for training data (e.g. corpus.txt or train.bin)
    #[arg(long, value_name = "FILE")]
    data: Option<PathBuf>,

    /// Scan and display all discovered training datasets in the specified directory (defaults to ./data)
    #[arg(long, value_name = "DIR")]
    scan_datasets: Option<Option<PathBuf>>,

    /// Tokenize a text or JSONL dataset into a pre-tokenized u16 binary dataset (.bin)
    #[arg(long, value_name = "FILE")]
    tokenize_dataset: Option<PathBuf>,

    /// Destination binary output path for --tokenize-dataset (defaults to <input>_train.bin)
    #[arg(long, value_name = "FILE")]
    tokenize_output: Option<PathBuf>,

    /// Split a dataset into train and validation sets (e.g. --split-dataset data/corpus.txt --split-ratio 0.95)
    #[arg(long, value_name = "FILE")]
    split_dataset: Option<PathBuf>,

    /// Train split fraction between 0.0 and 1.0 (default: 0.95)
    #[arg(long, default_value_t = 0.95)]
    split_ratio: f64,

    /// Extract clean training text from a JSONL instruction/conversation dataset
    #[arg(long, value_name = "FILE")]
    extract_jsonl: Option<PathBuf>,

    /// Output path for --extract-jsonl
    #[arg(long, value_name = "FILE")]
    extract_output: Option<PathBuf>,

    /// Validate a pre-tokenized binary dataset (.bin)
    #[arg(long, value_name = "FILE")]
    validate_dataset: Option<PathBuf>,

    /// Held-out text corpus or binary token file for periodic validation.
    #[arg(long, value_name = "FILE")]
    val_data: Option<PathBuf>,

    /// Evaluate the held-out stream every N steps (0 disables periodic evaluation).
    #[arg(long, default_value_t = 0)]
    eval_interval: usize,

    /// Number of validation batches per evaluation.
    #[arg(long, default_value_t = 10)]
    eval_steps: usize,

    /// Vocabulary size (default: 256 for byte, 50257 for BPE, or detected from vocab.json)
    #[arg(long)]
    vocab_size: Option<usize>,

    /// Model architecture scale preset: '50m' (50.6M params / 6GB VRAM), '15m' (14.4M params), '15m-bpe' (14.0M params), 'micro' (127k params), 'default' (1M params)
    #[arg(long, default_value = "micro")]
    model_size: String,

    /// Tokenizer strategy: 'byte' (default 256), 'char' (character vocabulary from vocab.json), or 'bpe' (GPT-2 BPE)
    #[arg(long, default_value = "byte", value_parser = ["byte", "char", "bpe"])]
    tokenizer: String,

    /// Path to a vocab.json file (for character tokenizer or custom vocabulary)
    #[arg(long, value_name = "FILE")]
    vocab_file: Option<PathBuf>,

    /// Path to a trained tokenizer.json / vocab artifact (alias of --vocab-file for UI & BPE parity)
    #[arg(long, value_name = "FILE")]
    tokenizer_path: Option<PathBuf>,

    /// Train a corpus byte-level BPE tokenizer from --data and save it to --tokenizer-out
    #[arg(long)]
    train_tokenizer: bool,

    /// Maximum vocabulary size when training a corpus BPE tokenizer
    #[arg(long, default_value_t = 8192)]
    tokenizer_vocab: usize,

    /// Destination tokenizer.json path for --train-tokenizer
    #[arg(long, value_name = "FILE")]
    tokenizer_out: Option<PathBuf>,

    /// Pre-tokenize --data using the CorpusBpeTokenizer at --tokenizer-path into a u16 .bin file
    #[arg(long)]
    tokenize_data: bool,

    /// Global gradient L2 norm clipping threshold (0.0 disables clipping)
    #[arg(long, default_value_t = 0.0)]
    grad_clip: f64,

    /// Optimizer learning rate (default: 3e-4)
    #[arg(long, alias = "lr", default_value_t = 3e-4)]
    learning_rate: f64,

    /// Override model embedding dimension d_model
    #[arg(long)]
    d_model: Option<usize>,

    /// Override number of transformer layers
    #[arg(long)]
    num_layers: Option<usize>,

    /// Override number of attention heads
    #[arg(long)]
    num_heads: Option<usize>,

    /// Override feed-forward hidden dimension d_ff
    #[arg(long)]
    d_ff: Option<usize>,

    /// Training sequence length (context window, default: 64)
    #[arg(long, default_value_t = 64)]
    seq_len: usize,

    /// Training batch size (default: 4)
    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    /// Number of sequences accumulated per optimizer step (micro-batch accumulation).
    #[arg(long, default_value_t = 1)]
    micro_batches: usize,

    /// Initiate from-scratch model training
    #[arg(long)]
    train: bool,

    /// Number of training steps to execute (default: 100)
    #[arg(long, default_value_t = 100)]
    steps: usize,

    /// Checkpoint snapshot interval in steps (default: 500)
    #[arg(long, default_value_t = 500)]
    checkpoint_interval: usize,

    /// Number of latest checkpoints to retain on disk (default: 3, 0 = keep all)
    #[arg(long, default_value_t = 3)]
    keep_checkpoints: usize,

    /// Directory for storing pausable checkpoints (default: ./checkpoints)
    #[arg(long, value_name = "DIR")]
    checkpoint_dir: Option<PathBuf>,

    /// Path to a specific checkpoint to resume training from
    #[arg(long, value_name = "CKPT")]
    resume: Option<PathBuf>,

    /// Allow explicit CLI flags to override checkpointed batch/sequence/optimizer settings on --resume
    #[arg(long)]
    allow_resume_overrides: bool,

    /// Disable automatic last-good checkpoint snapshots when runtime numerical instability trips training
    #[arg(long)]
    no_auto_snapshot_on_failure: bool,

    /// Optional loss-spike circuit breaker multiplier over moving average (0.0 disables spike tripping)
    #[arg(long, default_value_t = 0.0)]
    loss_spike_multiplier: f64,

    /// Merge a distributed checkpoint into a standalone local checkpoint.
    #[arg(long, value_name = "CKPT")]
    reshard_checkpoint: Option<PathBuf>,

    /// Destination directory for --reshard-checkpoint (defaults beside the input).
    #[arg(long, value_name = "DIR")]
    reshard_output: Option<PathBuf>,

    /// Network address of the remote Arch Linux NVIDIA worker (e.g. http://127.0.0.1:50051)
    #[arg(long, value_name = "ADDR")]
    arch_worker: Option<String>,

    /// Data type used for distributed pipeline boundary activations/gradients: 'f32' or 'bf16'
    #[arg(long, default_value = "f32", value_parser = ["f32", "bf16"])]
    boundary_dtype: String,

    /// Maximum in-flight pipeline micro-batch depth for distributed training (1..=16)
    #[arg(long, default_value_t = 2)]
    pipeline_depth: usize,

    /// Sample text from a trained model checkpoint
    #[arg(long)]
    generate: bool,

    /// Path to a checkpoint directory, or latest file, for --generate or resumption.
    #[arg(long, value_name = "SHA256")]
    expected_data_sha256: Option<String>,

    /// Text prompt to condition generation upon (default: "In the beginning")
    #[arg(long, default_value = "In the beginning")]
    prompt: String,

    /// Path to a specific checkpoint to load for generation (default: latest in checkpoint-dir)
    #[arg(long, value_name = "CKPT")]
    checkpoint: Option<PathBuf>,

    /// Maximum number of new tokens to generate (default: 50)
    #[arg(long, default_value_t = 50)]
    max_new_tokens: usize,
    /// Stream CPU-generated token chunks to stdout as they are sampled.
    #[arg(long)]
    stream_generation: bool,

    /// Sampling temperature (default: 0.8, 0.0 = greedy argmax)
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,

    /// Top-K sampling cutoff (default: 40, 0 = disabled)
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Top-P (nucleus) cumulative probability threshold (default: 0.9, 1.0 = disabled)
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
}

impl Args {
    fn effective_tokenizer_path(&self) -> Option<&std::path::Path> {
        self.tokenizer_path
            .as_deref()
            .or(self.vocab_file.as_deref())
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches)?;
    let cli_provided = |id: &str| matches.value_source(id) == Some(ValueSource::CommandLine);
    anyhow::ensure!(args.micro_batches > 0, "--micro-batches must be positive");
    if args.kernel_backend == "existing" {
        eprintln!(
            "Note: --kernel-backend existing is deprecated; Zigma uses unified custom WGSL IR."
        );
        args.kernel_backend = "custom".into();
    }
    anyhow::ensure!(
        args.kernel_tile == 16 || args.kernel_tile == 32,
        "--kernel-tile must be 16 or 32"
    );
    anyhow::ensure!(
        args.attention_tile == 16 || args.attention_tile == 32,
        "--attention-tile must be 16 or 32"
    );
    anyhow::ensure!(
        !cli_provided("attention_tile") || args.cubecl_probe,
        "--attention-tile applies only to --cubecl-probe score probes"
    );
    if args.warm_start.is_some() && args.resume.is_some() {
        anyhow::bail!("Choose --warm-start or --resume");
    }
    if let Some(input) = args.reshard_checkpoint.as_ref() {
        anyhow::ensure!(
            !args.train && !args.generate && !args.cubecl_probe,
            "--reshard-checkpoint is an offline operation; do not combine it with execution flags"
        );
        let output = args.reshard_output.clone().unwrap_or_else(|| {
            input
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("resharded-local")
        });
        let path = reshard_distributed_to_local(input, &output)?;
        println!("Resharded local checkpoint written to {}", path.display());
        return Ok(());
    }

    if let Some(opt_dir) = args.scan_datasets {
        let dir = opt_dir.unwrap_or_else(|| PathBuf::from("./data"));
        println!("Scanning datasets in {}...", dir.display());
        let datasets = zigma_core::training::dataset::DatasetManager::scan_directory(&dir);
        if datasets.is_empty() {
            println!("No datasets found in {}.", dir.display());
        } else {
            println!(
                "{:<32} {:<20} {:>10} {:>14} {:<18}",
                "FILE NAME", "FORMAT", "SIZE", "EST. TOKENS", "SHA-256"
            );
            println!("{}", "-".repeat(98));
            for d in datasets {
                let size_str = format_cli_size(d.size_bytes);
                let hash_str = d
                    .sha256
                    .as_deref()
                    .map(|h| format!("{}...", h.chars().take(12).collect::<String>()))
                    .unwrap_or_else(|| "-".into());
                println!(
                    "{:<32} {:<20} {:>10} {:>14} {:<18}",
                    d.file_name,
                    d.format.badge_name(),
                    size_str,
                    d.token_count_estimate,
                    hash_str
                );
            }
        }
        return Ok(());
    }

    if args.train_tokenizer {
        let corpus = args
            .data
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--train-tokenizer requires --data FILE"))?;
        let out = args.tokenizer_out.clone().unwrap_or_else(|| {
            corpus
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("tokenizer.json")
        });
        println!(
            "Training byte-level BPE tokenizer (vocab <= {}) on {}...",
            args.tokenizer_vocab,
            corpus.display()
        );
        let tok =
            CorpusBpeTokenizer::train(corpus, args.tokenizer_vocab).map_err(anyhow::Error::msg)?;
        tok.save(&out).map_err(anyhow::Error::msg)?;
        println!(
            "Saved tokenizer: {} (vocab_size = {})",
            out.display(),
            tok.vocab_size()
        );
        return Ok(());
    }

    if args.tokenize_data {
        let corpus = args
            .data
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--tokenize-data requires --data FILE"))?;
        let tok_path = args
            .effective_tokenizer_path()
            .ok_or_else(|| anyhow::anyhow!("--tokenize-data requires --tokenizer-path FILE"))?;
        let tok = CorpusBpeTokenizer::from_file(tok_path).map_err(anyhow::Error::msg)?;
        let out = args
            .tokenize_output
            .clone()
            .unwrap_or_else(|| zigma_core::training::corpus_bpe::tokenized_path_for(corpus));
        println!("Tokenizing {} -> {}...", corpus.display(), out.display());
        let report = tok
            .tokenize_to_binary(corpus, &out)
            .map_err(anyhow::Error::msg)?;
        println!(
            "Saved {}: {} tokens ({:.2} bytes/token)",
            out.display(),
            report.tokens,
            report.bytes_per_token()
        );
        return Ok(());
    }

    if let Some(ref input) = args.tokenize_dataset {
        let output = args.tokenize_output.clone().unwrap_or_else(|| {
            let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset");
            parent.join(format!("{stem}_train.bin"))
        });
        let explicit_strategy = cli_provided("tokenizer").then_some(args.tokenizer.as_str());
        let tokenizer = resolve_converter_tokenizer(
            args.effective_tokenizer_path(),
            explicit_strategy,
            args.vocab_size,
        )
        .map_err(anyhow::Error::msg)?;
        if let Some(explicit_vocab) = args.vocab_size {
            anyhow::ensure!(
                explicit_vocab >= tokenizer.vocab_size(),
                "--vocab-size ({explicit_vocab}) is smaller than tokenizer '{}' vocabulary ({})",
                tokenizer.identity(),
                tokenizer.vocab_size()
            );
        }
        println!(
            "Pre-tokenizing {} -> {} using {} (vocab_size={})...",
            input.display(),
            output.display(),
            tokenizer.identity(),
            tokenizer.vocab_size()
        );
        use std::io::Write;
        let stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
            input,
            &output,
            tokenizer.as_ref(),
            |curr, tot| {
                if tot > 0 {
                    print!(
                        "\rProgress: {:.1}% ({} MB)",
                        (curr as f64 / tot as f64) * 100.0,
                        curr / (1024 * 1024)
                    );
                    let _ = std::io::stdout().flush();
                }
            },
        )?;
        let skipped_note = if stats.skipped_lines > 0 {
            format!(
                ", skipped {} empty/unextractable JSONL lines",
                stats.skipped_lines
            )
        } else {
            String::new()
        };
        println!(
            "\nDone! Wrote {} tokens ({} bytes) in {:.2}s ({:.0} tok/s{skipped_note}).",
            stats.total_tokens,
            stats.output_bytes,
            stats.duration_ms as f64 / 1000.0,
            stats.tok_per_sec
        );
        return Ok(());
    }

    if let Some(ref input) = args.split_dataset {
        let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("corpus");
        let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("txt");
        let train_out = parent.join(format!("{stem}_train.{ext}"));
        let val_out = parent.join(format!("{stem}_val.{ext}"));
        println!(
            "Splitting {} -> {} and {} (ratio {:.2})...",
            input.display(),
            train_out.display(),
            val_out.display(),
            args.split_ratio
        );
        let stats = zigma_core::training::dataset::DatasetManager::split_corpus(
            input,
            &train_out,
            &val_out,
            args.split_ratio,
        )?;
        println!(
            "Done! Train: {} records ({} bytes) | Val: {} records ({} bytes)",
            stats.train_records, stats.train_bytes, stats.val_records, stats.val_bytes
        );
        return Ok(());
    }

    if let Some(ref input) = args.extract_jsonl {
        let output = args.extract_output.clone().unwrap_or_else(|| {
            let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
            parent.join(format!("{stem}_clean.txt"))
        });
        println!(
            "Extracting text from JSONL {} -> {}...",
            input.display(),
            output.display()
        );
        let stats =
            zigma_core::training::dataset::DatasetManager::extract_jsonl_to_text(input, &output)?;
        println!(
            "Done! Extracted {} records ({} bytes clean text, {} skipped).",
            stats.records_extracted, stats.output_bytes, stats.lines_skipped
        );
        return Ok(());
    }

    if let Some(ref input) = args.validate_dataset {
        let meta = BinaryDatasetMeta::load_for(input).map_err(anyhow::Error::msg)?;
        let vocab_size = match (args.vocab_size, meta.as_ref()) {
            (Some(explicit), Some(sidecar)) => {
                anyhow::ensure!(
                    explicit >= sidecar.vocab_size,
                    "--vocab-size ({explicit}) is smaller than {} metadata vocab_size ({})",
                    BinaryDatasetMeta::meta_path_for(input).display(),
                    sidecar.vocab_size
                );
                if explicit > sidecar.vocab_size {
                    eprintln!(
                        "Note: validating {} against --vocab-size {explicit} (sidecar {} records vocab_size={}, tokenizer='{}').",
                        input.display(),
                        BinaryDatasetMeta::meta_path_for(input).display(),
                        sidecar.vocab_size,
                        sidecar.tokenizer_id
                    );
                }
                explicit
            }
            (Some(explicit), None) => explicit,
            (None, Some(sidecar)) => {
                println!(
                    "Detected dataset metadata sidecar ({}): tokenizer='{}', vocab_size={}",
                    BinaryDatasetMeta::meta_path_for(input).display(),
                    sidecar.tokenizer_id,
                    sidecar.vocab_size
                );
                sidecar.vocab_size
            }
            (None, None) => {
                anyhow::bail!(
                    "Binary dataset {} has no metadata sidecar ({}); pass --vocab-size N explicitly",
                    input.display(),
                    BinaryDatasetMeta::meta_path_for(input).display()
                );
            }
        };
        println!(
            "Validating binary dataset {} against vocab size {}...",
            input.display(),
            vocab_size
        );
        let stats =
            zigma_core::training::dataset::DatasetManager::validate_binary(input, vocab_size)?;
        if stats.is_valid {
            println!(
                "VALID! {} tokens, min_token_id={}, max_token_id={}, vocab_size={}",
                stats.total_tokens, stats.min_token, stats.max_token, stats.vocab_size
            );
        } else {
            eprintln!(
                "INVALID! {}",
                stats.error.as_deref().unwrap_or("Unknown error")
            );
            std::process::exit(1);
        }
        return Ok(());
    }
    let loaded_plan = if let Some(path) = args.from_plan.as_ref() {
        let bytes = std::fs::read(path)?;
        let plan: zigma_core::compute::MultiGpuExecutionPlan = serde_json::from_slice(&bytes)
            .map_err(|e| anyhow::anyhow!("Invalid execution plan {}: {e}", path.display()))?;
        anyhow::ensure!(
            plan.memory_plan.fits_in_vram,
            "Execution plan does not fit in the recorded VRAM budgets"
        );
        anyhow::ensure!(
            plan.split_mode == args.split_mode || args.split_mode == SplitMode::Layer,
            "--split-mode conflicts with --from-plan (plan uses {})",
            plan.split_mode
        );
        args.split_mode = plan.split_mode;
        if plan.split_mode == SplitMode::Row {
            let plan_split = planned_tensor_split(&plan).ok_or_else(|| {
                anyhow::anyhow!(
                    "row execution plan is missing positive per-device row split fractions"
                )
            })?;
            if let Some(explicit) = args.tensor_split.as_ref() {
                let explicit_normalized = normalized_tensor_split(explicit).ok_or_else(|| {
                    anyhow::anyhow!("--tensor-split must contain finite positive values")
                })?;
                let plan_normalized = normalized_tensor_split(&plan_split).ok_or_else(|| {
                    anyhow::anyhow!("row execution plan contains invalid split fractions")
                })?;
                anyhow::ensure!(
                    explicit_normalized.len() == plan_normalized.len()
                        && explicit_normalized
                            .iter()
                            .zip(&plan_normalized)
                            .all(|(left, right)| (left - right).abs() <= 1e-9),
                    "--tensor-split conflicts with the fractions recorded in --from-plan"
                );
            } else {
                args.tensor_split = Some(plan_split);
            }
        }
        println!(
            "Loaded execution plan: {} ({} stages)",
            path.display(),
            plan.execution_stages.len()
        );
        Some(plan)
    } else {
        None
    };
    let loaded_plan_hash = args
        .from_plan
        .as_ref()
        .map(|path| {
            std::fs::read(path)
                .map(|bytes| format!("sha256:{:x}", Sha256::digest(bytes)))
                .map_err(anyhow::Error::from)
        })
        .transpose()?;
    if args.main_gpu != 0 && args.train {
        anyhow::bail!(
            "--main-gpu selection is available for GPU inference and probes; Burn autodiff training currently uses its backend-selected adapter"
        );
    }
    let planning = args.dry_run_plan
        || args.example_plan
        || args.plan_input.is_some()
        || args.plan_output.is_some();
    if !planning
        && args.from_plan.is_none()
        && (args.auto_fit
            || args.lora.is_some()
            || args.lora_apply_mode.is_some()
            || args.tensor_split.is_some()
            || args.split_mode == SplitMode::Row
            || args.offload_dir.is_some())
    {
        anyhow::bail!("Multi-GPU sharding, LoRA application, and offload require an executable plan; request --dry-run-plan with --plan-input or --example-plan, then rerun with --from-plan");
    }

    let plan_offload_dir: Option<PathBuf> = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .and_then(|af| af.disk_offload_allocation.as_ref())
        .map(|disk| disk.offload_dir.clone());
    let plan_has_offload_schedule = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .is_some_and(|af| !af.paging_schedule.is_empty() || af.disk_offload_allocation.is_some());

    if args.train {
        if let Some(plan) = loaded_plan.as_ref() {
            anyhow::ensure!(
                plan.split_mode == SplitMode::Layer,
                "Loaded row/tensor execution plans are planner artifacts only; runtime training currently supports --split-mode layer"
            );
            anyhow::ensure!(
                !plan_has_offload_schedule,
                "Loaded AutoFit execution plan requires host/disk offload paging, which is supported for --generate paged execution and dry-run planning, not Burn autodiff --train"
            );
            if plan.memory_plan.devices.len() > 1 {
                anyhow::ensure!(
                    args.arch_worker.is_some(),
                    "Loaded execution plan requires --arch-worker for its multi-device topology"
                );
            }
            anyhow::ensure!(
                plan.memory_plan.split_mode == args.split_mode,
                "Loaded execution plan split mode does not match the effective runtime mode"
            );
        }
    }

    if args.generate {
        println!(
            "================================================================================"
        );
        println!(
            "                   ZIGMA AUTOREGRESSIVE TEXT GENERATION ENGINE                  "
        );
        println!(
            "================================================================================"
        );

        let ckpt_dir = args
            .checkpoint_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("./checkpoints"));
        let ckpt_path = match args.checkpoint {
            Some(ref p) => p.clone(),
            None => {
                let mgr = CheckpointManager::new(&ckpt_dir)?;
                let latest_dir = mgr.latest_dir()?.ok_or_else(|| {
                    anyhow::anyhow!("No checkpoints found in {}", ckpt_dir.display())
                })?;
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
        if ckpt_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            println!(
                "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, Max-Tokens={}",
                args.temperature, args.top_k, args.top_p, args.max_new_tokens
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
            };
            use std::io::Write;
            let outcome = zigma_core::inference::model_loader::run_safetensors_llm_generation(
                &params,
                |chunk| {
                    print!("{chunk}");
                    let _ = std::io::stdout().flush();
                },
            )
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
            return Ok(());
        }

        let (static_lora, runtime_lora, lora_warnings) = validate_and_resolve_plan_lora(
            loaded_plan.as_ref(),
            args.lora_patches.as_ref(),
            false,
        )?;
        for warning in &lora_warnings {
            eprintln!("[ZIGMA LORA WARN] {warning}");
        }

        let explicit_strategy = cli_provided("tokenizer").then_some(args.tokenizer.as_str());
        let gen_cfg = GenerationConfig {
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
        };

        let effective_paged_dir = args.paged_weights_dir.clone().or(plan_offload_dir);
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
                checkpoint_tokenizer_sha256: ckpt_trainer
                    .and_then(|t| t.tokenizer_sha256.as_deref()),
            })
            .map_err(anyhow::Error::msg)?;
            println!("Model Parameters:       {}", meta.config.parameter_count());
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
            println!(
                "--------------------------------------------------------------------------------"
            );
            let manifest = dir.join("manifest.json");
            let store = if manifest.is_file() && static_lora.is_empty() {
                PagedTensorStore::open(dir)?
            } else {
                println!(
                    "Materializing checkpoint weights into verified pages at {}",
                    dir.display()
                );
                let ckpt = CheckpointManager::load(&ckpt_path)?;
                if static_lora.is_empty() {
                    let s = PagedTensorStore::materialize(&ckpt.weights, dir, 64 * 1024 * 1024)?;
                    drop(ckpt);
                    s
                } else {
                    let mut tmp = TransformerLm::new(ckpt.config.clone());
                    tmp.load_weights(&ckpt.weights);
                    drop(ckpt);
                    tmp.apply_lora_patches(&static_lora)
                        .map_err(anyhow::Error::msg)?;
                    tmp.materialize_paged_weights(dir, 64 * 1024 * 1024)?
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
            return Ok(());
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
                checkpoint_tokenizer_sha256: ckpt_trainer
                    .and_then(|t| t.tokenizer_sha256.as_deref()),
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
        println!(
            "--------------------------------------------------------------------------------"
        );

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
            return Ok(());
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
            return Ok(());
        }

        // Probe for local GPU compute engine unless explicit CPU requested
        let gpu_opt = if args.kernel_backend == "cpu" {
            anyhow::ensure!(
                !args.compare_kernels,
                "--compare-kernels requires GPU execution (omit --kernel-backend cpu)"
            );
            println!("Execution Engine:       CPU SIMD + KV-Cache");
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

        println!(
            "--------------------------------------------------------------------------------"
        );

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
        println!(
            "================================================================================"
        );
        return Ok(());
    }

    if args.cubecl_probe {
        use zigma_core::compute::cubecl::{portable_kernels, wgsl};
        println!(
            "{}",
            zigma_core::compute::zig_kernels::benchmark_zig_vs_scalar()
        );
        let gpu = if args.main_gpu == 0 {
            zigma_core::compute::WgpuEngine::new().await?
        } else {
            zigma_core::compute::WgpuEngine::new_with_adapter_index(args.main_gpu).await?
        };
        println!(
            "Custom WGSL probe: {} ({})",
            gpu.adapter_info.name, gpu.adapter_info.backend
        );
        let start = std::time::Instant::now();
        let x: Vec<f32> = (0..137).map(|i| i as f32 / 17.0 - 3.0).collect();
        let a = vec![0.5; x.len()];
        let b = vec![-0.25; x.len()];
        let result = portable_kernels::fma(&gpu, &x, &a, &b).await?;
        ensure_close(
            &result,
            &x.iter().map(|&v| v * 0.5 - 0.25).collect::<Vec<_>>(),
        )?;
        let vec4_result = portable_kernels::fma_vec4(&gpu, &x, &a, &b).await?;
        ensure_close(
            &vec4_result,
            &x.iter().map(|&v| v * 0.5 - 0.25).collect::<Vec<_>>(),
        )?;
        let left: Vec<_> = (0..15).map(|i| i as f32 / 7.0).collect();
        let right: Vec<_> = (0..35).map(|i| i as f32 / 11.0 - 1.0).collect();
        let result = portable_kernels::gemm_tiled(
            &gpu,
            &left,
            &right,
            3,
            5,
            7,
            args.kernel_tile,
            args.kernel_tile,
        )
        .await?;
        let reference: Vec<_> = (0..21)
            .map(|i| {
                (0..5)
                    .map(|k| left[i / 7 * 5 + k] * right[k * 7 + i % 7])
                    .sum()
            })
            .collect();
        let (max_abs, mean_abs, relative_l2) = error_metrics(&result, &reference);
        ensure_close(&result, &reference)?;
        println!(
            "GEMM numerical error: max_abs={max_abs:.6e} mean_abs={mean_abs:.6e} relative_l2={relative_l2:.6e}"
        );
        ensure_close(&[portable_kernels::sum(&gpu, &x).await?], &[x.iter().sum()])?;
        let seq_len = 4usize;
        let head_dim = 4usize;
        let q: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| i as f32 * 0.03125 - 0.5)
            .collect();
        let k: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| 0.25 - i as f32 * 0.017)
            .collect();
        let scores = portable_kernels::flash_attention_scores_tiled(
            &gpu,
            &q,
            &k,
            seq_len,
            head_dim,
            args.attention_tile,
        )
        .await?;
        let mut reference = Vec::with_capacity(seq_len * seq_len);
        for query in 0..seq_len {
            for key in 0..seq_len {
                reference.push(if key > query {
                    0.0
                } else {
                    (0..head_dim)
                        .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                        .sum::<f32>()
                        / (head_dim as f32).sqrt()
                });
            }
        }
        ensure_close(&scores, &reference)?;
        let values: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| 0.15 + i as f32 * 0.023)
            .collect();
        let attended =
            portable_kernels::flash_attention(&gpu, &q, &k, &values, seq_len, head_dim).await?;
        let mut attended_reference = Vec::with_capacity(seq_len * head_dim);
        for query in 0..seq_len {
            let mut logits = Vec::with_capacity(query + 1);
            for key in 0..=query {
                let score = (0..head_dim)
                    .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                    .sum::<f32>()
                    / (head_dim as f32).sqrt();
                logits.push(score);
            }
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
            let normalizer: f32 = weights.iter().sum();
            for col in 0..head_dim {
                attended_reference.push(
                    weights
                        .iter()
                        .enumerate()
                        .map(|(key, &weight)| weight * values[key * head_dim + col])
                        .sum::<f32>()
                        / normalizer,
                );
            }
        }
        if let Err(error) = ensure_close(&attended, &attended_reference) {
            eprintln!("online attention mismatch: {error}");
            for (index, (&actual, &expected)) in attended
                .iter()
                .zip(&attended_reference)
                .enumerate()
                .take(16)
            {
                eprintln!("  [{index}] gpu={actual:.6} cpu={expected:.6}");
            }
            return Err(error);
        }
        println!("FMA, rectangular GEMM ({}x{} workgroup), online causal FlashAttention, score parity ({}x{} workgroup), and partial sum reduction matched CPU references in {:?}", args.kernel_tile, args.kernel_tile, args.attention_tile, args.attention_tile, start.elapsed());
        let artifact = wgsl::compile(&portable_kernels::gemm_ir_tiled(
            args.kernel_tile,
            args.kernel_tile,
        ))?;
        println!("WGSL artifact hash: {}", artifact.hash());
        println!(
            "WGSL validation: valid | workgroup {:?} | inputs {} | outputs {} | shared bytes {}",
            artifact.workgroup_size(),
            artifact.input_count(),
            artifact.output_count(),
            artifact.shared_bytes()
        );
        if args.dump_wgsl {
            println!("WGSL source begin\n{}WGSL source end", artifact.source());
        }
        return Ok(());
    }

    if args.train {
        println!(
            "================================================================================"
        );
        println!(
            "                   ZIGMA FROM-SCRATCH MODEL TRAINING ENGINE                     "
        );
        println!(
            "================================================================================"
        );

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
                    .map_err(|e| {
                        anyhow::anyhow!("Failed to read tokenizer {}: {e}", path.display())
                    })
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
                loaded_plan.as_ref(),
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
            if cli_provided("d_model") {
                if let Some(d) = args.d_model {
                    anyhow::ensure!(
                        d == snapshot.config.d_model,
                        "--d-model ({d}) conflicts with checkpoint d_model ({}); use --warm-start to change model architecture",
                        snapshot.config.d_model
                    );
                }
            }
            if cli_provided("num_layers") {
                if let Some(l) = args.num_layers {
                    anyhow::ensure!(
                        l == snapshot.config.num_layers,
                        "--num-layers ({l}) conflicts with checkpoint num_layers ({}); use --warm-start to change model architecture",
                        snapshot.config.num_layers
                    );
                }
            }
            if cli_provided("num_heads") {
                if let Some(h) = args.num_heads {
                    anyhow::ensure!(
                        h == snapshot.config.num_heads,
                        "--num-heads ({h}) conflicts with checkpoint num_heads ({}); use --warm-start to change model architecture",
                        snapshot.config.num_heads
                    );
                }
            }
            if cli_provided("d_ff") {
                if let Some(ff) = args.d_ff {
                    anyhow::ensure!(
                        ff == snapshot.config.d_ff,
                        "--d-ff ({ff}) conflicts with checkpoint d_ff ({}); use --warm-start to change model architecture",
                        snapshot.config.d_ff
                    );
                }
            }
            if cli_provided("vocab_size") {
                if let Some(v) = args.vocab_size {
                    anyhow::ensure!(
                        v == snapshot.config.vocab_size,
                        "--vocab-size ({v}) conflicts with checkpoint vocab_size ({}); use --warm-start to change vocabulary",
                        snapshot.config.vocab_size
                    );
                }
            }
            if cli_provided("stage_split_layer") {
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
            if cli_provided("model_size") {
                let preset_cfg = match args.model_size.to_lowercase().as_str() {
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

        let is_text_path =
            |p: &std::path::Path| p.extension().and_then(|e| e.to_str()) != Some("bin");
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
        if let (Some(train_meta), Some(val_meta)) = (data_bin_meta.as_ref(), val_bin_meta.as_ref())
        {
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

        let needs_text_tokenizer = args.data.as_deref().is_some_and(is_text_path)
            || args.val_data.as_deref().is_some_and(is_text_path);
        let explicit_tok_choice = cli_provided("tokenizer")
            || args.effective_tokenizer_path().is_some()
            || args.model_size == "15m-bpe";

        let saved_trainer_ref = loaded_resume
            .as_ref()
            .and_then(|s| s.resume.trainer.as_ref());
        let saved_tok_id = saved_trainer_ref.and_then(|t| t.tokenizer_id.as_deref());
        let should_resolve_tokenizer = needs_text_tokenizer
            || explicit_tok_choice
            || saved_trainer_ref
                .is_some_and(|t| t.tokenizer_id.is_some() || t.tokenizer_sha256.is_some())
            || loaded_resume.as_ref().is_some_and(|s| {
                s.config.vocab_size == 50257
                    && args.effective_tokenizer_path().is_none()
                    && !cli_provided("tokenizer")
            });

        let resolved_tokenizer = if should_resolve_tokenizer {
            let inferred_strategy = if let Some(ref snapshot) = loaded_resume {
                if !cli_provided("tokenizer") && args.effective_tokenizer_path().is_none() {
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
            } else if !cli_provided("tokenizer")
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
                    cli_provided("tokenizer"),
                )
                .map_err(anyhow::Error::msg)?,
            )
        } else {
            None
        };

        let defaults = TrainerConfig::default();
        let saved_trainer = loaded_resume
            .as_ref()
            .and_then(|s| s.resume.trainer.as_ref());
        let effective_backend = if loaded_resume.is_some() && !cli_provided("training_backend") {
            saved_trainer
                .map(|t| t.backend.clone())
                .filter(|b| !b.trim().is_empty())
                .unwrap_or_else(|| args.training_backend.clone())
        } else {
            args.training_backend.clone()
        };
        let effective_seq_len = if loaded_resume.is_some() && !cli_provided("seq_len") {
            saved_trainer.map(|t| t.seq_len).unwrap_or(args.seq_len)
        } else {
            args.seq_len
        };
        let effective_batch_size = if args.arch_worker.is_some() {
            1
        } else if loaded_resume.is_some() && !cli_provided("batch_size") {
            saved_trainer
                .map(|t| t.batch_size.max(1))
                .unwrap_or_else(|| args.batch_size.max(1))
        } else {
            args.batch_size.max(1)
        };
        let effective_micro_batches = if loaded_resume.is_some() && !cli_provided("micro_batches") {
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
        let effective_learning_rate = if loaded_resume.is_some() && !cli_provided("learning_rate") {
            saved_trainer
                .map(|t| t.learning_rate)
                .unwrap_or(defaults.learning_rate)
        } else {
            args.learning_rate
        };
        let effective_grad_clip = if loaded_resume.is_some() && !cli_provided("grad_clip") {
            saved_trainer
                .map(|t| t.grad_clip_norm)
                .unwrap_or(args.grad_clip)
        } else {
            args.grad_clip
        };
        let effective_steps = if loaded_resume.is_some() && !cli_provided("steps") {
            saved_trainer
                .map(|t| t.max_steps)
                .filter(|&s| s > 0)
                .unwrap_or(args.steps)
        } else {
            args.steps
        };
        let effective_checkpoint_interval =
            if loaded_resume.is_some() && !cli_provided("checkpoint_interval") {
                saved_trainer
                    .map(|t| t.checkpoint_interval_steps.max(1))
                    .unwrap_or(args.checkpoint_interval)
            } else {
                args.checkpoint_interval
            };
        let effective_keep_checkpoints =
            if loaded_resume.is_some() && !cli_provided("keep_checkpoints") {
                saved_trainer
                    .map(|t| t.keep_checkpoints)
                    .unwrap_or(args.keep_checkpoints)
            } else {
                args.keep_checkpoints
            };
        let effective_loss_spike_multiplier =
            if loaded_resume.is_some() && !cli_provided("loss_spike_multiplier") {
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
        let mut validation: Option<Box<dyn TokenStream>> =
            if let Some(val_path) = args.val_data.as_ref() {
                let (_, _, stream) =
                    open_token_stream(val_path, resolved_tokenizer.as_ref(), vocab_size)?;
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
            if let Some(plan_hash) = loaded_plan_hash.as_deref() {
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
        trainer.execution_plan_hash = loaded_plan_hash.clone();

        // Trap SIGINT (Ctrl+C) to trigger graceful pause and commit state snapshot
        let pause_flag = trainer.pause_flag.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                println!("\n[ZIGMA] Caught SIGINT (Ctrl+C). Initiating graceful pause & state snapshot...");
                pause_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let tokens_per_step = trainer
            .config
            .batch_size
            .max(1)
            .saturating_mul(trainer.config.gradient_accumulation_steps.max(1))
            .saturating_mul(trainer.config.seq_len) as u64;
        if args.arch_worker.is_some() && args.batch_size > 1 {
            println!(
                "[ZIGMA NOTE] Distributed pipeline processes 1 sequence per micro-batch RPC; use --micro-batches for gradient accumulation."
            );
        }
        let mut telemetry_sink = CliTelemetrySink::start(
            &args,
            &trainer.config.backend,
            &ckpt_dir,
            trainer.config.max_steps,
            tokens_per_step,
        );

        if let Some(ref arch_addr) = args.arch_worker {
            anyhow::ensure!(
                args.split_mode == SplitMode::Layer,
                "distributed pipeline execution currently supports only layer plans; row/tensor plans remain offline planner artifacts"
            );
            anyhow::ensure!(
                (1..=16).contains(&args.pipeline_depth),
                "--pipeline-depth must be between 1 and 16 (got {})",
                args.pipeline_depth
            );
            let use_bf16_boundary = args.boundary_dtype == "bf16";
            println!("Cluster Topology:       Heterogeneous Distributed Pipeline");
            println!("Coordinator training backend: {}", trainer.config.backend);
            println!("Worker endpoint: {}", arch_addr);
            let mac = NodeHardwareProfile::mac_apple_silicon("coordinator", 0);
            let arch = NodeHardwareProfile::arch_linux_nvidia("worker", 0);
            let mut dist_spec = DistributedTrainingSpec::new_mac_and_arch_nvidia(
                mac,
                arch,
                trainer.model.config.num_layers,
                arch_addr,
            );
            anyhow::ensure!(
                trainer.model.config.num_layers >= 2,
                "Distributed training requires at least two layers"
            );
            dist_spec.stage_split_layer = args
                .stage_split_layer
                .or_else(|| trainer.worker_snapshot.as_ref().map(|s| s.start_layer))
                .or_else(|| loaded_plan.as_ref().and_then(planned_layer_split))
                .unwrap_or(trainer.model.config.num_layers / 2);
            anyhow::ensure!(
                dist_spec.stage_split_layer > 0
                    && dist_spec.stage_split_layer < trainer.model.config.num_layers,
                "execution plan produced an invalid coordinator/worker layer split: {} of {}",
                dist_spec.stage_split_layer,
                trainer.model.config.num_layers
            );
            println!(
                "  Pipeline Partition:   Mac (Layers 0..{}) <---> Arch Linux (Layers {}..{})",
                dist_spec.stage_split_layer, dist_spec.stage_split_layer, dist_spec.total_layers
            );
            println!(
                "  Boundary Transport:   {} (pipeline depth: {})",
                args.boundary_dtype, args.pipeline_depth
            );

            println!("Connecting to Arch Linux NVIDIA worker at {}...", arch_addr);
            let mut client = DistributedCoordinatorClient::connect(arch_addr.clone()).await?;
            let probe_payload = if loaded_plan.is_some() {
                vec![0x5a_u8; 64 * 1024]
            } else {
                Vec::new()
            };
            let probe_started = std::time::Instant::now();
            let probe = client.probe_worker_payload(&probe_payload).await?;
            let probe_elapsed = probe_started.elapsed();
            anyhow::ensure!(
                probe.payload.len() == probe_payload.len(),
                "worker pre-flight payload echo mismatch: sent {}, received {} bytes",
                probe_payload.len(),
                probe.payload.len()
            );
            let probe_ms = probe_elapsed.as_secs_f64() * 1_000.0;
            let mut measured_throughput_mbps = None;
            if probe_payload.is_empty() {
                println!(
                    "[ZIGMA PREFLIGHT] Worker {} reachable (backend {}, round trip {:.2} ms)",
                    probe.node_id, probe.backend, probe_ms
                );
            } else {
                let throughput_mbps = (probe_payload.len() as f64 * 8.0)
                    / probe_elapsed.as_secs_f64().max(f64::MIN_POSITIVE)
                    / 1_000_000.0;
                println!(
                    "[ZIGMA PREFLIGHT] Worker {} reachable (backend {}, round trip {:.2} ms, gRPC echo {:.1} Mb/s)",
                    probe.node_id, probe.backend, probe_ms, throughput_mbps
                );
                anyhow::ensure!(
                    throughput_mbps.is_finite() && throughput_mbps > 0.0,
                    "worker pre-flight throughput probe returned no usable bandwidth"
                );
                measured_throughput_mbps = Some(throughput_mbps);
            }
            if let (Some(plan), Some(throughput_mbps)) =
                (loaded_plan.as_ref(), measured_throughput_mbps)
            {
                validate_plan_link_budget(plan, throughput_mbps, probe_ms)?;
            }
            anyhow::ensure!(trainer.step==0 || trainer.worker_snapshot.is_some(),"Local checkpoints require weights-only warm start when switching to distributed training");
            let initial_worker_weights = trainer.model.export_weights();
            let init_resp = client
                .init_session_state_with_transport(
                    "zigma-training-session",
                    &trainer.model.config,
                    dist_spec.stage_split_layer,
                    dist_spec.total_layers,
                    trainer.config.learning_rate,
                    trainer.config.weight_decay,
                    Some(&initial_worker_weights),
                    trainer.worker_snapshot.as_ref(),
                    &trainer.config,
                    use_bf16_boundary,
                )
                .await?;
            println!(
                "[ZIGMA CLUSTER] Worker Handshake: {} (Backend: {}, Allocated Layers: {}, BF16 Boundary: {})",
                init_resp.message,
                init_resp.backend,
                init_resp.allocated_layers,
                init_resp.bf16_boundary_enabled
            );

            println!("Starting distributed training loop (Press Ctrl+C to pause)...");
            let identity = dataset.identity();
            if trainer
                .dataset_identity
                .as_ref()
                .is_some_and(|saved| saved != &identity)
            {
                anyhow::bail!("Dataset differs from checkpoint");
            }
            trainer.dataset_identity = Some(identity);
            if trainer.dataset_path.is_none() {
                trainer.dataset_path = dataset.source_path().map(|p| p.display().to_string());
            }
            let mut last_loss = trainer.last_loss;
            let mut last_saved: Option<(usize, PathBuf)> = None;
            let mut loss_history: VecDeque<f64> = VecDeque::with_capacity(20);
            let dist_keep_checkpoints = trainer.config.keep_checkpoints;
            // Seek dataset if resuming
            if trainer.initial_dataset_cursor > 0 && dataset.cursor() == 0 {
                dataset.seek(trainer.initial_dataset_cursor)?;
            }

            while trainer.step < trainer.config.max_steps {
                let step_started = std::time::Instant::now();
                let step_start_cursor = dataset.cursor();
                if trainer.pause_flag.load(std::sync::atomic::Ordering::SeqCst) {
                    let ckpt_path = save_distributed(
                        &mut trainer,
                        &mut client,
                        step_start_cursor,
                        last_loss,
                        dist_keep_checkpoints,
                    )
                    .await?;
                    telemetry_sink.finish("Paused", "paused", trainer.step);
                    println!(
                        "[ZIGMA] Distributed training paused at step {} (loss: {:.4})",
                        trainer.step, last_loss
                    );
                    println!(
                        "[ZIGMA] State snapshot committed to: {}",
                        ckpt_path.display()
                    );
                    println!(
                        "[ZIGMA] Resume with: zigma-cli --train --resume {} --arch-worker {}",
                        ckpt_path.display(),
                        arch_addr
                    );
                    println!("================================================================================");
                    return Ok(());
                }

                let micro_batches = trainer.config.gradient_accumulation_steps.max(1);
                let mut accumulated_gradients = std::collections::HashMap::new();
                let mut accumulated_loss = 0.0f32;
                // Maintain a configurable pipeline window (default 2). After warm-up, coordinator
                // stage-1 forward work and the oldest worker stage-2 backward RPC alternate instead
                // of queuing every forward and creating a full pipeline bubble.
                let mut pending_micro_batches =
                    std::collections::VecDeque::with_capacity(args.pipeline_depth);
                let mut rpc_elapsed_ms = 0.0f64;
                let mut send_boundary_bytes = 0usize;
                let mut recv_boundary_bytes = 0usize;
                let hidden_dim = trainer.model.config.d_model;
                let device = if trainer.config.backend == "wgpu" {
                    zigma_core::burn::tensor::Device::wgpu(Default::default())
                } else {
                    zigma_core::burn::tensor::Device::flex()
                };
                let mut weights = trainer.model.export_weights();
                let mut tripped_guard: Option<(FailureKind, String)> = None;
                let mut loop_error: Option<anyhow::Error> = None;
                {
                    let graph = zigma_core::training::autodiff::DifferentiableModel::new_for_stage(
                        &trainer.model.config,
                        &weights,
                        device,
                        0..dist_spec.stage_split_layer,
                        true,
                        false,
                    )
                    .map_err(anyhow::Error::msg)?;
                    let current_step_idx = trainer.step;
                    let mut consume_rpc =
                        |hidden: zigma_core::burn::tensor::Tensor<2>,
                         input_len: usize,
                         rpc_res: Result<(f32, Vec<f32>, usize, usize, f64), DistributedError>|
                         -> anyhow::Result<Option<(FailureKind, String)>> {
                            match rpc_res {
                                Ok((
                                    loss,
                                    grad_activations,
                                    sent_wire_bytes,
                                    recv_wire_bytes,
                                    elapsed_ms,
                                )) => {
                                    rpc_elapsed_ms += elapsed_ms;
                                    send_boundary_bytes =
                                        send_boundary_bytes.saturating_add(sent_wire_bytes);
                                    recv_boundary_bytes =
                                        recv_boundary_bytes.saturating_add(recv_wire_bytes);
                                    if grad_activations.len() != input_len * hidden_dim {
                                        anyhow::bail!(
                                        "Invalid worker response; restore the last complete checkpoint"
                                    );
                                    }
                                    if !loss.is_finite() {
                                        return Ok(Some((
                                        FailureKind::NonFiniteLoss,
                                        format!(
                                            "Runtime guard tripped at step {}: worker returned non-finite loss ({loss})",
                                            current_step_idx + 1
                                        ),
                                    )));
                                    }
                                    if !zigma_core::compute::zig_kernels::check_finite_f32(
                                        &grad_activations,
                                    ) {
                                        return Ok(Some((
                                        FailureKind::NonFiniteGradient,
                                        format!(
                                            "Runtime guard tripped at step {}: worker returned non-finite boundary gradient",
                                            current_step_idx + 1
                                        ),
                                    )));
                                    }
                                    accumulated_loss += loss;
                                    let upstream =
                                        graph.tensor(&grad_activations, input_len, hidden_dim);
                                    let gradients = graph
                                        .gradients((hidden * upstream).sum())
                                        .map_err(anyhow::Error::msg)?;
                                    for (name, gradient) in gradients {
                                        let entry = accumulated_gradients
                                            .entry(name)
                                            .or_insert_with(|| vec![0.0; gradient.len()]);
                                        for (sum, value) in entry.iter_mut().zip(gradient) {
                                            *sum += value;
                                        }
                                    }
                                    Ok(None)
                                }
                                Err(DistributedError::NonFinite(msg)) => Ok(Some((
                                    FailureKind::NonFiniteGradient,
                                    format!(
                                        "Runtime guard tripped at step {}: {msg}",
                                        current_step_idx + 1
                                    ),
                                ))),
                                Err(DistributedError::Status(status))
                                    if status.message().starts_with("NON_FINITE:") =>
                                {
                                    let detail =
                                        status.message().trim_start_matches("NON_FINITE:").trim();
                                    Ok(Some((
                                        FailureKind::NonFiniteGradient,
                                        format!(
                                            "Runtime guard tripped at step {}: {detail}",
                                            current_step_idx + 1
                                        ),
                                    )))
                                }
                                Err(err) => Err(anyhow::Error::from(err)),
                            }
                        };

                    for _ in 0..micro_batches {
                        let (inputs, targets) = match dataset.next_batch(trainer.config.seq_len) {
                            Ok(batch) => batch,
                            Err(err) => {
                                loop_error = Some(anyhow::Error::from(err));
                                break;
                            }
                        };
                        if let Err(err) =
                            autodiff::validate_batch(&trainer.model.config, &inputs, &targets)
                        {
                            loop_error = Some(anyhow::Error::msg(err));
                            break;
                        }
                        let hidden =
                            graph.layers(graph.embeddings(&inputs), 0, dist_spec.stage_split_layer);
                        let boundary = match autodiff::values(hidden.clone()) {
                            Ok(b) => b,
                            Err(err) => {
                                loop_error = Some(anyhow::Error::msg(err));
                                break;
                            }
                        };
                        // Send forward boundary activations without committing the
                        // worker update. Cloned tonic channels let the next
                        // coordinator forward pass overlap this RPC's transport
                        // and worker execution, while timing inside the spawned
                        // task isolates RPC + worker latency from window overlap.
                        let mut rpc_client = client.clone();
                        let rpc_step = current_step_idx as u64;
                        let input_len = inputs.len();
                        let rpc_handle = tokio::spawn(async move {
                            let rpc_started = std::time::Instant::now();
                            let result = rpc_client
                                .step_pipeline_with_dtype(
                                    "zigma-training-session",
                                    rpc_step,
                                    input_len,
                                    hidden_dim,
                                    boundary,
                                    targets,
                                    false,
                                    use_bf16_boundary,
                                )
                                .await;
                            let elapsed_ms = rpc_started.elapsed().as_secs_f64() * 1000.0;
                            result.map(
                                |(loss, grad_activations, sent_wire_bytes, recv_wire_bytes)| {
                                    (
                                        loss,
                                        grad_activations,
                                        sent_wire_bytes,
                                        recv_wire_bytes,
                                        elapsed_ms,
                                    )
                                },
                            )
                        });
                        pending_micro_batches.push_back((hidden, input_len, rpc_handle));
                        if pending_micro_batches.len() < args.pipeline_depth {
                            continue;
                        }

                        if let Some((hidden, input_len, rpc_handle)) =
                            pending_micro_batches.pop_front()
                        {
                            match rpc_handle.await {
                                Ok(res) => match consume_rpc(hidden, input_len, res) {
                                    Ok(Some(trip)) => {
                                        tripped_guard = Some(trip);
                                        break;
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        loop_error = Some(err);
                                        break;
                                    }
                                },
                                Err(err) => {
                                    loop_error =
                                        Some(anyhow::anyhow!("worker RPC task failed: {err}"));
                                    break;
                                }
                            }
                        }
                    }

                    while let Some((hidden, input_len, rpc_handle)) =
                        pending_micro_batches.pop_front()
                    {
                        match rpc_handle.await {
                            Ok(res) => {
                                if tripped_guard.is_none() && loop_error.is_none() {
                                    match consume_rpc(hidden, input_len, res) {
                                        Ok(Some(trip)) => tripped_guard = Some(trip),
                                        Ok(None) => {}
                                        Err(err) => loop_error = Some(err),
                                    }
                                }
                            }
                            Err(err) => {
                                if tripped_guard.is_none() && loop_error.is_none() {
                                    loop_error =
                                        Some(anyhow::anyhow!("worker RPC task failed: {err}"));
                                }
                            }
                        }
                    }
                    drop(graph);
                }

                if let Some(err) = loop_error {
                    let _ = client
                        .discard_pipeline_gradients("zigma-training-session", trainer.step as u64)
                        .await;
                    telemetry_sink.finish("Aborted", "failed", trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    return Err(err);
                }

                let candidate_loss = accumulated_loss / micro_batches as f32;
                if tripped_guard.is_none() && !candidate_loss.is_finite() {
                    tripped_guard = Some((
                        FailureKind::NonFiniteLoss,
                        format!(
                            "Runtime guard tripped at step {}: non-finite accumulated loss ({candidate_loss})",
                            trainer.step + 1
                        ),
                    ));
                }
                if tripped_guard.is_none()
                    && trainer.config.loss_spike_multiplier > 0.0
                    && trainer.config.loss_spike_multiplier.is_finite()
                    && loss_history.len() >= 5
                {
                    let avg = loss_history.iter().sum::<f64>() / loss_history.len() as f64;
                    if avg.is_finite()
                        && avg > 0.0
                        && f64::from(candidate_loss) > trainer.config.loss_spike_multiplier * avg
                    {
                        let reason = format!(
                            "Runtime guard tripped at step {}: loss {candidate_loss:.4} exceeded {:.2}x moving avg ({avg:.4})",
                            trainer.step + 1,
                            trainer.config.loss_spike_multiplier
                        );
                        tripped_guard = Some((
                            FailureKind::LossSpike {
                                loss: candidate_loss,
                                moving_avg: avg,
                                multiplier: trainer.config.loss_spike_multiplier,
                            },
                            reason,
                        ));
                    }
                }

                if tripped_guard.is_none() {
                    for gradient in accumulated_gradients.values_mut() {
                        for value in gradient {
                            *value /= micro_batches as f32;
                        }
                    }
                    if !autodiff::check_gradients_finite(&accumulated_gradients) {
                        tripped_guard = Some((
                            FailureKind::NonFiniteGradient,
                            format!(
                                "Runtime guard tripped at step {}: non-finite coordinator gradient before commit",
                                trainer.step + 1
                            ),
                        ));
                    }
                }

                let mut prepared_clip: Option<(f64, f32)> = None;
                if tripped_guard.is_none() {
                    let prep = match client
                        .prepare_pipeline_commit("zigma-training-session", trainer.step as u64)
                        .await
                    {
                        Ok(prep) => prep,
                        Err(err) => {
                            let _ = client
                                .discard_pipeline_gradients(
                                    "zigma-training-session",
                                    trainer.step as u64,
                                )
                                .await;
                            telemetry_sink.finish("Aborted", "failed", trainer.step);
                            let _ = client.terminate_session("zigma-training-session").await;
                            return Err(anyhow::Error::from(err));
                        }
                    };
                    if prep.pending_steps as usize != micro_batches {
                        let _ = client
                            .discard_pipeline_gradients(
                                "zigma-training-session",
                                trainer.step as u64,
                            )
                            .await;
                        telemetry_sink.finish("Aborted", "failed", trainer.step);
                        let _ = client.terminate_session("zigma-training-session").await;
                        anyhow::bail!(
                            "worker pending micro-batch count {} != expected {}",
                            prep.pending_steps,
                            micro_batches
                        );
                    }
                    if !prep.gradients_finite
                        || !prep.grad_norm_sq.is_finite()
                        || !prep.mean_loss.is_finite()
                    {
                        tripped_guard = Some((
                            FailureKind::NonFiniteGradient,
                            format!(
                                "Runtime guard tripped at step {}: non-finite worker gradients before commit",
                                trainer.step + 1
                            ),
                        ));
                    } else {
                        let stage1_norm_sq = autodiff::grad_norm_sq(&accumulated_gradients);
                        let global_norm_sq = stage1_norm_sq + prep.grad_norm_sq;
                        let global_norm = global_norm_sq.sqrt();
                        let clip_scale = autodiff::compute_grad_clip_scale(
                            global_norm,
                            trainer.config.grad_clip_norm,
                        );
                        if !global_norm.is_finite() || !clip_scale.is_finite() || clip_scale <= 0.0
                        {
                            tripped_guard = Some((
                                FailureKind::NonFiniteGradient,
                                format!(
                                    "Runtime guard tripped at step {}: non-finite global gradient norm ({global_norm})",
                                    trainer.step + 1
                                ),
                            ));
                        } else {
                            prepared_clip = Some((global_norm, clip_scale));
                        }
                    }
                }

                if let Some((_kind, reason)) = tripped_guard {
                    let _ = client
                        .discard_pipeline_gradients("zigma-training-session", trainer.step as u64)
                        .await;
                    let recovery_path = if !trainer.config.auto_snapshot_on_failure {
                        None
                    } else if !trainer.is_state_finite() {
                        telemetry_sink.finish("Aborted", "failed", trainer.step);
                        let _ = client.terminate_session("zigma-training-session").await;
                        anyhow::bail!(
                            "{reason}; refusing to save corrupt non-finite in-memory state"
                        );
                    } else if let Some((_, saved_path)) =
                        last_saved.as_ref().filter(|(saved_step, saved_path)| {
                            *saved_step == trainer.step && saved_path.is_file()
                        })
                    {
                        Some(saved_path.clone())
                    } else {
                        match save_distributed(
                            &mut trainer,
                            &mut client,
                            step_start_cursor,
                            last_loss,
                            dist_keep_checkpoints,
                        )
                        .await
                        {
                            Ok(path) => Some(path),
                            Err(save_err) => {
                                telemetry_sink.finish("Aborted", "failed", trainer.step);
                                let _ = client.terminate_session("zigma-training-session").await;
                                anyhow::bail!(
                                    "{reason}; failed to save recovery snapshot: {save_err}"
                                );
                            }
                        }
                    };
                    telemetry_sink.finish_tripped(trainer.step, &reason, recovery_path.as_deref());
                    println!(
                        "[CIRCUIT BREAKER] {} | last_good_step: {} | recovery_checkpoint: {}",
                        reason,
                        trainer.step,
                        recovery_path
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "disabled".into())
                    );
                    let _ = client.terminate_session("zigma-training-session").await;
                    anyhow::bail!("{reason}");
                }

                let Some((gradient_norm, clip_scale)) = prepared_clip else {
                    telemetry_sink.finish("Aborted", "failed", trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    anyhow::bail!("missing prepared distributed clip state");
                };
                autodiff::scale_gradients(&mut accumulated_gradients, clip_scale);
                if let Err(err) = autodiff::validate_adamw_inputs(
                    &weights,
                    &accumulated_gradients,
                    &trainer.optimizer_m,
                    &trainer.optimizer_v,
                    &trainer.config,
                ) {
                    let _ = client
                        .discard_pipeline_gradients("zigma-training-session", trainer.step as u64)
                        .await;
                    telemetry_sink.finish("Aborted", "failed", trainer.step);
                    let _ = client.terminate_session("zigma-training-session").await;
                    return Err(anyhow::Error::msg(err));
                }
                let commit = client
                    .commit_pipeline_gradients_with_scale(
                        "zigma-training-session",
                        trainer.step as u64,
                        trainer.config.learning_rate,
                        clip_scale,
                    )
                    .await
                    .inspect_err(|_| telemetry_sink.finish("Aborted", "failed", trainer.step))?;
                anyhow::ensure!(commit.success, "worker refused accumulated gradient commit");
                autodiff::adamw(
                    &mut weights,
                    &accumulated_gradients,
                    &mut trainer.optimizer_m,
                    &mut trainer.optimizer_v,
                    &trainer.config,
                    trainer.step,
                )
                .map_err(anyhow::Error::msg)?;
                trainer.model.load_weights(&weights);
                last_loss = candidate_loss;
                trainer.last_loss = last_loss;
                trainer.step += 1;
                if loss_history.len() >= 20 {
                    loss_history.pop_front();
                }
                loss_history.push_back(f64::from(last_loss));
                let step_time = step_started.elapsed().as_secs_f64();
                let tok_per_sec = if step_time > 0.0 {
                    (micro_batches * trainer.config.seq_len) as f64 / step_time
                } else {
                    0.0
                };
                let boundary_kib =
                    send_boundary_bytes.saturating_add(recv_boundary_bytes) as f64 / 1024.0;
                let rpc_ms = rpc_elapsed_ms / micro_batches.max(1) as f64;
                let mut step_val_loss = None;
                if args.eval_interval > 0 && trainer.step.is_multiple_of(args.eval_interval) {
                    if let Some(validation_stream) = validation.as_deref_mut() {
                        let validation_loss = evaluate_distributed(
                            DistributedEvalSpec {
                                model: &trainer.model,
                                seq_len: trainer.config.seq_len,
                                stage_split_layer: dist_spec.stage_split_layer,
                                step: trainer.step as u64,
                                use_bf16: use_bf16_boundary,
                            },
                            validation_stream,
                            args.eval_steps,
                            &mut client,
                        )
                        .await
                        .inspect_err(|_| {
                            telemetry_sink.finish("Aborted", "failed", trainer.step);
                        })?;
                        trainer.validation_loss = Some(validation_loss);
                        step_val_loss = Some(validation_loss);
                        println!(
                            "[EVAL step {:05}] validation loss: {:.4} perplexity: {:.4}",
                            trainer.step,
                            validation_loss,
                            validation_loss.exp()
                        );
                    }
                }
                telemetry_sink.record_step(StepTelemetryInput {
                    step: trainer.step,
                    max_steps: trainer.config.max_steps,
                    train_loss: last_loss,
                    val_loss: step_val_loss,
                    tok_per_sec,
                    step_time_ms: step_time * 1000.0,
                    learning_rate: trainer.config.learning_rate,
                    gradient_norm,
                    boundary_kib,
                    rpc_ms,
                });
                let log_interval = if trainer.config.max_steps >= 500 {
                    50
                } else {
                    10
                };
                if trainer.step % log_interval == 0 || trainer.step == 1 {
                    println!(
                        "[STEP {:05}/{}] loss: {:.4} | {:.1} tok/s | {:.1} ms | lr {:.3e} | grad {:.4} | boundary {:.1} KiB | rpc {:.1} ms",
                        trainer.step,
                        trainer.config.max_steps,
                        last_loss,
                        tok_per_sec,
                        step_time * 1000.0,
                        trainer.config.learning_rate,
                        gradient_norm,
                        boundary_kib,
                        rpc_ms
                    );
                }
                if trainer
                    .step
                    .is_multiple_of(trainer.config.checkpoint_interval_steps)
                {
                    let path = save_distributed(
                        &mut trainer,
                        &mut client,
                        dataset.cursor(),
                        last_loss,
                        dist_keep_checkpoints,
                    )
                    .await?;
                    println!("Checkpoint persisted: {}", path.display());
                    last_saved = Some((trainer.step, path));
                }
            }

            if !last_saved.as_ref().is_some_and(|(saved_step, saved_path)| {
                *saved_step == trainer.step && saved_path.is_file()
            }) {
                save_distributed(
                    &mut trainer,
                    &mut client,
                    dataset.cursor(),
                    last_loss,
                    dist_keep_checkpoints,
                )
                .await?;
            }
            client.terminate_session("zigma-training-session").await?;
            telemetry_sink.finish("Completed", "completed", trainer.step);
            println!("[ZIGMA] Distributed training completed successfully at step {} (final loss: {:.4})", trainer.step, last_loss);
            println!(
                "================================================================================"
            );
            return Ok(());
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
        println!(
            "================================================================================"
        );
        return Ok(());
    }

    // If dry-run plan requested or no config file provided, run the planner audit
    if args.dry_run_plan || args.example_plan || args.plan_input.is_some() {
        let input: Option<PlanningInput> = args
            .plan_input
            .as_ref()
            .map(|p| {
                std::fs::read(p)
                    .map_err(anyhow::Error::from)
                    .and_then(|bytes| serde_json::from_slice(&bytes).map_err(Into::into))
            })
            .transpose()?;
        anyhow::ensure!(
            args.example_plan != input.is_some(),
            "Choose --example-plan or --plan-input FILE"
        );
        anyhow::ensure!(
            args.example_plan || input.is_some(),
            "--plan-output requires --example-plan or --plan-input FILE"
        );
        let (devices, topo, model) = if let Some(ref input) = input {
            anyhow::ensure!(!input.adapters.is_empty(), "Provide adapter memory budgets");
            anyhow::ensure!(
                input.model.num_layers > 0
                    && input.model.hidden_dim > 0
                    && input.model.num_attention_heads > 0
                    && input.model.num_kv_heads > 0
                    && input.model.bytes_per_param.is_finite()
                    && input.model.bytes_per_param > 0.0
                    && input.model.bytes_per_layer > 0,
                "Invalid model metadata"
            );
            let adapters = wgpu_adapters().await;
            let mut devices = Vec::new();
            let mut ids = std::collections::HashSet::new();
            for budget in &input.adapters {
                anyhow::ensure!(
                    ids.insert(budget.adapter_index)
                        && budget.free_bytes <= budget.total_bytes
                        && budget.total_bytes > 0,
                    "Invalid or duplicate adapter budget"
                );
                let name = adapters.get(budget.adapter_index).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Adapter index {} is not discovered on this host",
                        budget.adapter_index
                    )
                })?;
                devices.push(GpuDevice::new(
                    budget.adapter_index,
                    name,
                    budget.total_bytes,
                    budget.free_bytes,
                ));
            }
            let mut topology = InterconnectTopology::default();
            for link in &input.links {
                anyhow::ensure!(
                    ids.contains(&link.source_gpu_id)
                        && ids.contains(&link.target_gpu_id)
                        && link.bandwidth_gbps.is_finite()
                        && link.bandwidth_gbps > 0.0,
                    "Invalid explicit topology link"
                );
                topology.insert_link(link.clone());
            }
            if ids.len() > 1 {
                for &a in &ids {
                    for &b in &ids {
                        anyhow::ensure!(
                            a == b || topology.links.contains_key(&(a, b)),
                            "Provide explicit directed topology assumptions for every adapter pair"
                        );
                    }
                }
            }
            println!("PROPOSED PLAN: adapter identities discovered through WGPU; memory budgets, topology and model metadata supplied by {}. No allocation, LoRA application or execution.",args.plan_input.as_ref().unwrap().display());
            (devices, topology, input.model.clone())
        } else {
            println!("EXAMPLE ONLY: synthetic hardware, memory budgets and model metadata. No allocation or execution.");
            (
                vec![
                    GpuDevice::new(0, "Example GPU 0", 24 << 30, 22 << 30),
                    GpuDevice::new(1, "Example GPU 1", 24 << 30, 18 << 30),
                ],
                InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::PcieGen4),
                ModelSpec::new_transformer(
                    "Example diffusion backbone",
                    32,
                    4096,
                    11008,
                    32,
                    32,
                    2.0,
                    1 << 30,
                ),
            )
        };
        if input.is_some() && args.lora.is_some() {
            anyhow::bail!("Use explicit lora metadata in --plan-input; adapter weights are not loaded/applied by the planner");
        }
        let lora_adapter = input.as_ref().and_then(|i| i.lora.clone()).or_else(|| {
            args.lora.as_ref().map(|path| {
                LoraAdapter::new(
                    path.clone(),
                    16,
                    32.0,
                    vec!["q_proj".into(), "out_proj".into(), "down_proj".into()],
                )
            })
        });

        let plan = if args.auto_fit {
            tracing::info!(
                "Executing --auto-fit parameter placement and memory reserve strategy..."
            );
            let pipeline = if let Some(ref i) = input {
                i.pipeline
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("auto-fit requires pipeline metadata"))?
            } else {
                DiffusionPipelineSpec::sdxl_pipeline()
            };
            let host_ram = if let Some(ref i) = input {
                i.host.clone().ok_or_else(|| {
                    anyhow::anyhow!("auto-fit requires explicit host memory budgets")
                })?
            } else {
                HostRamSpec::new(32 << 30, 24 << 30)
            };
            let offload_path = args
                .offload_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("./.zigma/offload"));
            let disk_spec = if let Some(ref i) = input {
                i.disk.clone()
            } else {
                Some(DiskOffloadSpec::new(offload_path, 250 << 30))
            };

            MultiGpuPlanner::plan_with_auto_fit(
                args.split_mode,
                &devices,
                &topo,
                &model,
                1,
                args.seq_len,
                args.tensor_split.as_deref(),
                lora_adapter.as_ref(),
                args.lora_apply_mode,
                &pipeline,
                &host_ram,
                disk_spec.as_ref(),
            )?
        } else {
            MultiGpuPlanner::plan(
                args.split_mode,
                &devices,
                &topo,
                &model,
                1,
                args.seq_len,
                args.tensor_split.as_deref(),
                lora_adapter.as_ref(),
                args.lora_apply_mode,
            )?
        };

        println!("{}", plan);

        if let Some(path) = args.plan_output.as_ref() {
            let json = serde_json::to_vec_pretty(&plan)?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, json)?;
            println!("Execution plan written to {}", path.display());
        }

        if args.dry_run_plan || args.example_plan || args.plan_input.is_some() {
            return Ok(());
        }
    }

    if args.from_plan.is_some() && loaded_plan.is_none() {
        anyhow::bail!("Execution plan could not be loaded");
    }

    if let Some(config_path) = args.config {
        anyhow::bail!(
            "Legacy generation-scheduler mode (--config {}) has been removed; use --train, --generate, or zigma-node --worker",
            config_path.display()
        );
    }

    Ok(())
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

fn ensure_close(actual: &[f32], expected: &[f32]) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(&a, &b)| a.is_finite()
                && b.is_finite()
                && (a - b).abs() <= 1e-4 + 1e-3 * b.abs()),
        "GPU numerical verification failed"
    );
    Ok(())
}

fn error_metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    if actual.len() != expected.len() || actual.is_empty() {
        return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    }
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut error_sq = 0.0f64;
    let mut reference_sq = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(expected) {
        let delta = f64::from(actual) - f64::from(expected);
        let abs = delta.abs();
        max_abs = max_abs.max(abs);
        sum_abs += abs;
        error_sq += delta * delta;
        let reference = f64::from(expected);
        reference_sq += reference * reference;
    }
    (
        max_abs,
        sum_abs / actual.len() as f64,
        (error_sq / reference_sq.max(f64::MIN_POSITIVE)).sqrt(),
    )
}

fn validate_plan_link_budget(
    plan: &MultiGpuExecutionPlan,
    measured_throughput_mbps: f64,
    measured_round_trip_ms: f64,
) -> anyhow::Result<()> {
    let topology = &plan.topology;
    if topology.min_bandwidth_gbps.is_finite() && topology.min_bandwidth_gbps > 0.0 {
        let required_mbps = topology.min_bandwidth_gbps * 8_000.0;
        anyhow::ensure!(
            measured_throughput_mbps + 1e-9 >= required_mbps,
            "worker link throughput {:.1} Mb/s is below the execution plan requirement {:.1} Mb/s",
            measured_throughput_mbps,
            required_mbps
        );
    }
    if topology.min_latency_us.is_finite() && topology.min_latency_us > 0.0 {
        // The plan stores one-way latency while the pre-flight probe measures RTT.
        // Allow a small scheduling margin for the two-way RPC envelope.
        let allowed_rtt_ms = (topology.min_latency_us / 1_000.0 * 2.0).max(1.0) * 1.25;
        anyhow::ensure!(
            measured_round_trip_ms <= allowed_rtt_ms,
            "worker RTT {:.2} ms exceeds the execution plan latency budget {:.2} ms",
            measured_round_trip_ms,
            allowed_rtt_ms
        );
    }
    Ok(())
}

fn planned_layer_split(plan: &MultiGpuExecutionPlan) -> Option<usize> {
    plan.planned_layer_split()
}

fn planned_tensor_split(plan: &MultiGpuExecutionPlan) -> Option<Vec<f64>> {
    plan.planned_tensor_split()
}

fn normalized_tensor_split(values: &[f64]) -> Option<Vec<f64>> {
    if values.is_empty()
        || values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return None;
    }
    let total = values.iter().sum::<f64>();
    (total.is_finite() && total > 0.0).then(|| values.iter().map(|value| value / total).collect())
}

struct DistributedEvalSpec<'a> {
    model: &'a TransformerLm,
    seq_len: usize,
    stage_split_layer: usize,
    step: u64,
    use_bf16: bool,
}

fn open_token_stream(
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
        if tok.kind() == "byte" {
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

async fn evaluate_distributed(
    spec: DistributedEvalSpec<'_>,
    validation: &mut dyn TokenStream,
    eval_steps: usize,
    client: &mut DistributedCoordinatorClient,
) -> anyhow::Result<f32> {
    anyhow::ensure!(eval_steps > 0, "evaluation steps must be positive");
    let saved_cursor = validation.cursor();
    let result = async {
        let mut total = 0.0f32;
        for _ in 0..eval_steps {
            let (inputs, targets) = validation
                .next_batch(spec.seq_len)
                .map_err(|e| anyhow::anyhow!("distributed validation stream error: {e}"))?;
            zigma_core::training::autodiff::validate_batch(&spec.model.config, &inputs, &targets)
                .map_err(anyhow::Error::msg)?;
            let boundary = spec.model.forward_stage1(&inputs, spec.stage_split_layer);
            let loss = client
                .evaluate_pipeline_with_dtype(
                    "zigma-training-session",
                    spec.step,
                    inputs.len(),
                    spec.model.config.d_model,
                    boundary,
                    targets,
                    spec.use_bf16,
                )
                .await?;
            anyhow::ensure!(loss.is_finite(), "non-finite distributed validation loss");
            total += loss;
        }
        Ok::<f32, anyhow::Error>(total / eval_steps as f32)
    }
    .await;
    validation.seek(saved_cursor)?;
    result
}

async fn save_distributed(
    trainer: &mut Trainer,
    client: &mut DistributedCoordinatorClient,
    cursor: u64,
    loss: f32,
    keep: usize,
) -> anyhow::Result<PathBuf> {
    let snapshot_json = client
        .stream_checkpoint_snapshot("zigma-training-session", trainer.step as u64)
        .await?;
    let snapshot: zigma_core::training::checkpoint::WorkerSnapshot =
        zigma_core::training::distributed::decode_snapshot(&snapshot_json)
            .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        snapshot.version == 2 && snapshot.step == trainer.step,
        "Worker checkpoint step/version mismatch"
    );
    trainer.model.load_weights(&snapshot.weights);
    trainer.worker_snapshot = Some(snapshot);
    trainer.worker_snapshot_hash = Some(format!("sha256:{:x}", Sha256::digest(&snapshot_json)));
    Ok(trainer.save_state_with_retention(cursor, loss, keep)?)
}

fn reshard_distributed_to_local(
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

fn load_lora_patches(path: &PathBuf) -> anyhow::Result<Vec<LoraPatch>> {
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

fn validate_and_resolve_plan_lora(
    loaded_plan: Option<&MultiGpuExecutionPlan>,
    lora_patches_path: Option<&PathBuf>,
    is_training: bool,
) -> anyhow::Result<(Vec<LoraPatch>, Vec<LoraPatch>, Vec<String>)> {
    if let Some(lp) = loaded_plan.and_then(|plan| plan.lora_plan.as_ref()) {
        let Some(path) = lora_patches_path else {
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

#[derive(serde::Deserialize)]
struct AdapterBudget {
    adapter_index: usize,
    total_bytes: u64,
    free_bytes: u64,
}
#[derive(serde::Deserialize)]
struct PlanningInput {
    adapters: Vec<AdapterBudget>,
    model: ModelSpec,
    #[serde(default)]
    links: Vec<zigma_core::compute::InterconnectLink>,
    host: Option<HostRamSpec>,
    pipeline: Option<DiffusionPipelineSpec>,
    disk: Option<DiskOffloadSpec>,
    lora: Option<LoraAdapter>,
}
async fn wgpu_adapters() -> Vec<String> {
    // Use the same enumeration as the node instead of inventing adapter identities.
    zigma_core::compute::WgpuEngine::adapter_names().await
}

struct StepTelemetryInput {
    step: usize,
    max_steps: usize,
    train_loss: f32,
    val_loss: Option<f32>,
    tok_per_sec: f64,
    step_time_ms: f64,
    learning_rate: f64,
    gradient_norm: f64,
    boundary_kib: f64,
    rpc_ms: f64,
}

struct CliTelemetrySink {
    registry: Option<RunRegistryWriter>,
    db: Option<ZirconDb>,
    run_id: String,
    tokens_per_step: u64,
    gpu_active: bool,
    active: bool,
    db_warned: bool,
    registry_warned: bool,
}

impl CliTelemetrySink {
    fn start(
        args: &Args,
        backend: &str,
        ckpt_dir: &std::path::Path,
        max_steps: usize,
        tokens_per_step: u64,
    ) -> Self {
        let gpu_active =
            !backend.eq_ignore_ascii_case("cpu") && !backend.eq_ignore_ascii_case("flex");
        let argv: Vec<String> = std::env::args().collect();
        let run_id = format!("run_{}_{}", std::process::id(), zigma_core::db::now_ms());
        let registry = match RunRegistryWriter::start_with_run_id(
            run_id.clone(),
            argv.clone(),
            ckpt_dir,
            args.from_plan.as_deref(),
            max_steps,
        ) {
            Ok(writer) => {
                println!(
                    "[ZIGMA TELEMETRY] Run manifest: {} | stream: {}",
                    writer.manifest_path().display(),
                    writer.telemetry_path().display()
                );
                Some(writer)
            }
            Err(error) => {
                eprintln!("[ZIGMA WARN] Unable to initialize run registry: {error}");
                None
            }
        };

        let db = match ZirconDb::open_default() {
            Ok(db) => {
                let row = RunRow {
                    run_id: run_id.clone(),
                    pid: std::process::id(),
                    source: "cli".into(),
                    status: "running".into(),
                    preset: args.model_size.clone(),
                    backend: backend.to_string(),
                    split_mode: args.split_mode.to_string(),
                    worker_endpoint: args.arch_worker.clone(),
                    data_path: args
                        .data
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "synthetic".into()),
                    val_data_path: args.val_data.as_ref().map(|p| p.display().to_string()),
                    checkpoint_dir: ckpt_dir.display().to_string(),
                    plan_path: args.from_plan.as_ref().map(|p| p.display().to_string()),
                    argv_json: serde_json::to_string(&argv).unwrap_or_else(|_| "[]".into()),
                    max_steps: max_steps as u64,
                    started_at_ms: 0,
                    heartbeat_ms: 0,
                };
                if let Err(error) = db.register_run(&row) {
                    eprintln!("[ZIGMA WARN] Unable to register run in SQLite: {error}");
                } else {
                    println!(
                        "[ZIGMA TELEMETRY] SQLite WAL ledger: {} (run_id={run_id})",
                        db.path().display()
                    );
                }
                Some(db)
            }
            Err(error) => {
                eprintln!("[ZIGMA WARN] Unable to open SQLite WAL database: {error}");
                None
            }
        };

        Self {
            registry,
            db,
            run_id,
            tokens_per_step,
            gpu_active,
            active: true,
            db_warned: false,
            registry_warned: false,
        }
    }

    fn record_step(&mut self, input: StepTelemetryInput) {
        let vram_bytes = zigma_core::compute::query_process_vram_bytes(self.gpu_active);
        let vram_gib = vram_bytes.map(|bytes| bytes as f64 / (1024.0 * 1024.0 * 1024.0));
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.append_telemetry(&TelemetryRecord {
                step: input.step,
                max_steps: input.max_steps,
                train_loss: Some(input.train_loss),
                val_loss: input.val_loss,
                tok_per_sec: input.tok_per_sec,
                step_time_ms: input.step_time_ms,
                learning_rate: input.learning_rate,
                gradient_norm: input.gradient_norm,
                boundary_kib: input.boundary_kib,
                rpc_ms: input.rpc_ms,
                vram_bytes,
                timestamp_unix_ms: zigma_core::training::unix_timestamp_ms(),
            }) {
                if !self.registry_warned {
                    eprintln!(
                        "[ZIGMA WARN] Unable to append step telemetry to run registry: {error}"
                    );
                    self.registry_warned = true;
                }
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.insert_metric(
                &self.run_id,
                &MetricPoint {
                    step: input.step as u64,
                    tokens_seen: (input.step as u64).saturating_mul(self.tokens_per_step),
                    train_loss: f64::from(input.train_loss),
                    val_loss: input.val_loss.map(f64::from),
                    tok_per_sec: input.tok_per_sec,
                    step_ms: input.step_time_ms,
                    lr: input.learning_rate,
                    grad_norm: input.gradient_norm,
                    boundary_kib: input.boundary_kib,
                    rpc_ms: input.rpc_ms,
                    vram_gib,
                },
            ) {
                if !self.db_warned {
                    eprintln!("[ZIGMA WARN] Unable to persist step metric in SQLite: {error}");
                    self.db_warned = true;
                }
            }
        }
    }

    fn finish(&mut self, registry_status: &str, db_status: &str, step: usize) {
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.set_status(registry_status, step) {
                eprintln!("[ZIGMA WARN] Unable to update final run registry status: {error}");
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.update_run_status(&self.run_id, db_status) {
                eprintln!("[ZIGMA WARN] Unable to update final SQLite run status: {error}");
            }
        }
        self.active = false;
    }

    fn finish_tripped(
        &mut self,
        step: usize,
        reason: &str,
        recovery_checkpoint: Option<&std::path::Path>,
    ) {
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.set_tripped(step, reason, recovery_checkpoint) {
                eprintln!("[ZIGMA WARN] Unable to record tripped status in run registry: {error}");
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.update_run_status(&self.run_id, "failed") {
                eprintln!("[ZIGMA WARN] Unable to mark tripped run failed in SQLite: {error}");
            }
        }
        self.active = false;
    }
}

impl Drop for CliTelemetrySink {
    fn drop(&mut self) {
        if self.active {
            if let Some(ref db) = self.db {
                if let Err(error) = db.update_run_status(&self.run_id, "stopped") {
                    eprintln!("[ZIGMA WARN] Unable to mark dropped run stopped in SQLite: {error}");
                }
            }
        }
    }
}

fn format_cli_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}

fn normalize_sha256_digest(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    anyhow::ensure!(
        hex_part.len() == 64 && hex_part.bytes().all(|b| b.is_ascii_hexdigit()),
        "Expected 64-character SHA-256 hex digest (optional 'sha256:' prefix), got '{}'",
        trimmed
    );
    Ok(format!("sha256:{}", hex_part.to_ascii_lowercase()))
}

fn verify_dataset_sha256(path: &std::path::Path, expected: &str) -> anyhow::Result<String> {
    let expected_norm = normalize_sha256_digest(expected)?;
    let actual = zigma_core::training::try_file_identity(path).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        actual == expected_norm,
        "Dataset SHA-256 mismatch for {}: expected {}, got {}",
        path.display(),
        expected_norm,
        actual
    );
    Ok(actual)
}

#[cfg(test)]
mod tests {
    use super::{
        error_metrics, normalize_sha256_digest, validate_plan_link_budget, verify_dataset_sha256,
    };
    use zigma_core::compute::{
        GpuDevice, InterconnectLink, InterconnectTopology, InterconnectType, ModelSpec,
        MultiGpuPlanner, SplitMode,
    };

    #[test]
    fn reports_kernel_error_metrics() {
        let (max_abs, mean_abs, relative_l2) = error_metrics(&[1.0, 3.0], &[1.0, 2.0]);
        assert!((max_abs - 1.0).abs() < 1e-12);
        assert!((mean_abs - 0.5).abs() < 1e-12);
        assert!((relative_l2 - (1.0f64 / 5.0f64.sqrt())).abs() < 1e-12);
    }

    #[test]
    fn rejects_live_link_below_plan_budget() {
        let mut topology =
            InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
        topology.insert_link(
            InterconnectLink::new(0, 1, InterconnectType::HostBridge)
                .with_bandwidth(1.0)
                .with_latency_us(1_000.0)
                .with_p2p(false),
        );
        topology.insert_link(
            InterconnectLink::new(1, 0, InterconnectType::HostBridge)
                .with_bandwidth(1.0)
                .with_latency_us(1_000.0)
                .with_p2p(false),
        );
        let devices = vec![
            GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
            GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
        ];
        let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
        let plan = MultiGpuPlanner::plan(
            SplitMode::Layer,
            &devices,
            &topology,
            &model,
            1,
            8,
            None,
            None,
            None,
        )
        .expect("plan");
        assert!(validate_plan_link_budget(&plan, 500.0, 2.0).is_err());
        assert!(validate_plan_link_budget(&plan, 7_900.0, 2.0).is_err());
        assert!(validate_plan_link_budget(&plan, 8_100.0, 1.0).is_ok());
    }

    #[test]
    fn verify_expected_data_sha256_accepts_match_and_rejects_mismatch_or_bad_hex() {
        let temp_file =
            std::env::temp_dir().join(format!("zigma_cli_sha_{}.txt", std::process::id()));
        std::fs::write(&temp_file, b"zigma deterministic dataset check").unwrap();

        let actual = zigma_core::training::try_file_identity(&temp_file).unwrap();
        let bare_hex = actual.strip_prefix("sha256:").unwrap().to_ascii_uppercase();
        assert_eq!(normalize_sha256_digest(&bare_hex).unwrap(), actual);
        assert_eq!(verify_dataset_sha256(&temp_file, &actual).unwrap(), actual);
        assert_eq!(
            verify_dataset_sha256(&temp_file, &bare_hex).unwrap(),
            actual
        );

        assert!(verify_dataset_sha256(&temp_file, &"0".repeat(64)).is_err());
        assert!(verify_dataset_sha256(&temp_file, "not-a-hex-digest").is_err());

        let _ = std::fs::remove_file(&temp_file);
    }

    #[test]
    fn validate_and_resolve_plan_lora_enforces_plan_mode_and_presence() {
        use super::validate_and_resolve_plan_lora;
        use zigma_core::compute::{LoraAdapter, LoraApplyMode, LoraPatch};

        let topology =
            InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
        let devices = vec![
            GpuDevice::new(0, "coordinator", 8 << 30, 7 << 30),
            GpuDevice::new(1, "worker", 8 << 30, 7 << 30),
        ];
        let model = ModelSpec::new_transformer("test", 2, 64, 160, 2, 2, 4.0, 16_384);
        let adapter = LoraAdapter::new("adapter".to_string(), 2, 4.0, vec!["q_proj".to_string()]);

        let runtime_plan = MultiGpuPlanner::plan(
            SplitMode::Layer,
            &devices,
            &topology,
            &model,
            1,
            8,
            None,
            Some(&adapter),
            Some(LoraApplyMode::Runtime),
        )
        .expect("runtime plan");

        assert!(validate_and_resolve_plan_lora(Some(&runtime_plan), None, false).is_err());

        let patch_file =
            std::env::temp_dir().join(format!("zigma_cli_lora_{}.json", std::process::id()));
        let patches = vec![LoraPatch {
            tensor_name: "layer_0.attn.w_q".to_string(),
            input_dim: 4,
            output_dim: 4,
            rank: 2,
            a: vec![0.1; 8],
            b: vec![0.2; 8],
            scale: 2.0,
        }];
        std::fs::write(&patch_file, serde_json::to_vec(&patches).unwrap()).unwrap();

        assert!(
            validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), true).is_err()
        );
        let (static_gen, runtime_gen, _) =
            validate_and_resolve_plan_lora(Some(&runtime_plan), Some(&patch_file), false)
                .expect("runtime lora generate");
        assert!(static_gen.is_empty());
        assert_eq!(runtime_gen.len(), 1);

        let immediate_plan = MultiGpuPlanner::plan(
            SplitMode::Layer,
            &devices,
            &topology,
            &model,
            1,
            8,
            None,
            Some(&adapter),
            Some(LoraApplyMode::Immediately),
        )
        .expect("immediate plan");

        let (static_train, runtime_train, _) =
            validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), true)
                .expect("immediate lora train");
        assert_eq!(static_train.len(), 1);
        assert!(runtime_train.is_empty());

        let (static_imm_gen, runtime_imm_gen, _) =
            validate_and_resolve_plan_lora(Some(&immediate_plan), Some(&patch_file), false)
                .expect("immediate lora generate");
        assert_eq!(static_imm_gen.len(), 1);
        assert!(runtime_imm_gen.is_empty());

        let _ = std::fs::remove_file(&patch_file);
    }
}

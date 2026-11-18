use clap::Parser;

use sha2::{Digest, Sha256};
use std::path::PathBuf;
use tonic::transport::Server;
use zigma_core::{
    compute::{
        DiffusionPipelineSpec, DiskOffloadSpec, GpuDevice, HostRamSpec, InterconnectTopology,
        InterconnectType, LoraAdapter, LoraApplyMode, LoraPatch, ModelSpec, MultiGpuExecutionPlan,
        MultiGpuPlanner, PagedTensorStore, RuntimeOffloadStore, SplitMode,
    },
    config::Config,
    db::{MetricPoint, RunRow, ZirconDb},
    rpc::server::GrpcServer,
    scheduler::Scheduler,
    training::{
        BinaryTokenStream, BpeTokenizer, ByteTokenizer, CharTokenizer, CheckpointManager,
        DistributedCoordinatorClient, DistributedTrainingSpec, FileTokenStream, GenerationConfig,
        NodeHardwareProfile, RunRegistryWriter, SyntheticTokenDataset, TelemetryRecord,
        TextGenerator, TokenStream, Tokenizer, TrainExitStatus, Trainer, TrainerConfig,
        TransformerConfig, TransformerLm,
    },
    zgeneration,
};

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Zigma Native AI Execution Engine & Scheduler"
)]
struct Args {
    /// Inference GEMM implementation: existing (default) or custom generated WGSL.
    #[arg(long, default_value="existing", value_parser=["existing","custom"])]
    kernel_backend: String,
    /// Compare every custom inference GEMM with a CPU reference; requires custom.
    #[arg(long)]
    compare_kernels: bool,
    /// Workgroup tile edge for custom GEMM probes (16 or 32).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    kernel_tile: u32,
    /// Workgroup tile edge for custom FlashAttention score probes (16 or 32).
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
    #[arg(long, default_value = "byte")]
    tokenizer: String,

    /// Path to a vocab.json file (for character tokenizer or custom vocabulary)
    #[arg(long, value_name = "FILE")]
    vocab_file: Option<PathBuf>,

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

    /// Merge a distributed checkpoint into a standalone local checkpoint.
    #[arg(long, value_name = "CKPT")]
    reshard_checkpoint: Option<PathBuf>,

    /// Destination directory for --reshard-checkpoint (defaults beside the input).
    #[arg(long, value_name = "DIR")]
    reshard_output: Option<PathBuf>,

    /// Network address of the remote Arch Linux NVIDIA worker (e.g. http://192.168.1.150:50051)
    #[arg(long, value_name = "ADDR")]
    arch_worker: Option<String>,

    /// Sample text from a trained model checkpoint
    #[arg(long)]
    generate: bool,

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

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let mut args = Args::parse();
    anyhow::ensure!(args.micro_batches > 0, "--micro-batches must be positive");
    if args.compare_kernels && args.kernel_backend != "custom" {
        anyhow::bail!("--compare-kernels requires --kernel-backend custom");
    }
    anyhow::ensure!(
        args.kernel_tile == 16 || args.kernel_tile == 32,
        "--kernel-tile must be 16 or 32"
    );
    anyhow::ensure!(
        args.attention_tile == 16 || args.attention_tile == 32,
        "--attention-tile must be 16 or 32"
    );
    if args.train && args.kernel_backend != "existing" {
        anyhow::bail!(
            "Custom forward kernels do not have autodiff backward support; use --training-backend"
        );
    }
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
                    .map(|h| format!("{}...", &h[..12]))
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

    if let Some(ref input) = args.tokenize_dataset {
        let output = args.tokenize_output.clone().unwrap_or_else(|| {
            let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset");
            parent.join(format!("{stem}_train.bin"))
        });
        println!(
            "Pre-tokenizing {} -> {}...",
            input.display(),
            output.display()
        );
        let vocab_size = args.vocab_size.unwrap_or(50257);
        let tokenizer = zigma_core::training::load_auto_tokenizer(
            args.vocab_file.as_deref(),
            None,
            vocab_size,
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
        println!(
            "\nDone! Wrote {} tokens ({} bytes) in {:.2}s ({:.0} tok/s).",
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
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("data");
            parent.join(format!("{stem}_clean.txt"))
        });
        println!(
            "Extracting text from JSONL {} -> {}...",
            input.display(),
            output.display()
        );
        let stats = zigma_core::training::dataset::DatasetManager::extract_jsonl_to_text(
            input, &output,
        )?;
        println!(
            "Done! Extracted {} records ({} bytes clean text, {} skipped).",
            stats.records_extracted, stats.output_bytes, stats.lines_skipped
        );
        return Ok(());
    }

    if let Some(ref input) = args.validate_dataset {
        let vocab_size = args.vocab_size.unwrap_or(50257);
        println!(
            "Validating binary dataset {} against vocab size {}...",
            input.display(),
            vocab_size
        );
        let stats = zigma_core::training::dataset::DatasetManager::validate_binary(
            input, vocab_size,
        )?;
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

    // Materialize the host staging buffer and disk page files described by an executable
    // plan before any training or inference work starts.  The store remains alive for the
    // duration of this process so a future page executor can reuse the same resources.
    let runtime_offload = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .map(RuntimeOffloadStore::prepare)
        .transpose()?;
    if let Some(store) = runtime_offload.as_ref() {
        println!(
            "[ZIGMA OFFLOAD] Prepared {} host staging bytes, {} disk pages{}",
            store.host_staging_bytes(),
            store.page_count(),
            store
                .manifest_path()
                .map(|path| format!(" (manifest: {})", path.display()))
                .unwrap_or_default()
        );
    }

    if args.train {
        if let Some(plan) = loaded_plan.as_ref() {
            anyhow::ensure!(
                plan.split_mode == SplitMode::Layer,
                "Loaded row/tensor execution plans are planner artifacts only; runtime training currently supports --split-mode layer"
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
            Some(p) => p,
            None => {
                let mgr = CheckpointManager::new(&ckpt_dir)?;
                let latest = mgr.latest()?.ok_or_else(|| {
                    anyhow::anyhow!("No checkpoints found in {}", ckpt_dir.display())
                })?;
                println!(
                    "Auto-detected latest checkpoint: step {} (loss: {:.4})",
                    latest.step, latest.loss
                );
                ckpt_dir.join(format!("step_{:08}", latest.step))
            }
        };

        println!("Loading checkpoint snapshot from: {}", ckpt_path.display());
        let ckpt = CheckpointManager::load(&ckpt_path)?;
        let mut model = TransformerLm::new(ckpt.config);
        model.load_weights(&ckpt.weights);

        println!("Model Parameters:       {}", model.config.parameter_count());
        println!(
            "Sampling Strategy:      Temp={:.2}, Top-K={}, Top-P={:.2}, Max-Tokens={}",
            args.temperature, args.top_k, args.top_p, args.max_new_tokens
        );
        println!("Prompt:                 \"{}\"", args.prompt);
        println!(
            "--------------------------------------------------------------------------------"
        );

        if let Some(ref dir) = args.paged_weights_dir {
            anyhow::ensure!(
                args.tokenizer == "byte",
                "--paged-weights-dir currently supports --tokenizer byte"
            );
            let manifest = dir.join("manifest.json");
            let store = if manifest.is_file() {
                PagedTensorStore::open(dir)?
            } else {
                println!(
                    "Materializing checkpoint weights into verified pages at {}",
                    dir.display()
                );
                model.materialize_paged_weights(dir, 64 * 1024 * 1024)?
            };
            let tokenizer = ByteTokenizer;
            let prompt_tokens = tokenizer.encode(&args.prompt);
            let generated = TextGenerator::generate_tokens_paged(
                &mut model,
                &store,
                &prompt_tokens,
                &GenerationConfig {
                    max_new_tokens: args.max_new_tokens,
                    temperature: args.temperature,
                    top_k: args.top_k,
                    top_p: args.top_p,
                },
            )
            .map_err(anyhow::Error::msg)?;
            println!(
                "Execution Engine:       Verified paged tensor store ({})",
                dir.display()
            );
            println!("\nGenerated Output:\n{}", tokenizer.decode(&generated));
            return Ok(());
        }

        if args.split_mode == SplitMode::Row {
            anyhow::ensure!(
                args.tokenizer == "byte",
                "row-parallel generation currently supports --tokenizer byte"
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
            let tokenizer = ByteTokenizer;
            let prompt_tokens = tokenizer.encode(&args.prompt);
            let generated = TextGenerator::generate_tokens_row_parallel(
                &model,
                &fractions,
                &prompt_tokens,
                &GenerationConfig {
                    max_new_tokens: args.max_new_tokens,
                    temperature: args.temperature,
                    top_k: args.top_k,
                    top_p: args.top_p,
                },
            )
            .map_err(anyhow::Error::msg)?;
            println!("Execution Engine:       Row-parallel CPU all-reduce ({fractions:?})");
            println!("\nGenerated Output:\n{}", tokenizer.decode(&generated));
            return Ok(());
        }

        // Probe for local GPU compute engine
        let gpu_opt = match if args.main_gpu == 0 {
            zigma_core::compute::WgpuEngine::new().await
        } else {
            zigma_core::compute::WgpuEngine::new_with_adapter_index(args.main_gpu).await
        } {
            Ok(mut engine) => {
                engine.custom_kernels = args.kernel_backend == "custom";
                engine.compare_kernels = args.compare_kernels;
                println!(
                    "Execution Engine:       Hardware GPU ({}, Backend: {}) + KV-Cache",
                    engine.adapter_info.name, engine.adapter_info.backend
                );
                Some(engine)
            }
            Err(e) => {
                if args.kernel_backend == "custom" {
                    anyhow::bail!("Explicit custom inference requires a working GPU: {e}");
                }
                println!(
                    "Execution Engine:       CPU SIMD + KV-Cache (GPU fallback: {})",
                    e
                );
                None
            }
        };

        println!(
            "--------------------------------------------------------------------------------"
        );

        let generator = TextGenerator::new(&model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: args.max_new_tokens,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
        };

        let generated_text = if args.tokenizer == "bpe" || model.config.vocab_size == 50257 {
            let bpe = BpeTokenizer::new_gpt2()?;
            if let Some(ref gpu) = gpu_opt {
                match generate_gpu_text(
                    &generator,
                    &args.prompt,
                    &bpe,
                    &gen_cfg,
                    gpu,
                    args.stream_generation,
                )
                .await
                {
                    Ok(t) => t,
                    Err(e) => {
                        if args.kernel_backend == "custom" {
                            return Err(e.into());
                        }
                        eprintln!(
                            "[GPU INFERENCE WARNING] GPU error: {}. Falling back to CPU KV-Cache.",
                            e
                        );
                        generate_cpu_text(
                            &generator,
                            &args.prompt,
                            &bpe,
                            &gen_cfg,
                            args.stream_generation,
                        )
                    }
                }
            } else {
                generate_cpu_text(
                    &generator,
                    &args.prompt,
                    &bpe,
                    &gen_cfg,
                    args.stream_generation,
                )
            }
        } else if args.tokenizer == "char" {
            let vocab_path = args
                .vocab_file
                .clone()
                .unwrap_or_else(|| PathBuf::from("data/shakespeare_vocab.json"));
            if vocab_path.exists() {
                let char_tok = CharTokenizer::from_file(&vocab_path)?;
                if let Some(ref gpu) = gpu_opt {
                    match generate_gpu_text(
                        &generator,
                        &args.prompt,
                        &char_tok,
                        &gen_cfg,
                        gpu,
                        args.stream_generation,
                    )
                    .await
                    {
                        Ok(t) => t,
                        Err(e) => {
                            if args.kernel_backend == "custom" {
                                return Err(e.into());
                            }
                            eprintln!("[GPU INFERENCE WARNING] GPU error: {}. Falling back to CPU KV-Cache.", e);
                            generate_cpu_text(
                                &generator,
                                &args.prompt,
                                &char_tok,
                                &gen_cfg,
                                args.stream_generation,
                            )
                        }
                    }
                } else {
                    generate_cpu_text(
                        &generator,
                        &args.prompt,
                        &char_tok,
                        &gen_cfg,
                        args.stream_generation,
                    )
                }
            } else {
                let byte_tok = ByteTokenizer;
                if let Some(ref gpu) = gpu_opt {
                    match generate_gpu_text(
                        &generator,
                        &args.prompt,
                        &byte_tok,
                        &gen_cfg,
                        gpu,
                        args.stream_generation,
                    )
                    .await
                    {
                        Ok(t) => t,
                        Err(e) => {
                            if args.kernel_backend == "custom" {
                                return Err(e.into());
                            }
                            eprintln!("[GPU INFERENCE WARNING] GPU error: {}. Falling back to CPU KV-Cache.", e);
                            generate_cpu_text(
                                &generator,
                                &args.prompt,
                                &byte_tok,
                                &gen_cfg,
                                args.stream_generation,
                            )
                        }
                    }
                } else {
                    generate_cpu_text(
                        &generator,
                        &args.prompt,
                        &byte_tok,
                        &gen_cfg,
                        args.stream_generation,
                    )
                }
            }
        } else {
            let byte_tok = ByteTokenizer;
            if let Some(ref gpu) = gpu_opt {
                match generate_gpu_text(
                    &generator,
                    &args.prompt,
                    &byte_tok,
                    &gen_cfg,
                    gpu,
                    args.stream_generation,
                )
                .await
                {
                    Ok(t) => t,
                    Err(e) => {
                        if args.kernel_backend == "custom" {
                            return Err(e.into());
                        }
                        eprintln!(
                            "[GPU INFERENCE WARNING] GPU error: {}. Falling back to CPU KV-Cache.",
                            e
                        );
                        generate_cpu_text(
                            &generator,
                            &args.prompt,
                            &byte_tok,
                            &gen_cfg,
                            args.stream_generation,
                        )
                    }
                }
            } else {
                generate_cpu_text(
                    &generator,
                    &args.prompt,
                    &byte_tok,
                    &gen_cfg,
                    args.stream_generation,
                )
            }
        };
        println!("\nGenerated Output:\n{}", generated_text);
        println!(
            "================================================================================"
        );
        return Ok(());
    }

    if args.cubecl_probe {
        use zigma_core::compute::cubecl::{portable_kernels, wgsl};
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

        let ckpt_dir = args
            .checkpoint_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("./checkpoints"));
        let train_cfg = TrainerConfig {
            backend: args.training_backend.clone(),
            max_steps: args.steps,
            checkpoint_interval_steps: args.checkpoint_interval,
            seq_len: args.seq_len,
            gradient_accumulation_steps: args.micro_batches,
            ..Default::default()
        };
        anyhow::ensure!(
            args.resume.is_none() || args.lora_patches.is_none(),
            "--lora-patches cannot be combined with exact --resume; use --warm-start"
        );
        let lora_patches = args
            .lora_patches
            .as_ref()
            .map(load_lora_patches)
            .transpose()?;

        if args.data.is_none() {
            if let Some(resume_path) = args.resume.as_ref() {
                let checkpoint = CheckpointManager::load(resume_path)?;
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

        // Determine vocabulary size
        let vocab_size = if let Some(ref path) = args.resume {
            let snapshot = CheckpointManager::load(path)?;
            anyhow::ensure!(
                args.vocab_size
                    .is_none_or(|v| v == snapshot.config.vocab_size),
                "Resume vocabulary differs from checkpoint"
            );
            snapshot.config.vocab_size
        } else if let Some(v) = args.vocab_size {
            v
        } else if args.tokenizer == "bpe" || args.model_size == "15m-bpe" {
            50257
        } else if let Some(ref vf) = args.vocab_file {
            if let Ok(tok) = CharTokenizer::from_file(vf) {
                tok.vocab_size()
            } else {
                256
            }
        } else if args.data.is_some() {
            256
        } else {
            1000
        };

        let mut dataset: Box<dyn TokenStream> = if let Some(ref data_path) = args.data {
            let metadata = std::fs::metadata(data_path)?;
            let file_size_bytes = metadata.len();
            let file_size_mb = (file_size_bytes as f64) / 1_000_000.0;
            let file_size_mib = (file_size_bytes as f64) / (1024.0 * 1024.0);
            let is_binary = data_path.extension().and_then(|e| e.to_str()) == Some("bin");
            if is_binary {
                println!(
                    "Dataset Source:         BinaryTokenStream ({})",
                    data_path.display()
                );
                println!(
                    "Dataset Size:           {} bytes ({:.2} MB / {:.2} MiB)",
                    file_size_bytes, file_size_mb, file_size_mib
                );
                println!(
                    "Tokenization Scheme:    Pre-tokenized binary (vocab_size: {})",
                    vocab_size
                );
                Box::new(BinaryTokenStream::open(data_path, vocab_size)?)
            } else {
                println!(
                    "Dataset Source:         FileTokenStream ({})",
                    data_path.display()
                );
                println!(
                    "Dataset Size:           {} bytes ({:.2} MB / {:.2} MiB)",
                    file_size_bytes, file_size_mb, file_size_mib
                );
                println!(
                    "Tokenization Scheme:    Byte-level streaming (vocab_size: {})",
                    vocab_size
                );
                Box::new(FileTokenStream::open(data_path, vocab_size)?)
            }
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
                let is_binary = val_path.extension().and_then(|e| e.to_str()) == Some("bin");
                Some(if is_binary {
                    Box::new(BinaryTokenStream::open(val_path, vocab_size)?) as Box<dyn TokenStream>
                } else {
                    Box::new(FileTokenStream::open(val_path, vocab_size)?) as Box<dyn TokenStream>
                })
            } else {
                None
            };

        let mut trainer = if let Some(ref resume_path) = args.resume {
            println!("Resuming from checkpoint: {}", resume_path.display());
            Trainer::resume_from(resume_path, train_cfg, &ckpt_dir)?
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
            model_cfg.max_seq_len = args.seq_len;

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
                // RoPE has no learned position table to resize when extending context.
                snapshot.config.max_seq_len = snapshot.config.max_seq_len.max(args.seq_len);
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

        let tokens_per_step = args
            .batch_size
            .saturating_mul(args.micro_batches)
            .saturating_mul(trainer.config.seq_len) as u64;
        let mut telemetry_sink =
            CliTelemetrySink::start(&args, &ckpt_dir, trainer.config.max_steps, tokens_per_step);

        if let Some(ref arch_addr) = args.arch_worker {
            anyhow::ensure!(
                args.split_mode == SplitMode::Layer,
                "distributed pipeline execution currently supports only layer plans; row/tensor plans remain offline planner artifacts"
            );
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
                .init_session_state(
                    "zigma-training-session",
                    &trainer.model.config,
                    dist_spec.stage_split_layer,
                    dist_spec.total_layers,
                    trainer.config.learning_rate,
                    trainer.config.weight_decay,
                    Some(&initial_worker_weights),
                    trainer.worker_snapshot.as_ref(),
                    &trainer.config,
                )
                .await?;
            println!(
                "[ZIGMA CLUSTER] Worker Handshake: {} (Backend: {}, Allocated Layers: {})",
                init_resp.message, init_resp.backend, init_resp.allocated_layers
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
            let mut last_loss = trainer.last_loss;
            // Seek dataset if resuming
            if trainer.initial_dataset_cursor > 0 && dataset.cursor() == 0 {
                dataset.seek(trainer.initial_dataset_cursor)?;
            }

            while trainer.step < trainer.config.max_steps {
                let step_started = std::time::Instant::now();
                if trainer.pause_flag.load(std::sync::atomic::Ordering::SeqCst) {
                    let ckpt_path = save_distributed(
                        &mut trainer,
                        &mut client,
                        dataset.cursor(),
                        last_loss,
                        args.keep_checkpoints,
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
                // Keep a two-entry pipeline window.  After warm-up, coordinator stage-1
                // forward work and the oldest worker stage-2 backward RPC alternate instead
                // of queuing every forward and creating a full pipeline bubble.
                let mut pending_micro_batches = std::collections::VecDeque::with_capacity(2);
                let mut rpc_elapsed_ms = 0.0f64;
                let mut boundary_bytes = 0usize;
                let hidden_dim = trainer.model.config.d_model;
                for _ in 0..micro_batches {
                    let (inputs, targets) = match dataset.next_batch(trainer.config.seq_len) {
                        Some(b) => b,
                        None => anyhow::bail!("Dataset exhausted or shorter than a sequence"),
                    };
                    zigma_core::training::autodiff::validate_batch(
                        &trainer.model.config,
                        &inputs,
                        &targets,
                    )
                    .map_err(anyhow::Error::msg)?;
                    let device = if trainer.config.backend == "wgpu" {
                        zigma_core::burn::tensor::Device::wgpu(Default::default())
                    } else {
                        zigma_core::burn::tensor::Device::flex()
                    };
                    let graph = zigma_core::training::autodiff::DifferentiableModel::new(
                        &trainer.model.config,
                        &trainer.model.export_weights(),
                        device,
                    )
                    .map_err(anyhow::Error::msg)?;
                    let hidden =
                        graph.layers(graph.embeddings(&inputs), 0, dist_spec.stage_split_layer);
                    let boundary = zigma_core::training::autodiff::values(hidden.clone())
                        .map_err(anyhow::Error::msg)?;
                    boundary_bytes =
                        boundary_bytes.saturating_add(boundary.len() * std::mem::size_of::<f32>());
                    // Send forward boundary activations without committing the
                    // worker update. Cloned tonic channels let the next
                    // coordinator forward pass overlap this RPC's transport
                    // and worker execution.
                    let mut rpc_client = client.clone();
                    let rpc_step = trainer.step as u64;
                    let input_len = inputs.len();
                    let rpc_started = std::time::Instant::now();
                    let rpc_handle = tokio::spawn(async move {
                        rpc_client
                            .step_pipeline(
                                "zigma-training-session",
                                rpc_step,
                                input_len,
                                hidden_dim,
                                boundary,
                                targets,
                                false,
                            )
                            .await
                    });
                    pending_micro_batches.push_back((
                        graph,
                        hidden,
                        input_len,
                        rpc_started,
                        rpc_handle,
                    ));
                    if pending_micro_batches.len() < 2 {
                        continue;
                    }

                    let (graph, hidden, input_len, rpc_started, rpc_handle) = pending_micro_batches
                        .pop_front()
                        .expect("pipeline window contains a micro-batch");
                    let (loss, grad_activations) = rpc_handle
                        .await
                        .map_err(|error| anyhow::anyhow!("worker RPC task failed: {error}"))??;
                    rpc_elapsed_ms += rpc_started.elapsed().as_secs_f64() * 1000.0;
                    accumulated_loss += loss;
                    if grad_activations.len() != input_len * trainer.model.config.d_model
                        || !loss.is_finite()
                        || grad_activations.iter().any(|v| !v.is_finite())
                    {
                        anyhow::bail!(
                            "Invalid worker response; restore the last complete checkpoint"
                        );
                    }
                    let upstream =
                        graph.tensor(&grad_activations, input_len, trainer.model.config.d_model);
                    let gradients = graph
                        .gradients((hidden * upstream).sum())
                        .map_err(anyhow::Error::msg)?;
                    drop(graph);
                    for (name, gradient) in gradients {
                        let entry = accumulated_gradients
                            .entry(name)
                            .or_insert_with(|| vec![0.0; gradient.len()]);
                        for (sum, value) in entry.iter_mut().zip(gradient) {
                            *sum += value;
                        }
                    }
                }
                while let Some((graph, hidden, input_len, rpc_started, rpc_handle)) =
                    pending_micro_batches.pop_front()
                {
                    let (loss, grad_activations) = rpc_handle
                        .await
                        .map_err(|error| anyhow::anyhow!("worker RPC task failed: {error}"))??;
                    rpc_elapsed_ms += rpc_started.elapsed().as_secs_f64() * 1000.0;
                    accumulated_loss += loss;
                    if grad_activations.len() != input_len * trainer.model.config.d_model
                        || !loss.is_finite()
                        || grad_activations.iter().any(|v| !v.is_finite())
                    {
                        anyhow::bail!(
                            "Invalid worker response; restore the last complete checkpoint"
                        );
                    }
                    let upstream =
                        graph.tensor(&grad_activations, input_len, trainer.model.config.d_model);
                    let gradients = graph
                        .gradients((hidden * upstream).sum())
                        .map_err(anyhow::Error::msg)?;
                    drop(graph);
                    for (name, gradient) in gradients {
                        let entry = accumulated_gradients
                            .entry(name)
                            .or_insert_with(|| vec![0.0; gradient.len()]);
                        for (sum, value) in entry.iter_mut().zip(gradient) {
                            *sum += value;
                        }
                    }
                }
                let commit = client
                    .commit_pipeline_gradients("zigma-training-session", trainer.step as u64)
                    .await?;
                anyhow::ensure!(commit.success, "worker refused accumulated gradient commit");
                last_loss = accumulated_loss / micro_batches as f32;
                trainer.last_loss = last_loss;
                let gradient_norm = accumulated_gradients
                    .values()
                    .flat_map(|values| values.iter())
                    .map(|value| f64::from(*value) * f64::from(*value))
                    .sum::<f64>()
                    .sqrt();
                for gradient in accumulated_gradients.values_mut() {
                    for value in gradient {
                        *value /= micro_batches as f32;
                    }
                }
                let mut weights = trainer.model.export_weights();
                zigma_core::training::autodiff::adamw(
                    &mut weights,
                    &accumulated_gradients,
                    &mut trainer.optimizer_m,
                    &mut trainer.optimizer_v,
                    &trainer.config,
                    trainer.step,
                )
                .map_err(anyhow::Error::msg)?;
                trainer.model.load_weights(&weights);
                trainer.step += 1;
                let step_time = step_started.elapsed().as_secs_f64();
                let tok_per_sec = if step_time > 0.0 {
                    (micro_batches * trainer.config.seq_len) as f64 / step_time
                } else {
                    0.0
                };
                let boundary_kib = boundary_bytes as f64 / 1024.0;
                let rpc_ms = rpc_elapsed_ms / micro_batches.max(1) as f64;
                let mut step_val_loss = None;
                if args.eval_interval > 0 && trainer.step.is_multiple_of(args.eval_interval) {
                    if let Some(validation_stream) = validation.as_deref_mut() {
                        let validation_loss = evaluate_distributed(
                            DistributedEvalSpec {
                                model: &trainer.model,
                                seq_len: trainer.config.seq_len,
                                backend: &trainer.config.backend,
                                stage_split_layer: dist_spec.stage_split_layer,
                                step: trainer.step as u64,
                            },
                            validation_stream,
                            args.eval_steps,
                            &mut client,
                        )
                        .await?;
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
                        args.keep_checkpoints,
                    )
                    .await?;
                    println!("Checkpoint persisted: {}", path.display());
                }
            }

            save_distributed(
                &mut trainer,
                &mut client,
                dataset.cursor(),
                last_loss,
                args.keep_checkpoints,
            )
            .await?;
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
        let exit_status = trainer.train_with_validation_and_telemetry(
            &mut dataset,
            validation.as_deref_mut(),
            args.eval_interval,
            args.eval_steps,
            |telemetry| {
                telemetry_sink.record_step(StepTelemetryInput {
                    step: telemetry.step,
                    max_steps: args.steps,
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
                        args.steps,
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
        let mut cfg = Config::load(Some(config_path))?;
        cfg.split_mode = args.split_mode;
        if let Some(mode) = args.lora_apply_mode {
            cfg.lora_apply_mode = Some(mode);
        }
        if let Some(ts) = args.tensor_split {
            cfg.tensor_split = Some(ts);
        }
        cfg.main_gpu = args.main_gpu;
        cfg.auto_fit = args.auto_fit;
        if let Some(dir) = args.offload_dir {
            cfg.offload_dir = Some(dir);
        }

        let scheduler = Scheduler::new(cfg).await?;
        let grpc = GrpcServer {
            scheduler: std::sync::Arc::new(scheduler),
        };

        tracing::info!("Binding Zigma generation service to [::1]:50051...");
        Server::builder()
            .add_service(zgeneration::generation_service_server::GenerationServiceServer::new(grpc))
            .serve("[::1]:50051".parse()?)
            .await?;
    }

    Ok(())
}

fn generate_cpu_text<T: Tokenizer>(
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

async fn generate_gpu_text<T: Tokenizer>(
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
        let required_mbps = topology.min_bandwidth_gbps * 1_000.0;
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
    backend: &'a str,
    stage_split_layer: usize,
    step: u64,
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
                .ok_or_else(|| anyhow::anyhow!("validation dataset exhausted unexpectedly"))?;
            zigma_core::training::autodiff::validate_batch(&spec.model.config, &inputs, &targets)
                .map_err(anyhow::Error::msg)?;
            let device = if spec.backend == "wgpu" {
                zigma_core::burn::tensor::Device::wgpu(Default::default())
            } else {
                zigma_core::burn::tensor::Device::flex()
            };
            let boundary = {
                let graph = zigma_core::training::autodiff::DifferentiableModel::new(
                    &spec.model.config,
                    &spec.model.export_weights(),
                    device.clone(),
                )
                .map_err(anyhow::Error::msg)?;
                let hidden = graph.layers(graph.embeddings(&inputs), 0, spec.stage_split_layer);
                zigma_core::training::autodiff::values(hidden).map_err(anyhow::Error::msg)?
            };
            let _ = device.sync();
            device.memory_cleanup();
            let loss = client
                .evaluate_pipeline(
                    "zigma-training-session",
                    spec.step,
                    inputs.len(),
                    spec.model.config.d_model,
                    boundary,
                    targets,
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
    active: bool,
}

impl CliTelemetrySink {
    fn start(
        args: &Args,
        ckpt_dir: &std::path::Path,
        max_steps: usize,
        tokens_per_step: u64,
    ) -> Self {
        let argv: Vec<String> = std::env::args().collect();
        let registry = match RunRegistryWriter::start(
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

        let run_id = format!("run_{}_{}", std::process::id(), zigma_core::db::now_ms());
        let db = match ZirconDb::open_default() {
            Ok(db) => {
                let row = RunRow {
                    run_id: run_id.clone(),
                    pid: std::process::id(),
                    source: "cli".into(),
                    status: "running".into(),
                    preset: args.model_size.clone(),
                    backend: args.training_backend.clone(),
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
            active: true,
        }
    }

    fn record_step(&mut self, input: StepTelemetryInput) {
        if let Some(ref mut reg) = self.registry {
            let _ = reg.append_telemetry(&TelemetryRecord {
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
                vram_bytes: 0,
                timestamp_unix_ms: zigma_core::training::unix_timestamp_ms(),
            });
        }
        if let Some(ref db) = self.db {
            let _ = db.insert_metric(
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
                    vram_gib: 0.0,
                },
            );
        }
    }

    fn finish(&mut self, registry_status: &str, db_status: &str, step: usize) {
        if let Some(ref mut reg) = self.registry {
            let _ = reg.set_status(registry_status, step);
        }
        if let Some(ref db) = self.db {
            let _ = db.update_run_status(&self.run_id, db_status);
        }
        self.active = false;
    }
}

impl Drop for CliTelemetrySink {
    fn drop(&mut self) {
        if self.active {
            if let Some(ref db) = self.db {
                let _ = db.update_run_status(&self.run_id, "stopped");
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

#[cfg(test)]
mod tests {
    use super::{error_metrics, validate_plan_link_budget};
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
        assert!(validate_plan_link_budget(&plan, 1_100.0, 1.0).is_ok());
    }
}

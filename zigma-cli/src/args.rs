use clap::{ArgGroup, Parser, Subcommand};
use std::path::PathBuf;
use zigma_core::compute::{LoraApplyMode, SplitMode};

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliSubcommand {
    /// Manage recurring and time-windowed scheduled agent tasks
    Schedule(ScheduleArgs),
    /// Zigma Agent subcommands (e.g. `agent schedule ...`)
    Agent(AgentArgs),
}

#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct AgentArgs {
    #[command(subcommand)]
    pub(crate) command: AgentSubcommand,
}

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentSubcommand {
    /// Manage recurring and time-windowed scheduled agent tasks
    Schedule(ScheduleArgs),
}

#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScheduleArgs {
    #[command(subcommand)]
    pub(crate) command: ScheduleCommand,
}

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub(crate) enum ScheduleCommand {
    /// Add a built-in preset scheduled task
    Add {
        /// Built-in preset name (e.g. ClusterProbeAndPlan, GovernanceDriftAudit, NightShiftTrainingWindow, DatasetHygieneAndPiiScrub, GoldenTrajectoryEval)
        #[arg(long, value_name = "PRESET")]
        preset: String,
        /// Recurrence cadence: interval (`every:15m`), 5-field UTC cron (`0 * * * *`), or window (`window:22:00-06:00@15m`)
        #[arg(long, value_name = "CADENCE")]
        cadence: String,
        /// Optional daily UTC active window (`HH:MM-HH:MM`, e.g. `22:00-06:00`)
        #[arg(long, value_name = "START-END")]
        window: Option<String>,
        /// Token/cost budget cap for Denial-of-Wallet circuit breaker gating (default: 50000)
        #[arg(long, default_value_t = 50_000, value_name = "LIMIT")]
        budget: u64,
        /// Optional human-readable display name
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Optional explicit task_id (defaults to a slug derived from the preset)
        #[arg(long, value_name = "ID")]
        task_id: Option<String>,
        /// Optional JSON configuration payload for the preset
        #[arg(long, value_name = "JSON")]
        payload: Option<String>,
    },
    /// Add a custom prompt-driven scheduled agent task
    AddCustom {
        /// Display title for the scheduled task
        #[arg(long, value_name = "TITLE")]
        name: String,
        /// Recurrence cadence: interval (`every:30m`), 5-field UTC cron (`0 9 * * 1-5`), or window (`window:09:00-17:00@30m`)
        #[arg(long, value_name = "CADENCE")]
        cadence: String,
        /// Prompt text executed on each scheduled trigger
        #[arg(long, value_name = "TEXT")]
        prompt: String,
        /// Optional daily UTC active window (`HH:MM-HH:MM`)
        #[arg(long, value_name = "START-END")]
        window: Option<String>,
        /// Token/cost budget cap (default: 50000)
        #[arg(long, default_value_t = 50_000, value_name = "LIMIT")]
        budget: u64,
        /// Optional explicit task_id
        #[arg(long, value_name = "ID")]
        task_id: Option<String>,
    },
    /// Display a formatted status table of all scheduled tasks
    List,
    /// Immediately execute one scheduled task for manual verification / dry-run
    RunNow {
        /// Persisted scheduled task_id to execute immediately
        #[arg(value_name = "TASK_ID")]
        task_id: String,
    },
    /// Enable or disable a scheduled task
    #[command(group(
        ArgGroup::new("toggle_state")
            .required(true)
            .args(["enable", "disable"])
    ))]
    Toggle {
        /// Persisted scheduled task_id to update
        #[arg(value_name = "TASK_ID")]
        task_id: String,
        /// Enable the scheduled task
        #[arg(long, conflicts_with = "disable")]
        enable: bool,
        /// Disable the scheduled task
        #[arg(long, conflicts_with = "enable")]
        disable: bool,
    },
    /// Seed the 5 recommended operational preset schedules idempotently
    SeedDefaults,
}

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Zigma Native AI Execution Engine & Scheduler"
)]
pub(crate) struct Args {
    /// Optional subcommand (e.g. `schedule ...` or `agent schedule ...`)
    #[command(subcommand)]
    pub(crate) command: Option<CliSubcommand>,
    /// Inference execution backend: unified custom WGSL IR (default) or CPU fallback.
    #[arg(long, default_value="custom", value_parser=["custom","wgsl","cpu","existing"])]
    pub(crate) kernel_backend: String,
    /// Compare GPU inference outputs against the CPU reference.
    #[arg(long)]
    pub(crate) compare_kernels: bool,
    /// Workgroup tile edge for custom GEMM probes (16 or 32).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    pub(crate) kernel_tile: u32,
    /// Workgroup tile edge for --cubecl-probe FlashAttention score probes (16 or 32; unused by --generate).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    pub(crate) attention_tile: u32,
    /// Include the validated generated WGSL source in `--cubecl-probe` output.
    #[arg(long)]
    pub(crate) dump_wgsl: bool,
    /// Training backend: Burn Flex CPU, Burn WGPU, or native Metal/CUDA with fused FlashAttention-2.
    #[arg(long, default_value="cpu", value_parser=["cpu","wgpu","metal","native-cuda"])]
    pub(crate) training_backend: String,
    /// Reproducible initialization seed.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
    /// Explicitly labeled two-GPU planning example.
    #[arg(long)]
    pub(crate) example_plan: bool,
    /// JSON model metadata, adapter memory budgets, and optional topology/offload assumptions.
    #[arg(long)]
    pub(crate) plan_input: Option<PathBuf>,

    /// Load a previously generated executable planner artifact before training.
    #[arg(long, value_name = "PLAN")]
    pub(crate) from_plan: Option<PathBuf>,

    /// Persist the computed planner artifact as JSON.
    #[arg(long, value_name = "PLAN")]
    pub(crate) plan_output: Option<PathBuf>,
    /// Start a new optimizer from checkpoint weights (including legacy checkpoints).
    #[arg(long)]
    pub(crate) warm_start: Option<PathBuf>,

    /// Optional path to a TOML config file
    #[arg(long, value_name = "FILE")]
    pub(crate) config: Option<PathBuf>,

    /// Multi-GPU execution partitioning mode: 'layer' (sequential blocks across VRAM)
    /// or 'row' (tensor-parallel matmul slices over high-speed interconnects).
    #[arg(long, value_enum, default_value_t = SplitMode::Layer)]
    pub(crate) split_mode: SplitMode,

    /// Explicit coordinator/worker boundary for distributed layer execution.
    /// For a 12-layer model, `--stage-split-layer 3` assigns layers 0..3 to
    /// the coordinator and layers 3..12 to the worker. Use with --warm-start
    /// when changing an existing checkpoint's topology.
    #[arg(long, value_name = "LAYER")]
    pub(crate) stage_split_layer: Option<usize>,

    /// LoRA weight application mode: 'immediately' (in-place static patching)
    /// or 'runtime' (dynamic activation addition). Under '--split-mode row',
    /// defaults to runtime evaluation; immediate mode emits a warning and skips split tensors.
    #[arg(long, value_enum)]
    pub(crate) lora_apply_mode: Option<LoraApplyMode>,

    /// Comma-separated proportional fractions for tensor-split sharding across GPUs (e.g. "1,1" or "3,1").
    #[arg(long, value_delimiter = ',')]
    pub(crate) tensor_split: Option<Vec<f64>>,

    /// Primary GPU device index for non-layer parameter storage (default: 0).
    #[arg(long, default_value_t = 0)]
    pub(crate) main_gpu: usize,

    /// Path to a LoRA adapter safetensors file to inspect or apply.
    #[arg(long, value_name = "LORA_FILE")]
    pub(crate) lora: Option<String>,

    /// JSON file containing materialized LoraPatch entries to apply to model weights.
    #[arg(long, value_name = "PATCHES_JSON")]
    pub(crate) lora_patches: Option<PathBuf>,

    /// Automatically determine parameter placement across GPU VRAM, Host RAM, and Disk Offload
    /// following strict allocation priority (diffusion -> te -> vae) and memory reserve buffers.
    #[arg(long)]
    pub(crate) auto_fit: bool,

    /// Directory for disk offload paging when parameters exceed VRAM and Host RAM capacity.
    #[arg(long, value_name = "DIR")]
    pub(crate) offload_dir: Option<PathBuf>,

    /// Use a verified page-backed tensor store for byte-token CPU generation.
    #[arg(long, value_name = "DIR")]
    pub(crate) paged_weights_dir: Option<PathBuf>,

    /// Dry-run multi-GPU memory buffer accounting and execution plan formulation, then exit.
    #[arg(long)]
    pub(crate) dry_run_plan: bool,

    /// Probe and verify the CubeCL polymorphic compute pipeline (PTX & SPIR-V), then exit.
    #[arg(long)]
    pub(crate) cubecl_probe: bool,

    /// Path to a text corpus or binary token file for training data (e.g. corpus.txt or train.bin)
    #[arg(long, value_name = "FILE")]
    pub(crate) data: Option<PathBuf>,

    /// Path to JSONL chat/instruction dataset for assistant-masked distributed SFT
    #[arg(long, value_name = "FILE")]
    pub(crate) sft_jsonl: Option<PathBuf>,

    /// Scan and display all discovered training datasets in the specified directory (defaults to ./data)
    #[arg(long, value_name = "DIR")]
    pub(crate) scan_datasets: Option<Option<PathBuf>>,

    /// Tokenize a text or JSONL dataset into a pre-tokenized u16 binary dataset (.bin)
    #[arg(long, value_name = "FILE")]
    pub(crate) tokenize_dataset: Option<PathBuf>,

    /// Destination binary output path for --tokenize-dataset (defaults to <input>_train.bin)
    #[arg(long, value_name = "FILE")]
    pub(crate) tokenize_output: Option<PathBuf>,

    /// Offload --tokenize-dataset to a remote Zigma worker node over gRPC (e.g. http://127.0.0.1:50052)
    #[arg(long, value_name = "URL")]
    pub(crate) tokenizer_worker: Option<String>,

    /// Offload --generate text inference to a remote Zigma worker node over gRPC (e.g. http://127.0.0.1:50052 for Pixel 10 Pro)
    #[arg(long, value_name = "URL")]
    pub(crate) inference_worker: Option<String>,

    /// Split a dataset into train and validation sets (e.g. --split-dataset data/corpus.txt --split-ratio 0.95)
    #[arg(long, value_name = "FILE")]
    pub(crate) split_dataset: Option<PathBuf>,

    /// Train split fraction between 0.0 and 1.0 (default: 0.95)
    #[arg(long, default_value_t = 0.95)]
    pub(crate) split_ratio: f64,

    /// Extract clean training text from a JSONL instruction/conversation dataset
    #[arg(long, value_name = "FILE")]
    pub(crate) extract_jsonl: Option<PathBuf>,

    /// Output path for --extract-jsonl
    #[arg(long, value_name = "FILE")]
    pub(crate) extract_output: Option<PathBuf>,

    /// Validate a pre-tokenized binary dataset (.bin)
    #[arg(long, value_name = "FILE")]
    pub(crate) validate_dataset: Option<PathBuf>,

    /// Held-out text corpus or binary token file for periodic validation.
    #[arg(long, value_name = "FILE")]
    pub(crate) val_data: Option<PathBuf>,

    /// Evaluate the held-out stream every N steps (0 disables periodic evaluation).
    #[arg(long, default_value_t = 0)]
    pub(crate) eval_interval: usize,

    /// Number of validation batches per evaluation.
    #[arg(long, default_value_t = 10)]
    pub(crate) eval_steps: usize,

    /// Vocabulary size (default: 256 for byte, 50257 for BPE, or detected from vocab.json)
    #[arg(long)]
    pub(crate) vocab_size: Option<usize>,

    /// Model architecture scale preset: '50m' (50.6M params / 6GB VRAM), '15m' (14.4M params), '15m-bpe' (14.0M params), 'micro' (127k params), 'default' (1M params)
    #[arg(long, default_value = "micro")]
    pub(crate) model_size: String,

    /// Tokenizer strategy shared by training, VLM, conversion, and inference.
    /// `bpe` keeps legacy behavior; `auto` detects char/Hugging Face artifacts.
    #[arg(
        long,
        default_value = "byte",
        value_parser = [
            "auto",
            "byte",
            "char",
            "bpe",
            "gpt2-bpe",
            "hf",
            "hf-bpe",
            "wordpiece",
            "unigram",
            "wordlevel",
            "corpus-bpe",
            "byte-patch"
        ]
    )]
    pub(crate) tokenizer: String,

    /// Byte-patch layout tag persisted in checkpoints/manifests (requires --tokenizer byte-patch).
    #[arg(
        long,
        default_value = "byte-grid",
        value_parser = ["byte-grid", "patch-pooled"]
    )]
    pub(crate) patch_layout: String,
    /// Byte-patch boundary policy: fixed stride or entropy/boundary-probability threshold hook.
    #[arg(
        long,
        default_value = "fixed-stride",
        value_parser = ["fixed-stride", "entropy-threshold"]
    )]
    pub(crate) patcher: String,
    /// Byte-patch denoising objective (requires --tokenizer byte-patch).
    #[arg(long, default_value="off", value_parser=["off","patch-span","block-byte","noisy-byte","latent-patch"])]
    pub(crate) denoise: String,
    /// Fraction of patches/codepoints masked by masked byte objectives.
    #[arg(long, default_value_t = 0.15)]
    pub(crate) denoise_mask_ratio: f32,
    /// noisy-byte: per-codepoint substitution (typo) probability.
    #[arg(long, default_value_t = 0.05)]
    pub(crate) denoise_typo_prob: f32,
    /// noisy-byte: per-codepoint adjacent swap probability.
    #[arg(long, default_value_t = 0.05)]
    pub(crate) denoise_swap_prob: f32,
    /// noisy-byte: per-codepoint MASK placeholder drop probability (no length change).
    #[arg(long, default_value_t = 0.05)]
    pub(crate) denoise_drop_prob: f32,
    /// latent-patch: Gaussian noise sigma.
    #[arg(long, default_value_t = 0.1)]
    pub(crate) denoise_latent_sigma: f32,
    /// latent-patch: whole-patch embedding dropout probability.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) denoise_latent_dropout: f32,
    /// Supervise only masked positions (`false` keeps clean next-byte supervision too).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) denoise_masked_loss_only: bool,
    /// Deterministic seed for denoising corruption.
    #[arg(long, default_value_t = 1337)]
    pub(crate) denoise_seed: u64,
    /// Maximum byte stride for fixed byte-patch boundaries.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(usize))]
    pub(crate) patch_stride: usize,
    /// Keep patch boundaries on UTF-8 codepoint boundaries.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) patch_utf8_safe: bool,
    /// entropy-threshold patcher score threshold.
    #[arg(long, default_value_t = 0.5)]
    pub(crate) patch_threshold: f32,
    /// entropy-threshold patcher minimum patch length in bytes.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(usize))]
    pub(crate) patch_min: usize,
    /// entropy-threshold patcher maximum patch length in bytes.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(usize))]
    pub(crate) patch_max: usize,
    /// Explicit git revision override for run/checkpoint lineage (no runtime git call).
    #[arg(long, value_name = "SHA")]
    pub(crate) git_sha: Option<String>,

    /// Path to a vocab.json file (for character tokenizer or custom vocabulary)
    #[arg(long, value_name = "FILE")]
    pub(crate) vocab_file: Option<PathBuf>,

    /// Path to a trained tokenizer.json / vocab artifact (alias of --vocab-file for UI & BPE parity)
    #[arg(long, value_name = "FILE")]
    pub(crate) tokenizer_path: Option<PathBuf>,

    /// Train a corpus byte-level BPE tokenizer from --data and save it to --tokenizer-out
    #[arg(long)]
    pub(crate) train_tokenizer: bool,

    /// Maximum vocabulary size when training a corpus BPE tokenizer
    #[arg(long, default_value_t = 8192)]
    pub(crate) tokenizer_vocab: usize,

    /// Destination tokenizer.json path for --train-tokenizer
    #[arg(long, value_name = "FILE")]
    pub(crate) tokenizer_out: Option<PathBuf>,

    /// Pre-tokenize --data using the CorpusBpeTokenizer at --tokenizer-path into a u16 .bin file
    #[arg(long)]
    pub(crate) tokenize_data: bool,

    /// Global gradient L2 norm clipping threshold (0.0 disables clipping)
    #[arg(long, default_value_t = 0.0)]
    pub(crate) grad_clip: f64,

    /// Optimizer learning rate / peak learning rate (default: 3e-4)
    #[arg(long, alias = "lr", default_value_t = 3e-4)]
    pub(crate) learning_rate: f64,

    /// Learning rate schedule for distributed --train: 'constant' (default) or 'cosine'
    #[arg(
        long,
        default_value = "constant",
        value_parser = ["constant", "cosine"]
    )]
    pub(crate) lr_schedule: String,

    /// Minimum learning rate floor for --lr-schedule cosine (default: 0.1 * --learning-rate)
    #[arg(long)]
    pub(crate) min_lr: Option<f64>,

    /// Override model embedding dimension d_model
    #[arg(long)]
    pub(crate) d_model: Option<usize>,

    /// Override number of transformer layers
    #[arg(long)]
    pub(crate) num_layers: Option<usize>,

    /// Override number of attention heads
    #[arg(long)]
    pub(crate) num_heads: Option<usize>,

    /// Override feed-forward hidden dimension d_ff
    #[arg(long)]
    pub(crate) d_ff: Option<usize>,

    /// Training sequence length (context window, default: 64)
    #[arg(long, default_value_t = 64)]
    pub(crate) seq_len: usize,

    /// Training batch size (default: 4)
    #[arg(long, default_value_t = 4)]
    pub(crate) batch_size: usize,

    /// Number of sequences accumulated per optimizer step (micro-batch accumulation).
    #[arg(long, default_value_t = 1)]
    pub(crate) micro_batches: usize,

    /// Initiate from-scratch model training
    #[arg(long)]
    pub(crate) train: bool,

    /// Number of training steps to execute (default: 100)
    #[arg(long, default_value_t = 100)]
    pub(crate) steps: usize,

    /// Checkpoint snapshot interval in steps (default: 500)
    #[arg(long, default_value_t = 500)]
    pub(crate) checkpoint_interval: usize,

    /// Number of latest checkpoints to retain on disk (default: 3, 0 = keep all)
    #[arg(long, default_value_t = 3)]
    pub(crate) keep_checkpoints: usize,

    /// Directory for storing pausable checkpoints (default: ./checkpoints)
    #[arg(long, value_name = "DIR")]
    pub(crate) checkpoint_dir: Option<PathBuf>,

    /// Path to a specific checkpoint to resume training from
    #[arg(long, value_name = "CKPT")]
    pub(crate) resume: Option<PathBuf>,

    /// Allow explicit CLI flags to override checkpointed batch/sequence/optimizer settings on --resume
    #[arg(long)]
    pub(crate) allow_resume_overrides: bool,

    /// Disable automatic last-good checkpoint snapshots when runtime numerical instability trips training
    #[arg(long)]
    pub(crate) no_auto_snapshot_on_failure: bool,

    /// Optional loss-spike circuit breaker multiplier over moving average (0.0 disables spike tripping)
    #[arg(long, default_value_t = 0.0)]
    pub(crate) loss_spike_multiplier: f64,

    /// Merge a distributed checkpoint into a standalone local checkpoint.
    #[arg(long, value_name = "CKPT")]
    pub(crate) reshard_checkpoint: Option<PathBuf>,

    /// Destination directory for --reshard-checkpoint (defaults beside the input).
    #[arg(long, value_name = "DIR")]
    pub(crate) reshard_output: Option<PathBuf>,

    /// Offline function-preserving checkpoint growth (deeper and/or wider).
    #[arg(long)]
    pub(crate) grow_model: bool,

    /// Source checkpoint directory or file for --grow-model.
    #[arg(long = "from", value_name = "CKPT")]
    pub(crate) grow_from: Option<PathBuf>,

    /// Destination directory for the grown checkpoint (--grow-model).
    #[arg(long = "out", value_name = "DIR")]
    pub(crate) grow_out: Option<PathBuf>,

    /// Target number of transformer layers for --grow-model.
    #[arg(long, value_name = "N")]
    pub(crate) target_layers: Option<usize>,

    /// Target d_model for --grow-model (heads grow in lockstep to preserve head_dim/RoPE).
    #[arg(long, value_name = "D")]
    pub(crate) target_d_model: Option<usize>,

    /// Target feed-forward width for --grow-model.
    #[arg(long, value_name = "F")]
    pub(crate) target_d_ff: Option<usize>,

    /// Target attention head count for --grow-model.
    #[arg(long, value_name = "H")]
    pub(crate) target_heads: Option<usize>,

    /// Placement of new identity blocks: interleave, stack, or append-identity.
    #[arg(
        long = "grow-depth-mode",
        default_value = "interleave",
        value_parser = ["interleave", "stack", "append-identity"]
    )]
    pub(crate) grow_depth_mode: String,

    /// Optional symmetric noise added to duplicated/new neurons to break symmetry.
    #[arg(long = "noise-std", default_value_t = 0.0)]
    pub(crate) noise_std: f32,

    /// Verify the grown model against the source on real --data batches.
    #[arg(long)]
    pub(crate) verify: bool,

    /// Number of real batches used by --verify.
    #[arg(long, default_value_t = 4)]
    pub(crate) verify_batches: usize,

    /// Maximum allowed absolute logit difference for --verify.
    #[arg(long, default_value_t = 1e-4)]
    pub(crate) verify_tolerance: f32,

    /// Network address of the remote Arch Linux NVIDIA worker (e.g. http://127.0.0.1:50051)
    #[arg(long, alias = "worker", value_name = "ADDR")]
    pub(crate) arch_worker: Option<String>,

    /// Bearer authentication token for distributed worker RPC (or ZIGMA_RPC_TOKEN env var).
    #[arg(long = "rpc-token", value_name = "TOKEN")]
    pub(crate) rpc_token: Option<String>,

    /// Data type used for distributed pipeline boundary activations/gradients: 'f32', 'fp16', 'bf16', or 'int8'
    #[arg(long, default_value = "fp16", value_parser = ["f32", "fp16", "bf16", "int8"])]
    pub(crate) boundary_dtype: String,

    /// Maximum in-flight pipeline micro-batch depth for distributed training (1..=16)
    #[arg(long, default_value_t = 2)]
    pub(crate) pipeline_depth: usize,

    /// Gradient checkpointing mode for coordinator Stage 1: 'auto', 'on', or 'off'
    #[arg(long, default_value = "auto", value_parser = ["auto", "on", "off"])]
    pub(crate) gradient_checkpointing: String,

    /// Mixed-precision compute mode for coordinator Stage 1: 'fp32' or 'fp16' (Apple Silicon Metal)
    #[arg(long, default_value = "fp32", value_parser = ["fp32", "fp16"])]
    pub(crate) amp: String,

    /// Optional backend override sent to the distributed worker ('auto', 'wgpu', 'cuda', 'native-cuda', 'metal', 'cpu')
    #[arg(long, default_value = "auto", value_parser = ["auto", "wgpu", "cuda", "native-cuda", "metal", "cpu"])]
    pub(crate) worker_backend: String,

    /// Sample text from a trained model checkpoint
    #[arg(long)]
    pub(crate) generate: bool,

    /// Path to a checkpoint directory, or latest file, for --generate or resumption.
    #[arg(long, value_name = "SHA256")]
    pub(crate) expected_data_sha256: Option<String>,

    /// Text prompt to condition generation upon (default: "In the beginning")
    #[arg(long, default_value = "In the beginning")]
    pub(crate) prompt: String,

    /// Path to a specific checkpoint to load for generation (default: latest in checkpoint-dir)
    #[arg(long, value_name = "CKPT")]
    pub(crate) checkpoint: Option<PathBuf>,

    /// Maximum number of new tokens to generate (default: 50)
    #[arg(long, default_value_t = 50)]
    pub(crate) max_new_tokens: usize,
    /// Stream CPU-generated token chunks to stdout as they are sampled.
    #[arg(long)]
    pub(crate) stream_generation: bool,

    /// Sampling temperature (default: 0.8, 0.0 = greedy argmax)
    #[arg(long, default_value_t = 0.8)]
    pub(crate) temperature: f32,

    /// Top-K sampling cutoff (default: 40, 0 = disabled)
    #[arg(long, default_value_t = 40)]
    pub(crate) top_k: usize,

    /// Top-P (nucleus) cumulative probability threshold (default: 0.9, 1.0 = disabled)
    #[arg(long, default_value_t = 0.9)]
    pub(crate) top_p: f32,

    /// CTRL-style repetition penalty for --generate (default: 1.12, 1.0 = disabled)
    #[arg(long, default_value_t = 1.12)]
    pub(crate) repeat_penalty: f32,

    /// Number of recent tokens considered by --repeat-penalty (default: 64, 0 = disabled)
    #[arg(long, default_value_t = 64)]
    pub(crate) repeat_last_n: usize,

    /// Train the Vision-Language Model (ViT + Multimodal Projector + Zigma LLM)
    #[arg(long)]
    pub(crate) train_vision: bool,

    /// Directory of image+caption pairs for VLM training
    #[arg(long, value_name = "DIR")]
    pub(crate) vision_data: Option<PathBuf>,

    /// Optional directory of held-out image+caption pairs for VLM validation
    #[arg(long, value_name = "DIR")]
    pub(crate) val_vision_data: Option<PathBuf>,

    /// Freeze LLM weights during --train-vision (train only vision encoder + multimodal projector)
    #[arg(long)]
    pub(crate) freeze_llm: bool,

    /// Optional learning rate override for vision encoder & projector parameters
    #[arg(long)]
    pub(crate) vision_lr: Option<f64>,

    /// Optional learning rate override for LLM parameters during --train-vision
    #[arg(long)]
    pub(crate) llm_lr: Option<f64>,

    /// Input image edge length (square) for ViT patchification
    #[arg(long, default_value_t = 112)]
    pub(crate) vision_image_size: usize,

    /// Square patch edge length for ViT patch embedding
    #[arg(long, default_value_t = 16)]
    pub(crate) vision_patch_size: usize,

    /// Hidden width of the Vision Transformer encoder
    #[arg(long, default_value_t = 256)]
    pub(crate) vision_dim: usize,

    /// Number of transformer encoder layers in the Vision Transformer
    #[arg(long, default_value_t = 4)]
    pub(crate) vision_layers: usize,

    /// Number of attention heads in the Vision Transformer
    #[arg(long, default_value_t = 4)]
    pub(crate) vision_heads: usize,

    /// Directory of a saved VLM vision checkpoint (vision_meta.json + vision_weights.bin)
    #[arg(long, value_name = "DIR")]
    pub(crate) vision_checkpoint: Option<PathBuf>,

    /// Path to a pretrained OpenAI CLIP vision safetensors file (e.g. ViT-B/16) for frozen vision tower + trainable 2-layer GELU projector
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) clip_vision_model: Option<PathBuf>,

    /// Optional image path for multimodal --generate captioning/answering
    #[arg(long, value_name = "IMAGE")]
    pub(crate) image: Option<PathBuf>,

    /// Train a native Audio-Language Model (frozen Whisper encoder + 2-layer GELU audio projector + Zigma LLM)
    #[arg(long)]
    pub(crate) train_audio: bool,

    /// Audio-text training dataset (directory of <audio>+<stem>.txt or manifest .jsonl)
    #[arg(long, value_name = "PATH")]
    pub(crate) audio_data: Option<PathBuf>,

    /// Optional held-out validation audio dataset for --train-audio
    #[arg(long, value_name = "PATH")]
    pub(crate) val_audio_data: Option<PathBuf>,

    /// Path to pretrained OpenAI Whisper safetensors file (defaults to models/whisper/whisper-base.en/model.safetensors)
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) whisper_audio_model: Option<PathBuf>,

    /// Directory of a saved ALM audio projector checkpoint (audio_meta.json + audio_weights.zbin)
    #[arg(long, value_name = "DIR")]
    pub(crate) audio_checkpoint: Option<PathBuf>,

    /// Optional learning rate override for audio projector parameters during --train-audio
    #[arg(long)]
    pub(crate) audio_lr: Option<f64>,

    /// Temporal average-pooling stride over 50 Hz Whisper encoder frames (default: 8 -> ~6.25 audio tokens/sec)
    #[arg(long, default_value_t = 8)]
    pub(crate) audio_stride: usize,

    /// Optional audio clip path (.wav/.mp3/.m4a) for multimodal --generate audio answering
    #[arg(long, value_name = "AUDIO")]
    pub(crate) audio: Option<PathBuf>,

    /// Train an SD 1.5 Kohya-compatible Diffusion LoRA adapter
    #[arg(long)]
    pub(crate) train_image_lora: bool,

    /// Base diffusion checkpoint (.safetensors) for --train-image-lora
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) base_model: Option<PathBuf>,

    /// Directory of training images (with optional sibling .txt captions) for --train-image-lora
    #[arg(long, value_name = "DIR")]
    pub(crate) image_dir: Option<PathBuf>,

    /// Fallback caption when an image lacks a sibling .txt caption file
    #[arg(long, default_value = "photo")]
    pub(crate) default_caption: String,

    /// Square training resolution for --train-image-lora (multiple of 8)
    #[arg(long, default_value_t = 512)]
    pub(crate) resolution: usize,

    /// LoRA bottleneck rank for --train-image-lora
    #[arg(long, default_value_t = 8)]
    pub(crate) lora_rank: usize,

    /// LoRA scaling alpha for --train-image-lora
    #[arg(long, default_value_t = 8.0)]
    pub(crate) lora_alpha: f32,

    /// Output Kohya .safetensors path for --train-image-lora
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) lora_output: Option<PathBuf>,

    /// Min-SNR gamma weighting for --train-image-lora (0.0 disables Min-SNR weighting)
    #[arg(long, default_value_t = 5.0)]
    pub(crate) min_snr_gamma: f64,

    /// Probability in [0.0, 1.0] of dropping captions to unconditional empty prompt during --train-image-lora
    #[arg(long, default_value_t = 0.0)]
    pub(crate) caption_dropout: f64,

    /// Linear LR warmup steps for --train (--lr-schedule cosine) and --train-image-lora (0 = no warmup / auto for LoRA)
    #[arg(long, default_value_t = 0)]
    pub(crate) warmup_steps: usize,

    /// Randomly horizontal-flip cached VAE latents during --train-image-lora
    #[arg(long)]
    pub(crate) random_flip: bool,

    /// Disable aspect-ratio bucketing and center-crop all images to square --resolution
    #[arg(long)]
    pub(crate) no_aspect_bucketing: bool,

    /// Store frozen LoRA base weights in FP16 and upcast on-the-fly in LoraLinear (saves VRAM)
    #[arg(long)]
    pub(crate) base_storage_f16: bool,

    /// Keep frozen LoRA base weights in FP32 (overrides the default FP16 storage for video LoRA)
    #[arg(long, conflicts_with = "base_storage_f16")]
    pub(crate) no_base_storage_f16: bool,

    /// Generate periodic PNG preview samples every N steps during --train-image-lora (0 disables)
    #[arg(long, default_value_t = 0)]
    pub(crate) preview_interval: usize,

    /// Prompt used when generating periodic --preview-interval validation PNGs
    #[arg(long, value_name = "TEXT")]
    pub(crate) preview_prompt: Option<String>,

    /// Output directory for periodic --preview-interval PNGs
    #[arg(long, value_name = "DIR")]
    pub(crate) preview_dir: Option<PathBuf>,

    /// Opt in to running SDXL LoRA training on CUDA (defaults to Mac M4 / CPU for sm_61 safety)
    #[arg(long)]
    pub(crate) allow_cuda_sdxl: bool,

    /// Train a native from-scratch Flow-Matching DiT text-to-image generator (no SDXL, no LoRA)
    #[arg(long)]
    pub(crate) train_image_scratch: bool,

    /// Generate an image from a saved from-scratch Flow-Matching DiT checkpoint (--checkpoint + --prompt)
    #[arg(long)]
    pub(crate) generate_image_scratch: bool,

    /// Square image size for --train-image-scratch (must be divisible by --scratch-patch-size)
    #[arg(long, default_value_t = 64)]
    pub(crate) scratch_image_size: usize,

    /// Patch size for --train-image-scratch DiT
    #[arg(long, default_value_t = 4)]
    pub(crate) scratch_patch_size: usize,

    /// Hidden dimension for --train-image-scratch DiT
    #[arg(long, default_value_t = 384)]
    pub(crate) scratch_dim: usize,

    /// Transformer depth for --train-image-scratch DiT
    #[arg(long, default_value_t = 8)]
    pub(crate) scratch_layers: usize,

    /// Attention head count for --train-image-scratch DiT
    #[arg(long, default_value_t = 6)]
    pub(crate) scratch_heads: usize,

    /// Text encoder transformer block depth for --train-image-scratch
    #[arg(long, default_value_t = 2)]
    pub(crate) scratch_text_layers: usize,

    /// Latent channel count (> 0 enables ZigmaConvVAE latent space; 0 = raw pixels)
    #[arg(long, default_value_t = 0)]
    pub(crate) scratch_latent_channels: usize,

    /// Spatial downsample factor of ZigmaConvVAE (2, 4, or 8 when latent channels > 0)
    #[arg(long, default_value_t = 4)]
    pub(crate) scratch_vae_downsample: usize,

    /// Pre-training steps for ZigmaConvVAE when --scratch-latent-channels > 0 and no --scratch-vae is provided
    #[arg(long, default_value_t = 800)]
    pub(crate) scratch_vae_steps: usize,

    /// Optional pre-trained vae.safetensors path for --train-image-scratch
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) scratch_vae: Option<PathBuf>,

    /// Classifier-free guidance scale for --generate-image-scratch
    #[arg(long, default_value_t = 3.5)]
    pub(crate) scratch_cfg_scale: f64,

    /// Output PNG path for --generate-image-scratch
    #[arg(long, value_name = "PNG")]
    pub(crate) scratch_out: Option<PathBuf>,

    /// Train a Video / Motion LoRA or Temporal Adapter on video clips (uses --base-model, --lora-output, --lora-rank, ...)
    #[arg(long)]
    pub(crate) train_video_lora: bool,

    /// Generate a neural T2V or latent-anchored I2V video clip (.gif + .mp4) from --base-model + optional --motion-module / --lora-path
    #[arg(long)]
    pub(crate) generate_video: bool,

    /// Generate an LTX-Video 2B (3D-RoPE Flow-Matching DiT) video clip (.gif + .mp4) from --base-model (.safetensors or .gguf)
    #[arg(long)]
    pub(crate) generate_ltx: bool,

    /// Optional T5-XXL GGUF text encoder path for --generate-ltx
    #[arg(long, value_name = "T5_GGUF")]
    pub(crate) ltx_t5: Option<PathBuf>,

    /// Optional separate LTX 3D Causal Video VAE .safetensors path for --generate-ltx
    #[arg(long, value_name = "VAE")]
    pub(crate) ltx_vae: Option<PathBuf>,

    /// Spatiotemporal Guidance (STG) scale for --generate-ltx (0.0 disables STG; 1.0 default)
    #[arg(long, default_value_t = 1.0)]
    pub(crate) ltx_stg: f64,

    /// Output .gif path for --generate-video (a sibling .mp4 is also exported via ffmpeg)
    #[arg(long, value_name = "GIF")]
    pub(crate) video_out: Option<PathBuf>,

    /// Inspect metadata, architecture, and quantization types of a .gguf model file
    #[arg(long, value_name = "GGUF")]
    pub(crate) inspect_gguf: Option<PathBuf>,

    /// Directory of video clips (.mp4/.mov/.webm/.mkv/.gif or frame folders) with sibling .txt captions
    #[arg(long, value_name = "DIR")]
    pub(crate) video_dir: Option<PathBuf>,

    /// Optional pretrained AnimateDiff-style motion module (.safetensors); omit for zero-init temporal adapters
    #[arg(long, value_name = "SAFETENSORS")]
    pub(crate) motion_module: Option<PathBuf>,

    /// Video training target: motion-lora (default), joint-lora, or temporal-adapter
    #[arg(long, default_value = "motion-lora", value_parser = ["motion-lora", "joint-lora", "temporal-adapter"])]
    pub(crate) video_train_target: String,

    /// Frames per training clip for --train-video-lora (2..=64)
    #[arg(long, default_value_t = 8)]
    pub(crate) num_frames: usize,

    /// Source-frame stride when sampling clips for --train-video-lora
    #[arg(long, default_value_t = 2)]
    pub(crate) frame_stride: usize,

    /// Frames per second for video preview GIF export
    #[arg(long, default_value_t = 8)]
    pub(crate) video_fps: u32,

    /// PYoCo shared-noise mixing alpha for correlated temporal noise (0 = independent frames)
    #[arg(long, default_value_t = 1.0)]
    pub(crate) noise_offset_alpha: f64,

    /// Run Zigma Agent live telemetry watchdog & context snapshot on active/recent ZirconDb runs
    #[arg(long)]
    pub(crate) agent_watchdog: bool,

    /// Run Zigma Agent pre-flight config, dataset, Pascal sm_61 / FP16, and worker auth check
    #[arg(long)]
    pub(crate) agent_preflight: bool,

    /// Start an interactive terminal Zigma Agent session connected to ZirconDb and worker endpoints
    #[arg(long)]
    pub(crate) agent_chat: bool,

    /// Specific ZirconDb run_id to target for --agent-watchdog / --agent-chat
    #[arg(long, value_name = "RUN_ID")]
    pub(crate) agent_run_id: Option<String>,

    /// Output structured JSON for --agent-watchdog or --agent-preflight
    #[arg(long)]
    pub(crate) agent_json: bool,

    /// List discovered Agent skills using compact Progressive Disclosure metadata
    #[arg(long)]
    pub(crate) skills_list: bool,

    /// Validate discovered Agent skills and report schema diagnostics
    #[arg(long)]
    pub(crate) skills_validate: bool,

    /// Activate and print full instructions for one validated Agent skill
    #[arg(long, value_name = "SKILL_ID")]
    pub(crate) skill_show: Option<String>,

    /// Serve Zigma's read-only MCP server over stdio (strict JSON-RPC 2.0 on stdout; logs on stderr)
    #[arg(long)]
    pub(crate) mcp_serve_stdio: bool,

    /// Path to workspace MCP server configuration JSON (default: .zigma/mcp.json)
    #[arg(long, value_name = "FILE")]
    pub(crate) mcp_config: Option<PathBuf>,

    /// List tools exposed by configured stdio MCP servers (or built-in read-only server)
    #[arg(long)]
    pub(crate) mcp_list_tools: bool,

    /// Connect to, handshake, and probe one configured stdio MCP server by name
    #[arg(long, value_name = "SERVER_NAME")]
    pub(crate) mcp_test_server: Option<String>,

    /// Invoke one MCP tool (built-in name or namespaced mcp.<server>.<tool>) through GovernedMcpGateway
    #[arg(long, value_name = "TOOL")]
    pub(crate) mcp_call: Option<String>,

    /// JSON arguments object for --mcp-call (default: {})
    #[arg(long, value_name = "JSON")]
    pub(crate) mcp_args: Option<String>,

    /// Explicitly approve a non-read-only or external MCP tool call invoked via --mcp-call
    #[arg(long)]
    pub(crate) mcp_approve: bool,

    /// Serve Zigma's read-only MCP server over Streamable HTTP POST (no deprecated HTTP+SSE)
    #[arg(long)]
    pub(crate) mcp_serve_http: bool,

    /// Bind address for --mcp-serve-http (defaults to loopback 127.0.0.1:8787)
    #[arg(long, default_value = "127.0.0.1:8787", value_name = "ADDR")]
    pub(crate) mcp_http_bind: String,

    /// Endpoint path for --mcp-serve-http
    #[arg(long, default_value = "/mcp", value_name = "PATH")]
    pub(crate) mcp_http_path: String,

    /// Explicitly permit --mcp-serve-http to bind a non-loopback interface
    #[arg(long)]
    pub(crate) mcp_allow_non_loopback: bool,

    /// Allowed HTTP Origin header(s) for --mcp-serve-http (repeatable)
    #[arg(long = "mcp-allowed-origin", value_name = "ORIGIN")]
    pub(crate) mcp_allowed_origins: Vec<String>,

    /// Environment variable name holding an optional Bearer token for Streamable HTTP MCP (never pass raw secrets in argv)
    #[arg(long, value_name = "ENV_VAR")]
    pub(crate) mcp_auth_token_env: Option<String>,
}

impl Args {
    pub(crate) fn effective_tokenizer_path(&self) -> Option<&std::path::Path> {
        self.tokenizer_path
            .as_deref()
            .or(self.vocab_file.as_deref())
    }
}

pub(crate) fn validate_execution_modes(args: &Args) -> anyhow::Result<()> {
    anyhow::ensure!(args.micro_batches > 0, "--micro-batches must be positive");
    anyhow::ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0.0,
        "--learning-rate must be finite and positive"
    );
    anyhow::ensure!(
        !(args.warm_start.is_some() && args.resume.is_some()),
        "Choose --warm-start or --resume"
    );

    let active_modes: Vec<&'static str> = [
        (args.train, "--train"),
        (args.train_vision, "--train-vision"),
        (args.train_audio, "--train-audio"),
        (args.train_image_lora, "--train-image-lora"),
        (args.train_image_scratch, "--train-image-scratch"),
        (args.generate_image_scratch, "--generate-image-scratch"),
        (args.train_video_lora, "--train-video-lora"),
        (args.generate_video, "--generate-video"),
        (args.generate_ltx, "--generate-ltx"),
        (args.agent_watchdog, "--agent-watchdog"),
        (args.agent_preflight, "--agent-preflight"),
        (args.agent_chat, "--agent-chat"),
        (args.skills_list, "--skills-list"),
        (args.skills_validate, "--skills-validate"),
        (args.skill_show.is_some(), "--skill-show"),
        (args.mcp_serve_stdio, "--mcp-serve-stdio"),
        (args.mcp_serve_http, "--mcp-serve-http"),
        (args.mcp_list_tools, "--mcp-list-tools"),
        (args.mcp_test_server.is_some(), "--mcp-test-server"),
        (args.mcp_call.is_some(), "--mcp-call"),
        (args.inspect_gguf.is_some(), "--inspect-gguf"),
        (args.generate, "--generate"),
        (args.cubecl_probe, "--cubecl-probe"),
        (
            args.dry_run_plan || args.example_plan || args.plan_input.is_some(),
            "--dry-run-plan/--example-plan/--plan-input",
        ),
    ]
    .into_iter()
    .filter_map(|(enabled, name)| enabled.then_some(name))
    .collect();
    anyhow::ensure!(
        active_modes.len() <= 1,
        "Choose a single execution mode (conflicting flags: {})",
        active_modes.join(", ")
    );

    if args.reshard_checkpoint.is_some() {
        anyhow::ensure!(
            active_modes.is_empty(),
            "--reshard-checkpoint is an offline operation; do not combine it with execution flags"
        );
    }

    if args.grow_model {
        anyhow::ensure!(
            active_modes.is_empty(),
            "--grow-model is an offline operation; do not combine it with execution flags"
        );
        anyhow::ensure!(
            args.grow_from.is_some(),
            "--grow-model requires --from <checkpoint dir|file>"
        );
        anyhow::ensure!(args.grow_out.is_some(), "--grow-model requires --out <dir>");
        anyhow::ensure!(
            args.noise_std.is_finite() && args.noise_std >= 0.0,
            "--noise-std must be finite and non-negative"
        );
        anyhow::ensure!(
            args.verify_tolerance.is_finite() && args.verify_tolerance > 0.0,
            "--verify-tolerance must be finite and positive"
        );
        anyhow::ensure!(args.verify_batches > 0, "--verify-batches must be positive");
    }

    if args.image.is_some() {
        anyhow::ensure!(
            args.generate || args.generate_video || args.generate_ltx,
            "--image is only supported with --generate, --generate-video, or --generate-ltx"
        );
    }
    if args.audio.is_some() {
        anyhow::ensure!(args.generate, "--audio is only supported with --generate");
        anyhow::ensure!(
            args.image.is_none(),
            "Choose either --image or --audio with --generate"
        );
    }
    if args.train_audio {
        anyhow::ensure!(
            args.audio_data.is_some(),
            "--train-audio requires --audio-data PATH"
        );
        anyhow::ensure!(args.steps > 0, "--steps must be positive");
        anyhow::ensure!(args.audio_stride > 0, "--audio-stride must be positive");
        if let Some(lr) = args.audio_lr {
            anyhow::ensure!(
                lr.is_finite() && lr > 0.0,
                "--audio-lr must be finite and positive"
            );
        }
    }

    if args.train_vision {
        anyhow::ensure!(
            args.vision_data.is_some(),
            "--train-vision requires --vision-data DIR"
        );
        anyhow::ensure!(args.steps > 0, "--steps must be positive");
        anyhow::ensure!(
            args.vision_image_size > 0 && args.vision_patch_size > 0,
            "--vision-image-size and --vision-patch-size must be positive"
        );
        anyhow::ensure!(
            args.vision_image_size
                .is_multiple_of(args.vision_patch_size),
            "--vision-image-size ({}) must be divisible by --vision-patch-size ({})",
            args.vision_image_size,
            args.vision_patch_size
        );
        anyhow::ensure!(
            args.vision_dim > 0 && args.vision_layers > 0 && args.vision_heads > 0,
            "--vision-dim, --vision-layers, and --vision-heads must be positive"
        );
        anyhow::ensure!(
            args.vision_dim.is_multiple_of(args.vision_heads),
            "--vision-dim ({}) must be divisible by --vision-heads ({})",
            args.vision_dim,
            args.vision_heads
        );
        if let Some(lr) = args.vision_lr {
            anyhow::ensure!(
                lr.is_finite() && lr > 0.0,
                "--vision-lr must be finite and positive"
            );
        }
        if let Some(lr) = args.llm_lr {
            anyhow::ensure!(
                lr.is_finite() && lr > 0.0,
                "--llm-lr must be finite and positive"
            );
        }
    }

    if args.train_image_lora {
        anyhow::ensure!(
            args.image_dir.is_some(),
            "--train-image-lora requires --image-dir DIR"
        );
        anyhow::ensure!(args.steps > 0, "--steps must be positive");
        anyhow::ensure!(
            args.resolution > 0 && args.resolution.is_multiple_of(8),
            "--resolution ({}) must be positive and divisible by 8",
            args.resolution
        );
        anyhow::ensure!(args.lora_rank > 0, "--lora-rank must be positive");
        anyhow::ensure!(
            args.lora_alpha.is_finite() && args.lora_alpha > 0.0,
            "--lora-alpha must be finite and positive"
        );
        anyhow::ensure!(
            args.min_snr_gamma.is_finite() && args.min_snr_gamma >= 0.0,
            "--min-snr-gamma must be finite and non-negative"
        );
        anyhow::ensure!(
            args.caption_dropout.is_finite() && (0.0..=1.0).contains(&args.caption_dropout),
            "--caption-dropout must be between 0.0 and 1.0"
        );
    }

    if args.train_image_scratch {
        anyhow::ensure!(
            args.image_dir.is_some() || args.vision_data.is_some(),
            "--train-image-scratch requires --image-dir DIR or --vision-data DIR"
        );
        anyhow::ensure!(
            args.steps > 0 || (args.scratch_latent_channels > 0 && args.scratch_vae_steps > 0),
            "--steps must be positive unless running standalone VAE pre-training (--scratch-latent-channels > 0 --scratch-vae-steps > 0)"
        );
    }

    if args.generate_image_scratch {
        anyhow::ensure!(
            args.checkpoint.is_some(),
            "--generate-image-scratch requires --checkpoint DIR"
        );
    }

    if args.train_video_lora {
        anyhow::ensure!(
            args.video_dir.is_some(),
            "--train-video-lora requires --video-dir DIR"
        );
        anyhow::ensure!(args.steps > 0, "--steps must be positive");
        anyhow::ensure!(
            args.resolution > 0 && args.resolution.is_multiple_of(8),
            "--resolution ({}) must be positive and divisible by 8",
            args.resolution
        );
        anyhow::ensure!(
            (2..=64).contains(&args.num_frames),
            "--num-frames must be in 2..=64 (got {})",
            args.num_frames
        );
        anyhow::ensure!(args.frame_stride > 0, "--frame-stride must be positive");
        anyhow::ensure!(args.lora_rank > 0, "--lora-rank must be positive");
        anyhow::ensure!(
            args.lora_alpha.is_finite() && args.lora_alpha > 0.0,
            "--lora-alpha must be finite and positive"
        );
        anyhow::ensure!(
            args.noise_offset_alpha.is_finite() && args.noise_offset_alpha >= 0.0,
            "--noise-offset-alpha must be finite and non-negative"
        );
        anyhow::ensure!(
            args.min_snr_gamma.is_finite() && args.min_snr_gamma >= 0.0,
            "--min-snr-gamma must be finite and non-negative"
        );
        anyhow::ensure!(
            args.caption_dropout.is_finite() && (0.0..=1.0).contains(&args.caption_dropout),
            "--caption-dropout must be between 0.0 and 1.0"
        );
    }

    if let Some(min_lr) = args.min_lr {
        anyhow::ensure!(
            min_lr.is_finite() && min_lr >= 0.0,
            "--min-lr must be finite and non-negative"
        );
    }

    Ok(())
}

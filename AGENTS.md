# Zigma Agent Guide (`AGENTS.md`)

Instructions and engineering conventions for AI coding agents working in the **Zigma** repository (`/Volumes/remove/Zigma`).

---

## 1. Workspace Architecture

Rust workspace (`Cargo.toml` members):

| Crate | Purpose |
|---|---|
| `zigma-core` | Core transformer training/inference engine, native Metal (`native/metal_stage.mm` + MSL shaders) and CUDA (`native/cuda_stage.cu`) stages, Zig SIMD CPU kernels (`zig/kernels.zig`), distributed pipeline transport/gRPC (`proto/zgeneration.proto`), checkpoint manager (`src/training/checkpoint.rs`), function-preserving model growth (`src/training/growth.rs`), SD/LTX image & video pipelines. |
| `zigma-cli` | Headless CLI (`--train`, `--grow-model`, inference, tokenizer, image/video LoRA). |
| `zigma-ui` | Desktop GUI (`eframe` / `egui`) with Training & Distributed Pipeline Studio, Image Studio (node graph + inspector + LoRA trainer), Checkpoints, Datasets, Inference, Planner, Agent, and Security surfaces. |
| `zigma-node` | Remote gRPC worker binary deployed on Linux/CUDA hosts (e.g., Arch Linux NVIDIA worker) for heterogeneous pipeline-parallel training and inference. |
| `zigma-db` | SQLite WAL telemetry & metadata ledger (`.zigma/zircon.db`). |
| `zigma-governance` | Security guardrails, PII privacy pipeline, audit logging. |
| `zigma-cubecl-macros` | Proc-macro support for CubeCL kernels. |

---

## 2. Hardware & Build Constraints

### macOS Coordinator (Apple M4, 16 GiB Unified Memory)
- **Always cap Cargo parallelism:** set `CARGO_BUILD_JOBS=6` on all `cargo check`, `cargo build`, and `cargo test` commands (and `CARGO_BUILD_JOBS=2` while training is active) to avoid memory pressure/OOM during release LTO.
- **Never run Metal inference / VLM sampling (`--generate` with `--training-backend metal` or `--image`) while Metal training is active:** On 16 GiB unified memory, allocating a second full Burn/Metal compute graph alongside active Metal training causes macOS unified-memory exhaustion / WindowServer crash. Either pause training first or run text-only sampling with `--kernel-backend cpu` (never VLM `--image` sampling while training is running).
- **Native Metal stage** is compiled automatically by `zigma-core/build.rs` on macOS (unless `ZIGMA_DISABLE_NATIVE_METAL=1`).
- **macOS App Bundle:** rebuild and package `Zigma.app` via:
  ```bash
  CARGO_BUILD_JOBS=6 ./scripts/bundle-macos-app.sh --release
  ```
  *(Note: `zigma-ui/build.rs` embeds `ZIGMA_GIT_SHA` and appends `-dirty` if the git working tree is unclean at compile time. Touch `zigma-ui/build.rs` after cleaning the working tree if you need to refresh the embedded SHA.)*

### Arch Linux Worker (`chyna@10.77.0.2:/home/chyna/Zigma`, GTX 1070 `sm_61`)
- Build the worker with:
  ```bash
  cargo build --release -p zigma-node --features native-cuda
  ```
- **CUDA 13 vs Pascal (`sm_61`) note:** Arch's system `/opt/cuda` (CUDA 13.5) dropped `compute_61`/`sm_61` support and Arch's system `g++` (> GCC 13) is rejected by `nvcc`.
  - `zigma-core/build.rs` auto-detects a CUDA `< 13` toolkit (e.g. Conda's CUDA 12.6 + `x86_64-conda-linux-gnu-g++`) when `CUDA_PATH` and `ZIGMA_CUDA_GENCODE` are unset.
  - `zigma-node/build.rs` embeds `-Wl,-rpath,...` into `zigma-node` so `libcublas.so.12` and `libcudart.so.12` resolve at runtime without `LD_LIBRARY_PATH` or `RUSTFLAGS`.
  - Do **not** break this auto-detection or remove `zigma-node/build.rs` when editing build scripts.

---

## 3. Coding & Safety Standards

- **No panics in production code:** Never use `.unwrap()`, `.expect()`, or `panic!()` in non-test code. Use `Result`, `thiserror`, and exhaustive matching.
- **No secrets in logs or commits:** Never print, log, or commit `ZIGMA_RPC_TOKEN`, `--auth-token` values, or API keys. Redact tokens if inspecting running process arguments.
- **Checkpoints:** Always read and write checkpoints through `CheckpointManager` (`zigma-core/src/training/checkpoint.rs`). Do not hand-roll `checkpoint.json` / `tensors-*.zbin` / `manifest.sha256`.
- **Serde backwards compatibility:** When adding new fields to persisted UI state or profile structs (`zigma-ui/src/state.rs`, `zigma-ui/src/views/image_studio/profiles.rs`, etc.), always annotate them with `#[serde(default = "...")]` so existing user state files on disk deserialize cleanly.
- **Verify honestly:** Only report build/test results, metrics, and file contents directly observed from tool output.

---

## 4. Training, Distributed Pipeline & Model Growth

- **Heterogeneous pipeline:** Mac (Metal, early layers `0..split`) ↔ Arch Linux (`native-cuda`, remaining layers `split..N`).
  - Use `--micro-batches` (e.g. `8` or `16`) to overlap Mac and Arch compute and minimize pipeline bubble.
  - Use `--grad-clip 1.0` for stability on wide or deeper runs.
  - Live per-step telemetry is written to `.zigma/runs/<pid>_run_<id>.metrics.jsonl` and `.zigma/zircon.db`.
- **Model Growth (`--grow-model`):**
  - Core logic: `zigma-core/src/training/growth.rs`; CLI: `zigma-cli/src/commands/growth.rs`; guide: `docs/model_growth.md`.
  - Supports function-preserving depth growth (`interleave`, `stack`, `append-identity`), Net2WiderNet width growth (`--target-d-model`, `--target-d-ff`, `--target-heads`), and `--verify` logit parity checks.
  - Always resume grown checkpoints via `--warm-start` (fresh optimizer, lower LR such as `2e-4`, `--grad-clip 1.0`).

---

## 5. Verification Commands

Run these before concluding code changes:
```bash
# Fast workspace check (all crates, bins, tests)
CARGO_BUILD_JOBS=6 cargo check --workspace --all-targets

# Targeted unit tests
CARGO_BUILD_JOBS=6 cargo test -p zigma-core growth
CARGO_BUILD_JOBS=6 cargo test -p zigma-cli growth
CARGO_BUILD_JOBS=6 cargo test -p zigma-ui
```

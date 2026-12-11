# Zigma Agent Guide (`AGENTS.md`)

Repo-specific guidance for AI coding agents. It assumes you are in a checkout or
worktree of Zigma; paths below are workspace-relative.

Sources of truth, in order: this file → `CONTRIBUTING.md` → `docs/README.md`
(docs map with implemented/experimental/design labels) → `README.md` (copyable
commands, env vars, limitations). `docs/AGENT_CONTEXT.md` is a session handoff
log with live run state; treat it as historical and verify against code.

---

## 1. Workspace map

| Crate / dir | Responsibility |
|---|---|
| `zigma-core` | Model math, training, datasets, inference (SD/SDXL/LTX/GGUF/VLM/audio), distributed gRPC, native Metal (`native/metal_stage.mm`) and CUDA (`native/cuda_stage.cu`) stages, Zig SIMD kernels (`zig/kernels.zig`), checkpointing, model growth. Re-exports `zigma-governance` and `zigma-db`. |
| `zigma-cli` | Headless CLI (`--train`, `--grow-model`, generation, tokenizer, image/video LoRA). Args live in `src/args.rs`. |
| `zigma-ui` | Desktop app (`eframe`/`egui`, bin-only crate, no `lib.rs`). All long work goes through `src/bridge/*` subprocess/RPC, not the UI thread. |
| `zigma-node` | gRPC worker binary; worker mode is the default (`--worker` is a no-op compatibility flag). |
| `zigma-node-android` | `cdylib` for the Android tokenize node; cross-compiled with `cargo ndk` by `scripts/build-android-node.sh`. |
| `zigma-db` | SQLite WAL ledger (`.zigma/zircon.db`). |
| `zigma-governance` | Guardrails, tenant isolation, envelope encryption, PII, MCP runtime. |
| `zigma-cubecl-macros` | Proc macros for the CubeCL/WGSL layer. |
| `proto/`, `vendor/`, `scripts/`, `docs/` | gRPC schema, patched crates, operators scripts, docs. |

`zigma-core` is the dependency of everything; a type or feature change there
recompiles the whole workspace, so `cargo check -p zigma-core` is the cheapest
first signal and a workspace check is the exception, not the default.

---

## 2. Build & toolchain gotchas

- **`protoc` is required.** `zigma-core/build.rs` runs `tonic_prost_build` on
  `proto/zgeneration.proto`; `prost-build` 0.14 does not bundle it (`PROTOC=...`
  overrides the lookup). CI installs `protobuf-compiler`. Editing the proto means
  regenerating by rebuilding, not by hand-editing the generated files.
- **Zig is optional, but its absence is easy to miss.** `zigma-core/build.rs`
  shells out to `zig build-lib zig/kernels.zig`. If `zig` is missing it only
  prints a `cargo:warning` and builds the pure-Rust CPU fallback
  (`has_zig_kernels` off). A performance result measured without noticing that
  warning is wrong. Override the binary with `ZIG`, or disable with
  `ZIGMA_DISABLE_ZIG=1` (the Android script does this).
- **`native-cuda` fails on macOS on purpose** — it is Linux/Windows only.
  Never add that feature to a Mac build; the Mac uses the native Metal stage and
  the `cuda` feature (Candle) separately.
- **`vendor/candle-kernels` is patched, not vendored verbatim** (`Cargo.toml`
  `[patch.crates-io]`). It adds Pascal `sm_61` atomicAdd emulation and pins the
  moe kernel to compute 80. Do not "refresh" it from crates.io without keeping
  those changes, and do not delete the patch to fix a build error.
- **Cap Cargo jobs on the 16 GiB Mac:** `CARGO_BUILD_JOBS=6`, or `2` while
  training. Release + thin LTO plus native Metal/CUDA can exhaust memory.
- `zigma-ui/build.rs` embeds `ZIGMA_GIT_SHA` (`-dirty` when the tree is
  unclean). Touch `zigma-ui/build.rs` to refresh it after committing.

---

## 3. Verification loop

```bash
# inner loop (minutes, not tens of minutes)
CARGO_BUILD_JOBS=6 cargo check -p zigma-core --all-targets
CARGO_BUILD_JOBS=6 cargo test -p zigma-core --lib <unique_test_name_fragment>

# integration tests (real files/processes, slower)
CARGO_BUILD_JOBS=6 cargo test -p zigma-core --test training_failures

# UI (bin-only crate)
CARGO_BUILD_JOBS=6 cargo test -p zigma-ui --bin zigma-ui -- --nocapture
```

- `cargo test ... <name>` filters by substring; use it instead of running the
  whole suite when you changed one function.
- Several tests are `#[ignore = "requires a hardware WGPU adapter..." ... ]`
  (`custom_wgsl`, `correct_training`, `gpu_session`, `wgpu_engine`). They are
  skipped by default; run them explicitly on real hardware with `-- --ignored`.
- **Do not run tree-wide `cargo fmt`.** On this branch `cargo fmt --all --
  --check` reports ~150 unrelated diffs, so it is not a useful gate. Format only
  what you touched: `rustfmt --edition 2021 --check <file>`. CI still runs the
  workspace check, so match surrounding style rather than reformatting files.
- CI also runs `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` with `CARGO_BUILD_JOBS=1`; a clippy warning is a
  failure there.
- Secret/security gates: `bash scripts/security/scan-secrets.sh --all`,
  `bash tests/security/test_secret_gate.sh`, `cargo deny check`. Install the
  pre-commit hook once with `scripts/security/install-hooks.sh` (sets
  `core.hooksPath=.githooks`).
- Distributed parity: `cargo build -p zigma-cli -p zigma-node` then
  `scripts/testing/distributed-resume.sh` (needs `jq`; it spawns a real worker).

---

## 4. Assets and runtime state

- **Assets are never committed.** `/models/`, `/data/`, `/checkpoints/`,
  `**/.zigma/`, `*.safetensors` are gitignored; every model/dataset path in the
  docs is operator-owned. Never stage weights, checkpoints, datasets, or
  generated catalogs.
- Runtime telemetry: `.zigma/runs/<pid>_run_<id>.metrics.jsonl` and
  `.zigma/zircon.db`. RPC token: `~/.zigma/rpc_token` (takes priority over the
  workspace `.zigma/rpc_token`); env `ZIGMA_RPC_TOKEN`.
- Full env list is in README §Environment variables. `ZIGMA_DEFAULT_SD_MODEL`
  and `ZIGMA_CLIP_TOKENIZER_DIR` explain most UI "model not found" reports;
  `ZIGMA_WORKSPACE_DIR` and `ZIGMA_CLI_BIN` explain "works in terminal, not in
  the app".

---

## 5. Distributed worker and image-generation gotchas

These account for most "it works locally but the worker fails" reports.

- **Model paths are rewritten before they cross gRPC.** Coordinator-side
  absolute paths are reduced to the suffix after `models/`, `checkpoints/`, or
  `data/` (`logical_worker_asset_reference`). The worker resolves the same
  relative layout inside its `--allowed-model-dir` roots (repeatable or
  `:`-separated). A path outside those roots, or a different directory layout,
  fails the new worker session and surfaces as `init failed` before the
  coordinator silently falls back to local execution.
- **All GPU work is serialized on one thread** (`blocking_worker_rpc` → a single
  `zigma-gpu-worker` thread). Design caches around evict-before-allocate, not
  concurrent allocations. A diffusion worker should hold exactly one UNet
  session; `init_diffusion_worker` clears resident sessions because
  `terminate_diffusion_worker` only runs on the success path, so cancelled or
  failed runs otherwise leak a full UNet (fatal on an 8 GiB worker).
- **SDXL on constrained memory:** use `sdxl_inference_unet_config()`, which sets
  `sliced_attention_size = Some(1)`. Candle's slicer drops remainder rows when
  `batch * heads` is not divisible by the slice size, and Candle never slices
  the mid block (this repo sets it explicitly). Attention is the peak
  allocation: upcast F32 `seq_len²` scores.
- **Fallbacks must stay diagnosable.** Remote failures fall back to local
  generation with a device label like `"(local fallback: init failed)"`. Keep
  the specific reason; do not collapse distinct failures into one string.
- If a local generation and a remote generation disagree, check dtype/device
  selection first: `select_candle_device()` (Metal) vs `select_worker_device()`
  (CUDA), both F16.

---

## 6. Memory guardrails (16 GiB Mac + 8 GiB GTX 1070)

- Never run Metal inference/VLM sampling or a release LTO build while Metal
  training is running — unified memory exhaustion takes down WindowServer, not
  just the process. Pause training, or run text-only sampling on the CPU.
- The pipeline is Mac Metal `0..split` ↔ Linux `native-cuda` `split..N`; use
  `--micro-batches 8`/`16` to overlap the two stages and `--grad-clip 1.0` on
  wide or longer runs.
- Worker host is `chyna@10.77.0.2` (GTX 1070, `sm_61`), CUDA 12.6 from Conda.
  `/opt/cuda` 13.x cannot target `sm_61` and Arch's newer `g++` is rejected by
  `nvcc`; `zigma-core/build.rs` auto-detects a CUDA < 13 toolkit when
  `CUDA_PATH`/`ZIGMA_CUDA_GENCODE` are unset, and `zigma-node/build.rs` bakes
  `-Wl,-rpath` for `libcudart/libcublas`. Do not break either. Details:
  `docs/operations/gtx1070-sm61-conda.md`.

---

## 7. Coding standards

- **No panics in non-test code:** no `.unwrap()`, `.expect()`, `panic!()`. Return
  `Result` with `thiserror`; make failure paths explicit.
- **No secrets anywhere:** never print, log, or commit `ZIGMA_RPC_TOKEN`,
  `--auth-token`, API keys, or `*.pem`/`*.key`. Redact argv when inspecting
  processes. Loopback-only binds may skip TLS; any non-loopback bind needs TLS
  plus a bearer token.
- **Checkpoints only via `CheckpointManager`**
  (`zigma-core/src/training/checkpoint.rs`) — not hand-rolled `checkpoint.json`,
  `tensors-*.zbin`, or `manifest.sha256`. Preserve versioned decoding and add a
  round-trip test when the schema changes.
- **Serde backwards compatibility:** new fields on persisted UI/profile state
  (`zigma-ui/src/state.rs`, `zigma-ui/src/views/image_studio/profiles.rs`, …)
  need `#[serde(default = "...")]` so existing files on disk still load.
- **Report only observed results.** Quote the command and its actual output;
  never infer a pass from a clean-looking diff.

---

## 8. Model growth (frequent request, easy to get wrong)

- Core `zigma-core/src/training/growth.rs`; CLI `zigma-cli/src/commands/growth.rs`;
  guide `docs/model_growth.md`.
- Function-preserving depth growth (`interleave`, `stack`, `append-identity`),
  Net2WiderNet width growth (`--target-d-model`, `--target-d-ff`,
  `--target-heads`), and `--verify` logit parity. It is an offline operation:
  `--grow-model` cannot be combined with execution flags.
- Resume grown checkpoints with `--warm-start` (fresh optimizer, lower LR such as
  `2e-4`, `--grad-clip 1.0`); expect a parity check before training.

---

## 9. Where to look before changing behavior

`docs/reference/cli.md` (flags), `docs/ui/desktop-ui.md` (bundle, credential
discovery), `docs/training/dataset-preparation.md` (dataset identity, sidecars),
`docs/architecture/` (invariants and failure modes), `docs/testing/`
(deterministic evals). `CONTRIBUTING.md` has the per-area checklists; follow
them rather than inventing a workflow.

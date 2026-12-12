# Copilot instructions

## Repository map

Zigma is a Rust workspace. `zigma-core` owns model, training, data, checkpoint,
inference, planning, and distributed-compute behavior. `zigma-cli` and
`zigma-ui` are separate front ends over that core; the desktop UI sends
long-running work through its bridge rather than running it in the egui frame
loop. `zigma-node` implements the remote worker service.

The gRPC contract is `proto/zgeneration.proto`; `zigma-core/build.rs` generates
both client and server bindings into `zigma_core::zgeneration`. Coordinator
calls are in `zigma-core/src/training/distributed/coordinator.rs`; worker RPC
implementations are in `service.rs`. Coordinator and worker filesystems are
independent: remote model paths must resolve inside worker allowlisted
directories.

Keep execution paths distinct. Burn autodiff is used for training, while
Candle, WGPU/WGSL, and native Metal/CUDA code serve inference and specialized
compute. Custom inference kernels are not automatically training backends.
Image and video workflows also have separate SD/SDXL, DiT, and LTX pipelines.
Read the relevant architecture record before changing a cross-crate flow; the
status labels in `docs/README.md` distinguish shipped, experimental, and
specification-only behavior.

## Build, test, and lint

On the macOS development host, cap Cargo parallelism to avoid memory pressure:

```sh
CARGO_BUILD_JOBS=6 cargo build --workspace
CARGO_BUILD_JOBS=6 cargo check --workspace --all-targets
CARGO_BUILD_JOBS=6 cargo test --workspace
```

While training is active, use `CARGO_BUILD_JOBS=2`. Do not run Metal
`--generate`/`--image` inference or VLM sampling concurrently with Metal
training on the 16 GiB M4.

Run one unit test by name, or a focused integration-test target:

```sh
CARGO_BUILD_JOBS=6 cargo test -p zigma-core --lib deep_growth_preserves_logits
CARGO_BUILD_JOBS=6 cargo test -p zigma-core --test training_failures
```

Other useful focused suites:

```sh
CARGO_BUILD_JOBS=6 cargo test -p zigma-core growth
CARGO_BUILD_JOBS=6 cargo test -p zigma-cli growth
CARGO_BUILD_JOBS=6 cargo test -p zigma-ui
```

The CI formatting, lint, test, and supply-chain gates are:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
bash scripts/security/scan-secrets.sh --all
bash tests/security/test_secret_gate.sh
cargo deny check
```

For platform-specific builds, use the repository's tested commands:

```sh
CARGO_BUILD_JOBS=6 ./scripts/bundle-macos-app.sh --release
CARGO_BUILD_JOBS=6 cargo build --release -p zigma-node --features native-cuda
```

The Pascal worker requires a CUDA toolkit below 13 for `sm_61`; preserve the
CUDA auto-detection and runtime rpath behavior in `zigma-core/build.rs` and
`zigma-node/build.rs`. See `docs/operations/gtx1070-sm61-conda.md`.

## Repository conventions

- Checkpoints must go through `CheckpointManager` in
  `zigma-core/src/training/checkpoint.rs`; preserve versioned decoding,
  dataset identity, and atomic publication semantics.
- Dataset binaries and sidecars are integrity-linked. Keep tokenization,
  splitting, and validation rules in sync; read
  `docs/training/dataset-preparation.md` before changing those workflows.
- Persisted UI state and profile structs need Serde defaults for added fields
  so existing user state files remain readable.
- Production code returns errors rather than panicking. Keep RPC, GPU, and
  checkpoint failures explicit; state-changing worker RPCs are not silently
  retried.
- Never log or commit `ZIGMA_RPC_TOKEN`, `--auth-token` values, or API keys.
  Treat user datasets and generated checkpoints as sensitive; do not add them
  to the repository.
- Native Metal is built by `zigma-core/build.rs` on macOS unless
  `ZIGMA_DISABLE_NATIVE_METAL=1`. Respect the platform build paths when
  changing native code.
- Update the relevant docs index when changing a CLI option, default, protocol,
  persisted format, supported backend, security behavior, or UI workflow.

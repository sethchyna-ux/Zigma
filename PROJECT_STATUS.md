# Zigma project status

Status date: 2026-11-30

This page is an evidence-backed snapshot of the current tree. It is not a
roadmap and does not treat every architecture document as a shipped feature.
See the [documentation map](docs/README.md) for the source of truth by area.

## Implemented and exercised

- Rust workspace crates for model training, inference, datasets, distributed
  worker RPC, planning, governance, persistence, CLI, and Desktop UI.
- CPU and WGPU text training with checkpointed optimizer/trainer state,
  held-out evaluation, validation-aware retention, and exact local resume.
- Layer-pipeline distributed training with bounded gRPC checkpoint streaming,
  micro-batch accumulation, boundary dtype selection, and restart/resume tests.
- Dataset preparation safeguards: tokenizer identity, dataset identity, binary
  sidecar token counts, byte lengths, and SHA-256 verification; empty binaries
  and malformed JSONL are rejected.
- Modular tokenizer resolution across conversion, training, VLM captions,
  checkpoint resume, and inference, including portable custom artifacts.
- Corpus BPE conversion that preserves pre-tokenization parity across large
  chunk boundaries.
- VLM image-caption loading with required readable non-empty pairs, train/val
  overlap checks, ordered dataset identity, and checkpoint-protected resume.
- Image-LoRA training/export with resumable metadata and a verified CUDA
  `sm_61` smoke path on the remote GTX 1070 worker.
- Custom WGSL/Naga/WGPU correctness probes and a CPU reference comparison path.
- Planner artifacts for layer/row placement, link budgets, and selected offload
  assumptions.
- Zigma Desktop UI with the Training, Checkpoints, Datasets & Corpus,
  Inference/WGSL, Image Studio, Compute Planner, and Security Center surfaces;
  macOS native menus and zoom actions are included in the bundle.
- Secret scanning, formatting, focused training tests, and UI tests are
  available as repository gates.

## Experimental or bounded paths

- Row/tensor-parallel execution and custom inference kernels require backend,
  topology, and numerical verification for the target hardware.
- CUDA image-LoRA on the Pascal worker requires the Python 3.11 custom PyTorch
  wheel with `sm_61` kernels and the CUDA 12.6 Rust runtime described in the
  [worker guide](docs/operations/gtx1070-sm61-conda.md).
- Image Studio contains graph authoring and supported diffusion paths, but
  neural motion-module execution is intentionally rejected by the validator.
- Host/disk offload is supported for planning and paged generation; it is not
  a blanket training accelerator.

## Unsupported in the current build

- RPC image-inference and generation-job execution.
- Generation-node mode; use `zigma-node --worker` for distributed training.
- Runtime LoRA patches on row-parallel generation.
- Video-LoRA over a remote worker.
- Direct PTX/SPIR-V compilation through the custom compiler; use WGSL/WGPU.

## Verification commands

```sh
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
bash scripts/security/scan-secrets.sh --all
cargo deny check
```

Focused checks and read-only dataset audits are collected in the [testing
guide](docs/testing/README.md). For a macOS app build, run:

```sh
bash scripts/bundle-macos-app.sh --release
plutil -lint Zigma.app/Contents/Info.plist
codesign --verify --deep --strict Zigma.app
```

The bundle script skips ad-hoc signing on exFAT because that filesystem cannot
preserve the required macOS signing metadata.

## Operational notes

The validated Pascal worker endpoint is `10.77.0.2:50051`. The recommended
static direct-link layout is Mac `10.77.0.1/30` to worker `10.77.0.2/30`; verify
the port before starting a run. Worker bearer authentication is optional for
local development but should be combined with TLS for non-loopback deployment.
Never put a real token, private key, dataset, checkpoint, or model weight in
the repository.

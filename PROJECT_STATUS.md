# Zigma project status

Status date: 2026-12-12

This page is an evidence-backed snapshot of the current tree. It is not a
roadmap and does not treat every architecture document as a shipped feature.
See the [documentation map](docs/README.md) for the source of truth by area.

## Implemented and exercised

- Rust workspace crates for training, inference, datasets, distributed worker
  RPC, planning, governance, persistence, CLI, desktop UI, and an Android node
  (`zigma-node-android`, built with `scripts/build-android-node.sh`).
- Training backends: Burn Flex CPU, Burn WGPU, native Metal, and native CUDA
  with fused FlashAttention-2 (`--training-backend cpu|wgpu|metal|native-cuda`),
  including fp16 AMP (`--amp`), automatic gradient checkpointing
  (`--gradient-checkpointing auto`), and selectable worker backends
  (`--worker-backend auto|wgpu|cuda|native-cuda|metal|cpu`).
- Layer-pipeline distributed training with bounded gRPC checkpoint streaming,
  micro-batch accumulation, boundary dtype selection (f32/bf16/int8), and
  restart/resume tests. The current foundation run uses an INT8 boundary at
  roughly 27 MB of activations per step.
- Pausable checkpoints: `ZGC1` binary tensor payload plus a small JSON header,
  with legacy inline-JSON loading for older checkpoints. Held-out evaluation,
  validation-aware retention, and exact local resume are covered by tests.
- Live training telemetry (`.zigma/runs/<pid>_<run>.json` and `.metrics.jsonl`)
  with loss, validation loss, tokens/second, step time, RPC time, boundary size,
  gradient norm, learning rate, and VRAM.
- Dataset preparation safeguards: tokenizer identity, dataset identity, binary
  sidecar token counts, byte lengths, and SHA-256 verification; empty binaries
  and malformed JSONL are rejected. Corpus BPE conversion preserves
  pre-tokenization parity across large chunk boundaries.
- Multimodal training: CLIP-pretrained ViT VLM stage training, and an
  audio-language model built from a frozen Whisper encoder plus a trainable GELU
  projector (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`).
- Image, video, and voice worker paths: image-LoRA and video-LoRA training,
  DiT image generation, LTX video generation, motion video, SDXL diffusion,
  GGUF model loading, kokoro-onnx speech synthesis, and Whisper transcription.
- Modular tokenizer resolution across conversion, training, VLM captions,
  checkpoint resume, and inference, including portable custom artifacts.
- Zigma Desktop UI with Training, Checkpoints, Datasets & Corpus,
  Inference/WGSL, Image Studio, Voice, Nodes, Agent, Model Export, Compute
  Planner, and Security Center surfaces. The app can also host the training
  worker gRPC service; non-loopback binds require `ZIGMA_RPC_TOKEN`
  (`zigma-ui/src/bridge/worker_host.rs`).
- Release tooling: `scripts/release-macos.sh` (DMG), `scripts/bundle-macos-app.sh`,
  and build/git-SHA badges embedded in the header, window title, and Info.plist.
- Custom WGSL/Naga/WGPU correctness probes with a CPU reference comparison path,
  and planner artifacts for layer/row placement, link budgets, and offload.
- Security and governance: secret scanning, encrypted envelopes, audit
  signatures, PII redaction, tenant isolation, and differential privacy helpers.

## Current training state (2026-12-12)

The `zigma_50m_foundation_v1` run is stopped at step **26,850 / 60,000**; its
last telemetry entry is 2026-12-12 13:53 local. It resumed from step 13,500 with:

- `--training-backend metal`, `--worker-backend native-cuda` at
  `http://10.77.0.2:50051`, `--boundary-dtype int8`, `--amp fp16`
- `--seq-len 800 --batch-size 2 --micro-batches 16`, `corpus-bpe` vocab 8192
- model: 8 layers, d_model 512, 8 heads, d_ff 1536 (the directory name says
  50M, but the stored config is the ~35M-class shape also used by
  `zigma_35m_best_27000`)

Last step: train loss 2.04, ~14,500 tok/s, 1.77 s/step, ~96 ms RPC, ~27 MB
boundary, ~810 MiB VRAM. Validation is flat: 3.39 at step 13,750 and 3.43 at
step 26,750 (eval every 250 steps). The older step-28,083 checkpoint in the same
directory reports 2.77, but the evaluation split is not recorded in checkpoint
metadata, so those numbers are not directly comparable until the val set is
confirmed.

Checkpoints are written every 500 steps; the latest is `step_00026500`.

### Checkpoint inventory

| Directory | Latest step | Shape (L / d_model / heads / d_ff / vocab / seq) | Val | Size |
| --- | --- | --- | --- | --- |
| `zigma_50m_foundation_v1` | 26,500 | 8 / 512 / 8 / 1536 / 8192 / 800 | 3.43 | 2.4 GB |
| `zigma_35m_best_27000` | 27,000 | 8 / 512 / 8 / 1536 / 8192 / 800 | 2.75 | 502 MB |
| `zigma_135m_fineweb_edu` | 31,250 | 16 / 768 / 12 / 2304 / 8192 / 800 | 2.88 | 9.2 GB |
| `zigma_200m_master_v3` | 20,000 | 24 / 768 / 12 / 2304 / 8192 / 800 | 2.88 | 10 GB |
| `zigma_200m_fineweb_edu` | 3,398 | 24 / 768 / 12 / 2304 / 8192 / 800 | 2.86 | 13 GB |
| `zigma_200m_choochootrain` | 3,493 | 24 / 768 / 12 / 2304 / 8192 / 800 | 1.41 | 13 GB |
| `zigma_200m_clip_vlm_stage2` | 2,000 | 24 / 768 / 12 / 2304 / 8192 / 800 | 1.50 | 10 GB |
| `zigma_200m_choochoo_warmstart_trial` | 500 | 24 / 768 / 12 / 2304 / 8192 / 1024 | 1.26 | 5.4 GB |
| `vlm_5000` | 15,000 | 20 / 1024 / 8 / 1024 / 8192 / 1024 | 3.10 | 4.5 GB |

Total checkpoint footprint on `/Volumes/remove` is roughly 70 GB.

## Platform notes and known gaps

- `cargo test --workspace` does not link on macOS: the `zigma-node-android`
  cdylib references `__mh_execute_header` (pulled in through `buildid`), which
  only exists in executables. Use
  `cargo test --workspace --exclude zigma-node-android` on the host; build the
  Android artifact with `scripts/build-android-node.sh` (cargo-ndk).
- `/Volumes/remove` was at 94% capacity (32 GiB free) on 2026-12-12. Prune old
  checkpoint steps before the next long run; every 500-step checkpoint of a
  200M model costs several GB.
- The foundation run's validation loss is flat across 13k steps. Confirm the
  evaluation split, then review learning rate, effective batch size, or the
  INT8/FP16 numerics path before spending another 33k steps.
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

- Generation-node mode; use `zigma-node --worker` for distributed training.
- Runtime LoRA patches on row-parallel generation.
- Direct PTX/SPIR-V compilation through the custom compiler; use WGSL/WGPU.

## Verification commands

```sh
cargo test --workspace --exclude zigma-node-android
cargo clippy --workspace --all-targets --exclude zigma-node-android -- -D warnings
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
preserve the required macOS signing metadata. Prefer rebuilding bundles from a
case-sensitive APFS checkout; file-mode-only diffs from exFAT checkouts are not
real changes.

## Operational notes

The validated Pascal worker endpoint is `10.77.0.2:50051`. The recommended
static direct-link layout is Mac `10.77.0.1/30` to worker `10.77.0.2/30`; verify
the port before starting a run. On 2026-12-12 the Mac's `en4` reported
`10.77.0.3/16`; the worker at `10.77.0.2:50051` accepted TCP connections while
port 50052 was closed, so check the port a run is actually configured for.
Worker bearer authentication is optional for local development but should be
combined with TLS for non-loopback deployment. Never put a real token, private key, dataset, checkpoint, or model
weight in the repository.

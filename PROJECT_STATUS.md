# Zigma Project Status

Status date: 2026-11-13

## Overall

The approved Zigma architecture and Zircon UI implementation are complete and committed. Workspace formatting, strict Clippy, workspace tests, and secret scanning passed.

## Implemented

- Shared-filesystem-free distributed checkpoint streaming over gRPC.
- Executable planner artifacts with runtime layer placement and link preflight.
- Distributed micro-batch gradient accumulation and pipeline telemetry.
- Held-out validation, perplexity metadata, and validation-aware checkpoint retention.
- Custom WGSL kernels for FMA, GEMM, reductions, RMSNorm/RoPE, causal attention, and KV-cache execution.
- Dataset-aware exact resume, execution-plan identity checks, and checkpoint resharding.
- Native Zircon GUI with training, checkpoint, inference/kernel, planner, security, telemetry, and CLI-equivalence views.
- Clickable macOS launcher: `Zigma.app` (generated via `scripts/bundle-macos-app.sh`) and `Zircon.command`.
- Durable local project memory: `PROJECT_MEMORY.md` (untracked/gitignored).

## Training validation

- Remote micro-model WGPU training passed over the Mac/Arch pipeline.
- Real corpus validation passed using `/path/to/Zigma/data/master_train.txt` (28.22 MB / 26.91 MiB, byte-level streaming).
- 50M model distributed training reached step 9,400 with loss values below 1.0 at several checkpoints.
- Deterministic checkpoint generation test passed from the step-8,500 checkpoint on Apple Metal and produced recognizable text.

## Current checkpoint

The latest safe checkpoint for continuation is:

```text
/path/to/Zigma/checkpoints/remote-50m-resume/step_00009000/checkpoint.json
```

The long run stopped around step 9,400 because the link-local gRPC connection timed out. Checkpoints through step 9,000 are complete.

## Networking state

- SSH to Arch: `WORKER_USER@WORKER_IP`.
- Direct Ethernet Mac interface: `en4`.
- Direct Ethernet Arch interface: `eno1`.
- Recommended stable training addresses: Mac `10.77.0.1/30`, Arch `10.77.0.2/30`.
- The previous link-local setup (`169.254.*`) was unstable because routes and ARP entries changed. Configure the static `/30` addresses on both interfaces before resuming.
- Worker service: `0.0.0.0:50052`, node ID `validated-gtx1070`.
- The gRPC transport now enables TCP_NODELAY and HTTP/2 keepalive while idle so long GPU/checkpoint operations do not silently age out the stream.

## Recommended next step

1. Configure persistent static addressing on Mac `en4` and Arch `eno1`.
2. Verify `nc -vz 10.77.0.2 50051` from the Mac.
3. Resume from the step-9,000 checkpoint using `http://10.77.0.2:50051` and checkpoint every 500 steps.
4. After completion, compare `--micro-batches 2` and `4` for throughput and GPU utilization, using the updated 7.5 GiB worker VRAM ceiling.
5. Add a held-out validation corpus to the next benchmark so quality is measured alongside training loss.

## Recent commits

- `2ad4cc3` — document project training and recovery state
- `e0e2b77` — clarify dataset size units
- `353936a` — add clickable Zircon macOS app bundle

# Correct training and resumable split execution

The training implementation builds the existing decoder-only transformer with
Burn autodiff. Embeddings, RoPE, causal attention, RMSNorm, SwiGLU and the LM head
retain inference weight names and shapes. Current presets use ordinary multi-head
attention; configurations with differing query/KV head counts are rejected.

`--training-backend cpu` uses Burn Flex; `--training-backend wgpu` selects Burn's
WGPU autodiff backend. `--seed` controls initialization (default 42). Training does
not use experimental custom inference kernels. The FP32 vector inference model
remains the numerical reference. CPU results are tested for exact restart parity;
GPU results are compared with tolerance, not promised bit-for-bit across devices.

```sh
cargo run -p zigma-cli -- --train --model-size micro --vocab-size 128 --steps 40 --seq-len 8
cargo run -p zigma-cli -- --train --resume checkpoints/step_00000040 --steps 80
cargo run -p zigma-cli -- --train --warm-start OLD_CHECKPOINT --steps 40
cargo run -p zigma-node -- --worker --listen 127.0.0.1:50051
cargo run -p zigma-cli -- --train --arch-worker http://127.0.0.1:50051 --steps 40
```

Split training keeps the stage-one autodiff graph on the coordinator. The worker
computes the loss and derivatives of its stage, updates every worker parameter,
and returns the boundary activation gradient. The coordinator backpropagates its
scalar product with the retained activations and uses the same AdamW algorithm.
The default partition divides layers evenly; resume preserves the saved partition.
Session IDs and step counters reject stale or repeated requests. State-changing
RPCs are never retried: an ambiguous failure requires both stages to restart from
the last complete coordinator checkpoint. This is checkpoint recovery, not a
transactional distributed commit protocol.

Version 2 snapshots contain weights, optimizer moments/configuration, completed
step, dataset identity/cursor, real timestamps and (for distributed runs) the
worker's complete state. The current graph has no stochastic training operations;
weights plus dataset/optimizer state determine continuation. Seeded initialization
is available for reproducible new runs. File datasets use SHA-256 content identities.

The coordinator requests worker state through the server-streaming
`StreamCheckpointChunk` RPC in bounded 8 MiB chunks. It then writes the combined
state using a temporary file, flush, fsync and atomic rename; the worker no
longer needs the coordinator's checkpoint directory or a shared filesystem
mount. The legacy unary save RPC remains for compatibility. Older snapshots are
pruned only after publication. Periodic, pause and final snapshots use the same
path and report write errors. Dataset changes and malformed or mismatched states
fail.

Unversioned snapshots came from synthetic-gradient training and support inference
or explicit weights-only warm start. Exact resume requires version 2. Changing
between local and distributed topology also requires a warm start. Resume preserves
saved optimizer settings and sequence length; the CLI may change total steps,
checkpoint interval and execution backend.

Validation lives in `correct_training`, `training_failures`, and the worker RPC
suite: finite differences, learnable-corpus loss reduction, split/local update
parity, real optimizer resume, cursor parity, stale requests and write failures.

For file-backed datasets, repeat `--data PATH` on resume; identity checking verifies
the file contents. Resume infers the vocabulary from the checkpoint. A reproducible
separate-process worker restart test is available after building both binaries:

```sh
cargo build -p zigma-cli -p zigma-node
scripts/testing/distributed-resume.sh
```

Worker startup does not probe the inference GPU engine. CPU sessions can listen
and train without initializing EGL or Vulkan. For Linux GPU troubleshooting,
check `nvidia-smi` (when using NVIDIA) and `vulkaninfo --summary` on the worker.
The standalone custom kernel probe honors WGPU's backend environment selection:
`WGPU_BACKEND=vulkan cargo run -p zigma-cli -- --cubecl-probe`.
This selection does not repair a missing Vulkan driver. Burn training backend
selection remains separate from the custom inference probe.

RoPE uses paired tensor dimensions and attention heads use batched matrix
multiplication. This keeps the operation graph's buffer fan-out independent of
model width/head count. Per-column concatenation previously produced a fused
kernel with 66 storage bindings at the 64-wide micro preset, exceeding Metal's
29-buffer limit. Hardware regression tests now cover the full micro preset and a
128-wide eight-head model on both Metal and Vulkan.

Tensor and gradient readback use Burn's fallible `try_into_data` API. Execution
failures abort the step instead of panicking or publishing a successful snapshot.
After a distributed failure, restart from the last complete combined checkpoint;
a failed run with no completed checkpoint must start fresh.

Large-model transport uses a versioned `ZGS2` binary FP32 envelope for worker
weights and AdamW moments, with legacy JSON decoding retained. The protobuf field
names `snapshot_json` and `resume_snapshot_json` remain for compatibility, but
callers must use `encode_snapshot`/`decode_snapshot`. The message limit is 1 GiB;
resume sends worker state without a redundant full-model weight map. This
accommodates compact snapshots for 100M-class models while retaining a bounded
transport allocation.

Worker RPC bodies run on Tokio's blocking pool so synchronous GPU compilation,
readback and checkpoint writes do not block HTTP/2 keep-alives. Idle connections
do not send client keep-alive pings during coordinator-only computation. Parameter
initialization seeds a generator once per tensor rather than querying OS entropy
for each scalar. Main-repo legacy checkpoints are used as weights-only warm starts.

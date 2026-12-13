# Model growth (deeper + wider)

`zigma-cli --grow-model` takes a trained from-scratch checkpoint and writes a larger
checkpoint that computes the **same function at step 0** (same logits and loss, up to
fp32 rounding). Training then continues with `--warm-start`, a fresh optimizer, and the
same dataset/tokenizer identity.

```bash
# The live 35M run rotates old steps, so snapshot the checkpoint before growing it.
cp -R checkpoints/zigma_50m_foundation_v1/step_00006000 /tmp/zigma_35m

# deeper: 8 -> 16 layers
zigma-cli --grow-model \
  --from /tmp/zigma_35m \
  --out checkpoints/grown_16l \
  --target-layers 16 \
  --verify --data data/zigma-foundation-v1-train/train.bin

# wider: d_model 512 -> 768, d_ff 1536 -> 2304, 8 -> 12 heads (head_dim stays 64)
zigma-cli --grow-model \
  --from /tmp/zigma_35m \
  --out checkpoints/grown_768 \
  --target-d-model 768 --target-d-ff 2304 --target-heads 12 \
  --verify --data data/zigma-foundation-v1-train/train.bin

# both in one call (widening is applied first, then depth)
zigma-cli --grow-model --from CKPT --out CKPT_GROWN \
  --target-layers 16 --target-d-model 768 --target-d-ff 2304 --target-heads 12
```

Flags:

| Flag | Meaning |
| --- | --- |
| `--from` | Source checkpoint directory or file |
| `--out` | Output directory (`step_00000000/` is created by `CheckpointManager`) |
| `--target-layers` | Target `num_layers` (must be >= source) |
| `--target-d-model` | Target `d_model` (must be >= source) |
| `--target-d-ff` | Target `d_ff` (must be >= source) |
| `--target-heads` | Target `num_heads`; must keep `d_model / num_heads` equal to the source head_dim |
| `--grow-depth-mode` | `interleave` (default), `stack`, or `append-identity` |
| `--noise-std` | Optional symmetric noise on duplicated/new neurons (default `0`) |
| `--verify` | Run source and grown models on real `--data` batches |
| `--verify-batches` | Number of batches for `--verify` (default `4`) |
| `--verify-tolerance` | Max allowed `|logit diff|` (default `1e-4`) |

The output is a normal Zigma checkpoint: `checkpoint.json`, `tensors-*.zbin`, and
`manifest.sha256`, produced by `CheckpointManager`. It has `step = 0`, empty optimizer
moments, `resume.version = 0` (weights-only warm start), and cleared worker/plan snapshot
fields. `tokenizer_id`, `tokenizer_sha256`, `dataset_identity`, and `dataset_path` are
preserved.

## Math

### Deep growth (identity blocks)

A pre-norm block computes `x1 = x + Attn(Norm1(x))`, `x2 = x1 + MLP(Norm2(x1))`.
Zeroing `attn.w_out` and `mlp.w_down` makes both branch outputs exactly zero, so
`x2 = x` regardless of the other weights. New blocks are therefore exact identities at
step 0, and the old block order is unchanged.

* `interleave` spreads new blocks as evenly as possible across the `L + 1` gaps.
* `stack` appends blocks copied from the final block (hidden projections intact, output
  projections zeroed) so they start from learned statistics.
* `append-identity` appends freshly randomized blocks (output projections zeroed).

### Wide growth — d_ff (Net2WiderNet)

New SwiGLU neurons copy an existing neuron (`j % F_source`). If source neuron `j` is
copied `k_j` times, each `mlp.w_down` copy is divided by `k_j`:

```
hidden_j = SiLU(x · gate_j) * (x · up_j)
out = Σ_j hidden_j * down_j
    = Σ_j (k_j * hidden_j) * (down_j / k_j)
```

so the MLP output is unchanged while the parameter count grows.

### Wide growth — d_model (residual rescaling)

Padding the residual stream with zeros is **not** enough: RMSNorm divides by
`sqrt(mean(x²) + eps)` over the new, larger `d_model`, which changes the normalized
values of the preserved channels (and makes the result depend on `eps`).

Instead we rescale the preserved residual channels by `c = sqrt(d_model_new / d_model_old)`
and compensate at every producer/consumer:

* `token_embeddings`: preserved columns are multiplied by `c`; new columns are zero.
* `norm1.gamma`, `norm2.gamma`, `final_norm.gamma`: preserved entries divided by `c`;
  new entries are `1` (they multiply zero activations).
* `attn.w_q/k/v`: preserved `[0..sd, 0..sd]` block copied unchanged; new-head columns
  `sd..dd` are Kaiming-initialized (multiplied by zero `attn.w_out` rows at step 0, so
  logits are exact while new heads immediately receive non-zero gradients at step 1).
* `mlp.w_gate/up`: copied unchanged (they consume the *normalized* values, which are unchanged).
* `attn.w_out` and `mlp.w_down`: preserved weights multiplied by `c` (the block output is
  written back into the scaled residual stream); new rows/columns are zero.
* `lm_head`: preserved rows `0..sd` copied unchanged; new rows `sd..dd` are Kaiming-initialized
  (multiplied by zero `final_norm` channels at step 0 for exact step-0 logits while unlocking
  non-zero step-1 gradients into the new residual channels).

Because the residual channels are scaled by `c`, the new mean-square is exactly
`c² · mean_old = mean_old · d_model_new / d_model_old`, i.e. the new RMS is exactly the
old RMS **including the epsilon term**. The normalized old channels therefore reproduce
the source values exactly, and new channels remain zero.

Attention heads keep the exact source `head_dim` (existing heads map to the same slot,
new heads have zero `q/k/v` and zero `w_out` rows). This is required because the RoPE
frequencies are `theta^(-2i/head_dim)`; changing `head_dim` would rotate existing pairs
differently. A wider model must therefore grow heads in lockstep: `d_model 768` with
source `head_dim 64` implies 12 heads. `--target-d-model` without `--target-heads`
derives the head count automatically; an inconsistent explicit `--target-heads` is a
clear error.

### Distributed checkpoints

Distributed checkpoints store full coordinator weights plus a `resume.worker` shard.
Growth starts from the coordinator tensors, fills any missing names from the worker
shard, validates the complete layer list against the config, grows it, and writes a
single local model with no worker snapshot. It can be loaded with `--warm-start` under
any `--stage-split-layer`.

## Recommended fine-tuning recipe

```bash
zigma-cli --train --warm-start checkpoints/grown_16l \
  --data data/zigma-foundation-v1-train/train.bin \
  --learning-rate 2e-4 --grad-clip 1.0 \
  --steps 500 --checkpoint-dir checkpoints/grown_16l_run
```

* Fresh optimizer state is mandatory (`--warm-start`, not `--resume`).
* `lr ≈ 2e-4` with a short warmup is a safe starting point; the identity blocks need a
  few steps before their zeroed output projections become useful.
* Keep `--grad-clip 1.0` while the newly inserted/duplicated parameters settle.
* Keep `--tokenizer-path` / dataset identity unchanged so resume/warm-start checks pass.
* For wide growth, `--noise-std 1e-4` can break symmetry between duplicated neurons. It
  intentionally introduces a tiny (< `1e-4` logit) perturbation.

## Observed verification and demo (Apple M4, fp32 CPU forward)

Source: a copy of the 35M foundation checkpoint `step_00006000`
(35.66M params, `d_model 512`, 8 layers, 8 heads, `d_ff 1536`, vocab 8192). The live
training run rotates its checkpoint directory (`--keep-checkpoints 5`), so copy the
checkpoint you intend to grow before running the demo.

| Growth | Result | Real-batch verification (4 batches, `seq_len 64`) |
| --- | --- | --- |
| 8 → 16 layers | 62.93M params | source loss 3.790957, grown loss 3.790957, max `|Δlogit|` **0.0** |
| `d_model 512→768`, `d_ff 1536→2304`, 8→12 heads | 73.94M params | source loss 3.790957, grown loss 3.790957, max `|Δlogit|` **3.24e-5** |

50-step `--warm-start` run on the 16-layer grown model (`seq_len 64`, batch 1, `lr 2e-4`,
grad clip 1.0, release CPU build):

```
[STEP 00001/50] loss: 3.2724 | 168.7 tok/s | lr 2.000e-4 | grad 6.2687
[STEP 00010/50] loss: 2.9633 | 104.0 tok/s | lr 2.000e-4 | grad 5.2853
[STEP 00020/50] loss: 4.0525 |  96.2 tok/s | lr 2.000e-4 | grad 6.2172
[STEP 00030/50] loss: 4.4637 |  95.0 tok/s | lr 2.000e-4 | grad 5.8909
[STEP 00040/50] loss: 3.9784 | 100.1 tok/s | lr 2.000e-4 | grad 5.7719
[STEP 00050/50] loss: 3.4138 | 101.4 tok/s | lr 2.000e-4 | grad 5.1874
```

The first loss (3.2724) equals the source checkpoint's loss on the same batch rather than
the ~9.01 cross-entropy of a fresh 8192-vocab model, confirming warm-start continuity.

## Throughput caveat

Growing the model costs throughput at the same batch/sequence geometry. Measured on the
same release fp32 CPU path, `seq_len 64`, batch 1:

| Model | Steady-state tok/s |
| --- | --- |
| 35M source (8 layers) | 163–179 |
| 63M, 16 layers (deep grown) | 95–104 |
| 74M, `d_model 768` (wide grown) | ~103 |

That is roughly **1.7×** slower per token for both grown variants. Expect fewer tok/s and
longer step times on Metal/CUDA as well; reduce batch size or `seq_len` if you are near
the memory limit. Growth is an offline operation and only needs CPU RAM (the 35M → 74M
growth used well under the 16 GiB budget).

## Tests

```bash
CARGO_BUILD_JOBS=6 cargo test -p zigma-core growth
CARGO_BUILD_JOBS=6 cargo test -p zigma-cli growth
CARGO_BUILD_JOBS=6 cargo check --workspace --all-targets
```

The core tests cover deep, wide, combined and `stack` growth logit parity, invalid
targets, `CheckpointManager` round-trip, and distributed-shard merging. The CLI test
exercises the `--verify` parity path and detects a deliberately tampered tensor.

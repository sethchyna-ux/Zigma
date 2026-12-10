# Agent prompt: Zigma model growth tool (deeper + wider)

You are working in the Zigma repo (`/Volumes/remove/Zigma`, Rust workspace: `zigma-core`, `zigma-cli`, `zigma-node`, `zigma-ui`). Implement a **checkpoint growth tool** that takes a trained from-scratch text-transformer checkpoint and produces a larger checkpoint that is **function-preserving** (same outputs/loss at step 0 of the grown model, within fp tolerance), so training can continue with `--warm-start`.

## Goal

`zigma-cli --grow-model --from <ckpt dir|file> --out <dir> [--target-layers N] [--target-d-model D] [--target-d-ff F] [--target-heads H] [--grow-depth-mode interleave|stack|append-identity] [--noise-std S] [--seed N] [--verify]`

Support:

1. **Deep growth** (more layers): keep d_model/heads/d_ff/vocab; insert new layers.
2. **Wide growth** (larger d_model and/or d_ff, optionally more heads): Net2Net-style widening.
3. Both in one invocation (widen first, then deepen).

## Hard requirements

- **Function preservation.** For new layers, zero the output projections (attention `o_proj` and MLP down-projection) so the residual stream is unchanged (identity block). For widening, duplicate neurons and divide the outgoing weights by the duplication count (Net2WiderNet); RMSNorm weights, embeddings, RoPE and attention head layout must stay consistent. d_model widening must keep the residual stream function-preserving (e.g. zero-pad the new residual channels in embeddings/norm scales so they contribute nothing, or document and implement a mathematically correct alternative). Add tiny optional noise (`--noise-std`, default 0) to break symmetry for duplicated neurons.
- `--verify` must run the old model and the grown model on a few real batches from `--data` and print max |logit diff| and loss for both; fail non-zero if the difference exceeds a stated tolerance.
- Output must be a valid Zigma checkpoint: `checkpoint.json` + `tensors-*.zbin` + `manifest.sha256`, written via the existing `CheckpointManager` in `zigma-core/src/training/checkpoint.rs` (do not hand-roll the format). Update `config` (`d_model`, `num_layers`, `num_heads`, `num_kv_heads`, `d_ff`, `max_seq_len` unchanged) and mark it warm-start only: **no optimizer state, step 0**, `resume`/worker snapshot fields cleared as required by `--warm-start`. Preserve `tokenizer_id`/`tokenizer_sha256`/dataset identity so `--tokenizer-path` checks still pass.
- Handle the **distributed worker snapshot**: the current checkpoints split layers across a Mac coordinator and an Arch/CUDA worker (`--stage-split-layer`). The grown checkpoint must be loadable by `--warm-start` with any `--stage-split-layer`; if the worker layers are stored separately in the snapshot, merge into one logical layer list first, grow, and re-emit in whatever form `--warm-start` expects. Read `zigma-core/src/training/trainer.rs` (warm-start path around the "Legacy checkpoint supports inference or weights-only warm start" messages) and `zigma-cli/src/args.rs` (`--warm-start`, `--stage-split-layer`) first.
- Validate the target config: `d_model % num_heads == 0`, head_dim multiple of 8 (FA2 / native kernels; prefer 64 or 128), `d_ff` sensible, targets >= source (never shrink). Clear errors via `thiserror`; **no `unwrap()`/`expect()`/`panic!` in non-test code**.
- Memory-aware: the Mac has 16 GiB. Stream tensors where practical; set `CARGO_BUILD_JOBS=4` for all cargo commands.
- Never print or log `ZIGMA_RPC_TOKEN` or any auth token.

## Deliverables

1. Core logic in `zigma-core/src/training/growth.rs` (new module, exported from `training/mod.rs`) with pure functions operating on the loaded tensors, unit-tested.
2. CLI wiring in `zigma-cli` (flag parsing in `args.rs`, dispatch in main) plus `--help` text.
3. Tests (`cargo test -p zigma-core growth` and CLI test): deep growth preserves logits within 1e-4 (fp32 CPU path); wide growth preserves logits; combined; invalid targets rejected; round-trip load via `CheckpointManager::load`.
4. A short doc `docs/model_growth.md`: math for each mode, recommended recipe (grow, then `--warm-start` with fresh optimizer, lr about 2e-4 with brief warmup, `--grad-clip 1.0`), and the throughput caveat (bigger model = fewer tok/s on Mac M4 + GTX 1070).
5. End-to-end demo: grow the 35M config (`d_model 512, 8 layers, 8 heads, d_ff 1536, vocab 8192`) to 16 layers and to `d_model 768, d_ff 2304, 12 heads`, run `--verify`, then a 50-step `--warm-start` run showing loss continues from the old value rather than resetting to about 9.

## Reference facts

- Model: decoder-only transformer, RoPE (theta 10000), RMSNorm (eps 1e-5), gated MLP, num_kv_heads == num_heads in current checkpoints, vocab 8192, tied/untied embeddings: check `zigma-core/src/training/model.rs`.
- Checkpoint code: `zigma-core/src/training/checkpoint.rs` (`TrainingCheckpoint`, `ResumeState`, `WorkerSnapshot`, `CheckpointManager::{load,save}`, `ZCKP` magic `.zbin` sidecars).
- Native stages (Metal/CUDA) live in `zigma-core/src/training/native_stage.rs`; growth operates on checkpoint tensors only and must not require touching kernels.
- Do NOT change `zigma-core/build.rs`, `zigma-node/build.rs` or the CUDA path.
- Verify with `CARGO_BUILD_JOBS=4 cargo check --workspace --all-targets` and the new tests before reporting. Report only results you actually observed.

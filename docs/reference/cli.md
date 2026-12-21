# CLI reference

The CLI is intentionally flag-driven rather than subcommand-driven. Print the
current generated help after building; it is the authority for defaults and
value validation:

```sh
cargo run -p zigma-cli -- --help
cargo run -p zigma-node -- --help
```

## Execution modes

Only one main execution mode may be selected at a time.

| Mode | Flag | Purpose |
| --- | --- | --- |
| Text training | `--train` | Train or resume the decoder-only Transformer locally or with a worker. |
| VLM training | `--train-vision` | Train the ViT/projector and optionally the Zigma language model on image-caption pairs. |
| Image adapter training | `--train-image-lora` | Train and export a diffusion LoRA adapter from a supported SD checkpoint. |
| Video adapter training | `--train-video-lora` | Train a local motion LoRA or temporal adapter from clips/frame folders. |
| Text generation | `--generate` | Generate from a Zigma checkpoint using the reference or custom inference backend. |
| Kernel probe | `--cubecl-probe` | Validate the custom WGSL pipeline against deterministic CPU references. |

`--reshard-checkpoint` is an offline conversion mode and cannot be combined
with an execution mode.

## Data and tokenizer options

- `--data FILE` selects text, JSONL, or pre-tokenized binary input.
- `--val-data FILE`, `--eval-interval N`, and `--eval-steps N` enable held-out
  evaluation for text training.
- `--tokenizer STRATEGY` selects `byte`, `char`, `bpe`, `gpt2-bpe`, `hf`,
  `hf-bpe`, `wordpiece`, `unigram`, `wordlevel`, `corpus-bpe`, or
  `byte-patch` (opt-in tokenizer-free byte patching; requires a raw byte
  corpus or `--tokenizer byte-patch`).
- `--tokenizer-path FILE` or `--vocab-file FILE` supplies the artifact used by
  the selected tokenizer.
- `--train-tokenizer`, `--tokenizer-vocab N`, and `--tokenizer-out FILE` train
  a corpus BPE artifact from the selected source.
- `--tokenize-data`, `--tokenize-output FILE` convert a source using the
  selected tokenizer.
- `--tokenize-dataset FILE` is the general converter for text/JSONL datasets;
  use `--validate-dataset FILE` to check a resulting binary and sidecar.
- `--split-dataset FILE` performs the CLI split path. For corpus BPE, the
  reproducible paragraph splitter is documented in [Corpus BPE preparation](../testing/corpus-bpe.md).

The [dataset preparation guide](../training/dataset-preparation.md) defines
the required order and the integrity rules. Training refuses an empty or
sidecar-mismatched binary.

## Training and checkpoint options

- `--model-size micro|default|15m|15m-bpe|50m` selects a preset; architecture
  dimensions can be overridden with `--d-model`, `--num-layers`, `--num-heads`,
  and `--d-ff`.
- `--training-backend cpu|wgpu` selects Burn autodiff execution.
- `--seq-len`, `--batch-size`, `--micro-batches`, `--steps`, `--learning-rate`,
  and `--grad-clip` control the optimizer workload.
- `--checkpoint-dir`, `--checkpoint-interval`, and `--keep-checkpoints` control
  snapshots. `--resume` restores optimizer/trainer state; `--warm-start`
  intentionally starts a fresh optimizer from checkpoint weights.
- `--allow-resume-overrides` permits explicit CLI overrides where the normal
  exact-resume checks would reject them.
- `--from-plan`, `--dry-run-plan`, `--plan-input`, and `--plan-output` select
  planner artifacts and preflight memory/link assumptions.

## Tokenizer-free byte-patch input and denoising

`--tokenizer byte-patch` opts into a tokenizer-free path that trains on raw
UTF-8 bytes (alphabet `0..=255` plus explicit `PAD`/`BOS`/`EOS`/`MASK`/`CTRL`
ids, identity `byte-patch:v1:261`). The default BPE/byte/char tokenizer path
is unchanged.

- `--patch-layout byte-grid|patch-pooled` selects the sequence layout
  (one backbone position per byte, or per pooled patch).
- `--patcher fixed-stride|entropy-threshold` selects the boundary policy;
  `--patch-stride N`, `--patch-utf8-safe`, `--patch-threshold`,
  `--patch-min`, and `--patch-max` tune it.
- `--denoise off|patch-span|block-byte|noisy-byte|latent-patch` enables an
  opt-in denoising objective. `--denoise-mask-ratio`,
  `--denoise-swap-prob`, `--denoise-drop-prob`, `--denoise-typo-prob`,
  `--denoise-latent-sigma`, `--denoise-latent-dropout`, and
  `--denoise-seed` tune it.
- Denoising is UTF-8 safe: masks, placeholder drops, swaps, and substitutions
  act on whole codepoint segments, and a window cut mid-codepoint keeps its
  orphan head untouched. Sequence length is preserved.

Example:

```sh
zigma-cli --train --tokenizer byte-patch \
  --patch-layout byte-grid --patch-stride 4 --patch-utf8-safe \
  --denoise patch-span --denoise-mask-ratio 0.15 --data corpus.txt
```

## Distributed options

- `--arch-worker URL` connects the coordinator to `zigma-node`.
- `--rpc-token TOKEN` or `ZIGMA_RPC_TOKEN` supplies the optional bearer token.
- `--split-mode layer|row`, `--stage-split-layer`, and `--tensor-split` select
  the supported placement strategy.
- `--boundary-dtype f32|fp16|bf16` selects the boundary wire format. Pascal
  GTX 1070 operation should use FP16 or FP32; it does not have native BF16.
- `--pipeline-depth N` controls in-flight pipeline micro-batches.

`zigma-node` listens on `127.0.0.1:50051` by default. Use `--listen`,
`--node-id`, `--allowed-model-dir`, `--auth-token`, `--tls-cert`, and
`--tls-key` for a deployed worker. The [RPC guide](../operations/rpc-token-and-app-bundle.md)
and [SM 6.1 guide](../operations/gtx1070-sm61-conda.md) cover deployment
details.

## Inference and adapter options

- `--checkpoint`, `--prompt`, `--max-new-tokens`, `--temperature`, `--top-k`,
  `--top-p`, and `--stream-generation` control text generation.
- `--kernel-backend custom|wgsl|cpu|existing`, `--compare-kernels`,
  `--kernel-tile`, and `--attention-tile` select or compare inference paths.
- `--lora`, `--lora-patches`, `--lora-apply-mode`, `--auto-fit`,
  `--offload-dir`, and `--paged-weights-dir` apply supported inference and
  placement features. Runtime LoRA patches on row-parallel generation remain
  unsupported.
- `--vision-checkpoint` and `--image` select the multimodal captioning path;
  it requires the compatible Zigma language-model checkpoint and vision
  checkpoint rather than a standalone diffusion file.

For image/video adapter flags, use the [vision and image-LoRA guide](../training/vision-and-image-lora.md)
because checkpoint family, resolution, caption, and resume identity rules are
part of the training contract.

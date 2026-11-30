# Vision and image-LoRA training

Zigma has two image-training paths:

- `--train-vision` trains the ViT encoder, multimodal projector, and optionally
  the Zigma language model against image-caption pairs.
- `--train-image-lora` trains a frozen SD 1.5 or SDXL UNet with persistent LoRA
  adapters and exports a Kohya-compatible adapter.

## Dataset preparation

For VLM training, use a directory containing supported images and sibling
captions with the same stem:

```text
dataset/
  image-0001.png
  image-0001.txt
  image-0002.jpg
  image-0002.txt
```

The loader accepts PNG, JPEG, and WebP files. Captions must be non-empty;
images are decoded during dataset loading. It computes an ordered SHA-256
identity from each caption and image byte stream. The identity is saved with
the vision checkpoint and exact resume refuses a changed dataset.

VLM captions use the same [modular tokenizer system](modular-tokenizers.md) as
text training and inference. Reuse the exact tokenizer artifact across those
workflows so checkpoint identities and vocabulary sizes remain compatible.

Run the non-destructive dataset audit before training:

```sh
bash scripts/audit-vision-dataset.sh data/cora_sdxl_train_images
bash scripts/audit-vision-dataset.sh data/train-images data/validation-images
```

The audit reports missing or orphan captions, zero-byte files, unreadable
images, duplicate image hashes, and train/validation image overlap. It does
not delete or rewrite anything. Keep validation images physically separate
from training images; the CLI rejects content overlap when both paths are
provided.

The VLM path center-crops non-square images before resizing to the configured
ViT edge length. This avoids geometric stretching but may remove content near
the sides. The image-LoRA path uses aspect buckets by default and records the
SDXL crop metadata in its conditioning IDs.

## VLM training

Minimal local run:

```sh
cargo run -p zigma-cli -- \
  --train-vision --training-backend cpu \
  --vision-data data/vision-train \
  --val-vision-data data/vision-validation \
  --model-size micro --seq-len 128 --steps 10 \
  --micro-batches 1 --checkpoint-interval 5 \
  --checkpoint-dir ./checkpoints/vision-smoke
```

Use `--freeze-llm` to train only the visual encoder and projector. Vision
checkpoints include vision weights, optimizer moments, cursor, dataset
identity, and SHA-256 digests. A legacy checkpoint without those fields can be
used with `--warm-start`; it is intentionally rejected for exact resume.

## Image-LoRA training

The image-LoRA path accepts optional sibling `.txt` captions and falls back to
`--default-caption` when one is absent:

```sh
cargo run -p zigma-cli -- \
  --train-image-lora \
  --base-model models/CyberRealistic_FINAL_FP16.safetensors \
  --image-dir data/cora_sdxl_train_images \
  --lora-output ./runs/image-lora-smoke.safetensors \
  --resolution 512 --steps 2 --micro-batches 1
```

`models/cora_qwen.safetensors` and `models/cora_dpo_13m_modern.safetensors`
are language-model checkpoints, while `models/cora_image_lora.safetensors`
is an adapter. None is a standalone SD base checkpoint for
`--train-image-lora`; use a complete SD 1.5/SDXL checkpoint such as
`models/CyberRealistic_FINAL_FP16.safetensors`.

SDXL is detected from checkpoint keys. Frozen UNet weights remain detached;
LoRA parameters and optimizer state stay in F32. Training uses VAE latent
pre-encoding, caption embeddings, Min-SNR weighting when enabled, global
gradient clipping, atomic adapter export, and a resumable sidecar.

The sidecar records and verifies the dataset SHA-256, base checkpoint SHA-256,
model family, rank, alpha, effective resolution, and micro-batch count.
Changing any of these requires a fresh run; it must not silently continue an
optimizer trajectory built for different inputs.

## Verification

```sh
cargo fmt --all -- --check
cargo check -p zigma-core -p zigma-cli
cargo test -p zigma-core training::vision::tests -- --nocapture
cargo test -p zigma-core training::image_lora::tests -- --nocapture
cargo test -p zigma-core training::lora_unet::tests -- --nocapture
```

For a real-data smoke run, use temporary output and checkpoint directories,
inspect step/loss events, confirm the adapter and resume sidecar exist, then
rerun with `--resume` against the unchanged dataset. Do not use the production
adapter as a test output.

The CLI prints and flushes explicit `UNet forward`, `backward`, and `optimizer
update` phases for each step. These phases can be substantially slower than
dataset loading because the full frozen diffusion UNet must participate in
backpropagation to compute LoRA gradients.

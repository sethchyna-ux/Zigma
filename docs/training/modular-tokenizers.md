# Modular tokenizers

Zigma resolves one tokenizer configuration across text training, VLM caption
training, dataset conversion, checkpoint resume, and inference. A checkpoint
stores the resolved tokenizer identity, so a different vocabulary or artifact
cannot be substituted silently.

## Strategies

| Strategy | Artifact | Use |
| --- | --- | --- |
| `auto` | Optional | Detect `vocab.json` or any Hugging Face `tokenizer.json`; byte fallback without a file |
| `byte` | None | Lossless UTF-8 bytes with a fixed 256-token vocabulary |
| `char` | `vocab.json` | Strict character vocabulary; unknown characters are errors |
| `bpe` | Optional | Backward-compatible GPT-2 BPE, or an artifact-backed tokenizer when a path is supplied |
| `gpt2-bpe` | None | Built-in GPT-2 `r50k_base` vocabulary |
| `hf` | `tokenizer.json` | Auto-detected Hugging Face BPE, WordPiece, Unigram, or WordLevel model |
| `hf-bpe` | `tokenizer.json` | Hugging Face BPE with model-family validation |
| `wordpiece` | `tokenizer.json` | Hugging Face WordPiece with model-family validation |
| `unigram` | `tokenizer.json` | Hugging Face Unigram/SentencePiece-style model with validation |
| `wordlevel` | `tokenizer.json` | Hugging Face WordLevel model with validation |
| `corpus-bpe` | `tokenizer.json` | Zigma-trained byte-level BPE with model-family validation |

## Train a project tokenizer

Split the corpus before fitting the tokenizer. Train only on the training
split; validation and test text must remain held out to avoid vocabulary
leakage.

```sh
cargo run -p zigma-cli -- \
  --train-tokenizer \
  --data data/splits/train.txt \
  --tokenizer-vocab 8192 \
  --tokenizer-out data/tokenizer.json
```

Use that artifact consistently for conversion, language-model training, and
vision-caption training:

```sh
cargo run -p zigma-cli -- \
  --tokenize-dataset data/splits/train.txt \
  --tokenize-output data/splits/train.bin \
  --tokenizer corpus-bpe \
  --tokenizer-path data/tokenizer.json

cargo run -p zigma-cli -- \
  --train --data data/splits/train.bin \
  --tokenizer corpus-bpe \
  --tokenizer-path data/tokenizer.json

cargo run -p zigma-cli -- \
  --train-vision --vision-data data/real_vision/train \
  --tokenizer corpus-bpe \
  --tokenizer-path data/tokenizer.json
```

For inference, place `tokenizer.json` beside the checkpoint or pass the same
`--tokenizer` and `--tokenizer-path`. Zigma verifies the artifact SHA-256,
tokenizer identity, and vocabulary size against checkpoint metadata.

## Adding another implementation

Implement the `Tokenizer` trait, add a `TokenizerKind`, and register it in
`TokenizerRegistry`. All existing consumers use the registry-backed
`ModularTokenizer`, so training and inference receive the new implementation
without separate resolver logic.

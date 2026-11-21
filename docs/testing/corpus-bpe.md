# Corpus BPE preparation

Create held-out data before training the tokenizer:

```sh
python3 scripts/prepare-bpe-split.py data/master_train.txt data/bpe8k-heldout
cargo run -p zigma-cli -- --train-tokenizer --tokenizer-vocab 8192 --data data/bpe8k-heldout/train.txt --tokenizer-out data/bpe8k-heldout/tokenizer.json
cargo run -p zigma-cli -- --tokenize-data --tokenizer-path data/bpe8k-heldout/tokenizer.json --data data/bpe8k-heldout/train.txt
cargo run -p zigma-cli -- --tokenize-data --tokenizer-path data/bpe8k-heldout/tokenizer.json --data data/bpe8k-heldout/validation.txt
```

The split hashes and deduplicates paragraphs. It prevents exact paragraph overlap,
but is not a document-disjoint split. The manifest records source and split hashes.
The preparation command refuses to overwrite an existing destination.

Train a fresh model with `--tokenizer-path data/bpe8k-heldout/tokenizer.json`,
`--data data/bpe8k-heldout/train.bin`, `--val-data data/bpe8k-heldout/validation.bin`,
`--eval-interval 250`, `--eval-steps 16`, and `--grad-clip 1.0`.
Do not warm-start byte-level embeddings into a BPE model. Vocabulary size is
derived from the trained artifact; the requested vocabulary is an upper bound.
An 8192-token embedding and output head also increase the 50m preset's parameter count.

Exact CLI resume requires the same tokenizer artifact. Its SHA-256 is recorded
in the saved trainer configuration. Keep the JSON alongside the run artifacts.

Per-token validation losses cannot be compared across byte and BPE models.
Bits per byte requires summed held-out negative log likelihood divided by
the evaluated original byte count and ln(2). Whole-corpus compression ratios
are not exact byte counts for a partial validation window.

## Verified preparation (2026-11-16)

The 8192-token artifact in `data/bpe8k-heldout/tokenizer.json` produced
5,409,653 training tokens and 97,425 validation tokens. A CPU smoke model
(d_model=16, two layers, 267,344 parameters) trained through step 2 and
resumed exactly through step 4 under `checkpoints/bpe8k-smoke-20261116`.
Checkpoint inspection confirmed cursor advancement, changed weights,
nonempty optimizer moments, clipping threshold 1.0, and matching tokenizer SHA-256.
Resume without the tokenizer was rejected. This verifies plumbing, not model
quality or GPU capacity. Distributed clipping currently applies independently
to each pipeline stage, not to the combined model-wide norm.

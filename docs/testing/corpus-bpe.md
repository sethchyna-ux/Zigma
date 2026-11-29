# Corpus BPE preparation

Create held-out data before training the tokenizer. Use one canonical output
directory and keep the generated manifest with the artifacts:

```sh
python3 scripts/prepare-bpe-split.py data/master_train.txt data/bpe8k-canonical
cargo run -p zigma-cli -- --train-tokenizer --tokenizer-vocab 8192 --data data/bpe8k-canonical/train.txt --tokenizer-out data/bpe8k-canonical/tokenizer.json
cargo run -p zigma-cli -- --tokenize-data --tokenizer-path data/bpe8k-canonical/tokenizer.json --data data/bpe8k-canonical/train.txt
cargo run -p zigma-cli -- --tokenize-data --tokenizer-path data/bpe8k-canonical/tokenizer.json --data data/bpe8k-canonical/validation.txt
```

The split hashes and deduplicates paragraphs. It prevents exact paragraph overlap,
but is not a document-disjoint split. The manifest records source and split hashes.
The preparation command refuses to overwrite an existing destination.

Train a fresh model with `--tokenizer-path data/bpe8k-canonical/tokenizer.json`,
`--data data/bpe8k-canonical/train.bin`, `--val-data data/bpe8k-canonical/validation.bin`,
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

## Reproducibility requirements

The manifest records both the raw source SHA-256 and the normalized-source
SHA-256. The splitter normalizes CRLF and CR line endings to LF before hashing
paragraphs, preventing mixed line endings from changing the train/validation
partition. Rebuild the tokenizer and binaries whenever the source or split
manifest changes.

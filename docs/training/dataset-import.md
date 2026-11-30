# One-click dataset imports

The Dataset & Corpus Manager can turn a new text, Markdown, or JSONL file into
a verified, pre-tokenized catalog entry in one action.

1. Choose the catalog directory and the new data file.
2. Give the dataset a clear label.
3. Select a [modular tokenizer](modular-tokenizers.md) and, when required, its
   artifact.
4. Select **Import + verify SHA + tokenize**.

An import never edits the original or overwrites an existing dataset label. It
copies the source into a temporary directory, compares the source and copied
SHA-256 identities, tokenizes the verified copy, verifies the binary sidecar,
and only then publishes the complete directory to the catalog.

For a label such as `Product Support 2026`, the catalog entry is:

```text
product-support-2026/
├── product-support-2026.source.txt
├── product-support-2026.tokens.bin
├── product-support-2026.tokens.bin.meta.json
└── product-support-2026.dataset.json
```

The dataset manifest records the human label, original and imported source,
source SHA-256, tokenizer strategy, tokenizer identity, tokenizer artifact
SHA-256 when applicable, vocabulary size, token count, and binary SHA-256. When
an artifact is supplied, the import copies it into the catalog entry and stores
a relative artifact filename, so the imported dataset remains portable.
Reusing a label is rejected so previous imports cannot be replaced silently.

Split training, validation, and test data before training a corpus tokenizer.
Fit the tokenizer on the training split only, then import each split with the
same tokenizer artifact. This keeps held-out evaluation independent.

## Create a custom tokenizer in the UI

In Dataset & Corpus Manager, select the training corpus in the dataset table,
open **Tokenize to .bin**, set **Target Vocab Size** to a value from 512 to
65,536, and choose the output `tokenizer.json` path. Click **Train Custom BPE
JSON**. The UI reloads the saved artifact before reporting success and adds it
to the dataset catalog. Use the same tokenizer path when starting text or VLM
training, and use **Start Pre-Tokenization** to create the matching `.bin`
stream.

The selected file is the tokenizer's training corpus. Select a training split,
not a validation or test file, to avoid vocabulary leakage.

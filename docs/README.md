# Zigma documentation

This is the documentation map for the Zigma workspace. Start with the
[project README](../README.md) for installation and copyable command examples,
then use the guides below for a specific workflow.

## Status vocabulary

- **Implemented** means the behavior is present in the current source tree and
  covered by a focused test or verification command.
- **Experimental** means the path exists and can be exercised, but hardware,
  performance, or format coverage is narrower than the default path.
- **Design/specification** means the document records an intended architecture
  or policy boundary; it is not a claim that every described capability is
  shipped.
- **Unsupported** means the current code rejects or does not execute the path.

When a document describes a design rather than a user workflow, it says so at
the top of the document. Paths, model files, and generated datasets in examples
are operator-owned artifacts and are not part of the repository.

## Start here

| Need | Read |
| --- | --- |
| Build the workspace or launch Zigma Desktop | [README](../README.md) |
| Understand the desktop application | [Desktop UI guide](ui/desktop-ui.md) |
| Prepare, split, tokenize, and validate data | [Dataset preparation](training/dataset-preparation.md) |
| Import data through the UI | [Dataset imports](training/dataset-import.md) |
| Choose or train a tokenizer | [Modular tokenizers](training/modular-tokenizers.md) |
| Run text, VLM, image-LoRA, or video-LoRA training | [Vision and adapter training](training/vision-and-image-lora.md) |
| Connect a remote worker | [RPC token and app bundle](operations/rpc-token-and-app-bundle.md) |
| Operate the GTX 1070 worker | [GTX 1070 SM 6.1 environment](operations/gtx1070-sm61-conda.md) |
| Contribute a code or documentation change | [Contributing](../CONTRIBUTING.md) |

## Documentation by area

### Architecture

The [architecture index](architecture/README.md) labels each design record as
implemented, experimental, or specification and links the invariants and
failure modes for training, placement, kernels, security, and runtime work.

### Training and data

- [Dataset preparation](training/dataset-preparation.md) — safe ordering of
  source audit, split, tokenizer fitting, conversion, sidecar validation, and
  held-out evaluation.
- [Dataset imports](training/dataset-import.md) — verified UI catalog imports.
- [Modular tokenizers](training/modular-tokenizers.md) — supported strategies
  and artifact identity rules.
- [Vision and image-LoRA training](training/vision-and-image-lora.md) — VLM,
  diffusion LoRA, dataset audits, and checkpoint identity.
- [Corpus BPE preparation](testing/corpus-bpe.md) — reproducible BPE split and
  evaluation procedure.

### Operations

- [Operations index](operations/README.md) — bundle, RPC, GPU worker, and
  network safety notes.
- [RPC token and app bundle](operations/rpc-token-and-app-bundle.md) — optional
  bearer authentication, TLS, token discovery, and macOS packaging.
- [GTX 1070 SM 6.1 Conda environment](operations/gtx1070-sm61-conda.md) — the
  Python 3.11/custom PyTorch wheel and CUDA 12.6 requirements.

### Reference

- [CLI reference](reference/cli.md) — execution modes and option groups; run
  `--help` for the generated full flag list.

### Testing and evaluation

- [Testing index](testing/README.md) — validation layers and the recommended
  local/CI checks.
- [Golden trajectories and evaluation](testing/GOLDEN_TRAJECTORIES_AND_EVALUATION.md)
  — deterministic behavioral evaluation.
- [Corpus BPE preparation](testing/corpus-bpe.md) — data/tokenizer checks.

### Design records

The [architecture index](architecture/README.md) is the canonical list. The
individual records remain useful as design history, but their status labels
should be read before treating a proposal as an operational guarantee.

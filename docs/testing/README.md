# Testing and verification

Use the smallest layer that answers the question, then run the broader gates
before merging.

## Focused checks

```sh
cargo test -p zigma-core --lib
cargo test -p zigma-core --test correct_training
cargo test -p zigma-core --test training_failures
cargo test -p zigma-core --test custom_wgsl
cargo test -p zigma-core --test behavioral_validation_test
cargo test -p zigma-ui --bin zigma-ui -- --nocapture
```

The trainer learning probe checks that a small learnable corpus reduces loss;
it is a regression signal for optimizer/data plumbing, not evidence of useful
generalization.

## Dataset checks

```sh
cargo run -p zigma-cli -- --validate-dataset PATH/to/train.bin
bash scripts/audit-vision-dataset.sh TRAIN_DIR [VALIDATION_DIR]
bash scripts/audit-video-dataset.sh VIDEO_DIR [MIN_FRAMES]
```

These checks are read-only. A successful binary validation includes sidecar
identity and SHA-256 checks; it does not judge semantic quality or leakage in a
plain-text corpus, so perform the split/deduplication steps separately.

## GPU and distributed checks

```sh
cargo run -p zigma-cli -- --cubecl-probe
WGPU_BACKEND=vulkan cargo run -p zigma-cli -- --cubecl-probe
cargo build -p zigma-cli -p zigma-node
scripts/testing/distributed-resume.sh
```

For the Pascal worker, follow the [SM 6.1 operations guide](../operations/gtx1070-sm61-conda.md)
and require a real `sm_61` CUDA self-check. A successful process start alone is
not a GPU verification.

## Full repository gate

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
bash scripts/security/scan-secrets.sh --all
bash tests/security/test_secret_gate.sh
cargo deny check
```

For macOS packaging also run the bundle checks in the [Desktop UI guide](../ui/desktop-ui.md).
See [Golden trajectories and evaluation](GOLDEN_TRAJECTORIES_AND_EVALUATION.md)
for deterministic behavioral evaluation and its limitations.

# Contributing to Zigma

Read the [project README](README.md) and [documentation map](docs/README.md)
before changing a workflow. Zigma spans model math, WGPU kernels, dataset
identity, checkpoint persistence, gRPC orchestration, governance helpers, and
the Desktop UI; a small flag or metadata change can affect several of them.

## Development principles

1. Keep model math, execution backends, and orchestration boundaries explicit.
2. Treat checkpoints and dataset sidecars as recoverable, versioned state.
3. Prefer deterministic CPU references before GPU optimization.
4. Do not claim a hardware path is supported until it has been exercised on the
   target CPU, Metal, Vulkan, or CUDA environment.
5. Keep custom WGSL inference separate from Burn autodiff training until the
   operation has a tested backward implementation.
6. Preserve security and privacy guardrails when adding logs, prompts, context,
   credentials, or external integrations.

## Local setup

```sh
git clone <repository-url>
cd Zigma
cargo build --workspace
scripts/security/install-hooks.sh
```

Use stable Rust and Cargo. Do not install dependencies globally as part of a
code change; document platform prerequisites instead. The GTX 1070 worker has
additional Python 3.11/custom-wheel requirements; see the [SM 6.1 guide](docs/operations/gtx1070-sm61-conda.md).

## Change workflow

1. Identify the owning crate and read the nearest architecture or workflow
   document.
2. Add or update a focused test before changing behavior where practical.
3. Implement the smallest complete change, keeping failure paths explicit.
4. Run formatting, focused tests, and Clippy proportional to the change.
5. Run secret scanning before committing.
6. Update the README or the relevant docs index when a command, default,
   limitation, protocol, file format, or UI surface changes.

Useful checks:

```sh
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
bash scripts/security/scan-secrets.sh --all
bash tests/security/test_secret_gate.sh
cargo deny check
```

For a faster inner loop:

```sh
cargo test -p zigma-core --lib
cargo test -p zigma-core --test correct_training
cargo test -p zigma-core --test custom_wgsl
cargo test -p zigma-ui --bin zigma-ui -- --nocapture
```

## Data and training changes

Training changes must state whether they affect local CPU behavior, local WGPU
behavior, distributed coordinator/worker behavior, checkpoint schema or resume
compatibility, dataset identity/cursor semantics, tokenizer identity, or
optimizer/numerical parity.

When changing checkpoint structures, preserve versioned decoding and add a
round-trip test. A binary dataset change must update its sidecar validation and
test empty files, stale hashes, byte-length mismatches, and tokenizer conflicts.
JSONL conversion must fail loudly on malformed records and deduplicate extracted
semantic text when making train/validation splits.

For vision or video data, keep audit commands read-only and test missing,
unreadable, empty, duplicate, and cross-split inputs. Never commit datasets,
checkpoints, model weights, or generated catalog artifacts.

## GPU and custom WGSL changes

For a new kernel:

1. Add a CPU numerical reference.
2. Add compiler diagnostics for invalid inputs.
3. Validate emitted WGSL through Naga.
4. Exercise execution and readback on the intended WGPU backend.
5. Compare numerical output with a documented tolerance.
6. Benchmark compile, upload, dispatch, and readback separately.

```sh
cargo run -p zigma-cli -- --cubecl-probe
WGPU_BACKEND=vulkan cargo run -p zigma-cli -- --cubecl-probe
```

Do not describe a scalar correctness implementation as a performance feature.
Do not connect a custom inference kernel to autodiff training without tested
backward behavior.

## Distributed worker development

`zigma-node` defaults to worker mode; `--worker` remains a compatibility flag.
Worker RPC authentication is optional for loopback development and should be
paired with TLS and a bearer token for non-loopback deployment:

```sh
nvidia-smi
vulkaninfo --summary
cargo run -p zigma-node -- \
  --worker --listen 0.0.0.0:50051 --node-id arch-worker-nvidia \
  --auth-token "$ZIGMA_RPC_TOKEN"
```

The coordinator owns the combined checkpoint directory and receives worker
snapshots over gRPC; no shared filesystem mount is required. State-changing RPCs
are not silently retried. Use the last complete coordinator checkpoint after a
worker or network failure.

## Desktop UI and bundle changes

UI changes should preserve CLI equivalence and keep long-running operations in
the bridge/subprocess path. Add a focused UI test for state or command parsing,
then verify the macOS bundle when touching menus, resources, or packaging:

```sh
cargo test -p zigma-ui --bin zigma-ui -- --nocapture
bash scripts/bundle-macos-app.sh --release
plutil -lint Zigma.app/Contents/Info.plist
codesign --verify --deep --strict Zigma.app
```

The bundle does not carry secrets. The script skips ad-hoc signing on exFAT.

## Documentation requirements

Update documentation when you add/remove a CLI option; change a default, model
preset, tokenizer, checkpoint format, gRPC message, size limit, timeout, retry
rule, GPU backend, security behavior, data-handling rule, or UI workflow.

Use the status vocabulary in [docs/README.md](docs/README.md). Architecture
records must describe invariants, failure modes, and known limitations, not
only the happy path. README examples must be copyable and must not contain
credentials or private machine paths.

## Security and privacy

Never commit API keys, tokens, private keys, passwords, or realistic secrets.
Use environment variables or a secret manager at execution boundaries. Treat
user datasets and generated checkpoints as potentially sensitive. AI-assisted
changes require human review under repository governance policy.

## Commit checklist

- [ ] Scope and owning crate are clear.
- [ ] Tests cover the changed behavior and failure path.
- [ ] `cargo fmt --all -- --check` passes.
- [ ] Relevant `cargo test` targets pass.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes.
- [ ] Secret scan and `cargo deny check` pass.
- [ ] README/docs updated if behavior changed.
- [ ] No checkpoints, datasets, build outputs, or credentials are staged.

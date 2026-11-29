# Contributing to Zigma

This is the practical development guide for Zigma. Read the project README
first for the architecture and user-facing commands.

## Development principles

1. Keep model math, execution backends, and orchestration boundaries explicit.
2. Treat checkpoints as recoverable state, not incidental log files.
3. Prefer deterministic tests and CPU references before GPU optimization.
4. Do not claim a hardware path is supported until it has been exercised on the
   target backend (Metal, Vulkan, or CPU).
5. Keep custom WGSL inference separate from Burn autodiff training until the
   operation has a tested backward implementation.
6. Preserve security and privacy guardrails when adding logging, prompts,
   context, or external integrations.

## Local setup

```sh
git clone <repository-url>
cd Zigma
cargo build --workspace
scripts/security/install-hooks.sh
```

The project uses stable Rust and a Cargo workspace. Do not install dependencies
globally as part of a code change; document platform prerequisites instead.

## Making a change

1. Identify the owning crate and read the nearest architecture document.
2. Add or update a focused test before changing behavior where practical.
3. Implement the smallest complete change, keeping error paths explicit.
4. Run formatting, unit tests, targeted integration tests, and Clippy.
5. Run the secret scanner before committing.
6. Update README or architecture documentation when a command, limitation, or
   protocol changes.

Useful checks (also enforced automatically in `.github/workflows/ci.yml`):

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
```

## Training changes

Training changes must state whether they affect local CPU behavior, local WGPU
behavior, distributed coordinator behavior, distributed worker behavior,
checkpoint schema/resume compatibility, dataset identity/cursor semantics, or
optimizer/numerical parity.

When changing checkpoint structures, preserve versioned decoding and add a
round-trip test. A distributed checkpoint is valid only when coordinator and
worker steps, optimizer state, topology, and dataset identity agree.

When changing distributed RPCs, test stale session IDs, step mismatches, worker
restart, transport failure, and checkpoint recovery. State-changing RPCs must
not be silently retried.

## GPU and custom WGSL changes

For a new kernel:

1. Add a CPU numerical reference.
2. Add IR/compiler diagnostics for invalid inputs.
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

Build the worker on the operating system where it will run. macOS binaries do
not run on Linux; for an Arch/NVIDIA worker, build or copy source and run Cargo
on the Arch host. Verify:

`zigma-node` defaults to worker mode (`--worker` is retained as a compatibility
flag). Worker RPC is unauthenticated; keep the listener on a trusted network or
configure TLS with `--tls-cert` and `--tls-key`:

```sh
nvidia-smi
vulkaninfo --summary
cargo run -p zigma-node -- \
  --worker --listen 0.0.0.0:50051 --node-id arch-worker-nvidia
```

From the coordinator host, verify the direct-link address and port:

```sh
ping WORKER_IP
nc -vz WORKER_IP 50051
```

The coordinator owns the combined checkpoint directory and receives worker
snapshots over gRPC (`StreamCheckpointChunk`); no shared filesystem mount is
required. Use the last complete checkpoint after a worker or network failure;
never resume from an incomplete or worker-only snapshot.

## Documentation requirements

Update documentation when you add/remove a CLI option; change a default, model
preset, tokenizer, or checkpoint format; change a gRPC message, size limit,
timeout, or retry rule; add a GPU backend; or change security, retention, or
data-handling behavior.

Architecture documents should describe invariants, failure modes, and known
limitations, not only the happy path. README examples must be copyable and
must not contain credentials or private machine paths.

## Security and privacy

Never commit API keys, tokens, private keys, passwords, or realistic secrets.
Use environment variables or a secret manager at execution boundaries. Treat
user datasets and generated checkpoints as potentially sensitive; do not add
them to source control.

AI-assisted changes require human review under the repository governance policy.
Reviewers should verify tests, failure handling, security boundaries, and any
claims about GPU correctness or performance.

## Commit checklist

- [ ] Scope and owning crate are clear.
- [ ] Tests cover the changed behavior and failure path.
- [ ] `cargo fmt --all -- --check` passes.
- [ ] Relevant `cargo test` targets pass.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes.
- [ ] Secret scan (`scripts/security/scan-secrets.sh --all`) and `cargo deny check` pass.
- [ ] README/architecture docs updated if behavior changed.
- [ ] No checkpoints, datasets, build outputs, or credentials are staged.

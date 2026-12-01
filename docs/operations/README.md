# Operations

## Build and packaging

- [Desktop UI guide](../ui/desktop-ui.md) — launch, native menus, zoom, and
  bundle verification.
- [RPC token and app bundle](rpc-token-and-app-bundle.md) — worker auth, TLS,
  token discovery, and macOS launch behavior.

## Compute workers

- [GTX 1070 SM 6.1 Conda environment](gtx1070-sm61-conda.md) — Python 3.11,
  custom PyTorch wheel, CUDA 12.6, and the verified endpoint `10.77.0.2:50051`.

The worker defaults to loopback and unauthenticated RPC for local development.
For any non-loopback listener, use a trusted network at minimum and prefer both
TLS and a bearer token. The node prints a warning when it binds a non-loopback
address without TLS.

## Operational invariants

- Keep datasets, checkpoints, model weights, token files, and private keys out
  of source control.
- Resume only from a complete checkpoint whose dataset/tokenizer identity still
  matches the current inputs.
- Treat a CPU fallback or an unverified CUDA capability as a failed GPU setup,
  not as successful acceleration.
- Use the last complete coordinator checkpoint after a worker or transport
  failure; state-changing RPCs are not silently retried.

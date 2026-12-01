# Zigma Desktop UI

Zigma Desktop is the `zigma-ui` crate, packaged as `Zigma.app` on macOS. It is
an egui front end over the same CLI and bridge commands used by the workspace;
it does not define a separate training or checkpoint format.

## Build and launch

From the repository root:

```sh
cargo run -p zigma-ui

# macOS distributable bundle
bash scripts/bundle-macos-app.sh --release
open Zigma.app
```

The bundle contains the UI executable, a CLI executable, and optional bundled
CLIP tokenizer assets. It does not contain datasets, checkpoints, model weights,
or RPC credentials. Use `--skip-build` only after the matching release
binaries already exist in `target/release`.

## Main surfaces

| Surface | Purpose |
| --- | --- |
| Training studio | Configure local text/VLM/adapter runs, tokenizer identity, validation, checkpointing, and remote worker settings. |
| Checkpoints | Inspect run metadata, dataset/tokenizer identity, validation results, and resume information. |
| Datasets & Corpus | Scan datasets, import verified sources, train a custom BPE artifact, tokenize, and validate binary sidecars. |
| Inference / WGSL | Generate text, stream CPU tokens, inspect token telemetry, and compare custom kernels with the CPU reference. |
| Image Studio | Build and inspect image/video graphs and launch supported diffusion workflows. Motion-module execution is currently rejected by the graph validator. |
| Compute planner | Model layer or row/tensor placement, link budgets, offload assumptions, and executable plan artifacts. |
| Security center | Run local security probes and inspect policy/audit information exposed by the workspace. |

The compact runtime header is collapsed by default. Expand **Runtime** when
changing the workspace, CLI path, worker endpoint, or RPC token. The bottom
drawer is the single resizable drawer and contains **Terminal** plus **CLI Sync
& Generator**.

## macOS menus and zoom

The macOS bundle installs native **Zigma**, **View**, and **Help** menus. The
View menu includes **Zoom In**, **Zoom Out**, **Reset Zoom**, and **Enter Full
Screen**. The keyboard equivalents are `⌘+`, `⌘−`, and `⌘0`; egui keyboard zoom
is enabled as well. Zoom is a UI scale operation and does not change image
canvas zoom or model inference parameters.

## Runtime data and safety

- Workspace profiles are stored under `.zigma/zigma_profiles.json` when the
  user saves them.
- The UI can read a bearer token from `ZIGMA_RPC_TOKEN`, `.zigma/rpc_token`,
  `.zigma/token`, or `~/.config/zigma/rpc_token`; keep those files outside source
  control with restrictive permissions.
- Dataset imports copy into a catalog and publish only after source and binary
  identity checks pass. Originals are not edited.
- Training, generation, and conversion are subprocess/bridge operations whose
  output is shown in the terminal drawer; a successful UI launch does not prove
  that a selected GPU, model, dataset, or worker is usable.

## UI verification

After UI changes, run the focused tests and, on macOS, rebuild the bundle:

```sh
cargo test -p zigma-ui --bin zigma-ui -- --nocapture
bash scripts/bundle-macos-app.sh --release
plutil -lint Zigma.app/Contents/Info.plist
codesign --verify --deep --strict Zigma.app
```

The last command is expected to work for an ad-hoc signed bundle on a
filesystem that preserves macOS signing metadata. The bundle script skips
signing on exFAT and prints that decision.

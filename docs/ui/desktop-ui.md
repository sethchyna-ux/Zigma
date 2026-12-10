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

The desktop window opens maximized from the first launch (restore size
`1680×1040`, minimum `1120×720`). This keeps the training hyperparameter grid,
tokenizer library, and loss plot visible without an initial resize. The layout
still adapts down to the minimum size; controls reflow rather than clipping.

## Main surfaces

| Surface | Purpose |
| --- | --- |
| Training studio | Configure local text/VLM/adapter runs, tokenizer identity, validation, checkpointing, and remote worker settings. |
| Checkpoints | Inspect run metadata, dataset/tokenizer identity, validation results, and resume information. |
| Datasets & Corpus | Scan datasets, import verified sources, train a custom BPE artifact, tokenize, and validate binary sidecars. |
| Inference / WGSL | Generate text, stream CPU tokens, inspect token telemetry, and compare custom kernels with the CPU reference. |
| Image Studio | Build and inspect image/video graphs and launch local or supported remote diffusion workflows. |
| Compute planner | Model layer or row/tensor placement, link budgets, offload assumptions, and executable plan artifacts. |
| Security center | Run local security probes and inspect policy/audit information exposed by the workspace. |

The compact runtime header is collapsed by default. Expand **Runtime** when
changing the workspace, CLI path, worker endpoint, or RPC token. The global
bottom drawer contains **Terminal** plus **CLI Sync & Generator**; it and the
Training log pane are independently resizable.

### Training studio layout

- Hyperparameters use a six-column grid (three label/value pairs per row). The
  previous eight-column grid clipped right-most controls at smaller window
  sizes, including **Vocab size**. Numeric drag controls also reserve width for
  their current digits, so values such as `256000` are fully visible.
- The **Training log** is a dedicated bottom pane in the loss-plot area rather
  than a collapsing section inside the scrolling controls. It is always visible
  while training, resizable from 120–520 px, shows the newest 200 lines, and has
  a **Clear** action. New log lines no longer snap it shut.
- The **Tokenizer Creator** left pane defaults to 500 px and is resizable.
  Vocab-size presets (`2048` … `32768`) sit on their own full-width row so the
  larger presets are not cut off.
- Labeled-tokenizer pickers use a 320 px menu so the full
  `[vocab=… · domain]` badge is visible instead of being clipped.

### Responsive layout

All application surfaces share the same width-aware layout behavior. The
central content area and split panes expand to the current window width; text
fields and output areas grow with their pane, while compact numeric controls
retain readable minimum widths. Grids and tables reflow at smaller sizes, and
only genuinely wide tables or canvases use horizontal scrolling. Resizing the
window therefore updates every tab consistently without requiring per-tab
layout settings.

### Image Studio coordinator and worker compatibility

- **Auto (capability-selected)** probes the configured worker before using the
  remote SD/SDXL path. If the probe fails, the status reports whether the
  problem is connectivity, authentication, TLS, worker health, or an asset
  allowlist issue, then continues locally.
- **Remote worker (explicit)** requires a configured, reachable worker and does
  not silently accept a local fallback result. It supports safetensors SD/SDXL
  image routes, standalone DiT/Flux GGUF image generation, MotionModule video,
  and the full LTX-Video route, including streamed frames and inline I2V
  anchors. Anchor-only non-LTX I2V remains local until its remote pipeline is
  available.
- Coordinator-local absolute paths below models/, checkpoints/, or data/
  are sent as logical worker-relative references. Start the worker from its
  workspace root or configure matching --allowed-model-dir /
  ZIGMA_ALLOWED_MODEL_DIRS roots on the Arch host.
- Remote LoRA dataset samples are staged inline when available, and streamed
  artifacts are written back to the coordinator's selected output path.
- In **Nodes**, the desktop can host the same gRPC worker service used by
  `zigma-node`. It binds to loopback by default. To accept another machine,
  configure the same `ZIGMA_RPC_TOKEN` on both hosts and bind to the desktop's
  LAN address (or `0.0.0.0:50051`). Run the coordinator UI on whichever host is
  currently coordinating and set its worker endpoint to the other host.

## macOS menus and zoom

The macOS bundle installs native **Zigma**, **File**, **Edit**, **View**,
**Window**, and **Help** menus. File includes window close and quit commands;
Edit provides the standard undo, redo, cut, copy, paste, and select-all
commands; Window provides minimize, zoom, and bring-all-to-front. The View menu
includes **Zoom In**, **Zoom Out**, **Reset Zoom**, and **Enter Full Screen**.
The Zigma application menu includes a populated **About Zigma** panel with
version, build, product description, and copyright metadata. The keyboard
equivalents are `⌘+`, `⌘−`, and `⌘0`; egui keyboard zoom is enabled as well.
Zoom is a UI scale operation and does not change image canvas zoom or model
inference parameters.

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

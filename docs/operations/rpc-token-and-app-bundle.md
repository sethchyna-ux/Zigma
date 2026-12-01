# Zigma Remote RPC Token Authentication & App Bundle Guide

Zigma protects distributed gRPC communication between coordinators (`zigma-cli`, `zigma-ui`, `Zigma.app`) and compute workers (`zigma-node`) via HTTP/2 `Authorization: Bearer <token>` metadata headers.

Bearer authentication is optional. A worker with no configured token can be
used for loopback development. A non-loopback listener without TLS prints a
security warning; use both TLS and a bearer token when the worker crosses a
trusted-host boundary. The token is an application secret, not a dataset or
model identity.

When authentication is enabled on the worker, every gRPC method—including worker health probes, session initialization, pipeline activations/gradients, checkpoint chunk streaming, and diffusion LoRA training—verifies that the transmitted bearer token strictly matches the worker's configured secret.

---

## 1. Setting Up the Worker (`zigma-node`)

On the compute worker host (e.g., Linux GPU node or secondary workstation), configure the auth token using either the CLI flag or environment variable:

### Option A: Via Command-Line Flag
```sh
target/release/zigma-node \
  --worker \
  --listen 0.0.0.0:50051 \
  --node-id arch-worker-nvidia \
  --auth-token "your-secure-shared-token" \
  --allowed-model-dir /home/models
```

### Option B: Via Environment Variable
```sh
export ZIGMA_RPC_TOKEN="your-secure-shared-token"
target/release/zigma-node \
  --worker \
  --listen 0.0.0.0:50051 \
  --node-id arch-worker-nvidia \
  --allowed-model-dir /home/models
```

On startup, `zigma-node` prints its authentication status:
```text
================================================================================
          ZIGMA DISTRIBUTED TRAINING COMPUTE WORKER          
================================================================================
Node Identifier:        arch-worker-nvidia
Listening Endpoint:     0.0.0.0:50051 (gRPC HTTP/2 Transport)
Authentication:         enabled (bearer token verified)
...
```

---

## 2. Passing the Token in the CLI (`zigma-cli`)

Coordinators connecting to the worker must supply the matching token.

### Option A: Via Environment Variable (Recommended for scripts)
```sh
export ZIGMA_RPC_TOKEN="your-secure-shared-token"
cargo run -p zigma-cli -- \
  --train \
  --model-size default \
  --split-mode layer \
  --arch-worker http://10.77.0.2:50051
```

### Option B: Via `--rpc-token` Command-Line Flag
```sh
cargo run -p zigma-cli -- \
  --train \
  --model-size default \
  --split-mode layer \
  --arch-worker http://10.77.0.2:50051 \
  --rpc-token "your-secure-shared-token"
```

---

## 3. Passing the Token to the macOS App (`Zigma.app`)

macOS GUI applications launched via Finder, Dock, or Spotlight do **not** inherit shell environment variables from `~/.zshrc` or `~/.bash_profile`. The bundle script does not copy tokens into `Info.plist` or app resources.

### Method 1: Launch with an environment variable

For a terminal launch, set the variable on the executable process:

```sh
ZIGMA_RPC_TOKEN="your-secure-shared-token" \
  Zigma.app/Contents/MacOS/Zigma
```

If your macOS version supports environment forwarding through `open`, the
equivalent `open --env ZIGMA_RPC_TOKEN=... Zigma.app` form may be used, but the
file-based methods below are more reliable for Finder-launched sessions.

---

### Method 2: Workspace or User Configuration File

If you don't want to re-bundle the app when tokens rotate, place the token in either of the following files:

1. **Workspace metadata file (current repository/directory):**
   ```sh
   mkdir -p .zigma
   echo "your-secure-shared-token" > .zigma/rpc_token
   chmod 600 .zigma/rpc_token
   ```
2. **Global user config file (cross-workspace):**
   ```sh
   mkdir -p ~/.config/zigma
   echo "your-secure-shared-token" > ~/.config/zigma/rpc_token
   chmod 600 ~/.config/zigma/rpc_token
   ```

On startup, `zigma-ui` checks these files automatically if `ZIGMA_RPC_TOKEN` is not already set in the environment.

---

### Method 3: In-App UI Command Drawer / Paste Buffer

When importing or pasting CLI commands into the Desktop UI (via the **Command Drawer**):
- Any command containing `--rpc-token <token>` or `--auth-token <token>` automatically extracts the token and activates it for the current session.
- Once active, the Training Studio displays a **`🔒 Token active`** badge next to the Worker endpoint field.

---

## 4. Diagnostics & Troubleshooting

| Error Message in UI / CLI | Root Cause | Solution |
| :--- | :--- | :--- |
| `Authentication required: missing Authorization metadata header` | The worker has authentication enabled, but the client did not send a token. | Set `export ZIGMA_RPC_TOKEN="<token>"` or save it in a supported local token file. |
| `Authentication failed: ZIGMA_RPC_TOKEN mismatch between coordinator and worker` | The token sent by the client does not match the token configured on `zigma-node`. | Verify that both sides use the identical string (no trailing whitespace or mismatched quotes). |
| `Safetensors checkpoint '...' not found in allowed worker directories` | The remote worker received a path outside its `--allowed-model-dir` allowlist. | Start `zigma-node` with `--allowed-model-dir <PATH>` or set `ZIGMA_ALLOWED_MODEL_DIRS`. |
| `gRPC probe failed: Connection refused` | The worker process is not running or firewall blocks port 50051. | Verify `zigma-node` is running with `--listen 0.0.0.0:50051` and check firewall / local network settings. |

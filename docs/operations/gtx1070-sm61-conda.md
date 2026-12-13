# GTX 1070 (`sm_61`) CUDA environment

The repository did not previously document the Linux Conda environment or the
custom PyTorch wheel used by the Pascal worker. The exact wheel artifact is not
checked into this repository, so its path or URL must be supplied by the
operator; do not substitute an arbitrary current PyTorch wheel. The wheel must
contain CUDA kernels for compute capability 6.1.

## Create or activate the environment

The verified host uses the Conda environment `pytorch_3.11`, with Python 3.11,
CUDA 12.6, and the approved custom SM 6.1 PyTorch wheel. If provisioning a
new host, use an equivalent Python 3.11 environment and install the approved
wheel supplied by the operator:

```sh
conda create -n pytorch_3.11 python=3.11 -y
conda activate pytorch_3.11

# Set this to the approved custom wheel for this host/toolkit.
export ZIGMA_SM61_TORCH_WHEEL=/path/to/approved/torch_sm61.whl
python -m pip install --no-index "$ZIGMA_SM61_TORCH_WHEEL"
python -m pip install safetensors
```

Keep the custom wheel pinned in the machine's deployment notes. The standard
PyTorch install command is not a valid replacement unless it explicitly lists
`sm_61` support.

## Verify the wheel before starting Zigma

These checks must report CUDA available, capability `(6, 1)`, and a successful
CUDA tensor operation. A CPU fallback is a failed setup, not a usable worker.

```sh
nvidia-smi
python - <<'PY'
import torch

assert torch.cuda.is_available(), "PyTorch cannot see CUDA"
name = torch.cuda.get_device_name(0)
capability = torch.cuda.get_device_capability(0)
print(f"device={name} capability={capability} torch={torch.__version__} cuda={torch.version.cuda}")
assert capability == (6, 1), f"expected GTX 1070 sm_61, got {capability}"

arch_list = set(torch.cuda.get_arch_list())
if arch_list:
    assert "sm_61" in arch_list, f"wheel lacks sm_61 kernels: {sorted(arch_list)}"

x = torch.ones((1024, 1024), device="cuda", dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print("CUDA_SM61_SELF_CHECK_OK")
PY
```

Then verify the Python UNet helper against the same SD 1.5 checkpoint:

```sh
export ZIGMA_PYTHON_BIN="$CONDA_PREFIX/bin/python"
export ZIGMA_CUDA_WORKER_SCRIPT="$PWD/scripts/cuda_unet_worker.py"
"$ZIGMA_PYTHON_BIN" "$ZIGMA_CUDA_WORKER_SCRIPT" \
  --self-test models/CyberRealistic_FINAL_FP16.safetensors
```

The self-test should report `device=cuda:0` and `SELF_TEST_OK`. If it reports
CPU, stop and repair the environment before using the worker.

## Build and run the Rust worker

The Rust CUDA worker is a separate path from the Python helper. On this Pascal
host, build and run it against the Conda CUDA 12.6 toolkit/runtime (with
`gxx_linux-64=13` providing `x86_64-conda-linux-gnu-g++` so Arch's GCC 14/15
and glibc 2.41+ `mathcalls.h` do not conflict with CUDA 12.6). Arch's system
`/opt/cuda` (CUDA 13.5) dropped `compute_61`/`sm_61` support and its cuBLAS path
reports `CUBLAS_STATUS_ARCH_MISMATCH` on the GTX 1070; do not use it for this
worker.

### Distributed training worker (`--features native-cuda`)

For heterogeneous pipeline-parallel training (`native-cuda` cuBLAS + FlashAttention-2
stage), `zigma-core/build.rs` automatically skips CUDA 13+ toolkits (even when
Arch's `/etc/profile.d/cuda.sh` exports `CUDA_PATH=/opt/cuda`), selects the
complete Conda CUDA 12.6 toolkit and `x86_64-conda-linux-gnu-g++`, and propagates
the CUDA 12 library rpath into `zigma-node` via `zigma-node/build.rs` so
`LD_LIBRARY_PATH` is not required at runtime.

You can either build directly from a default login shell or explicitly pin the
Conda toolkit via `CUDA_PATH`:

```sh
conda activate pytorch_3.11
export CUDA_PATH="$CONDA_PREFIX"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_PATH/bin:$PATH"
```

Build and launch from the repository root so the bundled tokenizer assets are
resolved correctly:

```sh
cargo build --release -p zigma-node --features native-cuda
ZIGMA_RPC_TOKEN="<matching-bearer-token>" \
target/release/zigma-node --worker --listen 0.0.0.0:50051 \
  --node-id worker-gtx1070 --allowed-model-dir /home/chyna
```

### Candle CUDA image-LoRA path (`--features cuda`)

If building the separate Candle CUDA path (`--features cuda`) instead of
`--features native-cuda`, also export `CUDARC_CUDA_VERSION` and
`LD_LIBRARY_PATH` (preferring `targets/x86_64-linux/lib` ahead of `lib` so
Conda's `libstdc++` does not shadow Arch's system `libstdc++`):

```sh
conda activate pytorch_3.11
export CUDA_PATH="$CONDA_PREFIX"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDARC_CUDA_VERSION=12060
cargo build --release -p zigma-node --features cuda
```

The GTX 1070 worker is expected at `10.77.0.2:50051`. Use that address from
the coordinator:

```sh
ZIGMA_RPC_TOKEN="$ZIGMA_RPC_TOKEN" cargo run -p zigma-cli -- \
  --arch-worker http://10.77.0.2:50051
```

Set the same `ZIGMA_RPC_TOKEN` value on both worker and coordinator (for macOS, store it in `.zigma/rpc_token` or `~/.config/zigma/rpc_token`; see [RPC Token & App Bundle Guide](rpc-token-and-app-bundle.md)). Set TLS options before
exposing the worker beyond a trusted local network. The Rust `candle-cuda` path and the Python PyTorch wheel
must each be validated; passing one check does not prove the other is usable.

The Rust image-LoRA smoke test must print
`device=NVIDIA CUDA (Candle F32 LoRA)` and complete a step. A message such as
`CUDA device initialization failed` followed by a CPU device label means the
worker is functioning only as a fallback and the GPU setup is not verified.

## Pascal limitations

The GTX 1070 is Pascal (`sm_61`) and has no native BF16 support. Use FP16 or
FP32 paths, avoid BF16 configuration, and keep the existing SDXL CUDA safety
gate unless the host has been measured with enough VRAM. The native macOS
image-LoRA command intentionally prefers Apple Metal/CPU; use the Linux worker
when the goal is CUDA execution on the GTX 1070.

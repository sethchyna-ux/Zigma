# Architectural Specification: Multi-GPU Split-Mode Mechanics and Memory Buffers

> Current status: layer-split execution and executable-plan resource preparation are live. Row/tensor reductions and LoRA weight patching remain planner-level capabilities, with explicit runtime guards rather than fake execution. See [planning inputs and capabilities](planning-and-capabilities.md) for the supported CLI behavior.

**Document ID:** ARCH-ZIGMA-COMPUTE-002  
**Author:** Principal Software Architect  
**Status:** Approved / Implemented  
**Target Systems:** `zigma-core::compute`, `zigma-cli`  
**Compliance Standards:** ADLC Level 2-4 Governance, Zero-Python Sovereignty  

---

## 1. Executive Summary & Context

Scaling multi-billion parameter diffusion pipelines (e.g., SDXL, Flux) and high-throughput LLM reasoning loops across heterogeneous consumer and workstation GPU topologies requires deterministic memory management and execution topology design. Interpreted multi-GPU orchestrations suffer from opaque CUDA Unified Memory paging stalls, non-deterministic driver-level out-of-memory (OOM) aborts, and interconnect saturation.

This specification details the architecture, mathematical buffer accounting, and runtime dispatch mechanics for **Zigma's** native Multi-GPU execution platform:
1. **Layer Split (`--split-mode layer`):** Pipeline-parallel sequential block partitioning across available VRAM headroom over standard PCIe interconnects.
2. **Row Split (`--split-mode row`):** Tensor-parallel matrix multiplication row/column slicing across ultra-high-speed interconnects (NVLink / PCIe P2P).
3. **Conservative GGML Row-Split Buffer Accounting:** Eliminates dynamic allocation OOMs by accounting 100% of the single-layer scratch and activation workspace buffer on *every* participating device.
4. **LoRA Runtime Fallbacks:** Enforces static in-place weight patching for non-split/layer-split tensors, while providing safe runtime activation-level evaluation and diagnostic warnings for row-split tensors.

---

## 2. Comparative Architectural Matrix

| Architectural Attribute | Layer Split (`--split-mode layer`) | Row Split (`--split-mode row`) |
| :--- | :--- | :--- |
| **Execution Mechanics** | Transformer blocks distributed sequentially across GPUs proportionally to available VRAM headroom. | Individual matrix multiplication (matmul) weight rows/columns sliced across all GPUs for intra-layer parallel computation. |
| **Device Parallelism** | Sequential per-device execution; Device $N$ executes block $K \dots M$, then streams boundary residual states to Device $N+1$. | Simultaneous intra-layer parallel execution; all GPUs execute GEMM kernels concurrently and synchronize via All-Reduce barriers. |
| **Interconnect Requirement** | **Standard PCIe:** Standard PCIe Gen3/Gen4 bandwidth ($\ge 8\text{ GB/s}$) is sufficient for residual stream transfers at layer block boundaries. | **High-Bandwidth Interconnect:** Extreme interconnect bandwidth required (NVLink $\ge 150\text{ GB/s}$ or PCIe Gen5 P2P $\ge 50\text{ GB/s}$) due to cross-device reduction operations per matmul. |
| **Memory Accounting Nuance** | Evaluates explicit per-device block allocations based on measured free VRAM headroom minus safety reserves. | **Conservative Accounting:** Because GGML/runtime allocators do not expose exact per-shard allocation slices, managed memory budgets count a split buffer's **full size** on each device. |
| **LoRA Application Strategy** | Supports direct static in-place memory patching (`--lora-apply-mode immediately`) before graph execution. | **Runtime Fallback:** Direct static patching cannot alter row-split tensors; automatically defaults to runtime application (`--lora-apply-mode runtime`). Explicit `immediately` skips split tensors with structured diagnostics. |
| **Communication Frequency** | $N_{\text{devices}} - 1$ residual transfers per inference forward pass. | $2 \times N_{\text{layers}}$ All-Reduce barriers per forward pass (Attention Out + MLP Down-projection). |

---

## 3. Mathematical Buffer Accounting Model

### 3.1 Mandatory Safety Reserve
All GPU memory calculations enforce a non-negotiable **512 MiB safety reserve** dedicated to backend scratch allocations, driver context allocations, and polymorphic kernel launches:
$$VRAM_{\text{usable}}(dev_i) = VRAM_{\text{free}}(dev_i) - 512\text{ MiB}$$

### 3.2 Layer Split (`--split-mode layer`)
Layer split assigns discrete transformer blocks $[L_{\text{start}}, L_{\text{end}}]$ across $N$ devices based on normalized usable headroom:
$$H_i = \max(0, VRAM_{\text{usable}}(dev_i) - \mathbb{I}(i = 0) \times W_{\text{non\_layer}})$$
$$\text{Layers}(dev_i) = \text{round}\left( \frac{H_i}{\sum_j H_j} \times N_{\text{layers}} \right)$$

Total memory required per device:
$$VRAM_{\text{req}}(dev_i) = W_{\text{assigned}}(dev_i) + B_{\text{scratch}}(1) + B_{\text{residual}} + 512\text{ MiB}$$
Where:
- $B_{\text{residual}} = \text{BatchSize} \times \text{SeqLen} \times d_{\text{model}} \times \text{sizeof}(\text{dtype})$
- $B_{\text{scratch}}(1)$ is the peak scratch memory required for a single transformer block.

### 3.3 Conservative GGML Row-Split Buffer Accounting (`--split-mode row`)
In tensor-parallel row-split configurations, weight matrices are sharded across devices:
$$W_i = \frac{W_{\text{layer}}}{N_{\text{devices}}}$$

However, runtime memory allocators in GGML-derived architectures allocate scratch workspaces dynamically for the full dimension of the layer without exposing per-shard granular workspace offsets. Under standard optimistic accounting, allocating $B_{\text{scratch}} / N$ results in catastrophic out-of-memory crashes when intermediate operations expand full dimensions during reduction barriers.

**The Conservative Accounting Invariant:**
Managed memory budgets count a split buffer's full size on **each** participating device:
$$VRAM_{\text{req}}(dev_i) = W_{\text{sharded}}(dev_i) + B_{\text{scratch, full}} + B_{\text{reduction}} + 512\text{ MiB}$$
Where:
- $B_{\text{scratch, full}}$ is the 100% full unpartitioned single-layer scratch buffer.
- $B_{\text{reduction}} = \text{BatchSize} \times \text{SeqLen} \times d_{\text{model}} \times \text{sizeof}(\text{dtype})$ for cross-device All-Reduce staging.

---

## 4. LoRA Runtime Fallback Architecture

Low-Rank Adaptation (LoRA) injects rank-decomposition matrices into targeted attention and MLP projections:
$$W' = W + \Delta W = W + \frac{\alpha}{r} (B \cdot A)$$

### 4.1 Constraint on Row-Split Tensors
When weights are row-split across multiple discrete GPU address spaces, tensor $W$ does not exist as a contiguous in-memory buffer. Attempting immediate static memory patching (`W = W + BA * scale`) across sharded physical buffers leads to memory corruption, out-of-bounds pointer writes, or synchronization races.

### 4.2 Resolution & Fallback Matrix

```mermaid
flowchart TD
    Start["LoRA Adapter Loaded"] --> ModeCheck{"Split Mode?"}
    ModeCheck -- "Layer Split" --> LoraModeLayer{"--lora-apply-mode?"}
    LoraModeLayer -- "Immediately" --> StaticPatch["Static In-Place Weight Patch (W = W + BA * scale)"]
    LoraModeLayer -- "Runtime" --> RuntimeLayer["Dynamic Activation Addition at Runtime"]
    
    ModeCheck -- "Row Split" --> LoraModeRow{"--lora-apply-mode?"}
    LoraModeRow -- "Runtime (Default)" --> RuntimeRow["Dynamic Activation Addition (y = xW + xBA*scale)"]
    LoraModeRow -- "Immediately (Explicit)" --> TensorCheck{"Is Tensor Row-Split?"}
    TensorCheck -- "Yes (Attention/MLP)" --> EmitWarning["Emit Diagnostic Warning & Skip Static Patch"]
    EmitWarning --> RuntimeRow
    TensorCheck -- "No (Embeddings/Norms)" --> StaticPatch
```

1. **Automatic Default:** Under `--split-mode row`, LoRA application automatically defaults to `LoraApplyMode::Runtime`.
2. **Explicit Immediate Mode Handling:** If the user explicitly sets `--lora-apply-mode immediately`:
   - Non-split tensors (e.g. token embeddings or final projection heads) are patched statically.
   - Sliced row-split tensors trigger an explicit diagnostic warning:
     `[LoRA Warning] <tensor_name>: Direct static patching cannot alter row-split tensor; skipping in-place modification under --split-mode row.`
   - The engine automatically routes execution to dynamic activation evaluation:
     $$y_i = x \cdot W_i + \frac{\alpha}{r} (x \cdot B_i \cdot A_i)$$
     followed by the standard cross-device All-Reduce reduction.

---

## 5. Physical Interconnect Validation & Diagnostic Engine

Cross-device reductions in row-split mode require sub-microsecond latency and massive bidirectional throughput. The topology inspection engine probes the physical fabric and enforces validation gates:

1. **NVLink / NVSwitch ($\ge 300\text{ GB/s}$, P2P Native):**
   - High-throughput all-reduce barriers without GPU bubble stalls. Optimal for `--split-mode row`.
2. **PCIe Gen5 x16 ($\ge 50\text{ GB/s}$, P2P Supported):**
   - Acceptable for small batch sizes.
3. **PCIe Gen3 / Gen4 x16 ($15 - 32\text{ GB/s}$):**
   - Interconnect bottleneck. Emits structured diagnostic warnings advising `--split-mode layer` to prevent severe GPU execution bubbles.
4. **Missing Peer-to-Peer (P2P):**
   - Bounces reduction transfers through host CPU RAM, severely penalizing throughput. Triggers a high-priority diagnostic alert.

---

## 6. Implementation & Verification in Zigma

The multi-GPU split-mode mechanics are implemented across the following core modules:
- [`zigma_core::compute::split_mode`](file:///Users/yocan/Zigma/zigma-core/src/compute/split_mode.rs): Type-safe CLI/config enums for `SplitMode` and `LoraApplyMode`.
- [`zigma_core::compute::buffer_accounting`](file:///Users/yocan/Zigma/zigma-core/src/compute/buffer_accounting.rs): VRAM headroom modeling, conservative GGML row-split buffer sizing, and 512 MiB safety reserve enforcement.
- [`zigma_core::compute::interconnect`](file:///Users/yocan/Zigma/zigma-core/src/compute/interconnect.rs): Interconnect topology discovery, link bandwidth profiling, and validation warnings.
- [`zigma_core::compute::lora`](file:///Users/yocan/Zigma/zigma-core/src/compute/lora.rs): LoRA resolution planner, static patching vs runtime fallback router, and diagnostic warnings.
- [`zigma_core::compute::planner`](file:///Users/yocan/Zigma/zigma-core/src/compute/planner.rs): Unified multi-GPU execution planning and graph sequencing.
- [`zigma-cli`](file:///Users/yocan/Zigma/zigma-cli/src/main.rs): Command-line options `--split-mode`, `--lora-apply-mode`, `--tensor-split`, `--main-gpu`, and `--dry-run-plan`.

### Verification Suite Results
```text
running 13 tests
test compute::tests::test_layer_split_proportional_distribution ... ok
test compute::tests::test_row_split_conservative_ggml_accounting ... ok
test compute::tests::test_interconnect_validation_row_vs_layer ... ok
test compute::tests::test_lora_runtime_fallback_on_row_split ... ok
test compute::tests::test_unified_multi_gpu_planner ... ok
...
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; finished in 0.01s
```

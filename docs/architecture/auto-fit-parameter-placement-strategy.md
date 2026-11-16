# Architectural Specification: Auto-Fit Parameter Placement and Memory Reserve Strategy

> Current status: placement calculations are executable through `--from-plan`: the runtime validates budgets and materializes bounded host staging plus sparse disk page storage before step zero. Transformer layer-split execution is live; row/tensor reductions, LoRA weight patching, and filling pages with model weights remain separate follow-on executor work. See [planning inputs and capabilities](planning-and-capabilities.md) for the supported CLI behavior.

**Document ID:** ARCH-ZIGMA-COMPUTE-003  
**Author:** Principal Software Architect  
**Status:** Approved / Implemented  
**Target Systems:** `zigma-core::compute::auto_fit`, `zigma-cli`  
**Compliance Standards:** ADLC Level 2-4 Governance, Zero-Python Sovereignty  

---

## 1. Executive Summary & Context

Deploying multi-billion parameter foundation diffusion models (e.g., SDXL 6.6B, FLUX.1 12B/32B) on consumer workstations and heterogeneous edge accelerators requires rigorous, deterministic resource budgeting. Under traditional interpreted runtimes (such as Python/PyTorch), running out of VRAM causes fatal CUDA allocations crashes, uncoordinated OS paging, or uncontrolled swap churn that freezes the host machine.

This specification establishes **Zigma's** native `--auto-fit` parameter placement and memory reserve architecture:
1. **Hierarchical Allocation Priority:** Parameters are budgeted and staged in strict topological order:
   $$\text{Diffusion Backbone} \longrightarrow \text{Text Encoders (TE)} \longrightarrow \text{Variational Autoencoder (VAE)}$$
2. **Mandatory 512 MiB VRAM Safety Buffer:** Enforced per-device reserve strictly quarantined from parameter storage to guarantee headroom for runtime scratch workspaces, transient activation graphs, and polymorphic kernel driver contexts.
3. **Host RAM Overhead Protection:** Enforces non-negotiable host memory preservation:
   $$\text{Reserve}_{\text{Host}} = \max(2\text{ GiB}, 0.10 \times \text{RAM}_{\text{total}})$$
   preventing system freezes, OOM kills, and OS desktop latency degradation.
4. **Disk Offload Paging:** Transparent page-aligned chunking (default 64 MiB) and asynchronous double-buffered DMA streaming for parameter blocks overflowing both VRAM and protected Host RAM tiers.

---

## 2. Multi-Tier Memory Hierarchy & Placement Priority

### 2.1 Component Allocation Priority Rationale

Generative diffusion pipelines do not evaluate all neural sub-networks with equal frequency:

| Component | Pipeline Role | Forward Invocations per Image | VRAM Allocation Priority | Placement Policy |
| :--- | :--- | :--- | :--- | :--- |
| **Diffusion Backbone** (U-Net / MMDiT) | Iterative latent denoising | $T \in [20, 50]$ steps | **Priority 1** (Highest) | Maximized in GPU VRAM. Evaluated repeatedly in the core loop; spilling layers to host memory incurs PCIe bandwidth bottlenecks. |
| **Text Encoder** (CLIP / T5-XXL) | Prompt conditioning | 1 invocation (pre-loop) | **Priority 2** (Intermediate) | Staged in remaining VRAM; spilled to Host RAM if VRAM is saturated by the Diffusion denoiser. |
| **VAE** (Decoder / Encoder) | Latent $\leftrightarrow$ Pixel space | 1 invocation (post-loop) | **Priority 3** (Deferred) | Staged in remaining VRAM; yields VRAM to Diffusion and TE. Offloaded to Host RAM or Disk with zero impact on denoising step throughput. |

### 2.2 Mathematical Tier Budgeting

```
+-------------------------------------------------------------------------+
|                              TIER 1: GPU VRAM                           |
|  [Usable Headroom = Free VRAM - 512 MiB Safety Buffer - Peak Scratch]   |
|  1. Diffusion Backbone (layers 0..K)                                    |
|  2. Text Encoder (if headroom permits)                                  |
|  3. VAE (if headroom permits)                                           |
+-------------------------------------------------------------------------+
                                    | (Spillover)
                                    v
+-------------------------------------------------------------------------+
|                            TIER 2: HOST SYSTEM RAM                      |
|       [Usable Headroom = Free RAM - max(2 GiB, 10% Total RAM)]          |
|  1. Overflow Diffusion layers (K+1..N)                                  |
|  2. Text Encoder weights & embeddings                                   |
|  3. VAE decoder weights                                                 |
+-------------------------------------------------------------------------+
                                    | (Spillover)
                                    v
+-------------------------------------------------------------------------+
|                         TIER 3: DISK OFFLOAD PAGING                     |
|           [Asynchronous Page Streaming: Default 64 MiB Pages]           |
|  * Parameter blocks paged on-demand via double-buffered PCIe DMA        |
|  * Prefetch (L+1) while executing (L); immediate VRAM eviction         |
+-------------------------------------------------------------------------+
```

---

## 3. Mathematical Reserve Specifications

### 3.1 Mandatory 512 MiB VRAM Safety Buffer
Every physical GPU device $dev_i$ enforces an immutable safety reservation:
$$\text{Buffer}_{\text{VRAM-Safety}} = 512\text{ MiB} = 536,870,912\text{ bytes}$$

Usable capacity for parameter storage on device $i$:
$$VRAM_{\text{usable}}(dev_i) = \max\left(0, VRAM_{\text{free}}(dev_i) - \text{Buffer}_{\text{VRAM-Safety}} - \text{Workspace}_{\text{scratch}}\right)$$

Where $\text{Workspace}_{\text{scratch}}$ is the peak single-layer activation and reduction workspace required during forward kernel launches.

### 3.2 Host RAM Overhead Protection
System stability dictates that user-space workloads must never starve the operating system kernel, filesystem caches, or desktop compositor. Zigma enforces:
$$\text{Reserve}_{\text{Host}}(RAM) = \max\left(2\text{ GiB}, 0.10 \times RAM_{\text{total}}\right)$$

Usable Host RAM allocated to offloaded parameter blocks:
$$RAM_{\text{usable}} = \max\left(0, RAM_{\text{free}} - \text{Reserve}_{\text{Host}}(RAM)\right)$$

Any allocation request violating $RAM_{\text{allocated}} \le RAM_{\text{usable}}$ is rejected and immediately routed to Tier 3 Disk Offload Paging.

---

## 4. Disk Offload Paging Architecture

When the cumulative parameter footprint of the pipeline exceeds the combined headroom of Tier 1 (VRAM) and Tier 2 (Host RAM), the engine activates **Tier 3 Disk Offload Paging**.

```mermaid
sequenceDiagram
    autonumber
    participant D as Disk Storage (NVMe/SSD)
    participant H as Pinned Host Buffer
    participant G as GPU Device Workspace
    participant K as Compute Kernel Engine

    Note over D,G: Double-Buffered Paged Execution Pipeline
    D->>H: Prefetch Disk -> Pinned Host Buffer (Layer L+1)
    H->>G: Asynchronous PCIe DMA Host -> Device (Layer L)
    G->>K: Launch Compute Kernel (Layer L)
    K-->>G: Compute Complete
    G->>G: Evict Layer L Parameters (Reclaim Headroom)
    Note over D,G: Ready for Next Iteration
```

### 4.1 Paging Operations (`PagingOp`)
The auto-fit planner generates deterministic execution stages for each offloaded layer:
1. `PrefetchDiskToHost`: Asynchronously reads page-aligned chunk files (`page_size_bytes = 64 MiB`) from disk into pinned host buffers.
2. `DmaHostToDevice`: Performs asynchronous PCIe DMA transfers from pinned host memory into the designated GPU execution scratch workspace.
3. `ExecuteLayerBlock`: Dispatches compute kernels with staged weights.
4. `EvictFromDevice`: Reclaims GPU memory immediately upon completion of the layer forward pass.

---

## 5. CLI & Engine Interface

The strategy is exposed through `zigma-cli`:

```bash
# Dry-run parameter auto-fit placement for the pipeline
zigma-cli --auto-fit --dry-run-plan

# Enable auto-fit with custom disk offload directory
zigma-cli --auto-fit --offload-dir /mnt/fast-nvme/zigma_offload

# Multi-GPU combined with split-mode and auto-fit
zigma-cli --split-mode layer --auto-fit --dry-run-plan
```

### 5.1 Configuration File Integration (`config.toml`)
```toml
model_path = "./models/sdxl_base.safetensors"
split_mode = "layer"
auto_fit = true
offload_dir = "./.zigma/offload"
main_gpu = 0
```

---

## 6. Verification & Test Suite Matrix

The implementation is verified by the following test suite in `zigma-core::compute::auto_fit`:
* `test_host_ram_reserve_calculation`: Validates 2 GiB floor vs 10% scaling across 8 GiB, 16 GiB, and 64 GiB system configurations.
* `test_component_priority_ordering`: Asserts strict invariant ordering (`diffusion` $\to$ `te` $\to$ `vae`).
* `test_auto_fit_pure_vram_fit`: Validates 100% VRAM allocation under high-headroom setups with 512 MiB safety reserve honored.
* `test_auto_fit_diffusion_priority_and_host_offload`: Validates that constrained VRAM is dedicated to Diffusion, spilling excess layers and lower-priority components to Host RAM.
* `test_auto_fit_disk_offload_paging_activation`: Simulates extreme memory constraints (32 GiB model on 2 GiB GPU + 4 GiB Host RAM) and verifies correct paging ops generation.
* `test_auto_fit_multi_gpu_distribution`: Confirms multi-GPU balanced parameter distribution before triggering host offload.

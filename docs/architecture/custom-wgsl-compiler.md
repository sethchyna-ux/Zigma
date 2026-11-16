# Custom WGSL compiler and rollout

The supported custom path is **Zigma builder IR → WGSL → Naga validation → WGPU**.
It runs through Metal on macOS and Vulkan on supported Linux adapters. It does not
produce native CUDA PTX. Legacy PTX/SPIR-V APIs return unsupported errors.

The initial language supports scalar FP32, U32 indices and booleans, assignments,
structured branches, unit-stride U32 loops, global buffers, shared memory, and
workgroup barriers. Buffers carry explicit element types and read/write roles.
Unsupported types, vectorization, subgroups, and operations are compile errors.
The v1 compiler conservatively rejects barriers and returns inside nested control flow; reduction barriers stay at the top level. Naga additionally validates the emitted program. The builder macro
wraps explicit builder operations; it does not translate arbitrary Rust syntax.

Vector FMA, rectangular GEMM, a workgroup partial-sum reduction, causal score
attention, online-softmax causal attention, and fused RMSNorm + RoPE use this
path. The public sum helper completes the partial reduction on the host. The
attention helper keeps the score matrix out of global memory and performs the
running max/normalizer/value accumulation in registers. Output readback proves
completed execution; CPU comparison, not an artifact hash, proves numerical
agreement for the tested inputs.

```sh
cargo run -p zigma-cli -- --cubecl-probe
cargo run -p zigma-cli -- --generate --checkpoint PATH --kernel-backend custom --compare-kernels
cargo test -p zigma-core --test custom_wgsl
cargo test -p zigma-core --test custom_wgsl -- --ignored --nocapture
```

The default inference path remains the existing WGPU shaders. Explicit custom
selection fails on compile/execute errors and GPU unavailability. Comparison mode
checks custom GEMM and the online attention probe against CPU references (absolute
tolerance 1e-4 plus 1e-3 relative tolerance). Custom kernels never bypass Burn
autodiff during training. The online attention and RMSNorm/RoPE helpers are
explicit portable-kernel APIs; they are not silently substituted into the default
Burn inference path.

CPU CI validates IR diagnostics and WGSL. Hardware tests must be explicitly run on
both Metal and Linux NVIDIA/Vulkan before promoting kernels to defaults. Required
hardware tests fail when no suitable device exists. First validate correctness;
then benchmark compilation, upload, dispatch, and readback separately.

Future milestones: device-resident operation chaining, multi-head/tiled
FlashAttention-2 scheduling across heads, and eventually a direct PTX backend.
The current decode launcher already accepts a one-row query plus separate cached
K/V lengths and a causal position offset. Each new operation needs numerical
reference tests before inference integration and tested backward operations
before training integration.

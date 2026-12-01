# Architecture records

These documents describe the boundaries and invariants of the Zigma workspace.
They are not all end-user guarantees. Read the status label before relying on
one as an implemented feature.

## Runtime and training

| Record | Status | Scope |
| --- | --- | --- |
| [From-scratch pausable training and heterogeneous cluster](from-scratch-pausable-model-training-and-heterogeneous-cluster.md) | Implemented core path | Transformer training, checkpoints, pipeline RPC, and recovery invariants. |
| [Planning and capabilities](planning-and-capabilities.md) | Implemented/experimental | Planner artifacts, placement, offload, and capability boundaries. |
| [Multi-GPU split mode mechanics](multi-gpu-split-mode-mechanics.md) | Experimental | Layer and row/tensor split behavior and transport assumptions. |
| [Automatic parameter placement](auto-fit-parameter-placement-strategy.md) | Experimental | Memory budgeting and offload strategy. |
| [MCP runtime decoupling and circuit breakers](mcp-runtime-decoupling-and-circuit-breakers.md) | Design/specification | Runtime isolation and circuit-breaker design. |

## Compute and kernels

| Record | Status | Scope |
| --- | --- | --- |
| [Custom WGSL compiler](custom-wgsl-compiler.md) | Implemented/experimental | Builder IR, WGSL generation, Naga validation, and WGPU execution. Custom inference kernels are not Burn autodiff training kernels. |

## Security, privacy, and governance

| Record | Status | Scope |
| --- | --- | --- |
| [Cryptographic envelope encryption and audit signing](cryptographic-envelope-encryption-and-audit-signing.md) | Implemented helpers | Local cryptographic primitives and audit records; deployment policy remains operator-owned. |
| [Real-time PII redaction and differential privacy](real-time-pii-redaction-and-differential-privacy.md) | Implemented helpers/specification | Governance utilities and policy boundaries, not a blanket guarantee that all data is private. |
| [Tenant context isolation and memory zeroization](tenant-context-isolation-and-memory-zeroization.md) | Implemented helpers | Tenant-scoped context lifecycle and cleanup invariants. |
| [Spirit profile drift and flight recorder](spirit-profile-drift-and-flight-recorder.md) | Design/specification | Behavioral monitoring and evaluation concepts. |

## Reading rule

The source code and focused tests are authoritative when a design record and a
runtime capability disagree. Known unsupported paths include generation-node
mode, RPC image inference/job execution, MotionModuleLoader graph execution,
runtime LoRA patches on row-parallel generation, and video-LoRA over a remote
worker in the current CLI.

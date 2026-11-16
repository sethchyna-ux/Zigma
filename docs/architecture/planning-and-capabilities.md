# Planning inputs and supported capabilities

Only explicit planning modes print device/memory plans. No-argument startup no
longer invents a two-GPU host. Use:

```sh
cargo run -p zigma-cli -- --dry-run-plan --plan-input docs/examples/planning-input.json --seq-len 64
cargo run -p zigma-cli -- --example-plan --dry-run-plan
```

Edit the sample's memory figures to your own budget before using it. Adapter indices
refer to WGPU enumeration on the current host. Adapter names are discovered; memory
budgets and model metadata are user-supplied estimates, not measured free VRAM.
Missing adapters and invalid budgets fail. For multiple adapters, supply explicit
directed `links` for each pair, with `source_gpu_id`, `target_gpu_id`, `link_type`,
`bandwidth_gbps` and `p2p_supported`; these remain user-supplied topology assumptions.

Optional `lora` is adapter metadata (`name`, `rank`, `alpha`, `target_modules`).
Materialized JSON `LoraPatch` entries can be applied to a fresh or warm-started
Transformer with `--lora-patches`; exact resume rejects patching because it would
invalidate the saved optimizer state. For `--auto-fit`, supply `pipeline` and `host` using the serialized
`DiffusionPipelineSpec` and `HostRamSpec` structures; optional `disk` contains an
explicit `DiskOffloadSpec` budget. No live planning path invents these budgets.
Plans are serialized execution artifacts. `--from-plan` validates the recorded
budgets/topology, materializes a bounded reusable host staging buffer and sparse
disk page files (with a versioned manifest), and applies layer placement before
step zero. The current distributed Transformer executor still uses layer-split execution;
row/tensor reductions are available through the validated coordinator/worker
matmul RPC and local all-reduce helper, but are not yet wired into every
Transformer training projection. `PagedTensorStore` now materializes and verifies
real Transformer tensors page-by-page, and `TransformerLm::forward_with_paged_weights`
retrieves each layer's pages immediately before execution. The CLI plan path still
prepares generic offload resources before binding a plan to that forward path.
`--main-gpu N` selects the Nth adapter from WGPU enumeration for inference and
CubeCL probes; distributed Burn autodiff training rejects nonzero selection
explicitly because Burn currently chooses its own backend adapter. Image generation and image job dispatch RPCs return
`Unimplemented`.
Generation-node mode exits immediately; `zigma-node --worker` is supported for
split text-model training.

The custom compiler rollout is documented in `custom-wgsl-compiler.md`. Native
image inference and LLM-based trajectory judging remain future work. The current
rubric engine is a deterministic checker of recorded traces and supplied flags.

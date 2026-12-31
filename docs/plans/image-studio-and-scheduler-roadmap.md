# Image Studio & Governed Agent Scheduler Roadmap

This engineering plan organizes the Image Studio upgrades and Governed Agent Scheduler milestones into a dependency-ordered roadmap grounded in the live `zigma` Rust workspace.

---

## Master Implementation Roadmap

| Phase | Track & Milestone | Status | Primary Files | Key Dependency / Prerequisite |
|---|---|---|---|---|
| **Phase 1** | Declarative Node Schema & Execution Modes | **Completed** | `zigma-ui/src/state.rs`, `zigma-ui/src/image_graph.rs`, `zigma-ui/src/views/image_studio/{canvas.rs,inspector.rs,mod.rs,profiles.rs}`, `zigma-ui/src/bridge/image_workflow.rs` | Backward-compatible `#[serde(default)]` migration on saved profiles |
| **Phase 2** | Dirty-Hash Graph Cache & Hardware Telemetry | **Completed** | `zigma-ui/src/bridge/image_workflow.rs`, `zigma-ui/src/image_graph.rs`, `zigma-core/src/compute/{auto_fit.rs,buffer_accounting.rs}`, `zigma-ui/src/views/image_studio/{canvas.rs,inspector.rs,mod.rs}` | Phase 1 deterministic node & promoted-parameter resolution |
| **Phase 3** | Compound Subgraphs & Form-Mode Profiles | **Completed** | `zigma-ui/src/image_graph.rs`, `zigma-ui/src/bridge/image_workflow.rs`, `zigma-ui/src/views/image_studio/{canvas.rs,profiles.rs}` | Phase 1 `ParamSpec` promotion + Phase 2 DAG pre-pass |
| **Phase 4** | Live WGSL / CubeCL Custom Compute Nodes | **Completed** | `zigma-ui/src/bridge/image_workflow.rs`, `zigma-core/src/compute/{wgpu_engine.rs,cubecl/wgsl.rs}` | Phase 1 `ParamValue::CodeWgsl` & uniform binding layout |
| **Phase 5** | Interactive Viewport, Video Studio & LoRA Loop | **Completed** | `zigma-ui/src/views/image_studio/{viewport.rs,lora_trainer.rs}`, `zigma-core/src/inference/{ltx_pipeline.rs,motion_module.rs,sd_pipeline.rs}` | Phase 2 tensor cache + `Mask` / `VideoFrames` socket types |
| **Phase 6** | Governed MCP Nodes & Agent Graph Co-Pilot | **Completed** | `zigma-governance/src/mcp/runtime.rs`, `zigma-ui/src/{image_graph.rs,views/image_studio/mod.rs}`, `zigma-governance/src/security/privacy.rs` | Phase 1 schema registry so MCP tools map to dynamic sockets |
| **Phase 7** | Agent Scheduler, Maintenance Presets & UI Panel | **Completed (`cf0cde7`)** | `zigma-core/src/scheduler/mod.rs`, `zigma-core/src/agent/learning.rs`, `zigma-db/src/{schema.sql,lib.rs}`, `zigma-cli/src/commands/schedule.rs`, `zigma-ui/src/{bridge/agent.rs,views/agent.rs}` | Independent track — merged to `main` |

---

## Detailed Phase Execution Plan

### Phase 1: Schema-Driven Dynamic Nodes & Widget-to-Pin Promotion *(Completed)*

Transform `zigma-ui/src/state.rs` and `zigma-ui/src/image_graph.rs` from a static node layout into a declarative socket and parameter specification while preserving compatibility with saved workflows in `profiles.rs`.

- **Extend Core Graph Types (`state.rs`, `image_graph.rs`):**
  - Extend `PortType` (aliased as `SocketType`) to cover `Model`, `Clip`, `Vae`, `Conditioning`, `Latent`, `Image`, `Mask`, `VideoFrames`, `MotionModule`, `LoraStack`, `Float`, `Int`, `Bool`, `Text`, and `Json` (preserving legacy `PromptText` and `MotionCtrl` variants with compatibility rules).
  - Add `ParamSpec` (`key`, `label`, `value`, `constraint`, `promoted_to_input`, `exposed_on_parent`), `ParamValue` (including `CodeWgsl` for Phase 4), `ParamConstraint`, and `NodeExecMode` (`Active`, `Bypass`, `Mute`).
  - Annotate all new fields with `#[serde(default)]` and add `migrate_legacy_profile` in `profiles.rs` so legacy JSON workflows deserialize cleanly and backfill parameter specs.
- **Inspector & Canvas Customization (`inspector.rs`, `canvas.rs`):**
  - Add pin-promotion toggles next to eligible controls in `inspector.rs` so sliders, dropdowns, and seeds dynamically appear as typed left-side input sockets on `canvas.rs`.
  - Render node header controls for custom title/color, `Active` / `Bypass` / `Mute` badges, optional `target_device` selector (`auto`, `metal`, `cuda`, or `zigma-node` peer), and collapsible 128px inline output thumbnails.
- **Scalar & Sweep Utility Nodes (`image_graph.rs`, `bridge/image_workflow.rs`):**
  - Implement lightweight generator/transform nodes: `FloatConstant`, `IntConstant`, `MathExpression`, `CurveMapper`, and `XyParamSweep` to drive promoted parameter pins and expand multi-cell parameter grid sweeps.
- **Verification Gate:** Unit tests in `zigma-ui` confirming round-trip serialization and migration of legacy profiles, dynamic pin promotion/unpromotion and wiring validation, `Bypass` vs `Mute` graph pruning, safe math/curve evaluation, and XY sweep expansion.

### Phase 2: Incremental Dirty-Hash Caching, Draft Mode & Hardware Badges

Eliminate redundant model reloads and upstream re-computation in `zigma-ui/src/bridge/image_workflow.rs`.

- **Content-Addressed Workflow Cache:** Compute deterministic node digests over `(node_kind, schema_version, resolved_params, upstream_output_hashes, target_device)` and cache intermediate CLIP, Latent, Mask, and decoded Image artifacts in a bounded LRU cache backed by `gpu_session.rs` / `paged_tensor.rs`, invalidating only downstream dependents on edits.
- **Per-Node Telemetry & VRAM Overlays:** Query `zigma-core/src/compute/auto_fit.rs` and `buffer_accounting.rs` during planning to estimate peak VRAM per node and stream lifecycle states (`Queued`, `Running`, `Cached`, `Bypassed`, `Error`) + timings (ms) to `canvas.rs`.
- **Interactive Fast-Draft Preview:** Add a Draft Mode on Drag toggle reducing sampler steps/resolution during slider drags and running a full-resolution pass on release.
- **Verification Gate:** Test verifying downstream parameter changes reuse cached Model/CLIP outputs without re-invoking `model_loader.rs`.

### Phase 3: Compound Nodes (Subgraphs) & Form-Mode Profiles

- **Subgraph Grouping & Encapsulation:** Add `CompoundSubgraph { subgraph_id, schema_version, inner_nodes, inner_edges }`, multi-select grouping on `canvas.rs`, automatic boundary socket mapping, `exposed_on_parent` promotion, breadcrumb drill-in navigation, and ungrouping.
- **DAG Flattening Pre-Pass:** Recursively expand nested subgraphs in `bridge/image_workflow.rs` while preserving Phase 2 dirty-hash cache keys.
- **Workbench Simple Form View:** Render saved profiles with exposed parameters as a clean form alongside `viewport.rs`.
- **Verification Gate:** Integration test covering nested subgraph flattening, boundary wire type-checking, and version-pinned profile loading.

### Phase 4: Native WGSL / CubeCL Custom Shader & Latent Kernel Nodes

- **Shader Node Backend:** Implement `CustomWgsl` accepting `Image`, `Mask`, or `Latent` inputs and arbitrary `f32`/`i32` uniforms, compiling via `zigma-core/src/compute/cubecl/wgsl.rs` and `wgpu_engine.rs` with pipeline caching by shader source hash and inline line/column compiler diagnostics in `inspector.rs`.
- **Built-In Studio Shader Presets:** Film Grain & Halation, Levels / RGB Curves, Frequency-Separated Sharpen, Chromatic Aberration / Vignette, and Latent Perlin/Gaussian Noise Injection.
- **Verification Gate:** Extend `zigma-core/tests/custom_wgsl.rs` with texture/latent round-trip tests and malformed-shader error-recovery tests.

### Phase 5: Interactive Viewport Masking, LTX Video Nodes & Closed-Loop LoRA

- **Layered Interactive Viewport:** Pan/zoom, before/after split wipe, brush/eraser mask painting, outpaint canvas handles, and regional bounding boxes outputting live `Mask` tensors.
- **Image-to-Video & Motion Nodes:** Native Studio nodes for LTX DiT Loader, LTX Image-to-Video Sampler, LTX VAE Decode, Motion Module Loader, and timeline frame scrubber / MP4-GIF export without disk round-trips.
- **Closed-Loop Dataset -> LoRA Curation:** `Stage to LoRA Dataset` sink pairing approved renders with VLM captions, dataset validation, LoRA training, and hot-reloading into active LoRA Stack nodes.
- **Verification Gate:** End-to-end smoke tests for viewport mask tensor dimensions, single-frame-to-LTX latent handoff, and hot-swap LoRA reloading.

### Phase 6: Governed MCP Tool Nodes & Agent Graph Co-Pilot

- **Dynamic MCP Node Adapter:** Discover connected MCP tool JSON schemas under an MCP Tools palette category, wrapped in `governance/circuit_breaker.rs`, `governance/budget.rs`, `security/privacy.rs` PII redaction, and `flight_recorder.rs`.
- **Natural-Language Graph Co-Pilot:** Expose structured graph mutation tools (`list_nodes`, `add_node`, `connect_pins`, `set_param`, `group_subgraph`) to the Zigma Agent with one-click undo snapshots.
- **Verification Gate:** Integration test grounded in `zigma-core/tests/mcp_circuit_breaker_test.rs` confirming runaway/timing-out MCP nodes trip breakers gracefully and fail only the affected branch.

### Phase 7: Governed Agent Scheduler & Automated Maintenance Windows *(Completed in `cf0cde7`)*

- **SQLite Persistence:** `scheduled_tasks` table + CRUD & state-transition helpers in `zigma-db/src/{schema.sql,lib.rs}`.
- **Core Runner & Closed-Loop Learning:** Non-blocking `SchedulerRunner` in `zigma-core/src/scheduler/mod.rs` with intervals, 5-field UTC cron, UTC time windows, budget & circuit-breaker gating, `FlightRecorder` audit chain logging, 5 built-in presets (`ClusterProbeAndPlan`, `GovernanceDriftAudit`, `NightShiftTrainingWindow`, `DatasetHygieneAndPiiScrub`, `GoldenTrajectoryEval`), and tool/skill scorecard distillation in `zigma-core/src/agent/learning.rs`.
- **CLI & Desktop UI:** `zigma-cli agent schedule` / `zigma-cli schedule` subcommands (`add`, `add-custom`, `list`, `run-now`, `toggle`, `seed-defaults`) and the Agent view **Scheduled Tasks & Maintenance Windows** panel in `zigma-ui/src/{bridge/agent.rs,views/agent.rs}`.

---

## Cross-Cutting Risks & Guardrails

1. **Profile Migration Compatibility:** Preserve `schema_version` on saved profiles and annotate all newly added fields with `#[serde(default)]`; verify deserialization against legacy profiles before changing any enum variants.
2. **VRAM Contention Between Studio & Night-Shift Scheduler:** Coordinate shared GPU sessions via `zigma-core/src/compute/gpu_session.rs` so active interactive Image Studio renders preempt or defer background scheduled training jobs cleanly.
3. **UI Thread Responsiveness:** Keep WGSL compilation, dirty-hash tensor caching, thumbnail downsampling, and checkpoint I/O off the main `egui` thread inside `zigma-ui/src/bridge/` workers.
4. **No Panics in Production Code:** Use `Result`, `thiserror`, and exhaustive matching without `.unwrap()`, `.expect()`, or `panic!()` in non-test code.

pub mod auto_fit;
pub mod buffer_accounting;
pub mod cubecl;
pub mod gpu_session;
pub mod interconnect;
pub mod lora;
pub mod paged_tensor;
pub mod planner;
pub mod runtime_offload;
pub mod split_mode;
pub mod tensor_parallel;
pub mod wgpu_engine;
pub mod zig_kernels;

pub use gpu_session::GpuModelSession;
pub use wgpu_engine::{GpuAdapterSummary, WgpuComputeError, WgpuEngine};

pub use auto_fit::{
    AllocationTier, AutoFitEngine, AutoFitError, AutoFitPlan, ComponentPlacement,
    DiffusionPipelineSpec, DiskOffloadAllocation, DiskOffloadSpec, HostRamAllocation, HostRamSpec,
    LayerPlacement, PagingOp, PipelineComponent, PipelineComponentType, DEFAULT_PAGE_SIZE_BYTES,
    HOST_RAM_MIN_RESERVE_BYTES, HOST_RAM_RESERVE_RATIO, MANDATORY_VRAM_SAFETY_RESERVE_BYTES,
};
pub use buffer_accounting::{
    DeviceMemoryAllocation, GpuDevice, MemoryAccountingEngine, MemoryAccountingError, ModelSpec,
    MultiGpuMemoryPlan, WorkloadProfile, MANDATORY_SAFETY_RESERVE_BYTES,
};
pub use interconnect::{InterconnectLink, InterconnectTopology, InterconnectType, TopologyWarning};
pub use lora::{
    apply_static_patch, canonical_lora_tensor_key, runtime_activation_delta, LoraAdapter,
    LoraApplicationPlan, LoraDiagnosticWarning, LoraMathError, LoraPatch, LoraTensorAction,
    LoraTensorResolution, ResolvedLoraPatches, TensorMetadata,
};
pub use paged_tensor::{PagedTensorError, PagedTensorStore};
pub use planner::{
    AdapterBudget, ExecutionOp, ExecutionPlannerError, MultiGpuExecutionPlan, MultiGpuPlanner,
    PlanningInput,
};
pub use runtime_offload::{RuntimeOffloadError, RuntimeOffloadStore};
pub use split_mode::{LoraApplyMode, SplitMode};
pub use tensor_parallel::{
    row_parallel_matmul, row_parallel_matmul_for_plan, shard_ranges, TensorParallelError,
};

/// Queries process GPU/Metal allocated memory bytes when GPU execution is active.
/// Returns `None` on CPU-only runs or when backend memory telemetry is unavailable,
/// distinguishing unavailable metrics from an explicit `0`.
pub fn query_process_vram_bytes(gpu_active: bool) -> Option<u64> {
    if !gpu_active {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        use objc2_metal::MTLDevice as _;
        objc2_metal::MTLCreateSystemDefaultDevice()
            .map(|dev| dev.currentAllocatedSize() as u64)
            .filter(|&bytes| bytes > 0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        // Cache process VRAM queries for 2 seconds so per-step telemetry loops do not fork
        // `nvidia-smi` synchronously on every training step.
        static LAST_SAMPLE: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);
        const CACHE_TTL: Duration = Duration::from_secs(2);

        if let Ok(guard) = LAST_SAMPLE.lock() {
            if let Some((ts, cached)) = *guard {
                if ts.elapsed() < CACHE_TTL {
                    return cached;
                }
            }
        }

        let measured = std::process::Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| {
                let stdout = String::from_utf8_lossy(&out.stdout);
                parse_nvidia_smi_pid_bytes(&stdout, std::process::id())
            });

        if let Ok(mut guard) = LAST_SAMPLE.lock() {
            *guard = Some((Instant::now(), measured));
        }
        measured
    }
}

#[cfg(any(not(target_os = "macos"), test))]
fn parse_nvidia_smi_pid_bytes(stdout: &str, pid: u32) -> Option<u64> {
    let mut total_mib: u64 = 0;
    let mut found = false;
    for line in stdout.lines() {
        let mut parts = line.split(',');
        let Some(line_pid) = parts.next().and_then(|s| s.trim().parse::<u32>().ok()) else {
            continue;
        };
        let Some(used_mib) = parts.next().and_then(|s| s.trim().parse::<u64>().ok()) else {
            continue;
        };
        if line_pid == pid {
            total_mib = total_mib.saturating_add(used_mib);
            found = true;
        }
    }
    if found && total_mib > 0 {
        total_mib.checked_mul(1024 * 1024)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_test_devices() -> Vec<GpuDevice> {
        vec![
            // GPU 0: RTX 4090 with 24 GiB total, 20 GiB free
            GpuDevice::new(
                0,
                "NVIDIA GeForce RTX 4090",
                24 * 1024 * 1024 * 1024,
                20 * 1024 * 1024 * 1024,
            ),
            // GPU 1: RTX 3090 with 24 GiB total, 16 GiB free
            GpuDevice::new(
                1,
                "NVIDIA GeForce RTX 3090",
                24 * 1024 * 1024 * 1024,
                16 * 1024 * 1024 * 1024,
            ),
        ]
    }

    fn setup_test_model() -> ModelSpec {
        // Standard 7B model representation: 32 layers, hidden 4096, intermediate 11008
        ModelSpec::new_transformer(
            "SDXL-Backbone-7B",
            32,
            4096,
            11008,
            32,
            32,
            2.0,                // F16 weights
            1024 * 1024 * 1024, // 1 GiB non-layer weights (embeddings + VAE)
        )
    }

    #[test]
    fn test_layer_split_proportional_distribution() {
        let devices = setup_test_devices();
        let model = setup_test_model();

        let plan = MemoryAccountingEngine::calculate_layer_split(&devices, &model, 1, 2048)
            .expect("Layer split planning should succeed");

        assert_eq!(plan.split_mode, SplitMode::Layer);
        assert!(!plan.conservative_accounting_applied);
        assert!(plan.fits_in_vram);
        assert_eq!(plan.devices.len(), 2);

        // Verify total assigned layers equals 32
        let mut total_assigned = 0;
        for d in &plan.devices {
            if let Some((start, end)) = d.assigned_layer_range {
                total_assigned += (end - start) + 1;
                // Verify 512 MiB safety reserve is honored
                assert_eq!(d.safety_reserve_bytes, MANDATORY_SAFETY_RESERVE_BYTES);
            }
        }
        assert_eq!(total_assigned, 32);

        // GPU 0 has more headroom (20 GiB vs 16 GiB), so it must receive equal or more layers
        let dev0_layers = plan.devices[0]
            .assigned_layer_range
            .map(|(s, e)| e - s + 1)
            .unwrap_or(0);
        let dev1_layers = plan.devices[1]
            .assigned_layer_range
            .map(|(s, e)| e - s + 1)
            .unwrap_or(0);
        assert!(dev0_layers >= dev1_layers);
    }

    #[test]
    fn test_row_split_conservative_ggml_accounting() {
        let devices = setup_test_devices();
        let model = setup_test_model();

        let plan = MemoryAccountingEngine::calculate_row_split(&devices, &model, 1, 2048, None)
            .expect("Row split planning should succeed");

        assert_eq!(plan.split_mode, SplitMode::Row);
        assert!(plan.conservative_accounting_applied);
        assert!(plan.fits_in_vram);

        // Under conservative GGML row-split buffer accounting, each device must account
        // for the FULL scratch buffer size rather than 1/N.
        for d in &plan.devices {
            assert_eq!(d.scratch_buffer_bytes, model.single_layer_scratch_bytes);
            assert_eq!(d.safety_reserve_bytes, MANDATORY_SAFETY_RESERVE_BYTES);
            assert!(d.communication_buffer_bytes > 0); // Reduction buffer accounted
            assert_eq!(d.row_split_fraction, Some(0.5));
        }
    }

    #[test]
    fn test_interconnect_validation_row_vs_layer() {
        // PCIe Gen3 mesh (15.75 GB/s, insufficient for row split)
        let topo_pcie = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::PcieGen3);
        let warnings_layer = topo_pcie.validate_split_mode(SplitMode::Layer);
        assert!(
            warnings_layer.is_empty(),
            "Layer split should not warn on PCIe Gen3"
        );

        let warnings_row = topo_pcie.validate_split_mode(SplitMode::Row);
        assert!(
            !warnings_row.is_empty(),
            "Row split must warn on low-bandwidth PCIe Gen3"
        );
        assert!(matches!(
            warnings_row[0],
            TopologyWarning::RowSplitSuboptimalBandwidth { .. }
        ));

        // NVLink mesh (300 GB/s, optimal for row split)
        let topo_nvlink = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::NvLink);
        let warnings_nvlink = topo_nvlink.validate_split_mode(SplitMode::Row);
        assert!(
            warnings_nvlink.is_empty(),
            "NVLink should generate zero topology warnings"
        );
    }

    #[test]
    fn test_lora_runtime_fallback_on_row_split() {
        let adapter = LoraAdapter::new(
            "artistic_style_lora",
            16,
            32.0,
            vec!["q_proj".to_string(), "out_proj".to_string()],
        );

        let tensors = vec![
            TensorMetadata::new(
                "model.layers.0.self_attn.q_proj.weight",
                Some(0),
                true,
                vec![4096, 4096],
            ),
            TensorMetadata::new(
                "model.layers.0.self_attn.out_proj.weight",
                Some(0),
                true,
                vec![4096, 4096],
            ),
            TensorMetadata::new("model.embed_tokens.weight", None, false, vec![32000, 4096]),
        ];

        // Case 1: Row split with default / runtime mode -> clean runtime evaluation
        let plan_runtime = LoraApplicationPlan::build(
            &adapter,
            &tensors,
            SplitMode::Row,
            Some(LoraApplyMode::Runtime),
        );
        assert_eq!(plan_runtime.runtime_evaluations_count, 2);
        assert_eq!(plan_runtime.skipped_count, 0);
        assert!(plan_runtime.warnings.is_empty());

        // Case 2: Row split with explicit 'Immediately' mode -> skips row-split tensors with warning!
        let plan_immediate = LoraApplicationPlan::build(
            &adapter,
            &tensors,
            SplitMode::Row,
            Some(LoraApplyMode::Immediately),
        );
        assert_eq!(plan_immediate.skipped_count, 2);
        assert_eq!(plan_immediate.warnings.len(), 2);
        for w in &plan_immediate.warnings {
            assert!(w
                .message
                .contains("Direct static patching cannot alter row-split tensor"));
        }

        // Case 3: Layer split with 'Immediately' mode -> static in-place patching
        let tensors_layer = vec![
            TensorMetadata::new(
                "model.layers.0.self_attn.q_proj.weight",
                Some(0),
                false,
                vec![4096, 4096],
            ),
            TensorMetadata::new(
                "model.layers.0.self_attn.out_proj.weight",
                Some(0),
                false,
                vec![4096, 4096],
            ),
        ];
        let plan_layer = LoraApplicationPlan::build(
            &adapter,
            &tensors_layer,
            SplitMode::Layer,
            Some(LoraApplyMode::Immediately),
        );
        assert_eq!(plan_layer.static_patches_count, 2);
        assert_eq!(plan_layer.skipped_count, 0);
        assert!(plan_layer.warnings.is_empty());
    }

    #[test]
    fn test_unified_multi_gpu_planner() {
        let devices = setup_test_devices();
        let model = setup_test_model();
        let topo = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::NvLink);

        let plan = MultiGpuPlanner::plan(
            SplitMode::Row,
            &devices,
            &topo,
            &model,
            1,
            2048,
            None,
            None,
            None,
        )
        .expect("Multi-GPU planning should succeed");

        assert_eq!(plan.split_mode, SplitMode::Row);
        assert!(plan.memory_plan.conservative_accounting_applied);
        assert!(!plan.execution_stages.is_empty());
    }

    #[test]
    fn query_process_vram_bytes_returns_none_when_gpu_inactive() {
        assert_eq!(query_process_vram_bytes(false), None);
    }

    #[test]
    fn parses_nvidia_smi_pid_memory_rows() {
        let sample = "101, 512\n4242, 1024\n4242, 256\n";
        assert_eq!(
            parse_nvidia_smi_pid_bytes(sample, 4242),
            Some(1280 * 1024 * 1024)
        );
        assert_eq!(parse_nvidia_smi_pid_bytes(sample, 9999), None);
        assert_eq!(parse_nvidia_smi_pid_bytes("4242, 0\n", 4242), None);
    }

    #[test]
    fn training_workload_accounts_for_adamw_grads_activations_and_lora() {
        let devices = vec![
            GpuDevice::new(1, "Coord", 16 << 30, 14 << 30),
            GpuDevice::new(2, "Worker", 16 << 30, 14 << 30),
        ];
        let topo = InterconnectTopology::homogeneous_mesh(&[1, 2], InterconnectType::HostBridge);
        let base_model = ModelSpec::new_transformer(
            "train-test",
            12,
            1024,
            2816,
            16,
            8,
            4.0,
            512 * 1024 * 1024,
        )
        .with_vocab_size(32_000)
        .with_lm_head_bytes(256 * 1024 * 1024);
        let train_model = base_model
            .clone()
            .with_workload(WorkloadProfile::training_adamw_fp32(false, 2, false));

        let inf_plan = MultiGpuPlanner::plan(
            SplitMode::Layer,
            &devices,
            &topo,
            &base_model,
            4,
            512,
            None,
            None,
            None,
        )
        .expect("inference plan");
        let train_plan = MultiGpuPlanner::plan(
            SplitMode::Layer,
            &devices,
            &topo,
            &train_model,
            4,
            512,
            None,
            None,
            None,
        )
        .expect("training plan");

        assert!(
            train_plan.memory_plan.total_allocated_bytes
                > inf_plan.memory_plan.total_allocated_bytes * 3,
            "FP32 AdamW training plan must exceed 3x inference-only weights"
        );
        assert!(train_plan.memory_plan.devices.iter().all(|d| d.optimizer_state_bytes > 0 && d.gradient_bytes > 0));
        // Non-zero device_id (1, 2) must still extract the exact pipeline split layer
        assert!(train_plan.planned_layer_split().is_some_and(|s| s > 0 && s < 12));

        // Q4 residual buffer must stay at FP16/FP32 activation precision, never 0.5 B/elem
        let q4_model = ModelSpec::new_transformer("q4-test", 4, 1024, 2816, 16, 8, 0.5, 0);
        assert_eq!(q4_model.residual_stream_buffer_bytes(2, 128), 2 * 128 * 1024 * 2);

        // Invalid row splits (negative / NaN / mismatched length) must be rejected
        assert!(MemoryAccountingEngine::calculate_row_split(
            &devices,
            &base_model,
            1,
            128,
            Some(&[3.0, -1.0])
        )
        .is_err());
        assert!(MemoryAccountingEngine::calculate_row_split(
            &devices,
            &base_model,
            1,
            128,
            Some(&[f64::NAN, 1.0])
        )
        .is_err());
        assert!(MemoryAccountingEngine::calculate_row_split(
            &devices,
            &base_model,
            1,
            128,
            Some(&[0.5, 0.25, 0.25])
        )
        .is_err());
    }

    #[test]
    fn plan_with_auto_fit_succeeds_when_model_exceeds_vram() {
        let devices = vec![GpuDevice::new(0, "Small-GPU", 6 << 30, 4 << 30)];
        let topo = InterconnectTopology::default();
        let host = HostRamSpec::new(32 << 30, 24 << 30);
        let disk = DiskOffloadSpec::new("/tmp/zigma_autofit_exceeds", 100 << 30);
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();
        let huge_model =
            ModelSpec::new_transformer("huge-7b", 32, 4096, 11008, 32, 32, 2.0, 1 << 30);
        let plan = MultiGpuPlanner::plan_with_auto_fit(
            SplitMode::Layer,
            &devices,
            &topo,
            &huge_model,
            1,
            1024,
            None,
            None,
            None,
            &pipeline,
            &host,
            Some(&disk),
        )
        .expect("plan_with_auto_fit must not fail before AutoFit offload runs");
        assert!(plan.auto_fit_plan.is_some());
        assert!(plan.auto_fit_plan.as_ref().unwrap().requires_host_offload());
    }
}

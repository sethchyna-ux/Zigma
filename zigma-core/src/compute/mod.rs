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
    MultiGpuMemoryPlan, MANDATORY_SAFETY_RESERVE_BYTES,
};
pub use interconnect::{InterconnectLink, InterconnectTopology, InterconnectType, TopologyWarning};
pub use lora::{
    apply_static_patch, runtime_activation_delta, LoraAdapter, LoraApplicationPlan,
    LoraDiagnosticWarning, LoraMathError, LoraPatch, LoraTensorAction, LoraTensorResolution,
    TensorMetadata,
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
}

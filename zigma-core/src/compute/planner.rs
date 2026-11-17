use crate::compute::auto_fit::{
    AutoFitEngine, AutoFitError, AutoFitPlan, DiffusionPipelineSpec, DiskOffloadSpec, HostRamSpec,
};
use crate::compute::buffer_accounting::{
    GpuDevice, MemoryAccountingEngine, ModelSpec, MultiGpuMemoryPlan,
};
use crate::compute::interconnect::{InterconnectTopology, TopologyWarning};
use crate::compute::lora::{LoraAdapter, LoraApplicationPlan, TensorMetadata};
use crate::compute::split_mode::{LoraApplyMode, SplitMode};
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// An atomic operation or barrier in the multi-GPU execution graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionOp {
    /// Compute transformer layer block sequentially on specified device.
    SequentialLayerBlock {
        device_id: usize,
        start_layer: usize,
        end_layer: usize,
    },
    /// Transfer residual stream hidden state across device boundaries over PCIe.
    ResidualTransfer {
        from_device_id: usize,
        to_device_id: usize,
        bytes: u64,
    },
    /// Parallel tensor-sharded matrix multiplication executed across all GPUs simultaneously.
    TensorParallelMatmul {
        layer_index: usize,
        op_name: String,
        participating_devices: Vec<usize>,
    },
    /// Cross-device reduction (All-Reduce sum) across all GPUs over high-speed interconnect.
    CrossDeviceAllReduce {
        layer_index: usize,
        reduction_bytes: u64,
        participating_devices: Vec<usize>,
    },
}

/// Unified multi-GPU execution plan encompassing memory, topology, and execution sequencing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiGpuExecutionPlan {
    pub split_mode: SplitMode,
    pub model_name: String,
    pub memory_plan: MultiGpuMemoryPlan,
    /// Interconnect assumptions used to generate topology diagnostics and stages.
    #[serde(default)]
    pub topology: InterconnectTopology,
    pub topology_warnings: Vec<TopologyWarning>,
    pub lora_plan: Option<LoraApplicationPlan>,
    pub auto_fit_plan: Option<AutoFitPlan>,
    pub execution_stages: Vec<ExecutionOp>,
}

impl fmt::Display for MultiGpuExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "================================================================================"
        )?;
        writeln!(
            f,
            "               ZIGMA MULTI-GPU EXECUTION & BUFFER PLAN                          "
        )?;
        writeln!(
            f,
            "================================================================================"
        )?;
        writeln!(f, "Target Model:        {}", self.model_name)?;
        writeln!(f, "Split Strategy:      --split-mode {}", self.split_mode)?;
        writeln!(
            f,
            "Interconnect:        {:.2} GB/s minimum, {:.2} µs minimum latency, native P2P: {}",
            self.topology.min_bandwidth_gbps,
            self.topology.min_latency_us,
            self.topology.all_pairs_p2p
        )?;
        writeln!(
            f,
            "Execution Paradigm:  {}",
            match self.split_mode {
                SplitMode::Layer => "Sequential transformer blocks across VRAM (Standard PCIe)",
                SplitMode::Row =>
                    "Tensor-parallel matmul row slices (High-speed interconnect/NVLink)",
            }
        )?;
        writeln!(
            f,
            "GGML Buffer Account: {}",
            if self.memory_plan.conservative_accounting_applied {
                "CONSERVATIVE (Full split buffer allocated on each device)"
            } else {
                "EXPLICIT (Layer-allocated headroom)"
            }
        )?;
        writeln!(f, "{:-<80}", "")?;
        write!(f, "{}", self.memory_plan)?;

        if !self.topology_warnings.is_empty() {
            writeln!(f, "\nTOPOLOGY DIAGNOSTICS & WARNINGS:")?;
            for w in &self.topology_warnings {
                writeln!(f, "  {}", w)?;
            }
        }

        if let Some(ref lora) = self.lora_plan {
            writeln!(f, "\nLORA RUNTIME & PATCHING STATUS:")?;
            writeln!(f, "  Adapter:             {}", lora.adapter_name)?;
            writeln!(
                f,
                "  Requested Mode:      --lora-apply-mode {}",
                lora.requested_mode
            )?;
            writeln!(f, "  Scaling Factor:      {:.4}", lora.scaling_factor)?;
            writeln!(
                f,
                "  Static Patches:      {} tensors",
                lora.static_patches_count
            )?;
            writeln!(
                f,
                "  Runtime Evaluations: {} tensors",
                lora.runtime_evaluations_count
            )?;
            writeln!(f, "  Skipped with Warning:{} tensors", lora.skipped_count)?;
            for w in &lora.warnings {
                writeln!(f, "    {}", w)?;
            }
        }

        if let Some(ref auto_fit) = self.auto_fit_plan {
            writeln!(f, "\n{}", auto_fit)?;
        }

        writeln!(
            f,
            "\nEXECUTION STAGES (Sample of {} operations):",
            self.execution_stages.len()
        )?;
        for (i, op) in self.execution_stages.iter().take(10).enumerate() {
            match op {
                ExecutionOp::SequentialLayerBlock {
                    device_id,
                    start_layer,
                    end_layer,
                } => {
                    writeln!(
                        f,
                        "  [{:02}] GPU {}: Compute Layers {}..{}",
                        i, device_id, start_layer, end_layer
                    )?;
                }
                ExecutionOp::ResidualTransfer {
                    from_device_id,
                    to_device_id,
                    bytes,
                } => {
                    writeln!(
                        f,
                        "  [{:02}] Transfer Residual Stream: GPU {} -> GPU {} ({:.2} MiB)",
                        i,
                        from_device_id,
                        to_device_id,
                        *bytes as f64 / 1024.0 / 1024.0
                    )?;
                }
                ExecutionOp::TensorParallelMatmul {
                    layer_index,
                    op_name,
                    participating_devices,
                } => {
                    writeln!(
                        f,
                        "  [{:02}] Layer {}: Parallel GEMM '{}' across GPUs {:?}",
                        i, layer_index, op_name, participating_devices
                    )?;
                }
                ExecutionOp::CrossDeviceAllReduce {
                    layer_index,
                    reduction_bytes,
                    participating_devices,
                } => {
                    writeln!(
                        f,
                        "  [{:02}] Layer {}: All-Reduce Reduction ({:.2} MiB) across GPUs {:?}",
                        i,
                        layer_index,
                        *reduction_bytes as f64 / 1024.0 / 1024.0,
                        participating_devices
                    )?;
                }
            }
        }
        if self.execution_stages.len() > 10 {
            writeln!(
                f,
                "  ... ({} further pipeline operations)",
                self.execution_stages.len() - 10
            )?;
        }

        writeln!(
            f,
            "================================================================================"
        )
    }
}

impl MultiGpuExecutionPlan {
    /// Extracts the coordinator/worker boundary layer index for pipeline parallelism, if defined.
    pub fn planned_layer_split(&self) -> Option<usize> {
        self.execution_stages.iter().find_map(|operation| {
            if let ExecutionOp::SequentialLayerBlock {
                device_id,
                start_layer,
                ..
            } = operation
            {
                (*device_id != 0).then_some(*start_layer)
            } else {
                None
            }
        })
    }

    /// Extracts normalized proportional fractions for tensor-parallel row splitting across devices.
    pub fn planned_tensor_split(&self) -> Option<Vec<f64>> {
        if self.split_mode != SplitMode::Row {
            return None;
        }
        let fractions = self
            .memory_plan
            .devices
            .iter()
            .map(|device| device.row_split_fraction)
            .collect::<Option<Vec<_>>>()?;
        (fractions.len() >= 2
            && fractions
                .iter()
                .all(|fraction| fraction.is_finite() && *fraction > 0.0))
        .then_some(fractions)
    }
}

#[derive(Debug, Error)]
pub enum ExecutionPlannerError {
    #[error("Memory accounting failed: {0}")]
    Memory(#[from] crate::compute::buffer_accounting::MemoryAccountingError),
    #[error("AutoFit planning failed: {0}")]
    AutoFit(#[from] AutoFitError),
    #[error("Zero compute devices provided to planner")]
    ZeroDevices,
}

/// Orchestrator for formulating execution plans.
pub struct MultiGpuPlanner;

impl MultiGpuPlanner {
    pub fn plan(
        split_mode: SplitMode,
        devices: &[GpuDevice],
        topology: &InterconnectTopology,
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
        tensor_split_proportions: Option<&[f64]>,
        lora_adapter: Option<&LoraAdapter>,
        requested_lora_mode: Option<LoraApplyMode>,
    ) -> Result<MultiGpuExecutionPlan, ExecutionPlannerError> {
        if devices.is_empty() {
            return Err(ExecutionPlannerError::ZeroDevices);
        }

        // 1. Calculate memory allocation plan
        let memory_plan = match split_mode {
            SplitMode::Layer => {
                MemoryAccountingEngine::calculate_layer_split(devices, model, batch_size, seq_len)?
            }
            SplitMode::Row => MemoryAccountingEngine::calculate_row_split(
                devices,
                model,
                batch_size,
                seq_len,
                tensor_split_proportions,
            )?,
        };

        // 2. Validate interconnect topology against split mode
        let topology_warnings = topology.validate_split_mode(split_mode);

        // 3. Synthesize model tensors for LoRA inspection
        let mut model_tensors = Vec::new();
        for l in 0..model.num_layers {
            let is_row_split = split_mode == SplitMode::Row;
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.q_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.hidden_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.k_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.hidden_dim / 4],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.v_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.hidden_dim / 4],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.out_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.hidden_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.mlp.down_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.intermediate_dim, model.hidden_dim],
            ));
        }

        // Add non-layer tensors (always non-split)
        model_tensors.push(TensorMetadata::new(
            "model.embed_tokens.weight",
            None,
            false,
            vec![32000, model.hidden_dim],
        ));

        // 4. Formulate LoRA application plan if adapter provided
        let lora_plan = lora_adapter.map(|adapter| {
            LoraApplicationPlan::build(adapter, &model_tensors, split_mode, requested_lora_mode)
        });

        // 5. Build sequence of execution operations
        let mut execution_stages = Vec::new();
        let device_ids: Vec<usize> = devices.iter().map(|d| d.device_id).collect();

        match split_mode {
            SplitMode::Layer => {
                let residual_bytes = model.residual_stream_buffer_bytes(batch_size, seq_len);
                let mut prev_device: Option<usize> = None;

                for alloc in &memory_plan.devices {
                    if let Some((start, end)) = alloc.assigned_layer_range {
                        if let Some(prev) = prev_device {
                            execution_stages.push(ExecutionOp::ResidualTransfer {
                                from_device_id: prev,
                                to_device_id: alloc.device_id,
                                bytes: residual_bytes,
                            });
                        }
                        execution_stages.push(ExecutionOp::SequentialLayerBlock {
                            device_id: alloc.device_id,
                            start_layer: start,
                            end_layer: end,
                        });
                        prev_device = Some(alloc.device_id);
                    }
                }
            }
            SplitMode::Row => {
                let reduction_bytes = model.reduction_buffer_bytes(batch_size, seq_len);
                for l in 0..model.num_layers {
                    // Attention QKV parallel GEMM
                    execution_stages.push(ExecutionOp::TensorParallelMatmul {
                        layer_index: l,
                        op_name: "self_attn.qkv".to_string(),
                        participating_devices: device_ids.clone(),
                    });
                    // Attention Output parallel GEMM + All-Reduce barrier
                    execution_stages.push(ExecutionOp::TensorParallelMatmul {
                        layer_index: l,
                        op_name: "self_attn.out_proj".to_string(),
                        participating_devices: device_ids.clone(),
                    });
                    execution_stages.push(ExecutionOp::CrossDeviceAllReduce {
                        layer_index: l,
                        reduction_bytes,
                        participating_devices: device_ids.clone(),
                    });
                    // FFN Gate & Up parallel GEMM
                    execution_stages.push(ExecutionOp::TensorParallelMatmul {
                        layer_index: l,
                        op_name: "mlp.gate_up".to_string(),
                        participating_devices: device_ids.clone(),
                    });
                    // FFN Down parallel GEMM + All-Reduce barrier
                    execution_stages.push(ExecutionOp::TensorParallelMatmul {
                        layer_index: l,
                        op_name: "mlp.down_proj".to_string(),
                        participating_devices: device_ids.clone(),
                    });
                    execution_stages.push(ExecutionOp::CrossDeviceAllReduce {
                        layer_index: l,
                        reduction_bytes,
                        participating_devices: device_ids.clone(),
                    });
                }
            }
        }

        Ok(MultiGpuExecutionPlan {
            split_mode,
            model_name: model.model_name.clone(),
            memory_plan,
            topology: topology.clone(),
            topology_warnings,
            lora_plan,
            auto_fit_plan: None,
            execution_stages,
        })
    }

    /// Formulate execution plan with full `--auto-fit` multi-tier parameter placement strategy.
    pub fn plan_with_auto_fit(
        split_mode: SplitMode,
        devices: &[GpuDevice],
        topology: &InterconnectTopology,
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
        tensor_split_proportions: Option<&[f64]>,
        lora_adapter: Option<&LoraAdapter>,
        requested_lora_mode: Option<LoraApplyMode>,
        pipeline: &DiffusionPipelineSpec,
        host_ram: &HostRamSpec,
        disk_offload: Option<&DiskOffloadSpec>,
    ) -> Result<MultiGpuExecutionPlan, ExecutionPlannerError> {
        let mut base_plan = Self::plan(
            split_mode,
            devices,
            topology,
            model,
            batch_size,
            seq_len,
            tensor_split_proportions,
            lora_adapter,
            requested_lora_mode,
        )?;

        let auto_fit = AutoFitEngine::plan_auto_fit(pipeline, devices, host_ram, disk_offload)?;
        base_plan.auto_fit_plan = Some(auto_fit);

        Ok(base_plan)
    }
}

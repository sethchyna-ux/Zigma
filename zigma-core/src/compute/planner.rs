use crate::compute::auto_fit::{
    AutoFitEngine, AutoFitError, AutoFitPlan, DiffusionPipelineSpec, DiskOffloadSpec, HostRamSpec,
};
use crate::compute::buffer_accounting::{
    GpuDevice, MemoryAccountingEngine, ModelSpec, MultiGpuMemoryPlan,
};
use crate::compute::interconnect::{InterconnectLink, InterconnectTopology, TopologyWarning};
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
    #[serde(default)]
    pub split_mode: SplitMode,
    #[serde(default)]
    pub model_name: String,
    pub memory_plan: MultiGpuMemoryPlan,
    /// Interconnect assumptions used to generate topology diagnostics and stages.
    #[serde(default)]
    pub topology: InterconnectTopology,
    #[serde(default)]
    pub topology_warnings: Vec<TopologyWarning>,
    #[serde(default)]
    pub lora_plan: Option<LoraApplicationPlan>,
    #[serde(default)]
    pub auto_fit_plan: Option<AutoFitPlan>,
    #[serde(default)]
    pub execution_stages: Vec<ExecutionOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_spec: Option<ModelSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq_len: Option<usize>,
}

/// Memory budget entry for an individual GPU adapter in planning specifications.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterBudget {
    pub adapter_index: usize,
    /// Optional explicit device name (used for remote/heterogeneous cluster nodes not local to the host).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_name: Option<String>,
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// True when this adapter shares physical memory with host RAM (e.g., Apple Silicon unified memory).
    #[serde(default)]
    pub unified_memory: bool,
}

/// Declarative specification describing hardware budgets, model topology, and interconnects
/// used to generate a `MultiGpuExecutionPlan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanningInput {
    pub adapters: Vec<AdapterBudget>,
    pub model: ModelSpec,
    #[serde(default)]
    pub links: Vec<InterconnectLink>,
    #[serde(default)]
    pub split_mode: Option<SplitMode>,
    #[serde(default)]
    pub batch_size: Option<usize>,
    #[serde(default)]
    pub seq_len: Option<usize>,
    #[serde(default)]
    pub stage_split_layer: Option<usize>,
    #[serde(default)]
    pub tensor_split: Option<Vec<f64>>,
    #[serde(default)]
    pub host: Option<HostRamSpec>,
    #[serde(default)]
    pub pipeline: Option<DiffusionPipelineSpec>,
    #[serde(default)]
    pub disk: Option<DiskOffloadSpec>,
    #[serde(default)]
    pub lora: Option<LoraAdapter>,
}

impl PlanningInput {
    /// Generates a concrete `MultiGpuExecutionPlan` from this declarative specification.
    pub fn to_execution_plan(&self) -> Result<MultiGpuExecutionPlan, ExecutionPlannerError> {
        if self.adapters.is_empty() {
            return Err(ExecutionPlannerError::ZeroDevices);
        }
        self.model.validate()?;
        let mut seen = std::collections::HashSet::with_capacity(self.adapters.len());
        let mut devices = Vec::with_capacity(self.adapters.len());
        for (i, b) in self.adapters.iter().enumerate() {
            if !seen.insert(b.adapter_index) || b.total_bytes == 0 || b.free_bytes > b.total_bytes {
                return Err(ExecutionPlannerError::InvalidInput(format!(
                    "adapter budget at index {i} (adapter_index={}) is duplicate or invalid (free={} > total={})",
                    b.adapter_index, b.free_bytes, b.total_bytes
                )));
            }
            let name = b
                .adapter_name
                .clone()
                .unwrap_or_else(|| format!("GPU-{} (Adapter {})", i, b.adapter_index));
            devices.push(
                GpuDevice::new(b.adapter_index, name, b.total_bytes, b.free_bytes)
                    .with_unified_memory(b.unified_memory),
            );
        }
        let mut topology = InterconnectTopology::default();
        for link in &self.links {
            if link.source_gpu_id == link.target_gpu_id
                || !seen.contains(&link.source_gpu_id)
                || !seen.contains(&link.target_gpu_id)
                || !link.bandwidth_gbps.is_finite()
                || link.bandwidth_gbps <= 0.0
                || !link.latency_us.is_finite()
                || link.latency_us < 0.0
            {
                return Err(ExecutionPlannerError::InvalidInput(format!(
                    "invalid interconnect link {}->{} (bw={}, latency_us={})",
                    link.source_gpu_id, link.target_gpu_id, link.bandwidth_gbps, link.latency_us
                )));
            }
            topology.insert_link(link.clone());
        }
        let split_mode = self.split_mode.unwrap_or(SplitMode::Layer);
        let batch_size = self.batch_size.unwrap_or(4).max(1);
        let seq_len = self.seq_len.unwrap_or(64).max(1);
        if let (Some(pipeline), Some(host)) = (self.pipeline.as_ref(), self.host.as_ref()) {
            let safe_host = HostRamSpec::new(host.total_ram_bytes, host.free_ram_bytes);
            MultiGpuPlanner::plan_with_auto_fit(
                split_mode,
                &devices,
                &topology,
                &self.model,
                batch_size,
                seq_len,
                self.tensor_split.as_deref(),
                self.lora.as_ref(),
                None,
                pipeline,
                &safe_host,
                self.disk.as_ref(),
            )
        } else {
            MultiGpuPlanner::plan_with_layer_split(
                split_mode,
                &devices,
                &topology,
                &self.model,
                batch_size,
                seq_len,
                self.tensor_split.as_deref(),
                self.lora.as_ref(),
                None,
                self.stage_split_layer,
            )
        }
    }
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
        let primary_device_id = self
            .execution_stages
            .iter()
            .find_map(|operation| match operation {
                ExecutionOp::SequentialLayerBlock { device_id, .. } => Some(*device_id),
                _ => None,
            })
            .or_else(|| self.memory_plan.devices.first().map(|d| d.device_id))?;

        self.execution_stages.iter().find_map(|operation| {
            if let ExecutionOp::SequentialLayerBlock {
                device_id,
                start_layer,
                ..
            } = operation
            {
                (*device_id != primary_device_id && *start_layer > 0).then_some(*start_layer)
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
    #[error("Stage split layer override is only valid for --split-mode layer")]
    InvalidLayerSplitForRowMode,
    #[error("Invalid planning input: {0}")]
    InvalidInput(String),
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
        Self::plan_with_layer_split(
            split_mode,
            devices,
            topology,
            model,
            batch_size,
            seq_len,
            tensor_split_proportions,
            lora_adapter,
            requested_lora_mode,
            None,
        )
    }

    pub fn plan_with_layer_split(
        split_mode: SplitMode,
        devices: &[GpuDevice],
        topology: &InterconnectTopology,
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
        tensor_split_proportions: Option<&[f64]>,
        lora_adapter: Option<&LoraAdapter>,
        requested_lora_mode: Option<LoraApplyMode>,
        stage_split_layer: Option<usize>,
    ) -> Result<MultiGpuExecutionPlan, ExecutionPlannerError> {
        if devices.is_empty() {
            return Err(ExecutionPlannerError::ZeroDevices);
        }

        // 1. Calculate memory allocation plan
        let mut memory_plan = match split_mode {
            SplitMode::Layer => MemoryAccountingEngine::calculate_layer_split_with_override(
                devices,
                model,
                batch_size,
                seq_len,
                stage_split_layer,
            )?,
            SplitMode::Row => {
                if stage_split_layer.is_some() {
                    return Err(ExecutionPlannerError::InvalidLayerSplitForRowMode);
                }
                MemoryAccountingEngine::calculate_row_split(
                    devices,
                    model,
                    batch_size,
                    seq_len,
                    tensor_split_proportions,
                )?
            }
        };

        // 2. Validate interconnect topology against split mode
        let topology_warnings = topology.validate_split_mode(split_mode);

        // 3. Synthesize model tensors for LoRA inspection using real model geometry
        let kv_dim = ((model.num_kv_heads.max(1) * model.hidden_dim)
            / model.num_attention_heads.max(1))
        .max(1);
        let vocab_size = model.vocab_size.unwrap_or(32_000);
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
                vec![model.hidden_dim, kv_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.v_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, kv_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.self_attn.out_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.hidden_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.mlp.gate_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.intermediate_dim],
            ));
            model_tensors.push(TensorMetadata::new(
                format!("model.layers.{}.mlp.up_proj.weight", l),
                Some(l),
                is_row_split,
                vec![model.hidden_dim, model.intermediate_dim],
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
            vec![vocab_size, model.hidden_dim],
        ));
        model_tensors.push(TensorMetadata::new(
            "lm_head.weight",
            None,
            false,
            vec![vocab_size, model.hidden_dim],
        ));

        // 4. Formulate LoRA application plan if adapter provided and include its memory footprint
        let lora_plan = lora_adapter.map(|adapter| {
            let plan = LoraApplicationPlan::build(
                adapter,
                &model_tensors,
                split_mode,
                requested_lora_mode,
            );
            MemoryAccountingEngine::apply_lora_memory(&mut memory_plan, &plan, adapter.rank, model);
            plan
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
            model_spec: Some(model.clone()),
            batch_size: Some(batch_size),
            seq_len: Some(seq_len),
        })
    }

    /// Formulate execution plan with full `--auto-fit` multi-tier parameter placement strategy.
    ///
    /// Runs `AutoFitEngine` first so models larger than combined GPU VRAM can spill to Host RAM /
    /// Disk offload rather than failing upfront with `TotalVramInsufficient`.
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
        let auto_fit = AutoFitEngine::plan_auto_fit(pipeline, devices, host_ram, disk_offload)?;

        match Self::plan(
            split_mode,
            devices,
            topology,
            model,
            batch_size,
            seq_len,
            tensor_split_proportions,
            lora_adapter,
            requested_lora_mode,
        ) {
            Ok(mut base_plan) => {
                base_plan.auto_fit_plan = Some(auto_fit);
                Ok(base_plan)
            }
            Err(ExecutionPlannerError::Memory(
                crate::compute::buffer_accounting::MemoryAccountingError::TotalVramInsufficient {
                    ..
                },
            )) => {
                // Model exceeds combined VRAM headroom — derive memory_plan directly from the
                // verified multi-tier AutoFit GPU allocations so offload plans succeed cleanly.
                let total_allocated_bytes = auto_fit
                    .gpu_vram_allocations
                    .iter()
                    .map(|d| d.total_accounted_bytes)
                    .fold(0u64, u64::saturating_add);
                let gpus_fit = auto_fit.gpu_vram_allocations.iter().all(|d| !d.is_oom);
                let memory_plan = MultiGpuMemoryPlan {
                    split_mode,
                    devices: auto_fit.gpu_vram_allocations.clone(),
                    total_weights_bytes: auto_fit.total_weights_bytes,
                    total_allocated_bytes,
                    fits_in_vram: gpus_fit && auto_fit.is_pure_vram(),
                    conservative_accounting_applied: split_mode == SplitMode::Row,
                };
                let topology_warnings = topology.validate_split_mode(split_mode);
                Ok(MultiGpuExecutionPlan {
                    split_mode,
                    model_name: pipeline.pipeline_name.clone(),
                    memory_plan,
                    topology: topology.clone(),
                    topology_warnings,
                    lora_plan: None,
                    auto_fit_plan: Some(auto_fit),
                    execution_stages: Vec::new(),
                    model_spec: Some(model.clone()),
                    batch_size: Some(batch_size),
                    seq_len: Some(seq_len),
                })
            }
            Err(err) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::InterconnectType;

    #[test]
    fn test_planning_input_to_execution_plan_roundtrip() {
        let json = r#"{
          "adapters": [{"adapter_index": 0, "total_bytes": 8589934592, "free_bytes": 4294967296}],
          "model": {
            "model_name": "Explicit micro-model metadata",
            "num_layers": 2,
            "hidden_dim": 64,
            "intermediate_dim": 160,
            "num_attention_heads": 2,
            "num_kv_heads": 2,
            "bytes_per_param": 4.0,
            "non_layer_weights_bytes": 65792,
            "bytes_per_layer": 188928,
            "single_layer_scratch_bytes": 20480
          },
          "links": []
        }"#;

        let input: PlanningInput = serde_json::from_str(json).expect("deserialize PlanningInput");
        assert_eq!(input.adapters.len(), 1);
        let plan = input
            .to_execution_plan()
            .expect("convert to execution plan");
        assert_eq!(plan.split_mode, SplitMode::Layer);
        assert_eq!(plan.memory_plan.devices.len(), 1);
    }

    #[test]
    fn test_multi_gpu_execution_plan_deserializes_without_split_mode() {
        let json = r#"{
          "model_name": "TestModel",
          "memory_plan": {
            "devices": [],
            "total_weights_bytes": 0,
            "total_allocated_bytes": 0,
            "fits_in_vram": true,
            "conservative_accounting_applied": false
          },
          "execution_stages": []
        }"#;

        let plan: MultiGpuExecutionPlan =
            serde_json::from_str(json).expect("deserializes default split_mode");
        assert_eq!(plan.split_mode, SplitMode::Layer);
        assert_eq!(plan.memory_plan.split_mode, SplitMode::Layer);
    }

    #[test]
    fn layer_split_override_updates_memory_plan_stages_and_serialized_json() {
        let devices = vec![
            GpuDevice::new(0, "Coord", 8 << 30, 8 << 30),
            GpuDevice::new(1, "Worker", 8 << 30, 8 << 30),
        ];
        let topology =
            InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
        let model = ModelSpec::new_transformer("test-12l", 12, 256, 680, 4, 4, 4.0, 2048 * 256 * 8)
            .with_vocab_size(2048);
        let adapter = LoraAdapter::new(
            "test-lora",
            8,
            16.0,
            vec!["k_proj".into(), "embed_tokens".into()],
        );

        let plan = MultiGpuPlanner::plan_with_layer_split(
            SplitMode::Layer,
            &devices,
            &topology,
            &model,
            2,
            64,
            None,
            Some(&adapter),
            Some(LoraApplyMode::Immediately),
            Some(4),
        )
        .expect("override split should plan cleanly");

        assert_eq!(plan.planned_layer_split(), Some(4));
        assert_eq!(
            plan.memory_plan.devices[0].assigned_layer_range,
            Some((0, 3))
        );
        assert_eq!(
            plan.memory_plan.devices[1].assigned_layer_range,
            Some((4, 11))
        );

        let serialized = serde_json::to_string(&plan).expect("serialize");
        let reparsed: MultiGpuExecutionPlan =
            serde_json::from_str(&serialized).expect("deserialize");
        assert_eq!(reparsed.planned_layer_split(), Some(4));
        assert_eq!(
            reparsed.memory_plan.devices[0].assigned_layer_range,
            Some((0, 3))
        );
        assert_eq!(
            reparsed.memory_plan.devices[1].assigned_layer_range,
            Some((4, 11))
        );

        let lora = plan.lora_plan.expect("lora plan present");
        assert!(lora
            .resolutions
            .iter()
            .any(|r| r.tensor_name == "model.embed_tokens.weight"));
    }

    #[test]
    fn layer_split_override_rejects_out_of_bounds_split() {
        let devices = vec![
            GpuDevice::new(0, "Coord", 8 << 30, 8 << 30),
            GpuDevice::new(1, "Worker", 8 << 30, 8 << 30),
        ];
        let topology =
            InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
        let model = ModelSpec::new_transformer("test-6l", 6, 128, 340, 4, 4, 4.0, 256 * 128 * 8);

        for invalid in [0usize, 6usize] {
            let res = MultiGpuPlanner::plan_with_layer_split(
                SplitMode::Layer,
                &devices,
                &topology,
                &model,
                1,
                32,
                None,
                None,
                None,
                Some(invalid),
            );
            assert!(res.is_err(), "split {invalid} must fail");
        }
    }
}

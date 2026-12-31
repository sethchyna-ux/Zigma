use crate::args::Args;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use zigma_core::compute::{
    DiffusionPipelineSpec, DiskOffloadSpec, GpuDevice, HostRamSpec, InterconnectTopology,
    InterconnectType, LoraAdapter, ModelSpec, MultiGpuExecutionPlan, MultiGpuPlanner, SplitMode,
};

pub(crate) struct LoadedPlanContext {
    pub(crate) loaded_plan: Option<MultiGpuExecutionPlan>,
    pub(crate) loaded_plan_hash: Option<String>,
    pub(crate) plan_offload_dir: Option<PathBuf>,
}

pub(crate) fn load_plan_context(args: &mut Args) -> anyhow::Result<LoadedPlanContext> {
    let loaded_plan = if let Some(path) = args.from_plan.as_ref() {
        let bytes = std::fs::read(path)?;
        let plan: zigma_core::compute::MultiGpuExecutionPlan = serde_json::from_slice(&bytes)
            .map_err(|e| anyhow::anyhow!("Invalid execution plan {}: {e}", path.display()))?;
        anyhow::ensure!(
            plan.memory_plan.fits_in_vram,
            "Execution plan does not fit in the recorded VRAM budgets"
        );
        anyhow::ensure!(
            plan.split_mode == args.split_mode || args.split_mode == SplitMode::Layer,
            "--split-mode conflicts with --from-plan (plan uses {})",
            plan.split_mode
        );
        args.split_mode = plan.split_mode;
        if plan.split_mode == SplitMode::Row {
            let plan_split = planned_tensor_split(&plan).ok_or_else(|| {
                anyhow::anyhow!(
                    "row execution plan is missing positive per-device row split fractions"
                )
            })?;
            if let Some(explicit) = args.tensor_split.as_ref() {
                let explicit_normalized = normalized_tensor_split(explicit).ok_or_else(|| {
                    anyhow::anyhow!("--tensor-split must contain finite positive values")
                })?;
                let plan_normalized = normalized_tensor_split(&plan_split).ok_or_else(|| {
                    anyhow::anyhow!("row execution plan contains invalid split fractions")
                })?;
                anyhow::ensure!(
                    explicit_normalized.len() == plan_normalized.len()
                        && explicit_normalized
                            .iter()
                            .zip(&plan_normalized)
                            .all(|(left, right)| (left - right).abs() <= 1e-9),
                    "--tensor-split conflicts with the fractions recorded in --from-plan"
                );
            } else {
                args.tensor_split = Some(plan_split);
            }
        }
        println!(
            "Loaded execution plan: {} ({} stages)",
            path.display(),
            plan.execution_stages.len()
        );
        Some(plan)
    } else {
        None
    };
    let loaded_plan_hash = args
        .from_plan
        .as_ref()
        .map(|path| {
            std::fs::read(path)
                .map(|bytes| format!("sha256:{:x}", Sha256::digest(bytes)))
                .map_err(anyhow::Error::from)
        })
        .transpose()?;
    if args.main_gpu != 0 && args.train {
        anyhow::bail!(
            "--main-gpu selection is available for GPU inference and probes; Burn autodiff training currently uses its backend-selected adapter"
        );
    }
    let planning = args.dry_run_plan
        || args.example_plan
        || args.plan_input.is_some()
        || args.plan_output.is_some();
    if !planning
        && !args.generate_video
        && !args.generate_ltx
        && args.from_plan.is_none()
        && (args.auto_fit
            || args.lora.is_some()
            || args.lora_apply_mode.is_some()
            || args.tensor_split.is_some()
            || args.split_mode == SplitMode::Row
            || args.offload_dir.is_some())
    {
        anyhow::bail!("Multi-GPU sharding, LoRA application, and offload require an executable plan; request --dry-run-plan with --plan-input or --example-plan, then rerun with --from-plan");
    }

    let plan_offload_dir: Option<PathBuf> = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .and_then(|af| af.disk_offload_allocation.as_ref())
        .map(|disk| disk.offload_dir.clone());
    let plan_has_offload_schedule = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .is_some_and(|af| !af.paging_schedule.is_empty() || af.disk_offload_allocation.is_some());

    if args.train {
        if let Some(plan) = loaded_plan.as_ref() {
            anyhow::ensure!(
                plan.split_mode == SplitMode::Layer,
                "Loaded row/tensor execution plans are planner artifacts only; runtime training currently supports --split-mode layer"
            );
            anyhow::ensure!(
                !plan_has_offload_schedule,
                "Loaded AutoFit execution plan requires host/disk offload paging, which is supported for --generate paged execution and dry-run planning, not Burn autodiff --train"
            );
            if plan.memory_plan.devices.len() > 1 {
                anyhow::ensure!(
                    args.arch_worker.is_some(),
                    "Loaded execution plan requires --arch-worker for its multi-device topology"
                );
            }
            anyhow::ensure!(
                plan.memory_plan.split_mode == args.split_mode,
                "Loaded execution plan split mode does not match the effective runtime mode"
            );
        }
    }

    Ok(LoadedPlanContext {
        loaded_plan,
        loaded_plan_hash,
        plan_offload_dir,
    })
}

pub(crate) async fn run_plan_command(args: &Args) -> anyhow::Result<bool> {
    if args.dry_run_plan || args.example_plan || args.plan_input.is_some() {
        let input: Option<PlanningInput> = args
            .plan_input
            .as_ref()
            .map(|p| {
                std::fs::read(p)
                    .map_err(anyhow::Error::from)
                    .and_then(|bytes| serde_json::from_slice(&bytes).map_err(Into::into))
            })
            .transpose()?;
        anyhow::ensure!(
            args.example_plan != input.is_some(),
            "Choose --example-plan or --plan-input FILE"
        );
        anyhow::ensure!(
            args.example_plan || input.is_some(),
            "--plan-output requires --example-plan or --plan-input FILE"
        );
        let (devices, topo, model) = if let Some(ref input) = input {
            anyhow::ensure!(!input.adapters.is_empty(), "Provide adapter memory budgets");
            anyhow::ensure!(
                input.model.num_layers > 0
                    && input.model.hidden_dim > 0
                    && input.model.num_attention_heads > 0
                    && input.model.num_kv_heads > 0
                    && input.model.bytes_per_param.is_finite()
                    && input.model.bytes_per_param > 0.0
                    && input.model.bytes_per_layer > 0,
                "Invalid model metadata"
            );
            let adapters = wgpu_adapters().await;
            let mut devices = Vec::new();
            let mut ids = std::collections::HashSet::new();
            for budget in &input.adapters {
                anyhow::ensure!(
                    ids.insert(budget.adapter_index)
                        && budget.free_bytes <= budget.total_bytes
                        && budget.total_bytes > 0,
                    "Invalid or duplicate adapter budget"
                );
                let name = adapters.get(budget.adapter_index).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Adapter index {} is not discovered on this host",
                        budget.adapter_index
                    )
                })?;
                devices.push(GpuDevice::new(
                    budget.adapter_index,
                    name,
                    budget.total_bytes,
                    budget.free_bytes,
                ));
            }
            let mut topology = InterconnectTopology::default();
            for link in &input.links {
                anyhow::ensure!(
                    ids.contains(&link.source_gpu_id)
                        && ids.contains(&link.target_gpu_id)
                        && link.bandwidth_gbps.is_finite()
                        && link.bandwidth_gbps > 0.0,
                    "Invalid explicit topology link"
                );
                topology.insert_link(link.clone());
            }
            if ids.len() > 1 {
                for &a in &ids {
                    for &b in &ids {
                        anyhow::ensure!(
                            a == b || topology.links.contains_key(&(a, b)),
                            "Provide explicit directed topology assumptions for every adapter pair"
                        );
                    }
                }
            }
            let plan_input_display = args
                .plan_input
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<unknown>".to_string());
            println!("PROPOSED PLAN: adapter identities discovered through WGPU; memory budgets, topology and model metadata supplied by {plan_input_display}. No allocation, LoRA application or execution.");
            (devices, topology, input.model.clone())
        } else {
            println!("EXAMPLE ONLY: synthetic hardware, memory budgets and model metadata. No allocation or execution.");
            (
                vec![
                    GpuDevice::new(0, "Example GPU 0", 24 << 30, 22 << 30),
                    GpuDevice::new(1, "Example GPU 1", 24 << 30, 18 << 30),
                ],
                InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::PcieGen4),
                ModelSpec::new_transformer(
                    "Example diffusion backbone",
                    32,
                    4096,
                    11008,
                    32,
                    32,
                    2.0,
                    1 << 30,
                ),
            )
        };
        if input.is_some() && args.lora.is_some() {
            anyhow::bail!("Use explicit lora metadata in --plan-input; adapter weights are not loaded/applied by the planner");
        }
        let lora_adapter = input.as_ref().and_then(|i| i.lora.clone()).or_else(|| {
            args.lora.as_ref().map(|path| {
                LoraAdapter::new(
                    path.clone(),
                    16,
                    32.0,
                    vec!["q_proj".into(), "out_proj".into(), "down_proj".into()],
                )
            })
        });

        let plan = if args.auto_fit {
            tracing::info!(
                "Executing --auto-fit parameter placement and memory reserve strategy..."
            );
            let pipeline = if let Some(ref i) = input {
                i.pipeline
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("auto-fit requires pipeline metadata"))?
            } else {
                DiffusionPipelineSpec::sdxl_pipeline()
            };
            let host_ram = if let Some(ref i) = input {
                i.host.clone().ok_or_else(|| {
                    anyhow::anyhow!("auto-fit requires explicit host memory budgets")
                })?
            } else {
                HostRamSpec::new(32 << 30, 24 << 30)
            };
            let offload_path = args
                .offload_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("./.zigma/offload"));
            let disk_spec = if let Some(ref i) = input {
                i.disk.clone()
            } else {
                Some(DiskOffloadSpec::new(offload_path, 250 << 30))
            };

            MultiGpuPlanner::plan_with_auto_fit(
                args.split_mode,
                &devices,
                &topo,
                &model,
                1,
                args.seq_len,
                args.tensor_split.as_deref(),
                lora_adapter.as_ref(),
                args.lora_apply_mode,
                &pipeline,
                &host_ram,
                disk_spec.as_ref(),
            )?
        } else {
            MultiGpuPlanner::plan(
                args.split_mode,
                &devices,
                &topo,
                &model,
                1,
                args.seq_len,
                args.tensor_split.as_deref(),
                lora_adapter.as_ref(),
                args.lora_apply_mode,
            )?
        };

        println!("{}", plan);

        if let Some(path) = args.plan_output.as_ref() {
            let json = serde_json::to_vec_pretty(&plan)?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, json)?;
            println!("Execution plan written to {}", path.display());
        }

        if args.dry_run_plan || args.example_plan || args.plan_input.is_some() {
            return Ok(true);
        }
    }

    Ok(false)
}

pub(crate) fn validate_plan_link_budget(
    plan: &MultiGpuExecutionPlan,
    measured_throughput_mbps: f64,
    measured_round_trip_ms: f64,
) -> anyhow::Result<()> {
    let topology = &plan.topology;
    if topology.min_bandwidth_gbps.is_finite() && topology.min_bandwidth_gbps > 0.0 {
        let required_mbps = topology.min_bandwidth_gbps * 8_000.0;
        anyhow::ensure!(
            measured_throughput_mbps + 1e-9 >= required_mbps,
            "worker link throughput {:.1} Mb/s is below the execution plan requirement {:.1} Mb/s",
            measured_throughput_mbps,
            required_mbps
        );
    }
    if topology.min_latency_us.is_finite() && topology.min_latency_us > 0.0 {
        // The plan stores one-way latency while the pre-flight probe measures RTT.
        // Allow a small scheduling margin for the two-way RPC envelope.
        let allowed_rtt_ms = (topology.min_latency_us / 1_000.0 * 2.0).max(1.0) * 1.25;
        anyhow::ensure!(
            measured_round_trip_ms <= allowed_rtt_ms,
            "worker RTT {:.2} ms exceeds the execution plan latency budget {:.2} ms",
            measured_round_trip_ms,
            allowed_rtt_ms
        );
    }
    Ok(())
}

pub(crate) fn planned_layer_split(plan: &MultiGpuExecutionPlan) -> Option<usize> {
    plan.planned_layer_split()
}

pub(crate) fn planned_tensor_split(plan: &MultiGpuExecutionPlan) -> Option<Vec<f64>> {
    plan.planned_tensor_split()
}

pub(crate) fn normalized_tensor_split(values: &[f64]) -> Option<Vec<f64>> {
    if values.is_empty()
        || values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return None;
    }
    let total = values.iter().sum::<f64>();
    (total.is_finite() && total > 0.0).then(|| values.iter().map(|value| value / total).collect())
}

#[derive(serde::Deserialize)]
struct AdapterBudget {
    adapter_index: usize,
    total_bytes: u64,
    free_bytes: u64,
}
#[derive(serde::Deserialize)]
struct PlanningInput {
    adapters: Vec<AdapterBudget>,
    model: ModelSpec,
    #[serde(default)]
    links: Vec<zigma_core::compute::InterconnectLink>,
    host: Option<HostRamSpec>,
    pipeline: Option<DiffusionPipelineSpec>,
    disk: Option<DiskOffloadSpec>,
    lora: Option<LoraAdapter>,
}
async fn wgpu_adapters() -> Vec<String> {
    // Use the same enumeration as the node instead of inventing adapter identities.
    zigma_core::compute::WgpuEngine::adapter_names().await
}

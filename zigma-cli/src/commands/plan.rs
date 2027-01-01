use crate::args::Args;
use crate::commands::cli_provided;
use clap::ArgMatches;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use zigma_core::compute::{
    DiffusionPipelineSpec, DiskOffloadSpec, GpuDevice, HostRamSpec, InterconnectTopology,
    InterconnectType, LoraAdapter, ModelSpec, MultiGpuExecutionPlan, MultiGpuPlanner,
    PlanningInput, SplitMode,
};

pub(crate) struct LoadedPlanContext {
    pub(crate) loaded_plan: Option<MultiGpuExecutionPlan>,
    pub(crate) loaded_plan_hash: Option<String>,
    pub(crate) plan_offload_dir: Option<PathBuf>,
}

pub(crate) fn load_plan_context(
    args: &mut Args,
    matches: &ArgMatches,
) -> anyhow::Result<LoadedPlanContext> {
    let explicit_split_mode = cli_provided(matches, "split_mode");
    let (loaded_plan, loaded_plan_hash) = if let Some(path) = args.from_plan.as_ref() {
        let bytes = std::fs::read(path)?;
        let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
        let plan: MultiGpuExecutionPlan = serde_json::from_slice(&bytes)
            .map_err(|e| anyhow::anyhow!("Invalid execution plan {}: {e}", path.display()))?;
        let auto_fit_gpus_ok = plan
            .auto_fit_plan
            .as_ref()
            .is_some_and(|af| af.gpu_vram_allocations.iter().all(|d| !d.is_oom));
        anyhow::ensure!(
            plan.memory_plan.fits_in_vram || auto_fit_gpus_ok,
            "Execution plan does not fit in the recorded VRAM budgets"
        );
        anyhow::ensure!(
            plan.split_mode == args.split_mode || !explicit_split_mode,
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
        (Some(plan), Some(digest))
    } else {
        (None, None)
    };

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

    if loaded_plan.is_some() && !args.train && !args.generate {
        anyhow::bail!(
            "--from-plan is currently enforced only for --train and --generate (not standalone vision/audio/image/video/scratch subcommands)"
        );
    }

    let plan_offload_dir: Option<PathBuf> = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .and_then(|af| af.disk_offload_allocation.as_ref())
        .map(|disk| disk.offload_dir.clone());
    let plan_has_offload_schedule = loaded_plan
        .as_ref()
        .and_then(|plan| plan.auto_fit_plan.as_ref())
        .is_some_and(|af| {
            !af.paging_schedule.is_empty()
                || af.disk_offload_allocation.is_some()
                || af.requires_host_offload()
        });

    if args.train {
        if let Some(plan) = loaded_plan.as_ref() {
            anyhow::ensure!(
                plan.memory_plan.fits_in_vram,
                "Loaded execution plan does not fit purely in VRAM; Burn autodiff --train requires fits_in_vram=true"
            );
            anyhow::ensure!(
                plan.split_mode == SplitMode::Layer,
                "Loaded row/tensor execution plans are planner artifacts only; runtime training currently supports --split-mode layer"
            );
            anyhow::ensure!(
                !plan_has_offload_schedule,
                "Loaded AutoFit execution plan requires host/disk offload paging, which is supported for --generate paged execution and dry-run planning, not Burn autodiff --train"
            );
            anyhow::ensure!(
                plan.memory_plan.devices.len() <= 2,
                "Loaded execution plan spans {} devices, but runtime distributed --train currently supports at most 2 stages (coordinator + 1 --arch-worker)",
                plan.memory_plan.devices.len()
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

pub(crate) async fn run_plan_command(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if args.dry_run_plan
        || args.example_plan
        || args.plan_input.is_some()
        || args.plan_output.is_some()
    {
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
            args.example_plan || input.is_some(),
            "--plan-output / --dry-run-plan requires --example-plan or --plan-input FILE"
        );
        anyhow::ensure!(
            args.example_plan != input.is_some(),
            "Choose --example-plan or --plan-input FILE"
        );
        let (devices, topo, model) = if let Some(ref input) = input {
            anyhow::ensure!(!input.adapters.is_empty(), "Provide adapter memory budgets");
            input
                .model
                .validate()
                .map_err(|e| anyhow::anyhow!("Invalid model metadata: {e}"))?;
            anyhow::ensure!(
                input.model.num_layers > 0 && input.model.bytes_per_layer > 0,
                "Invalid model metadata: num_layers and bytes_per_layer must be positive"
            );
            let needs_local_adapters = input.adapters.iter().any(|b| b.adapter_name.is_none());
            let adapters = if needs_local_adapters {
                wgpu_adapters().await
            } else {
                Vec::new()
            };
            let mut devices = Vec::new();
            let mut ids = std::collections::HashSet::new();
            for budget in &input.adapters {
                anyhow::ensure!(
                    ids.insert(budget.adapter_index)
                        && budget.free_bytes <= budget.total_bytes
                        && budget.total_bytes > 0,
                    "Invalid or duplicate adapter budget"
                );
                let name = if let Some(ref explicit_name) = budget.adapter_name {
                    explicit_name.clone()
                } else {
                    adapters
                        .get(budget.adapter_index)
                        .cloned()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Adapter index {} is not discovered on this host (set adapter_name for remote cluster nodes)",
                                budget.adapter_index
                            )
                        })?
                };
                devices.push(
                    GpuDevice::new(
                        budget.adapter_index,
                        name,
                        budget.total_bytes,
                        budget.free_bytes,
                    )
                    .with_unified_memory(budget.unified_memory),
                );
            }
            let mut topology = InterconnectTopology::default();
            for link in &input.links {
                anyhow::ensure!(
                    link.source_gpu_id != link.target_gpu_id
                        && ids.contains(&link.source_gpu_id)
                        && ids.contains(&link.target_gpu_id)
                        && link.bandwidth_gbps.is_finite()
                        && link.bandwidth_gbps > 0.0
                        && link.latency_us.is_finite()
                        && link.latency_us >= 0.0,
                    "Invalid explicit topology link {}->{}",
                    link.source_gpu_id,
                    link.target_gpu_id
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
            println!("PROPOSED PLAN: adapter identities discovered through WGPU or explicit remote names; memory budgets, topology and model metadata supplied by {plan_input_display}. No allocation, LoRA application or execution.");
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

        let effective_split_mode = if cli_provided(matches, "split_mode") {
            args.split_mode
        } else {
            input
                .as_ref()
                .and_then(|i| i.split_mode)
                .unwrap_or(args.split_mode)
        };
        let effective_batch_size = if cli_provided(matches, "batch_size") {
            args.batch_size.max(1)
        } else {
            input
                .as_ref()
                .and_then(|i| i.batch_size)
                .unwrap_or(args.batch_size)
                .max(1)
        };
        let effective_seq_len = if cli_provided(matches, "seq_len") {
            args.seq_len.max(1)
        } else {
            input
                .as_ref()
                .and_then(|i| i.seq_len)
                .unwrap_or(args.seq_len)
                .max(1)
        };
        let effective_stage_split = args
            .stage_split_layer
            .or_else(|| input.as_ref().and_then(|i| i.stage_split_layer));
        let effective_tensor_split = args
            .tensor_split
            .as_deref()
            .or_else(|| input.as_ref().and_then(|i| i.tensor_split.as_deref()));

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
                let raw_host = i.host.clone().ok_or_else(|| {
                    anyhow::anyhow!("auto-fit requires explicit host memory budgets")
                })?;
                // Recompute mandatory safety reserve so JSON cannot zero it out.
                HostRamSpec::new(raw_host.total_ram_bytes, raw_host.free_ram_bytes)
            } else {
                HostRamSpec::new(32 << 30, 24 << 30)
            };
            let offload_path = args
                .offload_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("./.zigma/offload"));
            let mut disk_spec = if let Some(ref i) = input {
                i.disk.clone()
            } else {
                Some(DiskOffloadSpec::new(offload_path.clone(), 250 << 30))
            };
            if let Some(ref mut disk) = disk_spec {
                if let Some(ref override_dir) = args.offload_dir {
                    disk.offload_dir = override_dir.clone();
                }
                anyhow::ensure!(
                    disk.page_size_bytes > 0 && disk.page_size_bytes.is_multiple_of(4),
                    "disk.page_size_bytes must be a positive multiple of 4"
                );
            }

            MultiGpuPlanner::plan_with_auto_fit(
                effective_split_mode,
                &devices,
                &topo,
                &model,
                effective_batch_size,
                effective_seq_len,
                effective_tensor_split,
                lora_adapter.as_ref(),
                args.lora_apply_mode,
                &pipeline,
                &host_ram,
                disk_spec.as_ref(),
            )?
        } else {
            MultiGpuPlanner::plan_with_layer_split(
                effective_split_mode,
                &devices,
                &topo,
                &model,
                effective_batch_size,
                effective_seq_len,
                effective_tensor_split,
                lora_adapter.as_ref(),
                args.lora_apply_mode,
                effective_stage_split,
            )?
        };

        println!("{}", plan);

        if let Some(path) = args.plan_output.as_ref() {
            let json = serde_json::to_vec_pretty(&plan)?;
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, json)?;
            println!("Execution plan written to {}", path.display());
        }

        return Ok(true);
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
    // Check latency against the coordinator<->worker link (or worst planned link latency)
    // rather than `min_latency_us` so heterogeneous NVLink + LAN topologies don't enforce
    // local NVLink microseconds on a remote worker link.
    let budget_latency_us = if plan.memory_plan.devices.len() >= 2 {
        let d0 = plan.memory_plan.devices[0].device_id;
        let d1 = plan.memory_plan.devices[1].device_id;
        match (topology.links.get(&(d0, d1)), topology.links.get(&(d1, d0))) {
            (Some(fwd), Some(rev)) => fwd.latency_us.max(rev.latency_us),
            (Some(link), None) | (None, Some(link)) => link.latency_us,
            (None, None) => topology.max_latency_us(),
        }
    } else {
        topology.max_latency_us()
    };
    if budget_latency_us.is_finite() && budget_latency_us > 0.0 {
        // The plan stores one-way latency while the pre-flight probe measures RTT.
        // Allow a small scheduling margin for the two-way RPC envelope.
        let allowed_rtt_ms = (budget_latency_us / 1_000.0 * 2.0).max(1.0) * 1.25;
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

async fn wgpu_adapters() -> Vec<String> {
    // Use the same enumeration as the node instead of inventing adapter identities.
    zigma_core::compute::WgpuEngine::adapter_names().await
}

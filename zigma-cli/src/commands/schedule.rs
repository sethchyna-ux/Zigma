use crate::args::{AgentSubcommand, Args, CliSubcommand, ScheduleCommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zigma_core::db::{now_ms, ScheduledTaskRow, ZirconDb};
use zigma_core::governance::FlightRecorder;
use zigma_core::scheduler::{
    compose_windowed_cadence, estimate_payload_tokens, format_utc_timestamp_ms, ScheduleSpec,
    ScheduledPresetKind, SchedulerRunner, SchedulerRunnerConfig,
};

pub(crate) fn run(args: &Args) -> anyhow::Result<bool> {
    let Some(schedule_cmd) = extract_schedule_command(args) else {
        return Ok(false);
    };
    let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let output = execute_schedule_command_in(&workspace_root, schedule_cmd, args.agent_json)?;
    if !output.is_empty() {
        println!("{output}");
    }
    Ok(true)
}

fn extract_schedule_command(args: &Args) -> Option<&ScheduleCommand> {
    match args.command.as_ref()? {
        CliSubcommand::Schedule(sched) => Some(&sched.command),
        CliSubcommand::Agent(agent) => match &agent.command {
            AgentSubcommand::Schedule(sched) => Some(&sched.command),
        },
    }
}

fn open_scheduler_runner(workspace_root: &Path) -> SchedulerRunner {
    let cfg = SchedulerRunnerConfig::for_workspace(workspace_root.to_path_buf());
    let audit_path = workspace_root.join(".zigma/audit/scheduler_flight_recorder.jsonl");
    if let Some(parent) = audit_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let recorder =
        FlightRecorder::from_file(&audit_path).unwrap_or_else(|_| FlightRecorder::in_memory());
    SchedulerRunner::new(cfg, Arc::new(recorder))
}

fn slugify(raw: &str) -> String {
    let slug: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        "task".to_string()
    } else {
        trimmed.chars().take(36).collect()
    }
}

fn format_utc_ms(ms: i64) -> String {
    format_utc_timestamp_ms(ms)
}

fn truncate_cell(raw: &str, max_chars: usize) -> String {
    let count = raw.chars().count();
    if count <= max_chars {
        raw.to_string()
    } else if max_chars <= 1 {
        raw.chars().take(max_chars).collect()
    } else {
        let prefix: String = raw.chars().take(max_chars - 1).collect();
        format!("{prefix}…")
    }
}

pub(crate) fn format_schedule_table(tasks: &[ScheduledTaskRow]) -> String {
    if tasks.is_empty() {
        return "No scheduled tasks registered. Run `zigma-cli agent schedule seed-defaults` to seed recommended presets.".to_string();
    }

    let mut out = String::new();
    out.push_str(&format!(
        "{:<28} {:<30} {:<8} {:<22} {:<20} {:<18} {}\n",
        "TASK ID", "NAME", "STATE", "CADENCE", "NEXT RUN (UTC)", "BUDGET (EST/CAP)", "LAST STATUS"
    ));
    out.push_str(&"-".repeat(150));
    out.push('\n');

    for t in tasks {
        let state = if t.enabled { "enabled" } else { "paused" };
        let next_str = format_utc_ms(t.next_run_at);
        let est_tokens = estimate_payload_tokens(&t.prompt_payload);
        let budget_str = if t.budget_limit == 0 {
            format!("{est_tokens}/default")
        } else {
            format!("{est_tokens}/{}", t.budget_limit)
        };
        let status_str = t.last_status.as_deref().unwrap_or("never_run");
        out.push_str(&format!(
            "{:<28} {:<30} {:<8} {:<22} {:<20} {:<18} {}\n",
            truncate_cell(&t.task_id, 28),
            truncate_cell(&t.name, 30),
            state,
            truncate_cell(&t.cron_or_interval, 22),
            next_str,
            truncate_cell(&budget_str, 18),
            truncate_cell(status_str, 44),
        ));
    }
    out.trim_end_matches('\n').to_string()
}

pub(crate) fn execute_schedule_command_in(
    workspace_root: &Path,
    cmd: &ScheduleCommand,
    json_output: bool,
) -> anyhow::Result<String> {
    let now = now_ms();
    let runner = open_scheduler_runner(workspace_root);
    let db_path = workspace_root.join(".zigma").join("zircon.db");

    match cmd {
        ScheduleCommand::Add {
            preset,
            cadence,
            window,
            budget,
            name,
            task_id,
            payload,
        } => {
            let parsed_preset =
                ScheduledPresetKind::parse(preset).map_err(|e| anyhow::anyhow!("{e}"))?;
            let (effective_cadence, validated_window) =
                compose_windowed_cadence(cadence, window.as_deref())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;

            let mut payload_val: serde_json::Value = match payload.as_deref() {
                Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw)
                    .map_err(|e| anyhow::anyhow!("Invalid --payload JSON: {e}"))?,
                _ => serde_json::json!({}),
            };
            if let Some(win) = validated_window {
                if let Some(obj) = payload_val.as_object_mut() {
                    obj.entry("window".to_string())
                        .or_insert_with(|| serde_json::Value::String(win));
                }
            }

            let display_name = name
                .clone()
                .filter(|n| !n.trim().is_empty())
                .unwrap_or_else(|| parsed_preset.as_str().replace('_', " "));
            let id = task_id
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("sched_{}_{}", parsed_preset.as_str(), now % 100_000));

            let row = runner
                .register_task(
                    id,
                    display_name,
                    parsed_preset,
                    effective_cadence,
                    payload_val.to_string(),
                    *budget,
                    now,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            if json_output {
                Ok(serde_json::to_string_pretty(&row)?)
            } else {
                Ok(format!(
                    "[SCHEDULE] Registered '{}' ({}) preset={} cadence={} budget={} next_run={}",
                    row.task_id,
                    row.name,
                    row.preset_kind,
                    row.cron_or_interval,
                    row.budget_limit,
                    format_utc_ms(row.next_run_at)
                ))
            }
        }

        ScheduleCommand::AddCustom {
            name,
            cadence,
            prompt,
            window,
            budget,
            task_id,
        } => {
            anyhow::ensure!(!name.trim().is_empty(), "--name cannot be empty");
            anyhow::ensure!(!prompt.trim().is_empty(), "--prompt cannot be empty");

            let (effective_cadence, validated_window) =
                compose_windowed_cadence(cadence, window.as_deref())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut payload_val = serde_json::json!({ "prompt": prompt.trim() });
            if let Some(win) = validated_window {
                if let Some(obj) = payload_val.as_object_mut() {
                    obj.insert("window".to_string(), serde_json::Value::String(win));
                }
            }
            let id = task_id
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("custom_{}_{}", slugify(name), now % 100_000));

            let row = runner
                .register_task(
                    id,
                    name.trim().to_string(),
                    ScheduledPresetKind::CustomPrompt,
                    effective_cadence,
                    payload_val.to_string(),
                    *budget,
                    now,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            if json_output {
                Ok(serde_json::to_string_pretty(&row)?)
            } else {
                Ok(format!(
                    "[SCHEDULE] Registered custom task '{}' ({}) cadence={} budget={} next_run={}",
                    row.task_id,
                    row.name,
                    row.cron_or_interval,
                    row.budget_limit,
                    format_utc_ms(row.next_run_at)
                ))
            }
        }

        ScheduleCommand::List => {
            let db = ZirconDb::open(&db_path)?;
            let tasks = db.list_scheduled_tasks()?;
            if json_output {
                Ok(serde_json::to_string_pretty(&tasks)?)
            } else {
                Ok(format_schedule_table(&tasks))
            }
        }

        ScheduleCommand::RunNow { task_id } => {
            let summary = runner
                .run_task_now(task_id, now)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if json_output {
                Ok(serde_json::to_string_pretty(&summary)?)
            } else {
                Ok(format!(
                    "[SCHEDULE RUN-NOW] {} ({}) -> {:?} | {} | {} ms | next_run={} | flight_record={}",
                    summary.task_id,
                    summary.preset_kind,
                    summary.outcome,
                    summary.status_label,
                    summary.duration_ms,
                    format_utc_ms(summary.next_run_at),
                    summary.flight_record_id.as_deref().unwrap_or("none")
                ))
            }
        }

        ScheduleCommand::Toggle {
            task_id,
            enable,
            disable,
        } => {
            let target_enabled = *enable && !*disable;
            let db = ZirconDb::open(&db_path)?;
            let Some(existing) = db.get_scheduled_task(task_id)? else {
                anyhow::bail!("Scheduled task '{task_id}' not found");
            };
            let recomputed_next = if target_enabled && existing.next_run_at <= now {
                let spec = ScheduleSpec::parse(&existing.cron_or_interval)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Some(
                    spec.next_run_after(now)
                        .map_err(|e| anyhow::anyhow!("{e}"))?,
                )
            } else {
                None
            };
            db.set_scheduled_task_enabled(task_id, target_enabled, recomputed_next)?;
            if target_enabled {
                let _ = runner.reset_task_circuit_breaker(task_id);
            }
            let updated = db
                .get_scheduled_task(task_id)?
                .ok_or_else(|| anyhow::anyhow!("Scheduled task '{task_id}' disappeared"))?;

            if json_output {
                Ok(serde_json::to_string_pretty(&updated)?)
            } else {
                Ok(format!(
                    "[SCHEDULE] Task '{}' is now {} (next_run={})",
                    updated.task_id,
                    if updated.enabled {
                        "ENABLED"
                    } else {
                        "DISABLED"
                    },
                    format_utc_ms(updated.next_run_at)
                ))
            }
        }

        ScheduleCommand::SeedDefaults => {
            let seeded = runner
                .seed_default_tasks(now)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if json_output {
                Ok(serde_json::to_string_pretty(&seeded)?)
            } else {
                Ok(format!(
                    "[SCHEDULE] Seeded {} default preset schedule(s):\n{}",
                    seeded.len(),
                    format_schedule_table(&seeded)
                ))
            }
        }
    }
}

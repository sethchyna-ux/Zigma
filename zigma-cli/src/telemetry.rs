use crate::args::Args;
use zigma_core::{
    db::{MetricPoint, RunRow, ZirconDb},
    training::{RunRegistryWriter, TelemetryRecord},
};

pub(crate) struct StepTelemetryInput {
    pub(crate) step: usize,
    pub(crate) max_steps: usize,
    pub(crate) train_loss: f32,
    pub(crate) val_loss: Option<f32>,
    pub(crate) tok_per_sec: f64,
    pub(crate) step_time_ms: f64,
    pub(crate) learning_rate: f64,
    pub(crate) gradient_norm: f64,
    pub(crate) boundary_kib: f64,
    pub(crate) rpc_ms: f64,
}

pub(crate) struct TelemetryRunMeta<'a> {
    pub(crate) preset: &'a str,
    pub(crate) backend: &'a str,
    pub(crate) split_mode: &'a str,
    pub(crate) data_path: &'a str,
    pub(crate) val_data_path: Option<&'a str>,
}

pub(crate) struct CliTelemetrySink {
    registry: Option<RunRegistryWriter>,
    db: Option<ZirconDb>,
    run_id: String,
    tokens_per_step: u64,
    gpu_active: bool,
    active: bool,
    db_warned: bool,
    registry_warned: bool,
}

impl CliTelemetrySink {
    pub(crate) fn start(
        args: &Args,
        backend: &str,
        ckpt_dir: &std::path::Path,
        max_steps: usize,
        tokens_per_step: u64,
    ) -> Self {
        let data_path = args
            .data
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "synthetic".into());
        let val_data_path = args.val_data.as_ref().map(|p| p.display().to_string());
        let split_mode = args.split_mode.to_string();
        Self::start_with_meta(
            args,
            &TelemetryRunMeta {
                preset: &args.model_size,
                backend,
                split_mode: &split_mode,
                data_path: &data_path,
                val_data_path: val_data_path.as_deref(),
            },
            ckpt_dir,
            max_steps,
            tokens_per_step,
        )
    }

    pub(crate) fn start_with_meta(
        args: &Args,
        meta: &TelemetryRunMeta<'_>,
        ckpt_dir: &std::path::Path,
        max_steps: usize,
        tokens_per_step: u64,
    ) -> Self {
        let gpu_active =
            !meta.backend.eq_ignore_ascii_case("cpu") && !meta.backend.eq_ignore_ascii_case("flex");
        let argv: Vec<String> = std::env::args().collect();
        let run_id = format!("run_{}_{}", std::process::id(), zigma_core::db::now_ms());
        let registry = match RunRegistryWriter::start_with_run_id(
            run_id.clone(),
            argv.clone(),
            ckpt_dir,
            args.from_plan.as_deref(),
            max_steps,
        ) {
            Ok(writer) => {
                println!(
                    "[ZIGMA TELEMETRY] Run manifest: {} | stream: {}",
                    writer.manifest_path().display(),
                    writer.telemetry_path().display()
                );
                Some(writer)
            }
            Err(error) => {
                eprintln!("[ZIGMA WARN] Unable to initialize run registry: {error}");
                None
            }
        };

        let db = match ZirconDb::open_default() {
            Ok(db) => {
                let row = RunRow {
                    run_id: run_id.clone(),
                    pid: std::process::id(),
                    source: "cli".into(),
                    status: "running".into(),
                    preset: meta.preset.to_string(),
                    backend: meta.backend.to_string(),
                    split_mode: meta.split_mode.to_string(),
                    worker_endpoint: args.arch_worker.clone(),
                    data_path: meta.data_path.to_string(),
                    val_data_path: meta.val_data_path.map(str::to_string),
                    checkpoint_dir: ckpt_dir.display().to_string(),
                    plan_path: args.from_plan.as_ref().map(|p| p.display().to_string()),
                    argv_json: serde_json::to_string(&argv).unwrap_or_else(|_| "[]".into()),
                    max_steps: max_steps as u64,
                    started_at_ms: 0,
                    heartbeat_ms: 0,
                };
                if let Err(error) = db.register_run(&row) {
                    eprintln!("[ZIGMA WARN] Unable to register run in SQLite: {error}");
                } else {
                    println!(
                        "[ZIGMA TELEMETRY] SQLite WAL ledger: {} (run_id={run_id})",
                        db.path().display()
                    );
                }
                Some(db)
            }
            Err(error) => {
                eprintln!("[ZIGMA WARN] Unable to open SQLite WAL database: {error}");
                None
            }
        };

        Self {
            registry,
            db,
            run_id,
            tokens_per_step,
            gpu_active,
            active: true,
            db_warned: false,
            registry_warned: false,
        }
    }

    pub(crate) fn telemetry_path(&self) -> Option<&std::path::Path> {
        self.registry
            .as_ref()
            .map(RunRegistryWriter::telemetry_path)
    }

    pub(crate) fn manifest_path(&self) -> Option<&std::path::Path> {
        self.registry.as_ref().map(RunRegistryWriter::manifest_path)
    }

    pub(crate) fn record_step(&mut self, input: StepTelemetryInput) {
        let vram_bytes = zigma_core::compute::query_process_vram_bytes(self.gpu_active);
        let vram_gib = vram_bytes.map(|bytes| bytes as f64 / (1024.0 * 1024.0 * 1024.0));
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.append_telemetry(&TelemetryRecord {
                step: input.step,
                max_steps: input.max_steps,
                train_loss: Some(input.train_loss),
                val_loss: input.val_loss,
                tok_per_sec: input.tok_per_sec,
                step_time_ms: input.step_time_ms,
                learning_rate: input.learning_rate,
                gradient_norm: input.gradient_norm,
                boundary_kib: input.boundary_kib,
                rpc_ms: input.rpc_ms,
                vram_bytes,
                timestamp_unix_ms: zigma_core::training::unix_timestamp_ms(),
            }) {
                if !self.registry_warned {
                    eprintln!(
                        "[ZIGMA WARN] Unable to append step telemetry to run registry: {error}"
                    );
                    self.registry_warned = true;
                }
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.insert_metric(
                &self.run_id,
                &MetricPoint {
                    step: input.step as u64,
                    tokens_seen: (input.step as u64).saturating_mul(self.tokens_per_step),
                    train_loss: f64::from(input.train_loss),
                    val_loss: input.val_loss.map(f64::from),
                    tok_per_sec: input.tok_per_sec,
                    step_ms: input.step_time_ms,
                    lr: input.learning_rate,
                    grad_norm: input.gradient_norm,
                    boundary_kib: input.boundary_kib,
                    rpc_ms: input.rpc_ms,
                    vram_gib,
                },
            ) {
                if !self.db_warned {
                    eprintln!("[ZIGMA WARN] Unable to persist step metric in SQLite: {error}");
                    self.db_warned = true;
                }
            }
        }
    }

    pub(crate) fn finish(&mut self, registry_status: &str, db_status: &str, step: usize) {
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.set_status(registry_status, step) {
                eprintln!("[ZIGMA WARN] Unable to update final run registry status: {error}");
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.update_run_status(&self.run_id, db_status) {
                eprintln!("[ZIGMA WARN] Unable to update final SQLite run status: {error}");
            }
        }
        self.active = false;
    }

    pub(crate) fn finish_tripped(
        &mut self,
        step: usize,
        reason: &str,
        recovery_checkpoint: Option<&std::path::Path>,
    ) {
        if let Some(ref mut reg) = self.registry {
            if let Err(error) = reg.set_tripped(step, reason, recovery_checkpoint) {
                eprintln!("[ZIGMA WARN] Unable to record tripped status in run registry: {error}");
            }
        }
        if let Some(ref db) = self.db {
            if let Err(error) = db.update_run_status(&self.run_id, "failed") {
                eprintln!("[ZIGMA WARN] Unable to mark tripped run failed in SQLite: {error}");
            }
        }
        self.active = false;
    }
}

impl Drop for CliTelemetrySink {
    fn drop(&mut self) {
        if self.active {
            if let Some(ref db) = self.db {
                if let Err(error) = db.update_run_status(&self.run_id, "stopped") {
                    eprintln!("[ZIGMA WARN] Unable to mark dropped run stopped in SQLite: {error}");
                }
            }
        }
    }
}

pub(crate) fn format_cli_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) fn normalize_sha256_digest(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    anyhow::ensure!(
        hex_part.len() == 64 && hex_part.bytes().all(|b| b.is_ascii_hexdigit()),
        "Expected 64-character SHA-256 hex digest (optional 'sha256:' prefix), got '{}'",
        trimmed
    );
    Ok(format!("sha256:{}", hex_part.to_ascii_lowercase()))
}

pub(crate) fn verify_dataset_sha256(
    path: &std::path::Path,
    expected: &str,
) -> anyhow::Result<String> {
    let expected_norm = normalize_sha256_digest(expected)?;
    let actual = zigma_core::training::try_file_identity(path).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        actual == expected_norm,
        "Dataset SHA-256 mismatch for {}: expected {}, got {}",
        path.display(),
        expected_norm,
        actual
    );
    Ok(actual)
}

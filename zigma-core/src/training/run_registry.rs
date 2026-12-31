use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use super::byte_patch::{ByteModeConfig, PatcherConfig, SequenceLayout};
use super::lineage::BuildLineage;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Metadata manifest written to `.zigma/runs/<pid>_<run_id>.json` for active and recent CLI runs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActiveRunManifest {
    pub pid: u32,
    pub run_id: String,
    pub started_at_unix_ms: u64,
    pub argv: Vec<String>,
    pub checkpoint_dir: String,
    pub plan_path: Option<String>,
    pub telemetry_jsonl: String,
    pub control_sock: String,
    pub status: String,
    pub max_steps: usize,
    pub current_step: usize,
    #[serde(default)]
    pub failure_reason: Option<String>,
    #[serde(default)]
    pub recovery_checkpoint: Option<String>,
    /// Input codec / layout / patcher / denoising summary (e.g. `byte-patch
    /// layout=byte-grid patcher=fixed-x4+utf8(max=7) denoise=patch-span`).
    /// Absent for legacy BPE runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_codec: Option<String>,
    /// Explicit byte-patch layout tag (`byte-grid` | `patch-pooled`); absent for legacy BPE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_layout: Option<SequenceLayout>,
    /// Patcher kind, UTF-8 safety, and patch-sizing parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patcher: Option<PatcherConfig>,
    /// Longest patch the configured patcher can emit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_max_len: Option<usize>,
    /// Optional compile-time/explicit build provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_lineage: Option<BuildLineage>,
}

/// Structured per-step telemetry appended as JSON lines to `<pid>_<run_id>.metrics.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TelemetryRecord {
    pub step: usize,
    pub max_steps: usize,
    pub train_loss: Option<f32>,
    pub val_loss: Option<f32>,
    pub tok_per_sec: f64,
    pub step_time_ms: f64,
    pub learning_rate: f64,
    pub gradient_norm: f64,
    pub boundary_kib: f64,
    pub rpc_ms: f64,
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    pub timestamp_unix_ms: u64,
}

/// Manages writing the active run manifest and appending structured JSONL step telemetry.
pub struct RunRegistryWriter {
    manifest_path: PathBuf,
    telemetry_path: PathBuf,
    telemetry_writer: BufWriter<File>,
    manifest: ActiveRunManifest,
    last_manifest_step: usize,
}

impl RunRegistryWriter {
    /// Resolves the run registry directory (`ZIGMA_RUN_DIR` or `.zigma/runs`).
    pub fn default_run_dir() -> PathBuf {
        std::env::var_os("ZIGMA_RUN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".zigma/runs"))
    }

    /// Starts a new run registry entry using the default run directory.
    pub fn start(
        argv: Vec<String>,
        checkpoint_dir: &Path,
        plan_path: Option<&Path>,
        max_steps: usize,
    ) -> io::Result<Self> {
        let pid = std::process::id();
        let started_at_unix_ms = unix_timestamp_ms();
        let run_id = format!("run_{pid}_{started_at_unix_ms}");
        Self::start_in_with_run_id(
            Self::default_run_dir(),
            run_id,
            argv,
            checkpoint_dir,
            plan_path,
            max_steps,
        )
    }

    /// Starts a new run registry entry using the default run directory and an explicit run ID.
    pub fn start_with_run_id(
        run_id: String,
        argv: Vec<String>,
        checkpoint_dir: &Path,
        plan_path: Option<&Path>,
        max_steps: usize,
    ) -> io::Result<Self> {
        Self::start_in_with_run_id(
            Self::default_run_dir(),
            run_id,
            argv,
            checkpoint_dir,
            plan_path,
            max_steps,
        )
    }

    /// Starts a new run registry entry in the specified directory.
    pub fn start_in(
        run_dir: impl AsRef<Path>,
        argv: Vec<String>,
        checkpoint_dir: &Path,
        plan_path: Option<&Path>,
        max_steps: usize,
    ) -> io::Result<Self> {
        let pid = std::process::id();
        let started_at_unix_ms = unix_timestamp_ms();
        let run_id = format!("run_{pid}_{started_at_unix_ms}");
        Self::start_in_with_run_id(run_dir, run_id, argv, checkpoint_dir, plan_path, max_steps)
    }

    /// Starts a new run registry entry in the specified directory with a caller-supplied run ID
    /// so JSON manifests and SQLite ledgers share one canonical identifier.
    pub fn start_in_with_run_id(
        run_dir: impl AsRef<Path>,
        run_id: String,
        argv: Vec<String>,
        checkpoint_dir: &Path,
        plan_path: Option<&Path>,
        max_steps: usize,
    ) -> io::Result<Self> {
        validate_run_id(&run_id)?;
        let dir = run_dir.as_ref();
        fs::create_dir_all(dir)?;

        let pid = std::process::id();
        let started_at_unix_ms = unix_timestamp_ms();
        let base_name = format!("{pid}_{run_id}");

        let manifest_path = dir.join(format!("{base_name}.json"));
        let telemetry_path = dir.join(format!("{base_name}.metrics.jsonl"));
        let control_sock = format!("/tmp/zigma_ctrl_{pid}.sock");

        let telemetry_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&telemetry_path)?;

        let redacted_argv = redact_argv(argv);

        let manifest = ActiveRunManifest {
            pid,
            run_id,
            started_at_unix_ms,
            argv: redacted_argv,
            checkpoint_dir: checkpoint_dir.display().to_string(),
            plan_path: plan_path.map(|path| path.display().to_string()),
            telemetry_jsonl: telemetry_path.display().to_string(),
            control_sock,
            status: "Running".to_string(),
            max_steps,
            current_step: 0,
            failure_reason: None,
            recovery_checkpoint: None,
            input_codec: None,
            input_layout: None,
            patcher: None,
            patch_max_len: None,
            build_lineage: None,
        };

        write_manifest_atomic(&manifest_path, &manifest)?;

        Ok(Self {
            manifest_path,
            telemetry_path,
            telemetry_writer: BufWriter::new(telemetry_file),
            manifest,
            last_manifest_step: 0,
        })
    }

    pub fn run_id(&self) -> &str {
        &self.manifest.run_id
    }

    /// Returns the path to the run manifest JSON file.
    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Returns the path to the JSONL telemetry file.
    pub fn telemetry_path(&self) -> &Path {
        &self.telemetry_path
    }

    /// Appends a single telemetry record line and flushes immediately so UI tailers observe it.
    pub fn append_telemetry(&mut self, record: &TelemetryRecord) -> io::Result<()> {
        let line = serde_json::to_string(record).map_err(io::Error::other)?;
        writeln!(self.telemetry_writer, "{line}")?;
        self.telemetry_writer.flush()?;

        self.manifest.current_step = record.step;
        if record.step <= 1
            || record.step >= self.manifest.max_steps
            || record.step.saturating_sub(self.last_manifest_step) >= 5
        {
            self.last_manifest_step = record.step;
            write_manifest_atomic(&self.manifest_path, &self.manifest)?;
        }
        Ok(())
    }

    /// Records the input codec / layout / patcher / denoising summary in the manifest so
    /// a run's representation is visible to tooling and cannot be confused with a BPE run.
    pub fn set_input_codec(&mut self, summary: &str) -> io::Result<()> {
        self.manifest.input_codec = Some(summary.to_string());
        write_manifest_atomic(&self.manifest_path, &self.manifest)
    }

    /// Records structured byte-patch layout and patch-sizing metadata. Legacy/default BPE
    /// configurations leave the manifest fields absent so existing manifests stay unchanged.
    pub fn set_input_config(&mut self, cfg: &ByteModeConfig) -> io::Result<()> {
        if cfg.is_default() {
            return Ok(());
        }
        self.manifest.input_codec = Some(cfg.summary());
        self.manifest.input_layout = cfg.layout;
        self.manifest.patcher = Some(cfg.patcher.clone());
        self.manifest.patch_max_len = Some(cfg.patcher.max_patch_len());
        write_manifest_atomic(&self.manifest_path, &self.manifest)
    }

    /// Records optional build/git provenance, preserving legacy manifest JSON when absent.
    pub fn set_build_lineage(&mut self, lineage: Option<&BuildLineage>) -> io::Result<()> {
        let Some(lineage) = lineage.filter(|lineage| !lineage.is_empty()) else {
            return Ok(());
        };
        self.manifest.build_lineage = Some(lineage.clone());
        write_manifest_atomic(&self.manifest_path, &self.manifest)
    }

    /// Updates the run status and step count in the manifest JSON atomically.
    pub fn set_status(&mut self, status: &str, step: usize) -> io::Result<()> {
        self.manifest.status = status.to_string();
        self.manifest.current_step = step;
        self.last_manifest_step = step;
        write_manifest_atomic(&self.manifest_path, &self.manifest)
    }

    /// Marks the run as tripped by a runtime numerical guard, recording failure cause and
    /// optional recovery checkpoint path atomically.
    pub fn set_tripped(
        &mut self,
        step: usize,
        reason: &str,
        recovery_checkpoint: Option<&Path>,
    ) -> io::Result<()> {
        self.manifest.status = "Tripped".to_string();
        self.manifest.current_step = step;
        self.last_manifest_step = step;
        self.manifest.failure_reason = Some(reason.to_string());
        self.manifest.recovery_checkpoint =
            recovery_checkpoint.map(|path| path.display().to_string());
        write_manifest_atomic(&self.manifest_path, &self.manifest)
    }
}

impl Drop for RunRegistryWriter {
    fn drop(&mut self) {
        let _ = self.telemetry_writer.flush();
        if self.manifest.status == "Running" {
            self.manifest.status = "Exited".to_string();
            let _ = write_manifest_atomic(&self.manifest_path, &self.manifest);
        }
    }
}

/// Checks whether an OS process with `pid` is currently alive.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        let Ok(native_pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        let rc = unsafe { libc::kill(native_pid, 0) };
        if rc == 0 {
            return true;
        }
        io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

/// Scans one or more `.zigma/runs` directories, validates process liveness, and sorts newest first.
pub fn discover_runs(dirs: &[PathBuf]) -> Vec<(PathBuf, ActiveRunManifest, bool)> {
    let mut seen_dirs = HashSet::new();
    let mut seen_runs = HashSet::new();
    let mut discovered = Vec::new();

    for dir in dirs {
        let canonical = fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
        if !seen_dirs.insert(canonical) || !dir.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(mut manifest) = serde_json::from_slice::<ActiveRunManifest>(&bytes) else {
                continue;
            };
            if !seen_runs.insert((manifest.pid, manifest.run_id.clone())) {
                continue;
            }
            let alive = is_pid_alive(manifest.pid);
            if !alive && manifest.status == "Running" {
                manifest.status = "Stale".to_string();
            }
            discovered.push((path, manifest, alive));
        }
    }

    discovered.sort_by(|left, right| {
        right
            .2
            .cmp(&left.2)
            .then_with(|| right.1.started_at_unix_ms.cmp(&left.1.started_at_unix_ms))
    });
    discovered
}

/// Returns current UNIX epoch time in milliseconds.
pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn validate_run_id(run_id: &str) -> io::Result<()> {
    if run_id.is_empty()
        || run_id == "."
        || run_id.contains('/')
        || run_id.contains('\\')
        || run_id.contains("..")
        || run_id.contains('\0')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid run_id: must be non-empty and must not contain '/', '\\', '..', or NUL",
        ));
    }
    Ok(())
}

fn is_sensitive_cli_flag(flag: &str) -> bool {
    matches!(
        flag.to_ascii_lowercase().as_str(),
        "--rpc-token"
            | "--auth-token"
            | "--api-key"
            | "--token"
            | "--secret"
            | "--password"
            | "--access-token"
            | "--client-secret"
            | "--bearer-token"
            | "--private-token"
            | "--hf-token"
    )
}

fn argv_secret_guardrail() -> &'static crate::security::guardrail::SecretGuardrail {
    static GUARDRAIL: std::sync::OnceLock<crate::security::guardrail::SecretGuardrail> =
        std::sync::OnceLock::new();
    GUARDRAIL.get_or_init(crate::security::guardrail::SecretGuardrail::new)
}

/// Redacts sensitive CLI flag values (`--flag val` and `--flag=val`) and detected
/// secret patterns before persisting `argv` to `.zigma/runs/*.json`.
pub fn redact_argv(argv: Vec<String>) -> Vec<String> {
    let guardrail = argv_secret_guardrail();
    let mut out = Vec::with_capacity(argv.len());
    let mut redact_next = false;

    for arg in argv {
        if redact_next {
            out.push("[REDACTED]".to_string());
            redact_next = false;
            continue;
        }
        if let Some((flag, _value)) = arg.split_once('=') {
            if is_sensitive_cli_flag(flag) {
                out.push(format!("{flag}=[REDACTED]"));
                continue;
            }
        } else if is_sensitive_cli_flag(&arg) {
            out.push(arg);
            redact_next = true;
            continue;
        }
        out.push(guardrail.redact_secrets(&arg));
    }

    out
}

fn write_manifest_atomic(path: &Path, manifest: &ActiveRunManifest) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(manifest).map_err(io::Error::other)?;
    let tmp_path = path.with_extension("json.tmp");
    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    fs::rename(tmp_path, path)
}

#[cfg(test)]
mod tests {
    use super::{discover_runs, is_pid_alive, RunRegistryWriter, TelemetryRecord};
    use std::path::PathBuf;

    fn temp_run_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zigma-run-registry-{name}-{}",
            super::unix_timestamp_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn writes_manifest_streams_jsonl_and_discovers_live_process() {
        let dir = temp_run_dir("live");
        let ckpt_dir = dir.join("checkpoints");
        let mut writer = RunRegistryWriter::start_in(
            &dir,
            vec![
                "zigma-cli".into(),
                "--train".into(),
                "--model-size".into(),
                "micro".into(),
            ],
            &ckpt_dir,
            None,
            10,
        )
        .expect("start writer");

        writer
            .append_telemetry(&TelemetryRecord {
                step: 1,
                max_steps: 10,
                train_loss: Some(4.25),
                val_loss: None,
                tok_per_sec: 1200.0,
                step_time_ms: 12.5,
                learning_rate: 3e-4,
                gradient_norm: 0.75,
                boundary_kib: 0.0,
                rpc_ms: 0.0,
                vram_bytes: None,
                timestamp_unix_ms: super::unix_timestamp_ms(),
            })
            .expect("append telemetry");

        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1.pid, std::process::id());
        assert_eq!(found[0].1.current_step, 1);
        assert_eq!(found[0].1.status, "Running");
        assert!(found[0].2);
        assert!(is_pid_alive(std::process::id()));

        let jsonl = std::fs::read_to_string(writer.telemetry_path()).expect("read jsonl");
        let parsed: TelemetryRecord =
            serde_json::from_str(jsonl.trim()).expect("parse telemetry record");
        assert_eq!(parsed.step, 1);
        assert_eq!(parsed.train_loss, Some(4.25));
        assert_eq!(parsed.vram_bytes, None);

        let legacy_json = r#"{"step":2,"max_steps":10,"train_loss":3.5,"val_loss":null,"tok_per_sec":100.0,"step_time_ms":5.0,"learning_rate":0.0003,"gradient_norm":0.5,"boundary_kib":0.0,"rpc_ms":0.0,"vram_bytes":1048576,"timestamp_unix_ms":1}"#;
        let legacy_parsed: TelemetryRecord =
            serde_json::from_str(legacy_json).expect("parse legacy vram_bytes");
        assert_eq!(legacy_parsed.vram_bytes, Some(1_048_576));

        writer.set_status("Completed", 10).expect("set completed");
        let updated = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(updated[0].1.status, "Completed");
        assert_eq!(updated[0].1.current_step, 10);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_codec_is_recorded_and_legacy_manifests_parse() {
        let dir = temp_run_dir("codec");
        let mut writer = RunRegistryWriter::start_in(
            &dir,
            vec!["zigma-cli".into(), "--train".into()],
            &dir.join("checkpoints"),
            None,
            3,
        )
        .expect("start writer");
        let before = std::fs::read_to_string(writer.manifest_path()).expect("read");
        assert!(
            !before.contains("input_codec"),
            "legacy manifests are unchanged"
        );

        writer
            .set_input_codec("byte-patch patcher=fixed-x4+utf8 denoise=patch-span")
            .expect("record codec");
        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(
            found[0].1.input_codec.as_deref(),
            Some("byte-patch patcher=fixed-x4+utf8 denoise=patch-span")
        );
        let legacy: super::ActiveRunManifest = serde_json::from_str(&before).expect("legacy");
        assert_eq!(legacy.input_codec, None);

        let config = crate::training::byte_patch::ByteModeConfig {
            codec: crate::training::byte_patch::InputCodec::BytePatch,
            layout: Some(crate::training::byte_patch::SequenceLayout::ByteGrid),
            ..Default::default()
        };
        writer.set_input_config(&config).expect("record config");
        let raw = std::fs::read_to_string(writer.manifest_path()).expect("read");
        let raw_json: serde_json::Value = serde_json::from_str(&raw).expect("parse manifest json");
        assert_eq!(raw_json["input_layout"], "byte-grid");
        assert_eq!(raw_json["patch_max_len"], 7);
        assert_eq!(raw_json["patcher"]["stride"], 4);
        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(
            found[0].1.input_layout,
            Some(crate::training::byte_patch::SequenceLayout::ByteGrid)
        );
        assert_eq!(found[0].1.patch_max_len, Some(7));
        assert_eq!(found[0].1.patcher.as_ref().map(|p| p.stride), Some(4));

        let lineage = crate::training::lineage::BuildLineage {
            git_sha: Some("abc1234".into()),
            git_dirty: Some(false),
            ..Default::default()
        };
        writer
            .set_build_lineage(Some(&lineage))
            .expect("record lineage");
        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(found[0].1.build_lineage, Some(lineage));

        // Default BPE config remains a no-op so legacy manifests stay unchanged.
        let before_bpe = std::fs::read_to_string(writer.manifest_path()).expect("read");
        writer
            .set_input_config(&crate::training::byte_patch::ByteModeConfig::default())
            .expect("default no-op");
        assert_eq!(
            before_bpe,
            std::fs::read_to_string(writer.manifest_path()).expect("read")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn marks_dead_pid_manifests_as_stale() {
        let dir = temp_run_dir("stale");
        std::fs::create_dir_all(&dir).expect("create dir");
        let manifest_path = dir.join("99999999_run_1.json");
        let manifest = super::ActiveRunManifest {
            pid: 99_999_999,
            run_id: "run_1".into(),
            started_at_unix_ms: 1,
            argv: vec!["zigma-cli".into(), "--train".into()],
            checkpoint_dir: "./checkpoints".into(),
            plan_path: None,
            telemetry_jsonl: dir
                .join("99999999_run_1.metrics.jsonl")
                .display()
                .to_string(),
            control_sock: "/tmp/zigma_ctrl_99999999.sock".into(),
            status: "Running".into(),
            max_steps: 100,
            current_step: 42,
            failure_reason: None,
            recovery_checkpoint: None,
            input_codec: None,
            input_layout: None,
            patcher: None,
            patch_max_len: None,
            build_lineage: None,
        };
        super::write_manifest_atomic(&manifest_path, &manifest).expect("write manifest");

        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(found.len(), 1);
        assert!(!found[0].2);
        assert_eq!(found[0].1.status, "Stale");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_run_id_and_tripped_state_persist_through_discovery() {
        let dir = temp_run_dir("tripped");
        let ckpt_dir = dir.join("checkpoints");
        let recovery = ckpt_dir.join("step_00000004/checkpoint.json");
        let run_id = "run_unified_42_9999".to_string();
        let mut writer = RunRegistryWriter::start_in_with_run_id(
            &dir,
            run_id.clone(),
            vec!["zigma-cli".into(), "--train".into()],
            &ckpt_dir,
            None,
            25,
        )
        .expect("start writer with explicit run id");
        assert_eq!(writer.run_id(), run_id);

        writer
            .set_tripped(4, "non-finite gradient detected", Some(&recovery))
            .expect("record tripped status");

        let found = discover_runs(std::slice::from_ref(&dir));
        assert_eq!(found.len(), 1);
        let (_, manifest, _) = &found[0];
        assert_eq!(manifest.run_id, run_id);
        assert_eq!(manifest.status, "Tripped");
        assert_eq!(manifest.current_step, 4);
        assert_eq!(
            manifest.failure_reason.as_deref(),
            Some("non-finite gradient detected")
        );
        assert_eq!(
            manifest.recovery_checkpoint.as_deref(),
            Some(recovery.display().to_string().as_str())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redacts_sensitive_cli_flags_and_secret_patterns_before_persisting() {
        let dir = temp_run_dir("redacted-argv");
        let ckpt_dir = dir.join("checkpoints");
        let fake_gh = concat!("gh", "p_123456789012345678901234567890123456");
        let fake_aws = concat!("AK", "IA1234567890ABCDEF");
        let raw_argv = vec![
            "zigma-cli".into(),
            "--train".into(),
            "--rpc-token".into(),
            "rpc-secret-val".into(),
            "--auth-token=auth-secret-val".into(),
            "--api-key".into(),
            "my-api-key-val".into(),
            "--token=bare-token-val".into(),
            "--secret".into(),
            "my-secret-val".into(),
            "--password=my-password-val".into(),
            "--max-tokens".into(),
            "2048".into(),
            format!("--note={fake_gh}"),
            concat!(
                "postgres://",
                "admin",
                ":",
                "superpass",
                "@db.internal/prod"
            )
            .to_string(),
            fake_aws.into(),
        ];

        let writer =
            RunRegistryWriter::start_in(&dir, raw_argv, &ckpt_dir, None, 10).expect("start writer");
        let manifest_json =
            std::fs::read_to_string(writer.manifest_path()).expect("read persisted manifest");

        for secret in [
            "rpc-secret-val",
            "auth-secret-val",
            "my-api-key-val",
            "bare-token-val",
            "my-secret-val",
            "my-password-val",
            fake_gh,
            "superpass",
            fake_aws,
        ] {
            assert!(
                !manifest_json.contains(secret),
                "persisted manifest must not contain secret {secret:?}"
            );
        }

        let manifest: super::ActiveRunManifest =
            serde_json::from_str(&manifest_json).expect("parse manifest");
        assert!(manifest
            .argv
            .contains(&"--auth-token=[REDACTED]".to_string()));
        assert!(manifest.argv.contains(&"--token=[REDACTED]".to_string()));
        assert!(manifest.argv.contains(&"--password=[REDACTED]".to_string()));
        assert!(manifest.argv.contains(&"--max-tokens".to_string()));
        assert!(manifest.argv.contains(&"2048".to_string()));
        let rpc_pos = manifest
            .argv
            .iter()
            .position(|a| a == "--rpc-token")
            .expect("--rpc-token preserved");
        assert_eq!(
            manifest.argv.get(rpc_pos + 1).map(String::as_str),
            Some("[REDACTED]")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unsafe_run_ids_with_path_separators_traversal_or_nul() {
        let dir = temp_run_dir("bad-run-id");
        let ckpt_dir = dir.join("checkpoints");

        for bad_id in [
            "",
            ".",
            "..",
            "../escape",
            "sub/run",
            "sub\\run",
            "run..id",
            "run\0id",
        ] {
            let err = RunRegistryWriter::start_in_with_run_id(
                &dir,
                bad_id.to_string(),
                vec!["zigma-cli".into()],
                &ckpt_dir,
                None,
                5,
            )
            .err()
            .unwrap_or_else(|| panic!("must reject run_id {bad_id:?}"));
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

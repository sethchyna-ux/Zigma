use rusqlite::{params, Connection, Result as SqlResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunRow {
    pub run_id: String,
    pub pid: u32,
    pub source: String,
    pub status: String,
    pub preset: String,
    pub backend: String,
    pub split_mode: String,
    pub worker_endpoint: Option<String>,
    pub data_path: String,
    pub val_data_path: Option<String>,
    pub checkpoint_dir: String,
    pub plan_path: Option<String>,
    pub argv_json: String,
    pub max_steps: u64,
    pub started_at_ms: i64,
    pub heartbeat_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricPoint {
    pub step: u64,
    pub tokens_seen: u64,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub tok_per_sec: f64,
    pub step_ms: f64,
    pub lr: f64,
    pub grad_norm: f64,
    pub boundary_kib: f64,
    pub rpc_ms: f64,
    pub vram_gib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointRow {
    pub checkpoint_path: String,
    pub run_id: Option<String>,
    pub step: u64,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub dataset_sha256: String,
    pub plan_hash: String,
    pub zgs2_shards: String,
    pub verified_ok: bool,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferenceBenchmarkRow {
    pub id: i64,
    pub checkpoint_path: String,
    pub attention_tile: u32,
    pub backend: String,
    pub prompt_hash: String,
    pub ttft_ms: f64,
    pub tok_per_sec: f64,
    pub max_abs_diff: f64,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenerationRow {
    pub job_id: String,
    pub prompt: String,
    pub expanded_prompt: String,
    pub negative_prompt: String,
    pub model_path: String,
    pub lora_path: Option<String>,
    pub lora_scale: f64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f64,
    pub seed: u64,
    pub sampler: String,
    pub backend: String,
    pub total_ms: f64,
    pub ms_per_step: f64,
    pub output_png_path: String,
    pub workflow_json: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SecurityAuditRow {
    pub id: i64,
    pub tenant: String,
    pub action_type: String,
    pub target_ref: String,
    pub verdict: String,
    pub dp_epsilon: f64,
    pub hmac_signature: Option<String>,
    pub details_json: String,
    pub created_at_ms: i64,
}

/// Embedded SQLite (WAL) store for training runs, step metrics, checkpoints, benchmarks, and security audits.
pub struct ZirconDb {
    conn: Connection,
    path: PathBuf,
}

impl ZirconDb {
    /// Resolves the SQLite database path (`ZIGMA_DB_PATH`, `ZIGMA_WORKSPACE_DIR/.zigma/zircon.db`, or `.zigma/zircon.db`).
    pub fn default_db_path() -> PathBuf {
        if let Some(explicit) = std::env::var_os("ZIGMA_DB_PATH") {
            return PathBuf::from(explicit);
        }
        if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
            return PathBuf::from(ws).join(".zigma").join("zircon.db");
        }
        PathBuf::from(".zigma").join("zircon.db")
    }

    /// Opens the default workspace `.zigma/zircon.db` in WAL mode.
    pub fn open_default() -> SqlResult<Self> {
        let db_path = Self::default_db_path();
        if let Some(parent) = db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        Self::open(&db_path)
    }

    /// Opens `.zigma/zircon.db` inside `workspace_root` and enables WAL mode.
    pub fn open_workspace(workspace_root: &Path) -> SqlResult<Self> {
        let zigma_dir = workspace_root.join(".zigma");
        let _ = std::fs::create_dir_all(&zigma_dir);
        Self::open(&zigma_dir.join("zircon.db"))
    }

    pub fn open(db_path: &Path) -> SqlResult<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        let db = Self {
            conn,
            path: db_path.to_path_buf(),
        };
        db.init_schema()?;
        Ok(db)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn journal_mode(&self) -> SqlResult<String> {
        self.conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
    }

    fn init_schema(&self) -> SqlResult<()> {
        self.conn.execute_batch(include_str!("schema.sql"))
    }

    // =========================================================================
    // 1. TRAINING RUN LIFECYCLE & HEARTBEATS
    // =========================================================================

    pub fn register_run(&self, run: &RunRow) -> SqlResult<()> {
        let now = now_ms();
        self.conn.execute(
            "INSERT INTO training_runs (
                run_id, pid, source, status, preset, backend, split_mode,
                worker_endpoint, data_path, val_data_path, checkpoint_dir,
                plan_path, argv_json, max_steps, started_at_ms, heartbeat_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
            ON CONFLICT(run_id) DO UPDATE SET
                pid = excluded.pid,
                source = excluded.source,
                status = excluded.status,
                preset = excluded.preset,
                backend = excluded.backend,
                split_mode = excluded.split_mode,
                worker_endpoint = excluded.worker_endpoint,
                data_path = excluded.data_path,
                val_data_path = excluded.val_data_path,
                checkpoint_dir = excluded.checkpoint_dir,
                plan_path = excluded.plan_path,
                argv_json = excluded.argv_json,
                max_steps = excluded.max_steps,
                heartbeat_ms = excluded.heartbeat_ms",
            params![
                run.run_id,
                run.pid,
                run.source,
                run.status,
                run.preset,
                run.backend,
                run.split_mode,
                run.worker_endpoint,
                run.data_path,
                run.val_data_path,
                run.checkpoint_dir,
                run.plan_path,
                run.argv_json,
                to_sql_i64(run.max_steps),
                if run.started_at_ms > 0 {
                    run.started_at_ms
                } else {
                    now
                },
                now,
            ],
        )?;
        Ok(())
    }

    pub fn update_run_status(&self, run_id: &str, status: &str) -> SqlResult<()> {
        let now = now_ms();
        self.conn.execute(
            "UPDATE training_runs SET status = ?2, heartbeat_ms = ?3 WHERE run_id = ?1",
            params![run_id, status, now],
        )?;
        Ok(())
    }

    /// Returns all runs whose status is `'running'` and whose heartbeat is within `stale_ms`.
    pub fn list_active_runs(&self, stale_ms: i64) -> SqlResult<Vec<RunRow>> {
        let cutoff = now_ms() - stale_ms;
        let mut stmt = self.conn.prepare_cached(
            "SELECT run_id, pid, source, status, preset, backend, split_mode,
                    worker_endpoint, data_path, val_data_path, checkpoint_dir,
                    plan_path, argv_json, max_steps, started_at_ms, heartbeat_ms
             FROM training_runs
             WHERE status = 'running' AND heartbeat_ms >= ?1
             ORDER BY started_at_ms DESC",
        )?;
        let rows = stmt.query_map(params![cutoff], row_to_run)?;
        rows.collect()
    }

    /// Lists recent training runs (active and completed/paused) paired with latest recorded step.
    pub fn list_recent_runs(&self, limit: usize) -> SqlResult<Vec<(RunRow, u64)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT r.run_id, r.pid, r.source, r.status, r.preset, r.backend, r.split_mode,
                    r.worker_endpoint, r.data_path, r.val_data_path, r.checkpoint_dir,
                    r.plan_path, r.argv_json, r.max_steps, r.started_at_ms, r.heartbeat_ms,
                    COALESCE((SELECT MAX(m.step) FROM training_metrics m WHERE m.run_id = r.run_id), 0)
             FROM training_runs r
             ORDER BY r.started_at_ms DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let run = row_to_run(row)?;
            let max_step = from_sql_u64(row.get::<_, i64>(16)?);
            Ok((run, max_step))
        })?;
        rows.collect()
    }

    // =========================================================================
    // 2. STEP TELEMETRY STREAMING & INCREMENTAL UI POLLING
    // =========================================================================

    pub fn insert_metric(&self, run_id: &str, m: &MetricPoint) -> SqlResult<()> {
        let now = now_ms();
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO training_metrics (
                run_id, step, tokens_seen, train_loss, val_loss,
                tok_per_sec, step_ms, lr, grad_norm, boundary_kib,
                rpc_ms, vram_gib, recorded_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                run_id,
                to_sql_i64(m.step),
                to_sql_i64(m.tokens_seen),
                m.train_loss,
                m.val_loss,
                m.tok_per_sec,
                m.step_ms,
                m.lr,
                m.grad_norm,
                m.boundary_kib,
                m.rpc_ms,
                m.vram_gib,
                now
            ],
        )?;
        tx.execute(
            "UPDATE training_runs SET heartbeat_ms = ?2 WHERE run_id = ?1",
            params![run_id, now],
        )?;
        tx.commit()
    }

    /// Incremental fetch for `zircon-ui/src/bridge.rs` (only fetches steps > `last_seen_step`).
    pub fn fetch_metrics_since(
        &self,
        run_id: &str,
        last_seen_step: u64,
    ) -> SqlResult<Vec<MetricPoint>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT step, tokens_seen, train_loss, val_loss, tok_per_sec,
                    step_ms, lr, grad_norm, boundary_kib, rpc_ms, vram_gib
             FROM training_metrics
             WHERE run_id = ?1 AND step > ?2
             ORDER BY step ASC",
        )?;
        let rows = stmt.query_map(params![run_id, to_sql_i64(last_seen_step)], |row| {
            Ok(MetricPoint {
                step: from_sql_u64(row.get::<_, i64>(0)?),
                tokens_seen: from_sql_u64(row.get::<_, i64>(1)?),
                train_loss: row.get(2)?,
                val_loss: row.get(3)?,
                tok_per_sec: row.get(4)?,
                step_ms: row.get(5)?,
                lr: row.get(6)?,
                grad_norm: row.get(7)?,
                boundary_kib: row.get(8)?,
                rpc_ms: row.get(9)?,
                vram_gib: row.get(10)?,
            })
        })?;
        rows.collect()
    }

    // =========================================================================
    // 3. ATOMIC CHECKPOINT INDEX & FINGERPRINT CACHE
    // =========================================================================

    pub fn upsert_checkpoint(&self, ckpt: &CheckpointRow) -> SqlResult<()> {
        let now = now_ms();
        self.conn.execute(
            "INSERT OR REPLACE INTO checkpoints (
                checkpoint_path, run_id, step, train_loss, val_loss,
                dataset_sha256, plan_hash, zgs2_shards, verified_ok, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                ckpt.checkpoint_path,
                ckpt.run_id,
                to_sql_i64(ckpt.step),
                ckpt.train_loss,
                ckpt.val_loss,
                ckpt.dataset_sha256,
                ckpt.plan_hash,
                ckpt.zgs2_shards,
                i32::from(ckpt.verified_ok),
                if ckpt.created_at_ms > 0 {
                    ckpt.created_at_ms
                } else {
                    now
                },
            ],
        )?;
        Ok(())
    }

    pub fn list_cached_checkpoints(&self, limit: usize) -> SqlResult<Vec<CheckpointRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT checkpoint_path, run_id, step, train_loss, val_loss,
                    dataset_sha256, plan_hash, zgs2_shards, verified_ok, created_at_ms
             FROM checkpoints
             ORDER BY step DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let verified: i32 = row.get(8)?;
            Ok(CheckpointRow {
                checkpoint_path: row.get(0)?,
                run_id: row.get(1)?,
                step: from_sql_u64(row.get::<_, i64>(2)?),
                train_loss: row.get(3)?,
                val_loss: row.get(4)?,
                dataset_sha256: row.get(5)?,
                plan_hash: row.get(6)?,
                zgs2_shards: row.get(7)?,
                verified_ok: verified != 0,
                created_at_ms: row.get(9)?,
            })
        })?;
        rows.collect()
    }

    // =========================================================================
    // 4. INFERENCE & WGSL KERNEL BENCHMARKS
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn record_inference_benchmark(
        &self,
        checkpoint_path: &str,
        attention_tile: u32,
        backend: &str,
        prompt_hash: &str,
        ttft_ms: f64,
        tok_per_sec: f64,
        max_abs_diff: f64,
    ) -> SqlResult<i64> {
        let now = now_ms();
        self.conn.execute(
            "INSERT INTO inference_benchmarks (
                checkpoint_path, attention_tile, backend, prompt_hash,
                ttft_ms, tok_per_sec, max_abs_diff, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                checkpoint_path,
                attention_tile,
                backend,
                prompt_hash,
                ttft_ms,
                tok_per_sec,
                max_abs_diff,
                now
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn recent_inference_benchmarks(
        &self,
        limit: usize,
    ) -> SqlResult<Vec<InferenceBenchmarkRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, checkpoint_path, attention_tile, backend, prompt_hash,
                    ttft_ms, tok_per_sec, max_abs_diff, created_at_ms
             FROM inference_benchmarks
             ORDER BY created_at_ms DESC, id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(InferenceBenchmarkRow {
                id: row.get(0)?,
                checkpoint_path: row.get(1)?,
                attention_tile: row.get(2)?,
                backend: row.get(3)?,
                prompt_hash: row.get(4)?,
                ttft_ms: row.get(5)?,
                tok_per_sec: row.get(6)?,
                max_abs_diff: row.get(7)?,
                created_at_ms: row.get(8)?,
            })
        })?;
        rows.collect()
    }

    // =========================================================================
    // 6. IMAGE GENERATION & NODE GRAPH STUDIO LEDGER
    // =========================================================================

    pub fn insert_image_generation(&self, row: &ImageGenerationRow) -> SqlResult<()> {
        let now = if row.created_at_ms > 0 {
            row.created_at_ms
        } else {
            now_ms()
        };
        self.conn.execute(
            "INSERT OR REPLACE INTO image_generations (
                job_id, prompt, expanded_prompt, negative_prompt, model_path,
                lora_path, lora_scale, width, height, steps, cfg_scale, seed,
                sampler, backend, total_ms, ms_per_step, output_png_path,
                workflow_json, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                row.job_id,
                row.prompt,
                row.expanded_prompt,
                row.negative_prompt,
                row.model_path,
                row.lora_path,
                row.lora_scale,
                row.width,
                row.height,
                row.steps,
                row.cfg_scale,
                to_sql_i64(row.seed),
                row.sampler,
                row.backend,
                row.total_ms,
                row.ms_per_step,
                row.output_png_path,
                row.workflow_json,
                now,
            ],
        )?;
        Ok(())
    }

    pub fn recent_image_generations(&self, limit: usize) -> SqlResult<Vec<ImageGenerationRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT job_id, prompt, expanded_prompt, negative_prompt, model_path,
                    lora_path, lora_scale, width, height, steps, cfg_scale, seed,
                    sampler, backend, total_ms, ms_per_step, output_png_path,
                    workflow_json, created_at_ms
             FROM image_generations
             ORDER BY created_at_ms DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(ImageGenerationRow {
                job_id: row.get(0)?,
                prompt: row.get(1)?,
                expanded_prompt: row.get(2)?,
                negative_prompt: row.get(3)?,
                model_path: row.get(4)?,
                lora_path: row.get(5)?,
                lora_scale: row.get(6)?,
                width: row.get(7)?,
                height: row.get(8)?,
                steps: row.get(9)?,
                cfg_scale: row.get(10)?,
                seed: from_sql_u64(row.get::<_, i64>(11)?),
                sampler: row.get(12)?,
                backend: row.get(13)?,
                total_ms: row.get(14)?,
                ms_per_step: row.get(15)?,
                output_png_path: row.get(16)?,
                workflow_json: row.get(17)?,
                created_at_ms: row.get(18)?,
            })
        })?;
        rows.collect()
    }

    // =========================================================================
    // 5. SECURITY & GOVERNANCE AUDIT LEDGER
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn record_security_audit(
        &self,
        tenant: &str,
        action_type: &str,
        target_ref: &str,
        verdict: &str,
        dp_epsilon: f64,
        hmac_signature: Option<&str>,
        details_json: &str,
    ) -> SqlResult<i64> {
        let now = now_ms();
        self.conn.execute(
            "INSERT INTO security_audits (
                tenant, action_type, target_ref, verdict,
                dp_epsilon, hmac_signature, details_json, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                tenant,
                action_type,
                target_ref,
                verdict,
                dp_epsilon,
                hmac_signature,
                details_json,
                now
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn recent_security_audits(&self, limit: usize) -> SqlResult<Vec<SecurityAuditRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, tenant, action_type, target_ref, verdict,
                    dp_epsilon, hmac_signature, details_json, created_at_ms
             FROM security_audits
             ORDER BY created_at_ms DESC, id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(SecurityAuditRow {
                id: row.get(0)?,
                tenant: row.get(1)?,
                action_type: row.get(2)?,
                target_ref: row.get(3)?,
                verdict: row.get(4)?,
                dp_epsilon: row.get(5)?,
                hmac_signature: row.get(6)?,
                details_json: row.get(7)?,
                created_at_ms: row.get(8)?,
            })
        })?;
        rows.collect()
    }
}

fn row_to_run(row: &rusqlite::Row<'_>) -> SqlResult<RunRow> {
    Ok(RunRow {
        run_id: row.get(0)?,
        pid: row.get(1)?,
        source: row.get(2)?,
        status: row.get(3)?,
        preset: row.get(4)?,
        backend: row.get(5)?,
        split_mode: row.get(6)?,
        worker_endpoint: row.get(7)?,
        data_path: row.get(8)?,
        val_data_path: row.get(9)?,
        checkpoint_dir: row.get(10)?,
        plan_path: row.get(11)?,
        argv_json: row.get(12)?,
        max_steps: from_sql_u64(row.get::<_, i64>(13)?),
        started_at_ms: row.get(14)?,
        heartbeat_ms: row.get(15)?,
    })
}

fn to_sql_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn from_sql_u64(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::{CheckpointRow, MetricPoint, RunRow, ZirconDb};
    use std::path::PathBuf;

    fn temp_workspace(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("zigma-db-{name}-{}", super::now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn opens_wal_streams_metrics_and_audits() {
        let ws = temp_workspace("wal-sync");
        let writer = ZirconDb::open_workspace(&ws).expect("open writer");
        let reader = ZirconDb::open_workspace(&ws).expect("open concurrent reader");

        assert_eq!(writer.journal_mode().expect("journal mode"), "wal");

        let run = RunRow {
            run_id: "run_1001".into(),
            pid: std::process::id(),
            source: "cli".into(),
            status: "running".into(),
            preset: "50m".into(),
            backend: "wgpu".into(),
            split_mode: "layer".into(),
            worker_endpoint: Some("http://127.0.0.1:50052".into()),
            data_path: "data/master_train.txt".into(),
            val_data_path: None,
            checkpoint_dir: "./checkpoints".into(),
            plan_path: None,
            argv_json: r#"["zigma-cli","--train","--model-size","50m"]"#.into(),
            max_steps: 100,
            started_at_ms: 0,
            heartbeat_ms: 0,
        };
        writer.register_run(&run).expect("register run");

        writer
            .insert_metric(
                &run.run_id,
                &MetricPoint {
                    step: 1,
                    tokens_seen: 128,
                    train_loss: 5.1,
                    val_loss: None,
                    tok_per_sec: 22.0,
                    step_ms: 5800.0,
                    lr: 3e-4,
                    grad_norm: 1.2,
                    boundary_kib: 256.0,
                    rpc_ms: 42.0,
                    vram_gib: 5.4,
                },
            )
            .expect("insert step 1");
        writer
            .insert_metric(
                &run.run_id,
                &MetricPoint {
                    step: 2,
                    tokens_seen: 256,
                    train_loss: 4.8,
                    val_loss: Some(4.9),
                    tok_per_sec: 23.0,
                    step_ms: 5500.0,
                    lr: 3e-4,
                    grad_norm: 1.1,
                    boundary_kib: 256.0,
                    rpc_ms: 40.0,
                    vram_gib: 5.4,
                },
            )
            .expect("insert step 2");

        let active = reader.list_active_runs(10_000).expect("list active");
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].run_id, "run_1001");

        let incremental = reader
            .fetch_metrics_since(&run.run_id, 1)
            .expect("fetch since 1");
        assert_eq!(incremental.len(), 1);
        assert_eq!(incremental[0].step, 2);
        assert_eq!(incremental[0].val_loss, Some(4.9));

        writer
            .upsert_checkpoint(&CheckpointRow {
                checkpoint_path: "./checkpoints/step_00000002".into(),
                run_id: Some(run.run_id.clone()),
                step: 2,
                train_loss: 4.8,
                val_loss: Some(4.9),
                dataset_sha256: "sha256:abc".into(),
                plan_hash: "none".into(),
                zgs2_shards: "local".into(),
                verified_ok: true,
                created_at_ms: 0,
            })
            .expect("upsert ckpt");
        assert_eq!(
            reader
                .list_cached_checkpoints(10)
                .expect("list ckpts")
                .len(),
            1
        );

        writer
            .record_inference_benchmark("./ckpt", 16, "WGPU", "sha256:prompt", 12.5, 48.0, 1e-6)
            .expect("record benchmark");
        assert_eq!(
            reader
                .recent_inference_benchmarks(10)
                .expect("list bench")
                .len(),
            1
        );

        writer
            .record_security_audit(
                "zircon-ui",
                "secret_scan",
                "scratchpad",
                "PASS",
                0.0,
                Some("hmac:deadbeef"),
                r#"{"findings":0}"#,
            )
            .expect("record audit");
        let audits = reader.recent_security_audits(10).expect("list audits");
        assert_eq!(audits.len(), 1);
        assert_eq!(audits[0].verdict, "PASS");

        writer
            .update_run_status(&run.run_id, "completed")
            .expect("complete run");
        assert!(reader
            .list_active_runs(10_000)
            .expect("active empty")
            .is_empty());

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn reregistering_run_preserves_metrics_without_cascade_wipe() {
        let ws = temp_workspace("upsert-cascade");
        let writer = ZirconDb::open_workspace(&ws).expect("open db");

        let mut run = RunRow {
            run_id: "run_upsert_test".into(),
            pid: 1001,
            source: "cli".into(),
            status: "running".into(),
            preset: "micro".into(),
            backend: "cpu".into(),
            split_mode: "layer".into(),
            worker_endpoint: None,
            data_path: "data/corpus.txt".into(),
            val_data_path: None,
            checkpoint_dir: "./checkpoints".into(),
            plan_path: None,
            argv_json: "[]".into(),
            max_steps: 100,
            started_at_ms: 12345,
            heartbeat_ms: 0,
        };
        writer.register_run(&run).expect("initial register");
        writer
            .insert_metric(
                &run.run_id,
                &MetricPoint {
                    step: 1,
                    tokens_seen: 64,
                    train_loss: 5.0,
                    val_loss: None,
                    tok_per_sec: 100.0,
                    step_ms: 10.0,
                    lr: 3e-4,
                    grad_norm: 1.0,
                    boundary_kib: 0.0,
                    rpc_ms: 0.0,
                    vram_gib: 0.0,
                },
            )
            .expect("insert metric");

        run.pid = 2002;
        run.status = "paused".into();
        writer.register_run(&run).expect("re-register same run_id");

        let retained = writer
            .fetch_metrics_since(&run.run_id, 0)
            .expect("fetch retained metrics");
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].step, 1);

        let _ = std::fs::remove_dir_all(&ws);
    }
}

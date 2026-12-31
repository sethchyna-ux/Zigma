use hmac::{Hmac, Mac};
use rusqlite::{params, Connection, Result as SqlResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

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
    pub vram_gib: Option<f64>,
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
    pub prev_hash: String,
    pub row_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DpBudgetRow {
    pub tenant: String,
    pub max_epsilon: f64,
    pub consumed_epsilon: f64,
    pub max_delta: f64,
    pub consumed_delta: f64,
    pub updated_at_ms: i64,
}

impl DpBudgetRow {
    pub fn remaining_epsilon(&self) -> f64 {
        (self.max_epsilon - self.consumed_epsilon).max(0.0)
    }

    pub fn remaining_delta(&self) -> f64 {
        (self.max_delta - self.consumed_delta).max(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuditChainVerification {
    pub total_rows: usize,
    pub verified_hash_rows: usize,
    pub verified_hmac_rows: usize,
    pub unsigned_rows: usize,
    pub legacy_unchained_rows: usize,
    pub tampered_row_ids: Vec<i64>,
}

/// Persisted recurring or time-windowed scheduled agent task.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduledTaskRow {
    pub task_id: String,
    pub name: String,
    pub preset_kind: String,
    pub cron_or_interval: String,
    pub prompt_payload: String,
    pub enabled: bool,
    pub last_run_at: Option<i64>,
    pub next_run_at: i64,
    pub last_status: Option<String>,
    pub budget_limit: u64,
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
        self.conn.execute_batch(include_str!("schema.sql"))?;
        let mut metrics_stmt = self.conn.prepare("PRAGMA table_info(training_metrics)")?;
        let vram_notnull = metrics_stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(1)?, row.get::<_, i64>(3)?))
            })?
            .collect::<SqlResult<Vec<_>>>()?
            .into_iter()
            .any(|(name, notnull)| name == "vram_gib" && notnull != 0);
        drop(metrics_stmt);
        if vram_notnull {
            self.conn.execute_batch(
                "BEGIN IMMEDIATE;
                 CREATE TABLE training_metrics_migrated (
                     run_id          TEXT NOT NULL REFERENCES training_runs(run_id) ON DELETE CASCADE,
                     step            INTEGER NOT NULL,
                     tokens_seen     INTEGER NOT NULL,
                     train_loss      REAL NOT NULL,
                     val_loss        REAL,
                     tok_per_sec     REAL NOT NULL,
                     step_ms         REAL NOT NULL,
                     lr              REAL NOT NULL,
                     grad_norm       REAL NOT NULL,
                     boundary_kib    REAL NOT NULL DEFAULT 0.0,
                     rpc_ms          REAL NOT NULL DEFAULT 0.0,
                     vram_gib        REAL,
                     recorded_at_ms  INTEGER NOT NULL,
                     PRIMARY KEY (run_id, step)
                 );
                 INSERT INTO training_metrics_migrated
                 SELECT run_id, step, tokens_seen, train_loss, val_loss, tok_per_sec,
                        step_ms, lr, grad_norm, boundary_kib, rpc_ms,
                        CASE WHEN vram_gib > 0.0 THEN vram_gib ELSE NULL END,
                        recorded_at_ms
                 FROM training_metrics;
                 DROP TABLE training_metrics;
                 ALTER TABLE training_metrics_migrated RENAME TO training_metrics;
                 CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON training_metrics(run_id, step);
                 COMMIT;",
            )?;
        }
        let mut stmt = self.conn.prepare("PRAGMA table_info(security_audits)")?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<SqlResult<_>>()?;
        if !cols.iter().any(|c| c == "prev_hash") {
            self.conn.execute_batch(
                "ALTER TABLE security_audits ADD COLUMN prev_hash TEXT NOT NULL DEFAULT '';",
            )?;
        }
        if !cols.iter().any(|c| c == "row_hash") {
            self.conn.execute_batch(
                "ALTER TABLE security_audits ADD COLUMN row_hash TEXT NOT NULL DEFAULT '';",
            )?;
        }
        Ok(())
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
    // 5. SECURITY, HMAC AUDIT LEDGER & PERSISTENT DP BUDGETS
    // =========================================================================

    fn with_immediate_tx<T, F>(&self, f: F) -> SqlResult<T>
    where
        F: FnOnce() -> SqlResult<T>,
    {
        self.conn.execute_batch("BEGIN IMMEDIATE;")?;
        match f() {
            Ok(val) => {
                self.conn.execute_batch("COMMIT;")?;
                Ok(val)
            }
            Err(err) => {
                let _ = self.conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_security_audit_internal(
        &self,
        tenant: &str,
        action_type: &str,
        target_ref: &str,
        verdict: &str,
        dp_epsilon: f64,
        explicit_hmac: Option<&str>,
        signing_key: Option<&[u8]>,
        details_json: &str,
    ) -> SqlResult<i64> {
        let now = now_ms();
        self.with_immediate_tx(|| {
            let mut prev_stmt = self.conn.prepare_cached(
                "SELECT row_hash FROM security_audits WHERE row_hash != '' ORDER BY id DESC LIMIT 1",
            )?;
            let prev_hash = match prev_stmt.query_row([], |row| row.get::<_, String>(0)) {
                Ok(hash) => hash,
                Err(rusqlite::Error::QueryReturnedNoRows) => "0".repeat(64),
                Err(err) => return Err(err),
            };
            let row_hash = compute_audit_row_hash(
                &prev_hash,
                tenant,
                action_type,
                target_ref,
                verdict,
                dp_epsilon,
                details_json,
                now,
            );
            let computed_hmac = explicit_hmac
                .map(ToString::to_string)
                .or_else(|| signing_key.and_then(|key| sign_audit_hash(key, &row_hash)));
            self.conn.execute(
                "INSERT INTO security_audits (
                    tenant, action_type, target_ref, verdict,
                    dp_epsilon, hmac_signature, details_json, created_at_ms,
                    prev_hash, row_hash
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    tenant,
                    action_type,
                    target_ref,
                    verdict,
                    dp_epsilon,
                    computed_hmac,
                    details_json,
                    now,
                    prev_hash,
                    row_hash
                ],
            )?;
            Ok(self.conn.last_insert_rowid())
        })
    }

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
        self.insert_security_audit_internal(
            tenant,
            action_type,
            target_ref,
            verdict,
            dp_epsilon,
            hmac_signature,
            None,
            details_json,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_security_audit_signed(
        &self,
        tenant: &str,
        action_type: &str,
        target_ref: &str,
        verdict: &str,
        dp_epsilon: f64,
        signing_key: Option<&[u8]>,
        details_json: &str,
    ) -> SqlResult<i64> {
        self.insert_security_audit_internal(
            tenant,
            action_type,
            target_ref,
            verdict,
            dp_epsilon,
            None,
            signing_key,
            details_json,
        )
    }

    pub fn recent_security_audits(&self, limit: usize) -> SqlResult<Vec<SecurityAuditRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, tenant, action_type, target_ref, verdict,
                    dp_epsilon, hmac_signature, details_json, created_at_ms,
                    prev_hash, row_hash
             FROM security_audits
             ORDER BY created_at_ms DESC, id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_security_audit)?;
        rows.collect()
    }

    pub fn verify_security_audit_chain(
        &self,
        signing_key: Option<&[u8]>,
    ) -> SqlResult<AuditChainVerification> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, tenant, action_type, target_ref, verdict,
                    dp_epsilon, hmac_signature, details_json, created_at_ms,
                    prev_hash, row_hash
             FROM security_audits
             ORDER BY id ASC",
        )?;
        let rows: Vec<SecurityAuditRow> = stmt
            .query_map([], row_to_security_audit)?
            .collect::<SqlResult<_>>()?;

        let mut verification = AuditChainVerification {
            total_rows: rows.len(),
            verified_hash_rows: 0,
            verified_hmac_rows: 0,
            unsigned_rows: 0,
            legacy_unchained_rows: 0,
            tampered_row_ids: Vec::new(),
        };
        let mut expected_prev_hash = "0".repeat(64);
        let mut saw_chained_row = false;

        for row in rows {
            if row.row_hash.is_empty() {
                if saw_chained_row {
                    verification.tampered_row_ids.push(row.id);
                } else {
                    verification.legacy_unchained_rows += 1;
                }
                continue;
            }
            saw_chained_row = true;
            let recomputed = compute_audit_row_hash(
                &row.prev_hash,
                &row.tenant,
                &row.action_type,
                &row.target_ref,
                &row.verdict,
                row.dp_epsilon,
                &row.details_json,
                row.created_at_ms,
            );
            let link_ok = row.prev_hash == expected_prev_hash;
            let hash_ok = recomputed == row.row_hash;
            if link_ok && hash_ok {
                verification.verified_hash_rows += 1;
            } else {
                verification.tampered_row_ids.push(row.id);
            }

            if let Some(key) = signing_key {
                match row.hmac_signature.as_deref() {
                    Some(sig) if verify_audit_hash(key, &row.row_hash, sig) => {
                        verification.verified_hmac_rows += 1;
                    }
                    Some(_) => {
                        if !verification.tampered_row_ids.contains(&row.id) {
                            verification.tampered_row_ids.push(row.id);
                        }
                    }
                    None => {
                        verification.unsigned_rows += 1;
                    }
                }
            }
            expected_prev_hash = if hash_ok { row.row_hash } else { recomputed };
        }
        Ok(verification)
    }

    pub fn get_dp_budget(
        &self,
        tenant: &str,
        default_max_epsilon: f64,
        default_max_delta: f64,
    ) -> SqlResult<DpBudgetRow> {
        let now = now_ms();
        self.with_immediate_tx(|| {
            self.conn.execute(
                "INSERT OR IGNORE INTO dp_privacy_budgets (
                    tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
                 ) VALUES (?1, ?2, 0.0, ?3, 0.0, ?4)",
                params![tenant, default_max_epsilon, default_max_delta, now],
            )?;
            self.conn.query_row(
                "SELECT tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
                 FROM dp_privacy_budgets
                 WHERE tenant = ?1",
                params![tenant],
                row_to_dp_budget,
            )
        })
    }

    pub fn consume_dp_budget(
        &self,
        tenant: &str,
        epsilon: f64,
        delta: f64,
        default_max_epsilon: f64,
        default_max_delta: f64,
    ) -> Result<DpBudgetRow, String> {
        if !epsilon.is_finite() || epsilon <= 0.0 || !delta.is_finite() || delta < 0.0 {
            return Err(
                "Differential privacy epsilon must be finite/positive and delta finite/non-negative"
                    .into(),
            );
        }
        let now = now_ms();
        self.with_immediate_tx(|| {
            self.conn.execute(
                "INSERT OR IGNORE INTO dp_privacy_budgets (
                    tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
                 ) VALUES (?1, ?2, 0.0, ?3, 0.0, ?4)",
                params![tenant, default_max_epsilon, default_max_delta, now],
            )?;
            let mut row = self.conn.query_row(
                "SELECT tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
                 FROM dp_privacy_budgets
                 WHERE tenant = ?1",
                params![tenant],
                row_to_dp_budget,
            )?;
            if row.consumed_epsilon + epsilon > row.max_epsilon {
                return Ok(Err(format!(
                    "Privacy budget exhausted for tenant '{}': requested epsilon {:.4}, remaining {:.4}",
                    tenant,
                    epsilon,
                    row.remaining_epsilon()
                )));
            }
            if row.consumed_delta + delta > row.max_delta {
                return Ok(Err(format!(
                    "Privacy delta budget exhausted for tenant '{}': requested {:.6}, remaining {:.6}",
                    tenant,
                    delta,
                    row.remaining_delta()
                )));
            }
            row.consumed_epsilon += epsilon;
            row.consumed_delta += delta;
            row.updated_at_ms = now;
            self.conn.execute(
                "UPDATE dp_privacy_budgets
                 SET consumed_epsilon = ?2, consumed_delta = ?3, updated_at_ms = ?4
                 WHERE tenant = ?1",
                params![tenant, row.consumed_epsilon, row.consumed_delta, now],
            )?;
            Ok(Ok(row))
        })
        .map_err(|err| format!("SQLite DP budget error: {err}"))?
    }

    pub fn reset_dp_budget(
        &self,
        tenant: &str,
        max_epsilon: f64,
        max_delta: f64,
    ) -> SqlResult<DpBudgetRow> {
        let now = now_ms();
        self.conn.execute(
            "INSERT INTO dp_privacy_budgets (
                tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
             ) VALUES (?1, ?2, 0.0, ?3, 0.0, ?4)
             ON CONFLICT(tenant) DO UPDATE SET
                max_epsilon = excluded.max_epsilon,
                consumed_epsilon = 0.0,
                max_delta = excluded.max_delta,
                consumed_delta = 0.0,
                updated_at_ms = excluded.updated_at_ms",
            params![tenant, max_epsilon, max_delta, now],
        )?;
        self.conn.query_row(
            "SELECT tenant, max_epsilon, consumed_epsilon, max_delta, consumed_delta, updated_at_ms
             FROM dp_privacy_budgets
             WHERE tenant = ?1",
            params![tenant],
            row_to_dp_budget,
        )
    }

    // =========================================================================
    // 8. SCHEDULED AGENT TASKS
    // =========================================================================

    pub fn upsert_scheduled_task(&self, task: &ScheduledTaskRow) -> SqlResult<()> {
        self.conn.execute(
            "INSERT INTO scheduled_tasks (
                task_id, name, preset_kind, cron_or_interval, prompt_payload,
                enabled, last_run_at, next_run_at, last_status, budget_limit
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
            ON CONFLICT(task_id) DO UPDATE SET
                name = excluded.name,
                preset_kind = excluded.preset_kind,
                cron_or_interval = excluded.cron_or_interval,
                prompt_payload = excluded.prompt_payload,
                enabled = excluded.enabled,
                last_run_at = excluded.last_run_at,
                next_run_at = excluded.next_run_at,
                last_status = excluded.last_status,
                budget_limit = excluded.budget_limit",
            params![
                task.task_id,
                task.name,
                task.preset_kind,
                task.cron_or_interval,
                task.prompt_payload,
                if task.enabled { 1i64 } else { 0i64 },
                task.last_run_at,
                task.next_run_at,
                task.last_status,
                to_sql_i64(task.budget_limit),
            ],
        )?;
        Ok(())
    }

    pub fn get_scheduled_task(&self, task_id: &str) -> SqlResult<Option<ScheduledTaskRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT task_id, name, preset_kind, cron_or_interval, prompt_payload,
                    enabled, last_run_at, next_run_at, last_status, budget_limit
             FROM scheduled_tasks
             WHERE task_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![task_id], row_to_scheduled_task)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    pub fn list_scheduled_tasks(&self) -> SqlResult<Vec<ScheduledTaskRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT task_id, name, preset_kind, cron_or_interval, prompt_payload,
                    enabled, last_run_at, next_run_at, last_status, budget_limit
             FROM scheduled_tasks
             ORDER BY next_run_at ASC, task_id ASC",
        )?;
        let rows = stmt.query_map([], row_to_scheduled_task)?;
        rows.collect()
    }

    /// Returns all enabled scheduled tasks whose `next_run_at <= now_ms`, oldest due first.
    pub fn list_due_scheduled_tasks(&self, now_ms: i64) -> SqlResult<Vec<ScheduledTaskRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT task_id, name, preset_kind, cron_or_interval, prompt_payload,
                    enabled, last_run_at, next_run_at, last_status, budget_limit
             FROM scheduled_tasks
             WHERE enabled = 1 AND next_run_at <= ?1
             ORDER BY next_run_at ASC, task_id ASC",
        )?;
        let rows = stmt.query_map(params![now_ms], row_to_scheduled_task)?;
        rows.collect()
    }

    pub fn set_scheduled_task_enabled(
        &self,
        task_id: &str,
        enabled: bool,
        next_run_at: Option<i64>,
    ) -> SqlResult<usize> {
        let enabled_i64 = if enabled { 1i64 } else { 0i64 };
        if let Some(next_ts) = next_run_at {
            self.conn.execute(
                "UPDATE scheduled_tasks
                 SET enabled = ?2, next_run_at = ?3
                 WHERE task_id = ?1",
                params![task_id, enabled_i64, next_ts],
            )
        } else {
            self.conn.execute(
                "UPDATE scheduled_tasks
                 SET enabled = ?2
                 WHERE task_id = ?1",
                params![task_id, enabled_i64],
            )
        }
    }

    /// Atomically persists the post-dispatch state transition for a scheduled task.
    pub fn record_scheduled_task_transition(
        &self,
        task_id: &str,
        last_run_at: i64,
        next_run_at: i64,
        last_status: &str,
        enabled: bool,
    ) -> SqlResult<usize> {
        self.conn.execute(
            "UPDATE scheduled_tasks
             SET last_run_at = ?2,
                 next_run_at = ?3,
                 last_status = ?4,
                 enabled = ?5
             WHERE task_id = ?1",
            params![
                task_id,
                last_run_at,
                next_run_at,
                last_status,
                if enabled { 1i64 } else { 0i64 },
            ],
        )
    }

    pub fn delete_scheduled_task(&self, task_id: &str) -> SqlResult<usize> {
        self.conn.execute(
            "DELETE FROM scheduled_tasks WHERE task_id = ?1",
            params![task_id],
        )
    }
}

fn row_to_scheduled_task(row: &rusqlite::Row<'_>) -> SqlResult<ScheduledTaskRow> {
    Ok(ScheduledTaskRow {
        task_id: row.get(0)?,
        name: row.get(1)?,
        preset_kind: row.get(2)?,
        cron_or_interval: row.get(3)?,
        prompt_payload: row.get(4)?,
        enabled: row.get::<_, i64>(5)? != 0,
        last_run_at: row.get(6)?,
        next_run_at: row.get(7)?,
        last_status: row.get(8)?,
        budget_limit: from_sql_u64(row.get::<_, i64>(9)?),
    })
}

fn row_to_security_audit(row: &rusqlite::Row<'_>) -> SqlResult<SecurityAuditRow> {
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
        prev_hash: row.get(9)?,
        row_hash: row.get(10)?,
    })
}

fn row_to_dp_budget(row: &rusqlite::Row<'_>) -> SqlResult<DpBudgetRow> {
    Ok(DpBudgetRow {
        tenant: row.get(0)?,
        max_epsilon: row.get(1)?,
        consumed_epsilon: row.get(2)?,
        max_delta: row.get(3)?,
        consumed_delta: row.get(4)?,
        updated_at_ms: row.get(5)?,
    })
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

#[allow(clippy::too_many_arguments)]
pub fn compute_audit_row_hash(
    prev_hash: &str,
    tenant: &str,
    action_type: &str,
    target_ref: &str,
    verdict: &str,
    dp_epsilon: f64,
    details_json: &str,
    created_at_ms: i64,
) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed(&mut hasher, prev_hash.as_bytes());
    update_len_prefixed(&mut hasher, tenant.as_bytes());
    update_len_prefixed(&mut hasher, action_type.as_bytes());
    update_len_prefixed(&mut hasher, target_ref.as_bytes());
    update_len_prefixed(&mut hasher, verdict.as_bytes());
    hasher.update(dp_epsilon.to_bits().to_be_bytes());
    update_len_prefixed(&mut hasher, details_json.as_bytes());
    hasher.update(created_at_ms.to_be_bytes());
    format!("{:x}", hasher.finalize())
}

fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let trimmed = hex.trim();
    if !trimmed.is_ascii() || !trimmed.len().is_multiple_of(2) {
        return Err("invalid hex string".into());
    }
    (0..trimmed.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&trimmed[i..i + 2], 16)
                .map_err(|_| format!("invalid hex byte at offset {i}"))
        })
        .collect()
}

pub fn sign_audit_hash(key: &[u8], row_hash: &str) -> Option<String> {
    let mut mac = HmacSha256::new_from_slice(key).ok()?;
    mac.update(row_hash.as_bytes());
    Some(format!("{:x}", mac.finalize().into_bytes()))
}

pub fn verify_audit_hash(key: &[u8], row_hash: &str, signature_hex: &str) -> bool {
    let Ok(sig_bytes) = decode_hex_bytes(signature_hex) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(key) else {
        return false;
    };
    mac.update(row_hash.as_bytes());
    mac.verify_slice(&sig_bytes).is_ok()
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
                    vram_gib: Some(5.4),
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
                    vram_gib: None,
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
        assert_eq!(incremental[0].vram_gib, None);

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
                    vram_gib: None,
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

    #[test]
    fn security_audit_hash_chain_and_hmac_detect_sql_tampering() {
        let ws = temp_workspace("audit-chain-tamper");
        let db = ZirconDb::open_workspace(&ws).expect("open db");
        let signing_key = b"zigma-test-hmac-key-32-bytes-001";

        let id1 = db
            .record_security_audit_signed(
                "tenant-a",
                "secret_scan",
                "sha256:aaa",
                "PASS",
                0.0,
                Some(signing_key),
                r#"{"findings":0}"#,
            )
            .expect("insert audit 1");
        let id2 = db
            .record_security_audit_signed(
                "tenant-a",
                "pii_redact",
                "sha256:bbb",
                "REDACTED",
                0.0,
                Some(signing_key),
                r#"{"redacted_items":2}"#,
            )
            .expect("insert audit 2");
        let id3 = db
            .record_security_audit_signed(
                "tenant-a",
                "dp_laplace",
                "vector:3",
                "PASS",
                0.5,
                Some(signing_key),
                r#"{"remaining":4.5}"#,
            )
            .expect("insert audit 3");

        let clean = db
            .verify_security_audit_chain(Some(signing_key))
            .expect("verify clean");
        assert_eq!(clean.total_rows, 3);
        assert_eq!(clean.verified_hash_rows, 3);
        assert_eq!(clean.verified_hmac_rows, 3);
        assert_eq!(clean.unsigned_rows, 0);
        assert!(clean.tampered_row_ids.is_empty());

        // Wrong HMAC key must flag all 3 signed rows even without SQL mutation
        let wrong = db
            .verify_security_audit_chain(Some(b"wrong-key"))
            .expect("verify wrong key");
        assert_eq!(wrong.verified_hmac_rows, 0);
        assert_eq!(wrong.tampered_row_ids, vec![id1, id2, id3]);

        // Raw SQL tampering on row 2 must invalidate row 2 hash and row 3 prev_hash linkage
        db.conn
            .execute(
                "UPDATE security_audits SET verdict = 'PASS' WHERE id = ?1",
                rusqlite::params![id2],
            )
            .expect("tamper row 2");
        let tampered = db
            .verify_security_audit_chain(Some(signing_key))
            .expect("verify tampered");
        assert_eq!(tampered.verified_hash_rows, 1);
        assert!(tampered.tampered_row_ids.contains(&id2));
        assert!(tampered.tampered_row_ids.contains(&id3));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn dp_privacy_budgets_persist_across_reopen_and_enforce_cap() {
        let ws = temp_workspace("dp-budget-persist");
        {
            let db = ZirconDb::open_workspace(&ws).expect("open db");
            let initial = db
                .get_dp_budget("tenant-x", 2.0, 1e-5)
                .expect("get initial");
            assert!((initial.remaining_epsilon() - 2.0).abs() < 1e-9);

            let after1 = db
                .consume_dp_budget("tenant-x", 1.25, 0.0, 2.0, 1e-5)
                .expect("consume 1.25");
            assert!((after1.remaining_epsilon() - 0.75).abs() < 1e-9);
        }

        // Reopen database from disk to verify persistence
        let reopened = ZirconDb::open_workspace(&ws).expect("reopen db");
        let persisted = reopened
            .get_dp_budget("tenant-x", 2.0, 1e-5)
            .expect("get persisted");
        assert!((persisted.remaining_epsilon() - 0.75).abs() < 1e-9);

        let err = reopened
            .consume_dp_budget("tenant-x", 1.0, 0.0, 2.0, 1e-5)
            .expect_err("over-budget request must fail");
        assert!(err.contains("Privacy budget exhausted"));

        let reset = reopened
            .reset_dp_budget("tenant-x", 2.0, 1e-5)
            .expect("reset");
        assert!((reset.remaining_epsilon() - 2.0).abs() < 1e-9);

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn migrates_legacy_notnull_vram_gib_column_to_nullable() {
        let ws = temp_workspace("migrate-vram-nullable");
        let db_path = ws.join(".zigma").join("zircon.db");
        std::fs::create_dir_all(db_path.parent().expect("parent")).expect("mkdir");
        {
            let conn = rusqlite::Connection::open(&db_path).expect("open raw sqlite");
            conn.execute_batch(
                "CREATE TABLE training_runs (
                    run_id TEXT PRIMARY KEY,
                    pid INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    split_mode TEXT NOT NULL,
                    worker_endpoint TEXT,
                    data_path TEXT NOT NULL,
                    val_data_path TEXT,
                    checkpoint_dir TEXT NOT NULL,
                    plan_path TEXT,
                    argv_json TEXT NOT NULL,
                    max_steps INTEGER NOT NULL,
                    started_at_ms INTEGER NOT NULL,
                    heartbeat_ms INTEGER NOT NULL
                );
                CREATE TABLE training_metrics (
                    run_id TEXT NOT NULL REFERENCES training_runs(run_id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    tokens_seen INTEGER NOT NULL,
                    train_loss REAL NOT NULL,
                    val_loss REAL,
                    tok_per_sec REAL NOT NULL,
                    step_ms REAL NOT NULL,
                    lr REAL NOT NULL,
                    grad_norm REAL NOT NULL,
                    boundary_kib REAL NOT NULL DEFAULT 0.0,
                    rpc_ms REAL NOT NULL DEFAULT 0.0,
                    vram_gib REAL NOT NULL DEFAULT 0.0,
                    recorded_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (run_id, step)
                );
                INSERT INTO training_runs VALUES (
                    'legacy_run', 1, 'cli', 'completed', 'micro', 'cpu', 'layer',
                    NULL, 'data.txt', NULL, './ckpt', NULL, '[]', 10, 1, 1
                );
                INSERT INTO training_metrics VALUES (
                    'legacy_run', 1, 64, 4.0, NULL, 100.0, 10.0, 0.001, 0.5, 0.0, 0.0, 0.0, 1
                );
                INSERT INTO training_metrics VALUES (
                    'legacy_run', 2, 128, 3.5, NULL, 100.0, 10.0, 0.001, 0.5, 0.0, 0.0, 2.5, 2
                );",
            )
            .expect("seed legacy schema");
        }

        let db = ZirconDb::open(&db_path).expect("reopen with migration");
        let rows = db
            .fetch_metrics_since("legacy_run", 0)
            .expect("fetch migrated metrics");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].vram_gib, None);
        assert_eq!(rows[1].vram_gib, Some(2.5));

        db.insert_metric(
            "legacy_run",
            &MetricPoint {
                step: 3,
                tokens_seen: 192,
                train_loss: 3.1,
                val_loss: None,
                tok_per_sec: 110.0,
                step_ms: 9.0,
                lr: 0.001,
                grad_norm: 0.4,
                boundary_kib: 0.0,
                rpc_ms: 0.0,
                vram_gib: None,
            },
        )
        .expect("insert nullable metric after migration");

        let rows_after = db
            .fetch_metrics_since("legacy_run", 2)
            .expect("fetch step 3");
        assert_eq!(rows_after.len(), 1);
        assert_eq!(rows_after[0].vram_gib, None);

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn scheduled_tasks_crud_due_queries_and_state_transitions() {
        use super::ScheduledTaskRow;

        let ws = temp_workspace("scheduled-tasks");
        let db = ZirconDb::open_workspace(&ws).expect("open db");

        let due_task = ScheduledTaskRow {
            task_id: "sched_cluster_1".into(),
            name: "Cluster Probe".into(),
            preset_kind: "cluster_probe_and_plan".into(),
            cron_or_interval: "every:5m".into(),
            prompt_payload: r#"{"split_mode":"layer"}"#.into(),
            enabled: true,
            last_run_at: None,
            next_run_at: 1_000_000,
            last_status: None,
            budget_limit: 50_000,
        };
        let future_task = ScheduledTaskRow {
            task_id: "sched_eval_2".into(),
            name: "Golden Eval".into(),
            preset_kind: "golden_trajectory_eval".into(),
            cron_or_interval: "0 3 * * *".into(),
            prompt_payload: "{}".into(),
            enabled: true,
            last_run_at: None,
            next_run_at: 2_000_000,
            last_status: None,
            budget_limit: 25_000,
        };
        let disabled_task = ScheduledTaskRow {
            task_id: "sched_disabled_3".into(),
            name: "Paused Night Shift".into(),
            preset_kind: "night_shift_training_window".into(),
            cron_or_interval: "window:22:00-06:00".into(),
            prompt_payload: "{}".into(),
            enabled: false,
            last_run_at: None,
            next_run_at: 500_000,
            last_status: Some("paused".into()),
            budget_limit: 100_000,
        };

        db.upsert_scheduled_task(&due_task).expect("upsert 1");
        db.upsert_scheduled_task(&future_task).expect("upsert 2");
        db.upsert_scheduled_task(&disabled_task).expect("upsert 3");

        let all = db.list_scheduled_tasks().expect("list all");
        assert_eq!(all.len(), 3);

        let due = db.list_due_scheduled_tasks(1_000_000).expect("list due");
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].task_id, "sched_cluster_1");

        let updated = db
            .record_scheduled_task_transition(
                "sched_cluster_1",
                1_000_000,
                1_300_000,
                "ok: placement=layer",
                true,
            )
            .expect("record transition");
        assert_eq!(updated, 1);

        let reloaded = db
            .get_scheduled_task("sched_cluster_1")
            .expect("get")
            .expect("exists");
        assert_eq!(reloaded.last_run_at, Some(1_000_000));
        assert_eq!(reloaded.next_run_at, 1_300_000);
        assert_eq!(reloaded.last_status.as_deref(), Some("ok: placement=layer"));
        assert!(reloaded.enabled);

        assert!(db
            .list_due_scheduled_tasks(1_200_000)
            .expect("none due")
            .is_empty());

        db.set_scheduled_task_enabled("sched_disabled_3", true, Some(1_100_000))
            .expect("enable");
        let due_after_enable = db.list_due_scheduled_tasks(1_100_000).expect("due now");
        assert_eq!(due_after_enable.len(), 1);
        assert_eq!(due_after_enable[0].task_id, "sched_disabled_3");

        assert_eq!(db.delete_scheduled_task("sched_eval_2").expect("delete"), 1);
        assert_eq!(db.list_scheduled_tasks().expect("remaining").len(), 2);

        let _ = std::fs::remove_dir_all(&ws);
    }
}

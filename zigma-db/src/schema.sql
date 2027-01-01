PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

-- 1. Active & Historical CLI/UI Training Runs
CREATE TABLE IF NOT EXISTS training_runs (
    run_id          TEXT PRIMARY KEY,
    pid             INTEGER NOT NULL,
    source          TEXT NOT NULL,          -- 'cli' or 'zircon-ui'
    status          TEXT NOT NULL,          -- 'running', 'paused', 'completed', 'failed', 'stopped'
    preset          TEXT NOT NULL,
    backend         TEXT NOT NULL,
    split_mode      TEXT NOT NULL,
    worker_endpoint TEXT,
    data_path       TEXT NOT NULL,
    val_data_path   TEXT,
    checkpoint_dir  TEXT NOT NULL,
    plan_path       TEXT,
    argv_json       TEXT NOT NULL,          -- Full CLI flags for 1-click UI hydration
    max_steps       INTEGER NOT NULL,
    started_at_ms   INTEGER NOT NULL,
    heartbeat_ms    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_status_hb ON training_runs(status, heartbeat_ms);
CREATE INDEX IF NOT EXISTS idx_runs_started_at ON training_runs(started_at_ms DESC);

-- 2. Time-Series Step Telemetry
CREATE TABLE IF NOT EXISTS training_metrics (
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
CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON training_metrics(run_id, step);

-- 3. Atomic Checkpoint Index & Fingerprints
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_path TEXT PRIMARY KEY,
    run_id          TEXT,
    step            INTEGER NOT NULL,
    train_loss      REAL NOT NULL,
    val_loss        REAL,
    dataset_sha256  TEXT NOT NULL,
    plan_hash       TEXT NOT NULL,
    zgs2_shards     TEXT NOT NULL,
    verified_ok     INTEGER NOT NULL DEFAULT 1,
    created_at_ms   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_step ON checkpoints(step DESC);

-- 4. Inference & WGSL Kernel Parity Benchmarks
CREATE TABLE IF NOT EXISTS inference_benchmarks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_path TEXT NOT NULL,
    attention_tile  INTEGER NOT NULL,       -- 16 or 32
    backend         TEXT NOT NULL,
    prompt_hash     TEXT NOT NULL,
    ttft_ms         REAL NOT NULL,
    tok_per_sec     REAL NOT NULL,
    max_abs_diff    REAL NOT NULL DEFAULT 0.0,
    created_at_ms   INTEGER NOT NULL
);

-- 5. Security & Governance Audit Ledger
CREATE TABLE IF NOT EXISTS security_audits (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant          TEXT NOT NULL,
    action_type     TEXT NOT NULL,          -- 'secret_scan', 'pii_redact', 'dp_laplace', 'dp_budget_reset', 'preflight_gate', 'ckpt_audit', 'det_suite'
    target_ref      TEXT NOT NULL,          -- File path or prompt SHA-256
    verdict         TEXT NOT NULL,          -- 'PASS', 'REDACTED', 'VIOLATION'
    dp_epsilon      REAL NOT NULL DEFAULT 0.0,
    hmac_signature  TEXT,
    details_json    TEXT NOT NULL,
    created_at_ms   INTEGER NOT NULL,
    prev_hash       TEXT NOT NULL DEFAULT '',
    row_hash        TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_security_created ON security_audits(created_at_ms DESC);

-- 7. Persistent Differential Privacy Budgets
CREATE TABLE IF NOT EXISTS dp_privacy_budgets (
    tenant           TEXT PRIMARY KEY,
    max_epsilon      REAL NOT NULL DEFAULT 5.0,
    consumed_epsilon REAL NOT NULL DEFAULT 0.0,
    max_delta        REAL NOT NULL DEFAULT 1e-5,
    consumed_delta   REAL NOT NULL DEFAULT 0.0,
    updated_at_ms    INTEGER NOT NULL
);

-- 6. Image Generation & Node Graph Studio Ledger
CREATE TABLE IF NOT EXISTS image_generations (
    job_id          TEXT PRIMARY KEY,
    prompt          TEXT NOT NULL,
    expanded_prompt TEXT NOT NULL DEFAULT '',
    negative_prompt TEXT NOT NULL DEFAULT '',
    model_path      TEXT NOT NULL,
    lora_path       TEXT,
    lora_scale      REAL NOT NULL DEFAULT 1.0,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    steps           INTEGER NOT NULL,
    cfg_scale       REAL NOT NULL,
    seed            INTEGER NOT NULL,
    sampler         TEXT NOT NULL,
    backend         TEXT NOT NULL,
    total_ms        REAL NOT NULL,
    ms_per_step     REAL NOT NULL,
    output_png_path TEXT NOT NULL,
    workflow_json   TEXT NOT NULL DEFAULT '{}',
    created_at_ms   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_img_gen_created ON image_generations(created_at_ms DESC);

-- 8. Recurring & Time-Windowed Scheduled Agent Tasks
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    task_id          TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    preset_kind      TEXT NOT NULL,
    cron_or_interval TEXT NOT NULL,
    prompt_payload   TEXT NOT NULL DEFAULT '',
    enabled          INTEGER NOT NULL DEFAULT 1,
    last_run_at      INTEGER,
    next_run_at      INTEGER NOT NULL,
    last_status      TEXT,
    budget_limit     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_due
    ON scheduled_tasks(enabled, next_run_at);

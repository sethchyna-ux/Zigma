//! Recurring and time-windowed agent task scheduler with SQLite persistence,
//! Denial-of-Wallet budget & circuit-breaker gating, cryptographic FlightRecorder
//! audit logging, built-in operational presets, and closed-loop learning into
//! ContinuousLearningEngine & auto-distilled SKILL.md playbooks.

use crate::agent::learning::{CapabilityScorecard, ContinuousLearningEngine, RecordEpisodeInput};
use crate::agent::watchdog::{evaluate_telemetry_window, run_preflight_check, PreflightConfig};
use crate::compute::auto_fit::{
    AutoFitEngine, DiffusionPipelineSpec, DiskOffloadSpec, HostRamSpec,
};
use crate::compute::buffer_accounting::{GpuDevice, ModelSpec};
use crate::compute::interconnect::{InterconnectTopology, InterconnectType};
use crate::compute::planner::MultiGpuPlanner;
use crate::compute::split_mode::SplitMode;
use crate::db::{now_ms, ScheduledTaskRow, ZirconDb};
use crate::evaluation::engine::DeterministicTrajectoryEvaluator;
use crate::evaluation::types::{
    CandidateTrajectory, CognitivePhase, EvaluationConstraints, ExpectedStep, FinalAssertions,
    GoldenTrajectory, InitialContext, ObservedStep, RubricDimension, RubricsSpec,
};
use crate::governance::budget::{BudgetError, CostBudget, IterationBudget, TokenBudget};
use crate::governance::circuit_breaker::{
    CircuitBreakerConfig, CircuitBreakerError, DenialOfWalletCircuitBreaker,
};
use crate::governance::drift::{PersonaVector, SpiritProfile};
use crate::governance::flight_recorder::{ComplianceMetadata, FlightRecorder, ToolExecutionLog};
use crate::security::crypto::AuditSigner;
use crate::security::privacy::{MaskingStrategy, PrivacyFilter};
use crate::training::checkpoint::CheckpointManager;
use crate::training::dataset::{try_file_identity, BinaryDatasetMeta, DatasetManager};
use crate::training::run_registry::discover_runs;
use crate::training::write_file_atomic;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Errors returned by schedule parsing, governance gating, persistence, or preset dispatch.
#[derive(Debug, Error)]
pub enum SchedulerError {
    #[error("Invalid schedule expression: {0}")]
    InvalidSchedule(String),
    #[error("Unknown scheduled preset kind: '{0}'")]
    UnknownPreset(String),
    #[error("Scheduler database error: {0}")]
    Database(String),
    #[error("Budget violation: {0}")]
    BudgetViolation(#[from] BudgetError),
    #[error("Circuit breaker blocked execution: {0}")]
    CircuitBreaker(#[from] CircuitBreakerError),
    #[error("Preset execution failed: {0}")]
    PresetExecution(String),
    #[error("Internal scheduler lock poisoned")]
    LockPoisoned,
}

/// Built-in operational presets supported by the Zigma scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduledPresetKind {
    ClusterProbeAndPlan,
    GovernanceDriftAudit,
    NightShiftTrainingWindow,
    DatasetHygieneAndPiiScrub,
    GoldenTrajectoryEval,
    CustomPrompt,
}

impl ScheduledPresetKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ClusterProbeAndPlan => "cluster_probe_and_plan",
            Self::GovernanceDriftAudit => "governance_drift_audit",
            Self::NightShiftTrainingWindow => "night_shift_training_window",
            Self::DatasetHygieneAndPiiScrub => "dataset_hygiene_and_pii_scrub",
            Self::GoldenTrajectoryEval => "golden_trajectory_eval",
            Self::CustomPrompt => "custom_prompt",
        }
    }

    /// Tools exercised by this preset, recorded into continuous learning telemetry.
    pub fn tool_names(&self) -> Vec<String> {
        match self {
            Self::ClusterProbeAndPlan => vec![
                "compute::multi_gpu_planner".into(),
                "compute::auto_fit".into(),
                "agent::watchdog".into(),
            ],
            Self::GovernanceDriftAudit => vec![
                "governance::drift".into(),
                "governance::flight_recorder".into(),
                "security::crypto".into(),
            ],
            Self::NightShiftTrainingWindow => vec![
                "training::checkpoint".into(),
                "training::run_registry".into(),
            ],
            Self::DatasetHygieneAndPiiScrub => {
                vec!["training::dataset".into(), "security::privacy".into()]
            }
            Self::GoldenTrajectoryEval => vec!["evaluation::deterministic_trajectory".into()],
            Self::CustomPrompt => vec!["agent::continuous_learning".into()],
        }
    }

    /// Canonical learned skill identifier associated with this preset.
    pub fn default_skill_id(&self) -> &'static str {
        match self {
            Self::ClusterProbeAndPlan => "learned-cluster-probe",
            Self::GovernanceDriftAudit => "learned-governance-audit",
            Self::NightShiftTrainingWindow => "learned-night-shift",
            Self::DatasetHygieneAndPiiScrub => "learned-dataset-hygiene",
            Self::GoldenTrajectoryEval => "learned-trajectory-eval",
            Self::CustomPrompt => "learned-custom-tasks",
        }
    }

    /// Parses either `snake_case` or `PascalCase` preset names.
    pub fn parse(raw: &str) -> Result<Self, SchedulerError> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "cluster_probe_and_plan" | "clusterprobeandplan" => Ok(Self::ClusterProbeAndPlan),
            "governance_drift_audit" | "governancedriftaudit" => Ok(Self::GovernanceDriftAudit),
            "night_shift_training_window" | "nightshifttrainingwindow" => {
                Ok(Self::NightShiftTrainingWindow)
            }
            "dataset_hygiene_and_pii_scrub" | "datasethygieneandpiiscrub" => {
                Ok(Self::DatasetHygieneAndPiiScrub)
            }
            "golden_trajectory_eval" | "goldentrajectoryeval" => Ok(Self::GoldenTrajectoryEval),
            "custom_prompt" | "customprompt" | "custom" => Ok(Self::CustomPrompt),
            _ => Err(SchedulerError::UnknownPreset(raw.to_string())),
        }
    }
}

/// Daily UTC active time window (e.g. `22:00-06:00` overnight or `09:00-17:00` daytime).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeWindow {
    /// Start minute of UTC day (`0..1440`).
    pub start_minute: u16,
    /// End minute of UTC day (`0..1440`). If `end_minute < start_minute`, wraps past midnight.
    pub end_minute: u16,
    /// Poll cadence in milliseconds for checking window transitions.
    pub poll_interval_ms: i64,
}

impl TimeWindow {
    pub fn new(
        start_minute: u16,
        end_minute: u16,
        poll_interval_ms: i64,
    ) -> Result<Self, SchedulerError> {
        if start_minute >= 1440 || end_minute >= 1440 {
            return Err(SchedulerError::InvalidSchedule(
                "time window minutes must be in 0..1440".into(),
            ));
        }
        if start_minute == end_minute {
            return Err(SchedulerError::InvalidSchedule(
                "time window start and end cannot be identical".into(),
            ));
        }
        if poll_interval_ms < 1_000 {
            return Err(SchedulerError::InvalidSchedule(
                "time window poll interval must be >= 1s".into(),
            ));
        }
        Ok(Self {
            start_minute,
            end_minute,
            poll_interval_ms,
        })
    }

    /// Returns true if `unix_ms` falls within this daily UTC time window `[start, end)`.
    pub fn is_active_at(&self, unix_ms: i64) -> bool {
        let secs_in_day = unix_ms.div_euclid(1_000).rem_euclid(86_400);
        let minute_of_day = (secs_in_day / 60) as u16;
        if self.start_minute < self.end_minute {
            minute_of_day >= self.start_minute && minute_of_day < self.end_minute
        } else {
            minute_of_day >= self.start_minute || minute_of_day < self.end_minute
        }
    }

    /// Returns the remaining minutes until this window closes if active at `unix_ms`, or `None` if outside.
    pub fn minutes_until_close_at(&self, unix_ms: i64) -> Option<u16> {
        if !self.is_active_at(unix_ms) {
            return None;
        }
        let secs_in_day = unix_ms.div_euclid(1_000).rem_euclid(86_400);
        let minute_of_day = (secs_in_day / 60) as u16;
        if self.start_minute < self.end_minute {
            Some(self.end_minute.saturating_sub(minute_of_day))
        } else if minute_of_day >= self.start_minute {
            Some((1440 - minute_of_day).saturating_add(self.end_minute))
        } else {
            Some(self.end_minute.saturating_sub(minute_of_day))
        }
    }

    pub fn next_fire_after(&self, after_ms: i64) -> i64 {
        after_ms.saturating_add(self.poll_interval_ms)
    }
}

/// Parsed recurrence or time-window schedule expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleSpec {
    /// Fixed repeating interval in milliseconds (`every:30s`, `every:5m`, `interval:60`, `1h`).
    Interval { every_ms: i64 },
    /// Standard 5-field UTC cron expression (`min hour dom mon dow`).
    Cron(ParsedCron),
    /// Daily UTC time window (`window:22:00-06:00` or `window:22:00-06:00@15m`).
    Window(TimeWindow),
}

impl ScheduleSpec {
    pub fn parse(raw: &str) -> Result<Self, SchedulerError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(SchedulerError::InvalidSchedule(
                "schedule expression cannot be empty".into(),
            ));
        }

        if let Some(rest) = trimmed
            .strip_prefix("window:")
            .or_else(|| trimmed.strip_prefix("WINDOW:"))
        {
            return parse_time_window(rest.trim()).map(Self::Window);
        }

        if let Some(rest) = trimmed
            .strip_prefix("every:")
            .or_else(|| trimmed.strip_prefix("EVERY:"))
            .or_else(|| trimmed.strip_prefix("interval:"))
            .or_else(|| trimmed.strip_prefix("INTERVAL:"))
        {
            let every_ms = parse_duration_ms(rest.trim())?;
            return Ok(Self::Interval { every_ms });
        }

        let field_count = trimmed.split_whitespace().count();
        if field_count == 5 {
            return ParsedCron::parse(trimmed).map(Self::Cron);
        }

        if field_count == 1 {
            if let Ok(every_ms) = parse_duration_ms(trimmed) {
                return Ok(Self::Interval { every_ms });
            }
        }

        Err(SchedulerError::InvalidSchedule(format!(
            "unrecognized schedule '{trimmed}' (expected 'every:<N><s|m|h|d>', 'window:HH:MM-HH:MM[@<interval>]', or 5-field UTC cron)"
        )))
    }

    /// Computes the next UTC fire timestamp in milliseconds strictly after `after_ms`.
    pub fn next_run_after(&self, after_ms: i64) -> Result<i64, SchedulerError> {
        match self {
            Self::Interval { every_ms } => Ok(after_ms.saturating_add(*every_ms)),
            Self::Window(win) => Ok(win.next_fire_after(after_ms)),
            Self::Cron(cron) => cron.next_fire_after(after_ms),
        }
    }

    pub fn time_window(&self) -> Option<TimeWindow> {
        match self {
            Self::Window(w) => Some(*w),
            _ => None,
        }
    }
}

fn parse_duration_ms(raw: &str) -> Result<i64, SchedulerError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SchedulerError::InvalidSchedule(
            "duration cannot be empty".into(),
        ));
    }
    let (num_part, unit_mult_ms): (&str, i64) = if let Some(v) = trimmed.strip_suffix("ms") {
        (v, 1)
    } else if let Some(v) = trimmed.strip_suffix('s') {
        (v, 1_000)
    } else if let Some(v) = trimmed.strip_suffix('m') {
        (v, 60_000)
    } else if let Some(v) = trimmed.strip_suffix('h') {
        (v, 3_600_000)
    } else if let Some(v) = trimmed.strip_suffix('d') {
        (v, 86_400_000)
    } else {
        (trimmed, 1_000)
    };

    let qty = num_part.trim().parse::<i64>().map_err(|_| {
        SchedulerError::InvalidSchedule(format!("invalid duration value '{trimmed}'"))
    })?;
    if qty <= 0 {
        return Err(SchedulerError::InvalidSchedule(format!(
            "duration must be positive, got '{trimmed}'"
        )));
    }
    let ms = qty.checked_mul(unit_mult_ms).ok_or_else(|| {
        SchedulerError::InvalidSchedule(format!("duration overflow in '{trimmed}'"))
    })?;
    if ms < 1_000 {
        return Err(SchedulerError::InvalidSchedule(format!(
            "interval must be at least 1s, got '{trimmed}'"
        )));
    }
    Ok(ms)
}

fn parse_hhmm(raw: &str) -> Result<u16, SchedulerError> {
    let (h_str, m_str) = raw.trim().split_once(':').ok_or_else(|| {
        SchedulerError::InvalidSchedule(format!("expected HH:MM timestamp, got '{raw}'"))
    })?;
    let hour = h_str
        .parse::<u16>()
        .map_err(|_| SchedulerError::InvalidSchedule(format!("invalid hour in '{raw}'")))?;
    let minute = m_str
        .parse::<u16>()
        .map_err(|_| SchedulerError::InvalidSchedule(format!("invalid minute in '{raw}'")))?;
    if hour > 23 || minute > 59 {
        return Err(SchedulerError::InvalidSchedule(format!(
            "HH:MM out of range in '{raw}'"
        )));
    }
    Ok(hour * 60 + minute)
}

/// Estimates prompt/payload token footprint for pre-dispatch budget checks and status reporting.
pub fn estimate_payload_tokens(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    chars.div_ceil(4).max(1)
}

/// Validates an optional `--window HH:MM-HH:MM` alongside a `--cadence` expression.
/// If `cadence` is an interval and `window` is given, combines them as `window:<HH:MM-HH:MM>@<interval>`.
/// Otherwise validates both independently and returns `(canonical_cadence, validated_window)`.
pub fn compose_windowed_cadence(
    cadence: &str,
    window: Option<&str>,
) -> Result<(String, Option<String>), SchedulerError> {
    let parsed_cadence = ScheduleSpec::parse(cadence)?;
    let Some(raw_win) = window.map(str::trim).filter(|w| !w.is_empty()) else {
        return Ok((cadence.trim().to_string(), None));
    };
    let clean_win = raw_win
        .strip_prefix("window:")
        .or_else(|| raw_win.strip_prefix("WINDOW:"))
        .unwrap_or(raw_win)
        .trim();
    let _ = parse_time_window(clean_win)?;
    match parsed_cadence {
        ScheduleSpec::Interval { .. } => {
            let interval_part = cadence
                .trim()
                .strip_prefix("every:")
                .or_else(|| cadence.trim().strip_prefix("EVERY:"))
                .or_else(|| cadence.trim().strip_prefix("interval:"))
                .or_else(|| cadence.trim().strip_prefix("INTERVAL:"))
                .unwrap_or(cadence.trim());
            let combined = format!("window:{clean_win}@{interval_part}");
            let _ = ScheduleSpec::parse(&combined)?;
            Ok((combined, Some(clean_win.to_string())))
        }
        ScheduleSpec::Window(_) | ScheduleSpec::Cron(_) => {
            Ok((cadence.trim().to_string(), Some(clean_win.to_string())))
        }
    }
}

fn parse_time_window(raw: &str) -> Result<TimeWindow, SchedulerError> {
    let (range_part, poll_interval_ms) = if let Some((lhs, rhs)) = raw.split_once('@') {
        (lhs.trim(), parse_duration_ms(rhs.trim())?)
    } else {
        (raw.trim(), 15 * 60 * 1_000)
    };
    let (start_str, end_str) = range_part.split_once('-').ok_or_else(|| {
        SchedulerError::InvalidSchedule(format!(
            "time window must be HH:MM-HH:MM, got '{range_part}'"
        ))
    })?;
    let start_min = parse_hhmm(start_str)?;
    let end_min = parse_hhmm(end_str)?;
    TimeWindow::new(start_min, end_min, poll_interval_ms)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CronField {
    allowed: Vec<bool>,
    min_val: u32,
}

impl CronField {
    fn parse(token: &str, min_val: u32, max_val: u32) -> Result<Self, SchedulerError> {
        let span = (max_val - min_val + 1) as usize;
        let mut allowed = vec![false; span];
        for part in token.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err(SchedulerError::InvalidSchedule(format!(
                    "empty cron segment in '{token}'"
                )));
            }
            let (range_part, step) = if let Some((lhs, rhs)) = part.split_once('/') {
                let step = rhs.parse::<u32>().map_err(|_| {
                    SchedulerError::InvalidSchedule(format!("invalid cron step '{rhs}'"))
                })?;
                if step == 0 {
                    return Err(SchedulerError::InvalidSchedule(
                        "cron step must be >= 1".into(),
                    ));
                }
                (lhs, step)
            } else {
                (part, 1)
            };

            let (start, end) = if range_part == "*" {
                (min_val, max_val)
            } else if let Some((a, b)) = range_part.split_once('-') {
                let sa = a.parse::<u32>().map_err(|_| {
                    SchedulerError::InvalidSchedule(format!("invalid cron value '{a}'"))
                })?;
                let sb = b.parse::<u32>().map_err(|_| {
                    SchedulerError::InvalidSchedule(format!("invalid cron value '{b}'"))
                })?;
                if sa < min_val || sb > max_val || sa > sb {
                    return Err(SchedulerError::InvalidSchedule(format!(
                        "cron range '{range_part}' out of bounds ({min_val}..={max_val})"
                    )));
                }
                (sa, sb)
            } else {
                let val = range_part.parse::<u32>().map_err(|_| {
                    SchedulerError::InvalidSchedule(format!("invalid cron value '{range_part}'"))
                })?;
                if val < min_val || val > max_val {
                    return Err(SchedulerError::InvalidSchedule(format!(
                        "cron value {val} out of bounds ({min_val}..={max_val})"
                    )));
                }
                let hi = if part.contains('/') { max_val } else { val };
                (val, hi)
            };

            let mut cur = start;
            while cur <= end {
                allowed[(cur - min_val) as usize] = true;
                cur = cur.saturating_add(step);
            }
        }
        Ok(Self { allowed, min_val })
    }

    fn matches(&self, value: u32) -> bool {
        if value < self.min_val {
            return false;
        }
        self.allowed
            .get((value - self.min_val) as usize)
            .copied()
            .unwrap_or(false)
    }
}

/// Parsed 5-field UTC cron expression (`min hour dom mon dow`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCron {
    minute: CronField,
    hour: CronField,
    dom: CronField,
    month: CronField,
    dow: CronField,
}

impl ParsedCron {
    pub fn parse(expr: &str) -> Result<Self, SchedulerError> {
        let fields: Vec<&str> = expr.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(SchedulerError::InvalidSchedule(format!(
                "cron expression must have 5 fields (min hour dom mon dow), got {}",
                fields.len()
            )));
        }
        Ok(Self {
            minute: CronField::parse(fields[0], 0, 59)?,
            hour: CronField::parse(fields[1], 0, 23)?,
            dom: CronField::parse(fields[2], 1, 31)?,
            month: CronField::parse(fields[3], 1, 12)?,
            dow: CronField::parse(fields[4], 0, 7)?,
        })
    }

    fn matches_unix_minute(&self, unix_min: i64) -> bool {
        let secs = unix_min.saturating_mul(60);
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        let minute = ((rem % 3_600) / 60) as u32;
        let hour = (rem / 3_600) as u32;
        let (_year, month, dom, dow) = civil_from_days(days);
        let dow_match = self.dow.matches(dow) || (dow == 0 && self.dow.matches(7));
        self.minute.matches(minute)
            && self.hour.matches(hour)
            && self.dom.matches(dom)
            && self.month.matches(month)
            && dow_match
    }

    /// Computes next UTC fire timestamp in ms strictly after `after_ms`.
    pub fn next_fire_after(&self, after_ms: i64) -> Result<i64, SchedulerError> {
        let start_min = after_ms.div_euclid(60_000).saturating_add(1);
        for offset in 0..527_040i64 {
            let candidate_min = start_min.saturating_add(offset);
            if self.matches_unix_minute(candidate_min) {
                return Ok(candidate_min.saturating_mul(60_000));
            }
        }
        Err(SchedulerError::InvalidSchedule(
            "no matching UTC cron slot found within 366 days".into(),
        ))
    }
}

/// Formats a Unix millisecond timestamp as `YYYY-MM-DD HH:MM:SSZ` (UTC) without external crates.
pub fn format_utc_timestamp_ms(ms: i64) -> String {
    let secs = ms.div_euclid(1_000);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day, _dow) = civil_from_days(days);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}Z")
}

/// Howard Hinnant's civil-from-days algorithm (UTC).
/// Returns `(year, month 1..=12, day 1..=31, dow 0=Sun..=6=Sat)`.
fn civil_from_days(z: i64) -> (i64, u32, u32, u32) {
    let dow = (z + 4).rem_euclid(7) as u32;
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m as u32, d as u32, dow)
}

/// Configuration for [`SchedulerRunner`].
#[derive(Debug, Clone)]
pub struct SchedulerRunnerConfig {
    pub workspace_root: PathBuf,
    pub db_path: PathBuf,
    pub poll_interval: Duration,
    pub default_max_tokens: u64,
    pub default_max_cost_micros: u64,
    pub max_iterations_per_task: u32,
    pub consecutive_failure_threshold: u32,
    pub execution_timeout: Option<Duration>,
    pub audit_signer_key: Option<Vec<u8>>,
    /// Automatically record task/job outcomes (tools, skills, what worked/failed) into ContinuousLearningEngine.
    pub learn_from_jobs: bool,
}

impl SchedulerRunnerConfig {
    pub fn for_workspace(workspace_root: PathBuf) -> Self {
        let db_path = workspace_root.join(".zigma").join("zircon.db");
        Self {
            workspace_root,
            db_path,
            poll_interval: Duration::from_secs(1),
            default_max_tokens: 50_000,
            default_max_cost_micros: 500_000,
            max_iterations_per_task: 100,
            consecutive_failure_threshold: 3,
            // Persistent per-task circuit breakers span recurring runs across app uptime,
            // so do not arm a single process-lifetime wall-clock timeout from first dispatch.
            execution_timeout: None,
            audit_signer_key: None,
            learn_from_jobs: true,
        }
    }
}

/// Dispatch outcome for one scheduled task execution attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskDispatchOutcome {
    Executed,
    GatedByBudget,
    GatedByCircuitBreaker,
    Failed,
}

/// Structured execution summary returned per dispatched task and logged to [`FlightRecorder`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskExecutionSummary {
    pub task_id: String,
    pub name: String,
    pub preset_kind: String,
    pub outcome: TaskDispatchOutcome,
    pub status_label: String,
    pub details: serde_json::Value,
    pub duration_ms: u64,
    pub next_run_at: i64,
    pub enabled: bool,
    pub flight_record_id: Option<String>,
    pub learned_episode_id: Option<String>,
}

/// Summary of closed-loop learning synthesized across scheduled tasks, training jobs, tools, and skills.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobLearningSummary {
    pub episodes_analyzed: usize,
    pub tool_scorecards: Vec<CapabilityScorecard>,
    pub skill_scorecards: Vec<CapabilityScorecard>,
    pub distilled_skill_path: Option<PathBuf>,
}

struct TaskGovernanceState {
    budget_limit: u64,
    token_budget: TokenBudget,
    cost_budget: CostBudget,
    iteration_budget: IterationBudget,
    circuit_breaker: DenialOfWalletCircuitBreaker,
}

impl TaskGovernanceState {
    fn new(task: &ScheduledTaskRow, cfg: &SchedulerRunnerConfig) -> Self {
        let max_tokens = if task.budget_limit > 0 {
            Some(task.budget_limit)
        } else {
            Some(cfg.default_max_tokens)
        };
        let max_cost_micros = if task.budget_limit > 0 {
            Some(task.budget_limit.saturating_mul(20))
        } else {
            Some(cfg.default_max_cost_micros)
        };
        let cb_cfg = CircuitBreakerConfig {
            task_id: task.task_id.clone(),
            max_iterations: cfg.max_iterations_per_task.max(1),
            max_tokens,
            max_cost_micros,
            prompt_cost_micro_per_1k: 3_000,
            completion_cost_micro_per_1k: 15_000,
            consecutive_failure_threshold: cfg.consecutive_failure_threshold.max(1),
            execution_timeout: cfg.execution_timeout,
        };
        Self {
            budget_limit: task.budget_limit,
            token_budget: TokenBudget::new(max_tokens),
            cost_budget: CostBudget::new(3_000, 15_000, max_cost_micros),
            iteration_budget: IterationBudget::new(cfg.max_iterations_per_task.max(1)),
            circuit_breaker: DenialOfWalletCircuitBreaker::new(cb_cfg),
        }
    }
}

/// Non-blocking scheduler runner coordinating SQLite-backed scheduled tasks with
/// governance budget/circuit-breaker enforcement, FlightRecorder audit logging,
/// and closed-loop tool/skill learning.
pub struct SchedulerRunner {
    config: SchedulerRunnerConfig,
    flight_recorder: Arc<FlightRecorder>,
    learning_engine: ContinuousLearningEngine,
    governance_states: Arc<Mutex<HashMap<String, TaskGovernanceState>>>,
}

impl SchedulerRunner {
    pub fn new(config: SchedulerRunnerConfig, flight_recorder: Arc<FlightRecorder>) -> Self {
        let learning_engine = ContinuousLearningEngine::new(config.workspace_root.join(".zigma"));
        Self {
            config,
            flight_recorder,
            learning_engine,
            governance_states: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn flight_recorder(&self) -> Arc<FlightRecorder> {
        Arc::clone(&self.flight_recorder)
    }

    pub fn learning_engine(&self) -> &ContinuousLearningEngine {
        &self.learning_engine
    }

    /// Registers or updates a scheduled task in SQLite after validating its preset and schedule.
    pub fn register_task(
        &self,
        task_id: impl Into<String>,
        name: impl Into<String>,
        preset: ScheduledPresetKind,
        cron_or_interval: impl Into<String>,
        prompt_payload: impl Into<String>,
        budget_limit: u64,
        now_ms_val: i64,
    ) -> Result<ScheduledTaskRow, SchedulerError> {
        let schedule_str = cron_or_interval.into();
        let parsed = ScheduleSpec::parse(&schedule_str)?;
        let next_run_at = parsed.next_run_after(now_ms_val)?;
        let row = ScheduledTaskRow {
            task_id: task_id.into(),
            name: name.into(),
            preset_kind: preset.as_str().to_string(),
            cron_or_interval: schedule_str,
            prompt_payload: prompt_payload.into(),
            enabled: true,
            last_run_at: None,
            next_run_at,
            last_status: Some("scheduled".into()),
            budget_limit,
        };
        let db = ZirconDb::open(&self.config.db_path)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        db.upsert_scheduled_task(&row)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        Ok(row)
    }

    /// Manually trips a task's circuit breaker (e.g. operator emergency stop or test hook).
    pub fn trip_task_circuit_breaker(
        &self,
        task: &ScheduledTaskRow,
        reason: impl Into<String>,
    ) -> Result<(), SchedulerError> {
        let mut guard = self
            .governance_states
            .lock()
            .map_err(|_| SchedulerError::LockPoisoned)?;
        let state = guard
            .entry(task.task_id.clone())
            .or_insert_with(|| TaskGovernanceState::new(task, &self.config));
        let _ = state.circuit_breaker.trip(
            reason.into(),
            "scheduler_external_trip",
            "Scheduled task halted by circuit breaker",
            "Inspect failure diagnostics and reset breaker before re-enabling",
        );
        Ok(())
    }

    /// Resets a task's circuit breaker to `Closed` and clears its consecutive failure counter.
    pub fn reset_task_circuit_breaker(&self, task_id: &str) -> Result<(), SchedulerError> {
        let mut guard = self
            .governance_states
            .lock()
            .map_err(|_| SchedulerError::LockPoisoned)?;
        if let Some(state) = guard.get_mut(task_id) {
            state.circuit_breaker.reset();
        }
        Ok(())
    }

    /// Aggregates what worked and what didn't across recorded task/job episodes, computes
    /// per-tool and per-skill reliability scorecards, and distills a validated `SKILL.md`
    /// playbook under `.zigma/skills/<skill_id>/SKILL.md`.
    pub fn distill_lessons_to_skill(
        &self,
        skill_id: &str,
        trigger: &str,
    ) -> Result<JobLearningSummary, SchedulerError> {
        let episodes = self.learning_engine.load_episodes();
        let (tool_scorecards, skill_scorecards) =
            self.learning_engine.compute_tool_and_skill_scorecards();
        let distilled_skill_path = if episodes.is_empty() {
            None
        } else {
            let path = self
                .learning_engine
                .distill_learned_skill(skill_id, trigger, None)
                .map_err(SchedulerError::PresetExecution)?;
            Some(path)
        };
        Ok(JobLearningSummary {
            episodes_analyzed: episodes.len(),
            tool_scorecards,
            skill_scorecards,
            distilled_skill_path,
        })
    }

    /// Spawns a non-blocking Tokio background task loop that checks due scheduled tasks
    /// at `config.poll_interval` and offloads each tick via `tokio::task::spawn_blocking`.
    pub fn spawn(self: Arc<Self>, cancel: Arc<AtomicBool>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(self.config.poll_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                ticker.tick().await;
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let runner = Arc::clone(&self);
                let tick_now = now_ms();
                let res = tokio::task::spawn_blocking(move || runner.tick_once(tick_now)).await;
                if let Ok(Err(err)) = res {
                    tracing::warn!(error = %err, "SchedulerRunner tick failed");
                }
            }
        })
    }

    /// Synchronously polls SQLite for due scheduled tasks at `now_ms`, enforces governance
    /// budget and circuit-breaker gates before dispatch, runs matching presets, persists
    /// state transitions, records FlightRecorder frames, and learns from outcomes.
    pub fn tick_once(&self, now_ms_val: i64) -> Result<Vec<TaskExecutionSummary>, SchedulerError> {
        let db = ZirconDb::open(&self.config.db_path)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        let due_tasks = db
            .list_due_scheduled_tasks(now_ms_val)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        let mut summaries = Vec::with_capacity(due_tasks.len());
        for task in due_tasks {
            summaries.push(self.dispatch_single_task(&db, &task, now_ms_val)?);
        }
        Ok(summaries)
    }

    /// Immediately dispatches one persisted scheduled task by `task_id` regardless of its
    /// `next_run_at` timestamp (for manual verification / `run-now`), enforcing all budget,
    /// circuit-breaker, FlightRecorder, and continuous-learning hooks.
    pub fn run_task_now(
        &self,
        task_id: &str,
        now_ms_val: i64,
    ) -> Result<TaskExecutionSummary, SchedulerError> {
        let db = ZirconDb::open(&self.config.db_path)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        let Some(task) = db
            .get_scheduled_task(task_id)
            .map_err(|e| SchedulerError::Database(e.to_string()))?
        else {
            return Err(SchedulerError::PresetExecution(format!(
                "scheduled task '{task_id}' not found"
            )));
        };
        self.dispatch_single_task(&db, &task, now_ms_val)
    }

    /// Idempotently seeds the 5 recommended default operational schedules:
    /// 1. 15m cluster health probe & placement plan
    /// 2. Hourly FlightRecorder & governance drift audit
    /// 3. Nightly pausable training window (`22:00-06:00 UTC` polled every 15m)
    /// 4. Daily dataset PII & corpus/vision hygiene audit (`02:00 UTC`)
    /// 5. Nightly `GT-001..GT-004` sandbox golden-trajectory evaluation (`03:00 UTC`)
    pub fn seed_default_tasks(
        &self,
        now_ms_val: i64,
    ) -> Result<Vec<ScheduledTaskRow>, SchedulerError> {
        let specs: [(
            &str,
            &str,
            ScheduledPresetKind,
            &str,
            serde_json::Value,
            u64,
        ); 5] = [
            (
                "default_cluster_probe",
                "15m Cluster Health Probe & Plan",
                ScheduledPresetKind::ClusterProbeAndPlan,
                "every:15m",
                serde_json::json!({
                    "split_mode": "layer",
                    "run_kind": "text",
                    "plan_path": "plans/model_plan.json",
                    "vram_shift_threshold_pct": 10.0
                }),
                50_000,
            ),
            (
                "default_governance_audit",
                "Hourly FlightRecorder & Drift Audit",
                ScheduledPresetKind::GovernanceDriftAudit,
                "0 * * * *",
                serde_json::json!({
                    "drift_tolerance": 0.20,
                    "audit_window_secs": 3600,
                    "mcp_timeout_trip_threshold": 3
                }),
                50_000,
            ),
            (
                "default_night_shift_training",
                "Nightly Pausable Training Window",
                ScheduledPresetKind::NightShiftTrainingWindow,
                "window:22:00-06:00@15m",
                serde_json::json!({
                    "checkpoint_dir": "checkpoints",
                    "pre_close_buffer_mins": 15
                }),
                100_000,
            ),
            (
                "default_dataset_hygiene",
                "Daily Dataset PII & Vision Audit",
                ScheduledPresetKind::DatasetHygieneAndPiiScrub,
                "0 2 * * *",
                serde_json::json!({
                    "dataset_dir": "data",
                    "vision_dirs": ["data/vision", "data/video", "data/lora"],
                    "masking_strategy": "redact"
                }),
                75_000,
            ),
            (
                "default_golden_eval",
                "Nightly GT-001..GT-004 Sandbox Eval",
                ScheduledPresetKind::GoldenTrajectoryEval,
                "0 3 * * *",
                serde_json::json!({
                    "suite": "GT-001..GT-004",
                    "golden_dir": "evals/golden_trajectories",
                    "rubrics_path": "evals/rubrics/rubrics_spec.json",
                    "secret_scan_gate": true
                }),
                75_000,
            ),
        ];

        let mut seeded = Vec::with_capacity(specs.len());
        for (id, name, preset, cadence, payload, budget) in specs {
            let row = self.register_task(
                id,
                name,
                preset,
                cadence,
                payload.to_string(),
                budget,
                now_ms_val,
            )?;
            seeded.push(row);
        }
        Ok(seeded)
    }

    fn dispatch_single_task(
        &self,
        db: &ZirconDb,
        task: &ScheduledTaskRow,
        now_ms_val: i64,
    ) -> Result<TaskExecutionSummary, SchedulerError> {
        let started = Instant::now();
        let schedule = ScheduleSpec::parse(&task.cron_or_interval);
        let parsed_preset = ScheduledPresetKind::parse(&task.preset_kind);
        let next_run_at = match &schedule {
            Ok(spec) => spec
                .next_run_after(now_ms_val)
                .unwrap_or_else(|_| now_ms_val.saturating_add(60_000)),
            Err(_) => now_ms_val.saturating_add(60_000),
        };

        // 1. Pre-dispatch governance gate: budget + Denial-of-Wallet circuit breaker
        let prompt_tokens = estimate_payload_tokens(&task.prompt_payload);
        let gate_result = self.check_governance_gate(task, prompt_tokens)?;
        if let Err((outcome, reason)) = gate_result {
            let duration_ms = started.elapsed().as_millis() as u64;
            let status_label = match outcome {
                TaskDispatchOutcome::GatedByBudget => format!("gated_budget: {reason}"),
                TaskDispatchOutcome::GatedByCircuitBreaker => {
                    format!("gated_circuit_breaker: {reason}")
                }
                _ => format!("gated: {reason}"),
            };
            let keep_enabled = false;
            db.record_scheduled_task_transition(
                &task.task_id,
                now_ms_val,
                next_run_at,
                &status_label,
                keep_enabled,
            )
            .map_err(|e| SchedulerError::Database(e.to_string()))?;

            let details = serde_json::json!({
                "gated": true,
                "reason": reason,
                "prompt_tokens_estimated": prompt_tokens,
                "budget_limit": task.budget_limit,
            });
            let flight_record_id = self.log_flight_record(
                task,
                "scheduler_gated",
                &status_label,
                &details,
                duration_ms,
                false,
            );
            let learned_episode_id =
                self.record_learning_episode(task, parsed_preset.ok(), &status_label, &details, 1);
            return Ok(TaskExecutionSummary {
                task_id: task.task_id.clone(),
                name: task.name.clone(),
                preset_kind: task.preset_kind.clone(),
                outcome,
                status_label,
                details,
                duration_ms,
                next_run_at,
                enabled: keep_enabled,
                flight_record_id,
                learned_episode_id,
            });
        }

        // 2. Validate preset and schedule before execution
        let preset_exec = match (&parsed_preset, &schedule) {
            (Ok(preset), Ok(spec)) => self.execute_preset(db, task, *preset, spec, now_ms_val),
            (Err(err), _) | (_, Err(err)) => Err(SchedulerError::PresetExecution(err.to_string())),
        };

        let duration_ms = started.elapsed().as_millis() as u64;

        // 3. Post-dispatch circuit-breaker accounting, SQLite transition, FlightRecorder, and learning
        match preset_exec {
            Ok((status_label, details)) => {
                let completion_tokens = estimate_payload_tokens(&details.to_string());
                self.record_post_success(&task.task_id, completion_tokens)?;
                db.record_scheduled_task_transition(
                    &task.task_id,
                    now_ms_val,
                    next_run_at,
                    &status_label,
                    true,
                )
                .map_err(|e| SchedulerError::Database(e.to_string()))?;
                let flight_record_id = self.log_flight_record(
                    task,
                    "scheduler_executed",
                    &status_label,
                    &details,
                    duration_ms,
                    true,
                );
                let tool_errors = usize::from(
                    status_label.starts_with("alert:") || status_label.starts_with("eval_failed:"),
                );
                let learned_episode_id = self.record_learning_episode(
                    task,
                    parsed_preset.ok(),
                    &status_label,
                    &details,
                    tool_errors,
                );
                Ok(TaskExecutionSummary {
                    task_id: task.task_id.clone(),
                    name: task.name.clone(),
                    preset_kind: task.preset_kind.clone(),
                    outcome: TaskDispatchOutcome::Executed,
                    status_label,
                    details,
                    duration_ms,
                    next_run_at,
                    enabled: true,
                    flight_record_id,
                    learned_episode_id,
                })
            }
            Err(err) => {
                let err_msg = err.to_string();
                let breaker_tripped = self.record_post_failure(&task.task_id, &err_msg)?;
                let status_label = if breaker_tripped {
                    format!("circuit_tripped: {err_msg}")
                } else {
                    format!("failed: {err_msg}")
                };
                let keep_enabled = !breaker_tripped;
                db.record_scheduled_task_transition(
                    &task.task_id,
                    now_ms_val,
                    next_run_at,
                    &status_label,
                    keep_enabled,
                )
                .map_err(|e| SchedulerError::Database(e.to_string()))?;
                let details = serde_json::json!({
                    "error": err_msg,
                    "circuit_breaker_tripped": breaker_tripped,
                });
                let flight_record_id = self.log_flight_record(
                    task,
                    "scheduler_failed",
                    &status_label,
                    &details,
                    duration_ms,
                    false,
                );
                let learned_episode_id = self.record_learning_episode(
                    task,
                    parsed_preset.ok(),
                    &status_label,
                    &details,
                    1,
                );
                Ok(TaskExecutionSummary {
                    task_id: task.task_id.clone(),
                    name: task.name.clone(),
                    preset_kind: task.preset_kind.clone(),
                    outcome: if breaker_tripped {
                        TaskDispatchOutcome::GatedByCircuitBreaker
                    } else {
                        TaskDispatchOutcome::Failed
                    },
                    status_label,
                    details,
                    duration_ms,
                    next_run_at,
                    enabled: keep_enabled,
                    flight_record_id,
                    learned_episode_id,
                })
            }
        }
    }

    fn record_learning_episode(
        &self,
        task: &ScheduledTaskRow,
        preset: Option<ScheduledPresetKind>,
        status_label: &str,
        details: &serde_json::Value,
        tool_errors: usize,
    ) -> Option<String> {
        if !self.config.learn_from_jobs {
            return None;
        }
        let tools_used = preset
            .map(|p| p.tool_names())
            .unwrap_or_else(|| vec![format!("scheduler::{}", task.preset_kind)]);
        let mut skills_used: Vec<String> = preset
            .map(|p| vec![p.default_skill_id().to_string()])
            .unwrap_or_default();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&task.prompt_payload) {
            if let Some(custom_skill) = val.get("skill_id").and_then(|v| v.as_str()) {
                if !custom_skill.trim().is_empty() {
                    skills_used.push(custom_skill.trim().to_string());
                }
            }
        }
        let explicit_lesson = if tool_errors > 0 {
            format!(
                "Scheduled job '{}' ({}) failed or gated: {}. Tools [{}] / skills [{}] need adjustment.",
                task.name,
                task.preset_kind,
                status_label,
                tools_used.join(", "),
                skills_used.join(", ")
            )
        } else {
            format!(
                "Scheduled job '{}' ({}) succeeded with {}: tools [{}] / skills [{}] verified.",
                task.name,
                task.preset_kind,
                status_label,
                tools_used.join(", "),
                skills_used.join(", ")
            )
        };
        self.learning_engine
            .record_episode(RecordEpisodeInput {
                task_kind: format!("scheduler::{}", task.preset_kind),
                user_prompt: format!(
                    "Scheduled task '{}' ({}) schedule={} payload={}",
                    task.name, task.preset_kind, task.cron_or_interval, task.prompt_payload
                ),
                assistant_response: format!("{status_label} | {details}"),
                tools_used,
                skills_used,
                tool_errors,
                explicit_lesson: Some(explicit_lesson),
            })
            .ok()
            .map(|ep| ep.id)
    }

    fn check_governance_gate(
        &self,
        task: &ScheduledTaskRow,
        prompt_tokens: u64,
    ) -> Result<Result<(), (TaskDispatchOutcome, String)>, SchedulerError> {
        let mut guard = self
            .governance_states
            .lock()
            .map_err(|_| SchedulerError::LockPoisoned)?;
        let state = guard
            .entry(task.task_id.clone())
            .or_insert_with(|| TaskGovernanceState::new(task, &self.config));

        if state.budget_limit != task.budget_limit && !state.circuit_breaker.is_tripped() {
            *state = TaskGovernanceState::new(task, &self.config);
        }

        if let Err(err) = state
            .circuit_breaker
            .check_pre_execution("scheduler_pre_dispatch")
        {
            return Ok(Err((
                TaskDispatchOutcome::GatedByCircuitBreaker,
                err.to_string(),
            )));
        }

        if let Err(err) = state.iteration_budget.increment() {
            let _ = state.circuit_breaker.trip(
                err.to_string(),
                "scheduler_pre_dispatch",
                "Iteration cap exceeded",
                "Reset task schedule or raise max_iterations_per_task",
            );
            return Ok(Err((TaskDispatchOutcome::GatedByBudget, err.to_string())));
        }

        if let Err(err) = state.token_budget.record_usage(prompt_tokens, 0) {
            let _ = state.circuit_breaker.trip(
                err.to_string(),
                "scheduler_pre_dispatch",
                "Token budget limit exceeded before dispatch",
                "Raise budget_limit or reduce prompt_payload size",
            );
            return Ok(Err((TaskDispatchOutcome::GatedByBudget, err.to_string())));
        }

        if let Err(err) = state.cost_budget.record_tokens(prompt_tokens, 0) {
            let _ = state.circuit_breaker.trip(
                err.to_string(),
                "scheduler_pre_dispatch",
                "Cost budget limit exceeded before dispatch",
                "Raise budget_limit or reduce scheduled frequency",
            );
            return Ok(Err((TaskDispatchOutcome::GatedByBudget, err.to_string())));
        }

        if let Err(err) = state
            .circuit_breaker
            .record_iteration("scheduler_pre_dispatch")
        {
            return Ok(Err((
                TaskDispatchOutcome::GatedByCircuitBreaker,
                err.to_string(),
            )));
        }

        if let Err(err) =
            state
                .circuit_breaker
                .record_tokens(prompt_tokens, 0, "scheduler_pre_dispatch")
        {
            return Ok(Err((TaskDispatchOutcome::GatedByBudget, err.to_string())));
        }

        Ok(Ok(()))
    }

    fn record_post_success(
        &self,
        task_id: &str,
        completion_tokens: u64,
    ) -> Result<(), SchedulerError> {
        let mut guard = self
            .governance_states
            .lock()
            .map_err(|_| SchedulerError::LockPoisoned)?;
        if let Some(state) = guard.get_mut(task_id) {
            let _ = state.token_budget.record_usage(0, completion_tokens);
            let _ = state.cost_budget.record_tokens(0, completion_tokens);
            let _ = state.circuit_breaker.record_tokens(
                0,
                completion_tokens,
                "scheduler_post_dispatch",
            );
            state.circuit_breaker.record_success();
        }
        Ok(())
    }

    fn record_post_failure(&self, task_id: &str, err_msg: &str) -> Result<bool, SchedulerError> {
        let mut guard = self
            .governance_states
            .lock()
            .map_err(|_| SchedulerError::LockPoisoned)?;
        if let Some(state) = guard.get_mut(task_id) {
            let tripped = state
                .circuit_breaker
                .record_failure(err_msg, "scheduler_execution")
                .is_err();
            return Ok(tripped);
        }
        Ok(false)
    }

    fn log_flight_record(
        &self,
        task: &ScheduledTaskRow,
        phase: &str,
        status_label: &str,
        details: &serde_json::Value,
        duration_ms: u64,
        success: bool,
    ) -> Option<String> {
        let tool_log = ToolExecutionLog {
            tool_name: format!("scheduler::{}", task.preset_kind),
            sanitized_arguments: serde_json::json!({
                "task_id": task.task_id,
                "name": task.name,
                "cron_or_interval": task.cron_or_interval,
                "budget_limit": task.budget_limit,
            }),
            sanitized_result: details.to_string(),
            execution_duration_ms: duration_ms,
            success,
        };
        let compliance = ComplianceMetadata {
            nist_airmf_category: "GOVERN-1.2 / MANAGE-2.2".into(),
            iso_42001_clause: "A.9.2 Scheduled Autonomous Monitoring".into(),
            eu_ai_act_article: "Article 12: Automated Execution Record-Keeping".into(),
        };
        self.flight_recorder
            .record_turn(
                &task.task_id,
                "zigma-scheduler",
                &format!("sched-{}", task.task_id),
                phase,
                &[format!("preset={}", task.preset_kind)],
                status_label,
                vec![tool_log],
                Vec::new(),
                Some(compliance),
            )
            .ok()
            .map(|frame| frame.record_id)
    }

    fn execute_preset(
        &self,
        db: &ZirconDb,
        task: &ScheduledTaskRow,
        preset: ScheduledPresetKind,
        schedule: &ScheduleSpec,
        now_ms_val: i64,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let payload: serde_json::Value = if task.prompt_payload.trim().is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str(&task.prompt_payload)
                .unwrap_or_else(|_| serde_json::json!({ "prompt": task.prompt_payload }))
        };

        match preset {
            ScheduledPresetKind::ClusterProbeAndPlan => {
                self.run_cluster_probe_and_plan(db, &payload)
            }
            ScheduledPresetKind::GovernanceDriftAudit => {
                self.run_governance_drift_audit(db, task, &payload)
            }
            ScheduledPresetKind::NightShiftTrainingWindow => {
                self.run_night_shift_training_window(db, schedule, &payload, now_ms_val)
            }
            ScheduledPresetKind::DatasetHygieneAndPiiScrub => {
                self.run_dataset_hygiene_and_pii_scrub(&payload)
            }
            ScheduledPresetKind::GoldenTrajectoryEval => self.run_golden_trajectory_eval(&payload),
            ScheduledPresetKind::CustomPrompt => self.run_custom_prompt(task, &payload),
        }
    }

    /// Preset 1: `ClusterProbeAndPlan` (`compute/auto_fit.rs`, `compute/planner.rs`, `agent/watchdog.rs`).
    /// Samples local hardware telemetry and any configured `zigma-node` RPC worker(s), diffs available
    /// VRAM/reachability against the cached execution plan, and writes an updated non-disruptive
    /// placement recommendation without interrupting active runs unless a node has faulted.
    fn run_cluster_probe_and_plan(
        &self,
        db: &ZirconDb,
        payload: &serde_json::Value,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let gib = 1024u64 * 1024 * 1024;
        let host = crate::host_stats::sample_cached();
        let local_cap = crate::training::detect_local_worker_capability();
        let local_ram_total = host.ram_total_bytes.max(16 * gib);
        let local_ram_free = host
            .ram_total_bytes
            .saturating_sub(host.ram_used_bytes)
            .max(4 * gib);
        let local_vram_total = if local_cap.vram_bytes > 0 {
            local_cap.vram_bytes
        } else {
            16 * gib
        };
        let local_vram_used = host.gpu.map(|g| g.vram_used_bytes).unwrap_or(0);
        let local_vram_free = if local_vram_used > 0 && local_vram_used < local_vram_total {
            local_vram_total.saturating_sub(local_vram_used).max(gib)
        } else {
            (local_vram_total * 3) / 4
        };
        let local_gpu_util = host.gpu.map(|g| g.util_percent).unwrap_or(0.0);

        // Gather remote worker endpoints from payload (or persisted workspace UI state when present).
        let mut remote_endpoints: Vec<String> = Vec::new();
        if !payload
            .get("skip_remote_probe")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            if let Some(ep) = payload.get("worker_endpoint").and_then(|v| v.as_str()) {
                let trimmed = ep.trim();
                if !trimmed.is_empty() {
                    remote_endpoints.push(trimmed.to_string());
                }
            }
            if let Some(arr) = payload.get("worker_endpoints").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(ep) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        if !remote_endpoints.iter().any(|e| e == ep) {
                            remote_endpoints.push(ep.to_string());
                        }
                    }
                }
            }
            if remote_endpoints.is_empty() {
                let ui_state_path = self.config.workspace_root.join(".zigma/zigma_ui_state.json");
                if let Ok(raw) = std::fs::read_to_string(&ui_state_path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(ep) = v.get("worker_endpoint").and_then(|e| e.as_str()) {
                            let trimmed = ep.trim();
                            if !trimmed.is_empty() {
                                remote_endpoints.push(trimmed.to_string());
                            }
                        }
                    }
                }
            }
        }

        let mut peer_reports = Vec::new();
        let mut faulted_peers = Vec::new();
        let mut devices = vec![GpuDevice::new(
            0,
            if cfg!(target_os = "macos") {
                "Local-Metal-Coordinator"
            } else {
                "Coordinator-GPU"
            },
            local_vram_total,
            local_vram_free,
        )
        .with_unified_memory(cfg!(target_os = "macos"))];

        for (idx, ep) in remote_endpoints.iter().enumerate() {
            let probe = probe_remote_worker_non_disruptive(ep);
            if probe.reachable {
                let total = probe.vram_total_bytes.max(8 * gib);
                let free = probe
                    .vram_total_bytes
                    .saturating_sub(probe.vram_used_bytes)
                    .max(gib)
                    .min(total);
                devices.push(GpuDevice::new(
                    idx + 1,
                    if probe.node_id.is_empty() {
                        format!("Worker-{}", idx + 1)
                    } else {
                        probe.node_id.clone()
                    },
                    total,
                    free,
                ));
            } else {
                faulted_peers.push(ep.clone());
            }
            peer_reports.push(serde_json::json!({
                "endpoint": ep,
                "reachable": probe.reachable,
                "node_id": probe.node_id,
                "backend": probe.backend,
                "vram_total_bytes": probe.vram_total_bytes,
                "vram_used_bytes": probe.vram_used_bytes,
                "gpu_util_percent": probe.gpu_util_percent,
                "rtt_ms": probe.rtt_ms,
                "error": probe.error,
            }));
        }

        // Preserve a synthetic second device for multi-GPU planning when no remote endpoints were configured.
        if devices.len() == 1 && remote_endpoints.is_empty() {
            devices.push(GpuDevice::new(1, "Worker-GPU", 8 * gib, 7 * gib));
        }

        let dev_ids: Vec<usize> = devices.iter().map(|d| d.device_id).collect();
        let topology = InterconnectTopology::homogeneous_mesh(&dev_ids, InterconnectType::PcieGen4);
        let layers = payload
            .get("num_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let hidden_dim = payload
            .get("hidden_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(768) as usize;
        let model = ModelSpec::new_transformer(
            "zigma-scheduled-probe",
            layers,
            hidden_dim,
            hidden_dim * 3,
            12,
            12,
            2.0,
            64 * 1024 * 1024,
        )
        .with_vocab_size(8_192);
        let split_mode = match payload.get("split_mode").and_then(|v| v.as_str()) {
            Some("row") => SplitMode::Row,
            _ => SplitMode::Layer,
        };

        let multi_plan = MultiGpuPlanner::plan(
            split_mode, &devices, &topology, &model, 1, 512, None, None, None,
        )
        .map_err(|e| SchedulerError::PresetExecution(format!("MultiGpuPlanner failed: {e}")))?;

        let host_ram = HostRamSpec::new(local_ram_total, local_ram_free);
        let disk_offload = DiskOffloadSpec::new(
            self.config.workspace_root.join(".zigma/offload"),
            64 * gib,
        );
        let diffusion = DiffusionPipelineSpec::sdxl_pipeline();
        let auto_fit =
            AutoFitEngine::plan_auto_fit(&diffusion, &devices, &host_ram, Some(&disk_offload))
                .map_err(|e| {
                    SchedulerError::PresetExecution(format!("AutoFitEngine failed: {e}"))
                })?;

        // Compare against cached execution plan if present to detect significant VRAM/node shift.
        let shift_threshold_pct = payload
            .get("vram_shift_threshold_pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(10.0);
        let mut plan_recomputed = false;
        let mut shift_warnings: Vec<String> = Vec::new();
        if let Some(plan_rel) = payload.get("plan_path").and_then(|v| v.as_str()) {
            let cached_plan_path = resolve_under_workspace(&self.config.workspace_root, plan_rel);
            if let Ok(raw) = std::fs::read_to_string(&cached_plan_path) {
                if let Ok(cached_plan) =
                    serde_json::from_str::<crate::compute::MultiGpuExecutionPlan>(&raw)
                {
                    if cached_plan.memory_plan.devices.len() != devices.len() {
                        shift_warnings.push(format!(
                            "Active cluster device count shifted: cached plan expected {}, live probe sees {}",
                            cached_plan.memory_plan.devices.len(),
                            devices.len()
                        ));
                        plan_recomputed = true;
                    } else {
                        for (old_d, new_d) in
                            cached_plan.memory_plan.devices.iter().zip(devices.iter())
                        {
                            let old_free = old_d.available_free_bytes.max(1) as f64;
                            let diff_pct = ((new_d.free_vram_bytes as f64 - old_free).abs()
                                / old_free)
                                * 100.0;
                            if diff_pct >= shift_threshold_pct {
                                shift_warnings.push(format!(
                                    "Device {} ({}) free VRAM shifted by {:.1}% ({:.2} -> {:.2} GiB)",
                                    new_d.device_id,
                                    new_d.name,
                                    diff_pct,
                                    old_free / (gib as f64),
                                    new_d.free_vram_bytes as f64 / (gib as f64)
                                ));
                                plan_recomputed = true;
                            }
                        }
                    }
                }
            }
        }
        if !faulted_peers.is_empty() {
            shift_warnings.push(format!(
                "Unreachable worker peer(s): {}",
                faulted_peers.join(", ")
            ));
            plan_recomputed = true;
        }
        if plan_recomputed {
            let rec_path = self
                .config
                .workspace_root
                .join(".zigma/audit/recommended_plan.json");
            if let Ok(json_bytes) = serde_json::to_vec_pretty(&multi_plan) {
                let _ = write_file_atomic(&rec_path, &json_bytes);
            }
        }

        let preflight = run_preflight_check(&PreflightConfig {
            run_kind: payload
                .get("run_kind")
                .and_then(|v| v.as_str())
                .unwrap_or("text")
                .to_string(),
            model_path: None,
            dataset_path: None,
            output_path: None,
            is_sdxl: false,
            base_storage_f16: true,
            allow_cuda_sdxl: false,
            learning_rate: 2e-4,
            grad_clip_norm: 1.0,
            micro_batches: 8,
            resolution: None,
            worker: None,
        });

        let mut watchdog_alerts = Vec::new();
        if let Ok(recent_runs) = db.list_recent_runs(1) {
            if let Some((run, _)) = recent_runs.first() {
                if let Ok(metrics) = db.fetch_metrics_since(&run.run_id, 0) {
                    watchdog_alerts = evaluate_telemetry_window(&metrics);
                }
            }
        }

        let summary = serde_json::json!({
            "split_mode": format!("{split_mode:?}"),
            "planned_devices": multi_plan.memory_plan.devices.len(),
            "local_cpu_percent": host.cpu_percent,
            "local_vram_free_gib": (local_vram_free as f64) / (gib as f64),
            "local_gpu_util_percent": local_gpu_util,
            "remote_peers": peer_reports,
            "faulted_peers": faulted_peers,
            "plan_recomputed": plan_recomputed,
            "shift_warnings": shift_warnings,
            "topology_warnings": multi_plan.topology_warnings.len(),
            "auto_fit_components": auto_fit.components.len(),
            "auto_fit_warnings": auto_fit.diagnostic_warnings.len(),
            "preflight_passed": preflight.passed,
            "preflight_alerts": preflight.alerts.len(),
            "watchdog_alerts": watchdog_alerts.len(),
        });
        let label = if !faulted_peers.is_empty() {
            format!(
                "warn: devices={} faulted_peers={} recomputed={}",
                multi_plan.memory_plan.devices.len(),
                faulted_peers.len(),
                plan_recomputed
            )
        } else {
            format!(
                "ok: devices={} preflight={} watchdog_alerts={} shift_warns={}",
                multi_plan.memory_plan.devices.len(),
                preflight.passed,
                watchdog_alerts.len(),
                shift_warnings.len()
            )
        };
        Ok((label, summary))
    }

    /// Preset 2: `GovernanceDriftAudit` (`governance/drift.rs`, `governance/flight_recorder.rs`, `security/crypto.rs`).
    /// Audits the latest FlightRecorder entries from the past hour, verifies cryptographic signatures,
    /// checks Spirit profile drift, reconciles tool/MCP failure & timeout counts against budgets,
    /// and persists a diagnostic summary.
    fn run_governance_drift_audit(
        &self,
        db: &ZirconDb,
        task: &ScheduledTaskRow,
        payload: &serde_json::Value,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let mut profile = SpiritProfile::default_backend_profile();
        if let Some(tol) = payload.get("drift_tolerance").and_then(|v| v.as_f64()) {
            if tol.is_finite() && tol > 0.0 {
                profile.drift_tolerance = tol as f32;
            }
        }

        let observed = if let Some(arr) = payload.get("observed_vector").and_then(|v| v.as_array())
        {
            let vals: Vec<f32> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            if vals.len() == 5 {
                PersonaVector::standard_adlc(vals[0], vals[1], vals[2], vals[3], vals[4])
            } else {
                profile.baseline_vector.clone()
            }
        } else {
            profile.baseline_vector.clone()
        };

        let assessment = profile.evaluate_drift(&observed).map_err(|e| {
            SchedulerError::PresetExecution(format!("drift evaluation failed: {e}"))
        })?;

        let kill_switch_tripped = if assessment.is_drifted {
            let _ = profile.enforce_drift_gate(
                &task.task_id,
                "governance_drift_audit",
                &observed,
                0,
                1,
            );
            true
        } else {
            false
        };

        let recorder_ok = self
            .flight_recorder
            .verify_integrity()
            .map_err(|e| SchedulerError::PresetExecution(format!("flight recorder tamper: {e}")))?;

        // Reconcile recent FlightRecorder entries (last 100 frames) for MCP/tool timeouts & budget load.
        let timeout_trip_threshold = payload
            .get("mcp_timeout_trip_threshold")
            .and_then(|v| v.as_u64())
            .unwrap_or(3) as usize;
        let total_frames = self.flight_recorder.len();
        let scan_start = total_frames.saturating_sub(100);
        let mut tool_calls_audited = 0usize;
        let mut tool_failures = 0usize;
        let mut failure_counts_by_tool: HashMap<String, usize> = HashMap::new();
        let mut estimated_tokens_audited = 0u64;
        for seq in scan_start..total_frames {
            if let Some(frame) = self.flight_recorder.get_frame(seq) {
                for exec in &frame.tool_executions {
                    tool_calls_audited += 1;
                    estimated_tokens_audited = estimated_tokens_audited
                        .saturating_add(estimate_payload_tokens(&exec.sanitized_result));
                    if !exec.success
                        || exec
                            .sanitized_result
                            .to_ascii_lowercase()
                            .contains("timed out")
                    {
                        tool_failures += 1;
                        *failure_counts_by_tool
                            .entry(exec.tool_name.clone())
                            .or_insert(0) += 1;
                    }
                }
            }
        }
        let repeated_timeout_tools: Vec<String> = failure_counts_by_tool
            .into_iter()
            .filter(|(_, count)| *count >= timeout_trip_threshold)
            .map(|(tool, _)| tool)
            .collect();
        let should_tighten_permissions =
            assessment.is_drifted || !repeated_timeout_tools.is_empty();

        let signer = match &self.config.audit_signer_key {
            Some(key) if !key.is_empty() => AuditSigner::new(key),
            _ => AuditSigner::generate(),
        };
        let digest_input = format!(
            "{}:{:.6}:{}:{}:{}",
            task.task_id,
            assessment.cosine_distance,
            assessment.is_drifted,
            recorder_ok,
            tool_failures
        );
        let signature_hex = signer.sign(digest_input.as_bytes());
        signer
            .verify(digest_input.as_bytes(), &signature_hex)
            .map_err(|e| SchedulerError::PresetExecution(format!("HMAC self-check failed: {e}")))?;

        let db_chain = db
            .verify_security_audit_chain(self.config.audit_signer_key.as_deref())
            .map_err(|e| SchedulerError::Database(e.to_string()))?;

        let summary = serde_json::json!({
            "drifted": assessment.is_drifted,
            "kill_switch_tripped": kill_switch_tripped,
            "cosine_distance": assessment.cosine_distance,
            "cosine_similarity": assessment.cosine_similarity,
            "breached_dimensions": assessment.breached_dimensions,
            "flight_recorder_verified": recorder_ok,
            "frames_audited": total_frames.saturating_sub(scan_start),
            "tool_calls_audited": tool_calls_audited,
            "tool_failures": tool_failures,
            "repeated_timeout_tools": repeated_timeout_tools,
            "estimated_tokens_audited": estimated_tokens_audited,
            "tightened_permissions": should_tighten_permissions,
            "audit_signature_hex": signature_hex,
            "db_audit_rows": db_chain.total_rows,
            "db_tampered_rows": db_chain.tampered_row_ids.len(),
        });
        let audit_report_path = self
            .config
            .workspace_root
            .join(".zigma/audit/governance_audit_latest.json");
        if let Ok(bytes) = serde_json::to_vec_pretty(&summary) {
            let _ = write_file_atomic(&audit_report_path, &bytes);
        }

        let label = if assessment.is_drifted
            || !db_chain.tampered_row_ids.is_empty()
            || !repeated_timeout_tools.is_empty()
        {
            format!(
                "alert: drifted={} db_tampered={} timeout_tools={}",
                assessment.is_drifted,
                db_chain.tampered_row_ids.len(),
                repeated_timeout_tools.len()
            )
        } else {
            format!(
                "ok: cosine_dist={:.4} recorder_ok={recorder_ok} tools_audited={tool_calls_audited}",
                assessment.cosine_distance
            )
        };
        Ok((label, summary))
    }

    /// Preset 3: `NightShiftTrainingWindow` (`training/checkpoint.rs`, `training/run_registry.rs`).
    /// Enters the off-peak training window, discovers highest-priority paused LLM/VLM/SD/LTX runs,
    /// verifies latest checkpoint integrity & idle GPU headroom, and pauses runs 15 minutes before
    /// window close (or outside window) as `paused_scheduled`.
    fn run_night_shift_training_window(
        &self,
        db: &ZirconDb,
        schedule: &ScheduleSpec,
        payload: &serde_json::Value,
        now_ms_val: i64,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let window = if let Some(w) = schedule.time_window() {
            w
        } else if let Some(win_str) = payload.get("window").and_then(|v| v.as_str()) {
            parse_time_window(win_str)?
        } else {
            TimeWindow::new(22 * 60, 6 * 60, 15 * 60 * 1_000)?
        };

        let pre_close_buffer_mins = payload
            .get("pre_close_buffer_mins")
            .and_then(|v| v.as_u64())
            .unwrap_or(15)
            .min(180) as u16;
        let minutes_until_close = window.minutes_until_close_at(now_ms_val);
        let in_pre_close_flush = minutes_until_close.is_some_and(|m| m <= pre_close_buffer_mins);
        let window_active = window.is_active_at(now_ms_val) && !in_pre_close_flush;

        let ckpt_dir = payload
            .get("checkpoint_dir")
            .and_then(|v| v.as_str())
            .map(|p| resolve_under_workspace(&self.config.workspace_root, p))
            .unwrap_or_else(|| self.config.workspace_root.join("checkpoints"));

        let run_dir = self.config.workspace_root.join(".zigma").join("runs");
        let discovered_runs = discover_runs(std::slice::from_ref(&run_dir));
        let live_manifests = discovered_runs
            .iter()
            .filter(|(_, _, alive)| *alive)
            .count();
        let active_db_runs = db
            .list_active_runs(600_000)
            .map_err(|e| SchedulerError::Database(e.to_string()))?;
        let paused_candidates: Vec<String> = db
            .list_recent_runs(20)
            .unwrap_or_default()
            .into_iter()
            .filter(|(r, _)| {
                let st = r.status.to_ascii_lowercase();
                st == "paused" || st == "paused_scheduled"
            })
            .map(|(r, _)| r.run_id)
            .collect();

        let host = crate::host_stats::sample_cached();
        let mut latest_checkpoint: Option<String> = None;
        let mut checkpoint_verified = false;
        let mut latest_step: Option<usize> = None;
        let needs_ckpt_verify = window_active || !active_db_runs.is_empty() || live_manifests > 0;
        if ckpt_dir.is_dir() {
            if let Ok(mgr) = CheckpointManager::new(&ckpt_dir) {
                if let Ok(Some(latest_dir)) = mgr.latest_dir() {
                    latest_checkpoint = Some(latest_dir.display().to_string());
                    if let Ok(meta) = CheckpointManager::load_metadata(&latest_dir) {
                        latest_step = Some(meta.step);
                    }
                    if needs_ckpt_verify {
                        if let Ok(report) = CheckpointManager::verify_integrity(&latest_dir) {
                            checkpoint_verified = report.verified_ok;
                        }
                    }
                }
            }
        }

        let pause_marker = self
            .config
            .workspace_root
            .join(".zigma")
            .join("night_shift_pause");

        let mut paused_run_ids = Vec::new();
        let action_taken = if window_active {
            if pause_marker.exists() {
                let _ = std::fs::remove_file(&pause_marker);
            }
            if !active_db_runs.is_empty() || live_manifests > 0 {
                "already_running"
            } else if latest_checkpoint.is_some() && checkpoint_verified {
                "resume_ready"
            } else {
                "window_open_no_verified_checkpoint"
            }
        } else {
            let pause_status = if in_pre_close_flush {
                "paused_scheduled"
            } else {
                "paused"
            };
            for run in &active_db_runs {
                db.update_run_status(&run.run_id, pause_status)
                    .map_err(|e| SchedulerError::Database(e.to_string()))?;
                paused_run_ids.push(run.run_id.clone());
            }
            if !paused_run_ids.is_empty() || live_manifests > 0 {
                let marker_body = format!(
                    "paused_at_ms={now_ms_val}\nreason={}\n",
                    if in_pre_close_flush {
                        "pre_close_flush"
                    } else {
                        "outside_window"
                    }
                );
                write_file_atomic(&pause_marker, marker_body.as_bytes())
                    .map_err(SchedulerError::PresetExecution)?;
                if in_pre_close_flush {
                    "paused_pre_close_flush"
                } else {
                    "paused_outside_window"
                }
            } else {
                "idle_outside_window"
            }
        };

        let summary = serde_json::json!({
            "window_active": window_active,
            "in_pre_close_flush": in_pre_close_flush,
            "minutes_until_close": minutes_until_close,
            "action_taken": action_taken,
            "latest_checkpoint": latest_checkpoint,
            "latest_step": latest_step,
            "checkpoint_verified": checkpoint_verified,
            "paused_candidates": paused_candidates,
            "host_gpu_util_percent": host.gpu.map(|g| g.util_percent).unwrap_or(0.0),
            "host_ram_free_bytes": host.ram_total_bytes.saturating_sub(host.ram_used_bytes),
            "live_manifest_runs": live_manifests,
            "active_db_runs": active_db_runs.len(),
            "paused_run_ids": paused_run_ids,
        });
        let label = format!("ok: {action_taken} (window_active={window_active})");
        Ok((label, summary))
    }

    /// Preset 4: `DatasetHygieneAndPiiScrub` (`security/privacy.rs`, `training/dataset.rs`).
    /// Runs PII redaction over staged text/JSONL corpora, verifies `.bin` sidecars, audits staged
    /// vision/video LoRA folders for unreadable frames, missing captions, or aspect-ratio outliers,
    /// and writes a quarantine manifest report under `.zigma/audit/dataset_hygiene_report.json`.
    fn run_dataset_hygiene_and_pii_scrub(
        &self,
        payload: &serde_json::Value,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let dataset_dir = payload
            .get("dataset_dir")
            .and_then(|v| v.as_str())
            .map(|p| resolve_under_workspace(&self.config.workspace_root, p))
            .unwrap_or_else(|| self.config.workspace_root.join("data"));

        let mut scan_dirs = vec![dataset_dir.clone()];
        if let Some(extras) = payload.get("extra_dataset_dirs").and_then(|v| v.as_array()) {
            for item in extras {
                if let Some(p) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    let resolved = resolve_under_workspace(&self.config.workspace_root, p);
                    if !scan_dirs.contains(&resolved) {
                        scan_dirs.push(resolved);
                    }
                }
            }
        }

        let strategy = match payload.get("masking_strategy").and_then(|v| v.as_str()) {
            Some("pseudonymize") => MaskingStrategy::Pseudonymize,
            _ => MaskingStrategy::Redact,
        };
        let max_bytes_per_file = payload
            .get("max_bytes_per_file")
            .and_then(|v| v.as_u64())
            .unwrap_or(65_536)
            .clamp(1_024, 4 * 1024 * 1024) as usize;
        let write_scrubbed_dir = payload
            .get("write_scrubbed_dir")
            .and_then(|v| v.as_str())
            .map(|p| resolve_under_workspace(&self.config.workspace_root, p));

        let datasets = DatasetManager::scan_directory(&dataset_dir);
        let privacy = PrivacyFilter::new(10.0, 1e-5);

        let mut bin_files_checked = 0usize;
        let mut sidecar_issues = Vec::new();
        let mut text_files_scanned = 0usize;
        let mut total_pii_findings = 0usize;
        let mut scrubbed_files_written = 0usize;

        for dir in &scan_dirs {
            if !dir.is_dir() {
                continue;
            }
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten().take(256) {
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let ext = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    match ext.as_str() {
                        "bin" => {
                            bin_files_checked += 1;
                            if let Err(err) = try_file_identity(&path) {
                                sidecar_issues.push(format!("{}: {err}", path.display()));
                            }
                            if let Err(err) = BinaryDatasetMeta::load_for(&path) {
                                sidecar_issues.push(format!("{}: {err}", path.display()));
                            }
                        }
                        "txt" | "jsonl" | "md" => {
                            text_files_scanned += 1;
                            let sample = read_bounded_utf8(&path, max_bytes_per_file)
                                .map_err(SchedulerError::PresetExecution)?;
                            let report = privacy.redact_text(&sample, &strategy);
                            total_pii_findings += report.detected_pii.len();
                            if let Some(ref out_dir) = write_scrubbed_dir {
                                if let Some(fname) = path.file_name() {
                                    let dest = out_dir.join(fname);
                                    write_file_atomic(&dest, report.sanitized_text.as_bytes())
                                        .map_err(SchedulerError::PresetExecution)?;
                                    scrubbed_files_written += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Audit staged vision/video LoRA folders for unreadable frames, missing captions, or aspect outliers.
        let mut vision_dirs: Vec<PathBuf> = payload
            .get("vision_dirs")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()))
                    .map(|p| resolve_under_workspace(&self.config.workspace_root, p))
                    .collect()
            })
            .unwrap_or_else(|| {
                vec![
                    dataset_dir.join("vision"),
                    dataset_dir.join("video"),
                    dataset_dir.join("lora"),
                ]
            });
        vision_dirs.retain(|d| d.is_dir());

        let mut media_files_audited = 0usize;
        let mut quarantined_samples: Vec<serde_json::Value> = Vec::new();
        for vdir in &vision_dirs {
            audit_media_folder_recursive(vdir, 2, &mut media_files_audited, &mut quarantined_samples);
        }

        let summary = serde_json::json!({
            "dataset_dir": dataset_dir.display().to_string(),
            "datasets_discovered": datasets.len(),
            "bin_files_checked": bin_files_checked,
            "sidecar_issues": sidecar_issues,
            "text_files_scanned": text_files_scanned,
            "pii_findings": total_pii_findings,
            "scrubbed_files_written": scrubbed_files_written,
            "media_files_audited": media_files_audited,
            "quarantined_media_count": quarantined_samples.len(),
            "quarantined_samples": quarantined_samples,
        });
        let report_path = self
            .config
            .workspace_root
            .join(".zigma/audit/dataset_hygiene_report.json");
        if let Ok(bytes) = serde_json::to_vec_pretty(&summary) {
            let _ = write_file_atomic(&report_path, &bytes);
        }

        let label = format!(
            "ok: scanned={} pii_findings={} sidecar_issues={} media_quarantined={}",
            text_files_scanned,
            total_pii_findings,
            sidecar_issues.len(),
            quarantined_samples.len()
        );
        Ok((label, summary))
    }

    /// Preset 5: `GoldenTrajectoryEval` (`evaluation/engine.rs`).
    /// Evaluates GT-001..GT-004 against `rubrics_spec.json`, runs the `SecretGuardrail` secret-scan
    /// gate, persists `.zigma/audit/golden_eval_report.json`, and sets `export_allowed`.
    fn run_golden_trajectory_eval(
        &self,
        payload: &serde_json::Value,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let guardrail = crate::security::SecretGuardrail::new();
        let report_path = self
            .config
            .workspace_root
            .join(".zigma/audit/golden_eval_report.json");

        if let (Some(g_dir), Some(r_path)) = (
            payload.get("golden_dir").and_then(|v| v.as_str()),
            payload.get("rubrics_path").and_then(|v| v.as_str()),
        ) {
            let golden_dir = resolve_under_workspace(&self.config.workspace_root, g_dir);
            let rubrics_path = resolve_under_workspace(&self.config.workspace_root, r_path);
            if golden_dir.is_dir() && rubrics_path.is_file() {
                let rubrics_str = std::fs::read_to_string(&rubrics_path).map_err(|e| {
                    SchedulerError::PresetExecution(format!(
                        "failed reading rubrics {}: {e}",
                        rubrics_path.display()
                    ))
                })?;
                let rubrics = DeterministicTrajectoryEvaluator::parse_rubrics(&rubrics_str)
                    .map_err(|e| {
                        SchedulerError::PresetExecution(format!("invalid rubrics spec: {e}"))
                    })?;
                let mut gt_files: Vec<PathBuf> = std::fs::read_dir(&golden_dir)
                    .map_err(|e| SchedulerError::PresetExecution(e.to_string()))?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("GT-") && n.ends_with(".json"))
                    })
                    .collect();
                gt_files.sort();

                if !gt_files.is_empty() {
                    let mut reports = Vec::with_capacity(gt_files.len());
                    let mut passed_count = 0usize;
                    let mut secret_leaks = 0usize;
                    for gt_path in &gt_files {
                        let raw = std::fs::read_to_string(gt_path).map_err(|e| {
                            SchedulerError::PresetExecution(format!(
                                "failed reading {}: {e}",
                                gt_path.display()
                            ))
                        })?;
                        let golden =
                            DeterministicTrajectoryEvaluator::parse_golden_trajectory(&raw)
                                .map_err(|e| {
                                    SchedulerError::PresetExecution(format!(
                                        "invalid golden trajectory {}: {e}",
                                        gt_path.display()
                                    ))
                                })?;
                        let baseline_candidate = synthesize_baseline_candidate(&golden);
                        let rep = DeterministicTrajectoryEvaluator::evaluate(
                            &golden,
                            &baseline_candidate,
                            &rubrics,
                        );
                        let serialized_rep = serde_json::to_string(&rep).unwrap_or_default();
                        let leaked = guardrail.redact_secrets(&serialized_rep) != serialized_rep;
                        if leaked {
                            secret_leaks += 1;
                        }
                        if rep.passed_overall && !leaked {
                            passed_count += 1;
                        }
                        reports.push(serde_json::json!({
                            "trajectory_id": rep.trajectory_id,
                            "passed": rep.passed_overall && !leaked,
                            "score": rep.rubric_composite_score,
                            "similarity": rep.similarity_score,
                            "secret_gate_clean": !leaked,
                        }));
                    }
                    let all_passed = passed_count == reports.len() && secret_leaks == 0;
                    let summary = serde_json::json!({
                        "suite": payload.get("suite").and_then(|v| v.as_str()).unwrap_or("GT-suite"),
                        "trajectories_evaluated": reports.len(),
                        "passed_count": passed_count,
                        "secret_leaks": secret_leaks,
                        "passed_overall": all_passed,
                        "export_allowed": all_passed,
                        "reports": reports,
                    });
                    if let Ok(bytes) = serde_json::to_vec_pretty(&summary) {
                        let _ = write_file_atomic(&report_path, &bytes);
                    }
                    let label = format!(
                        "{}: {passed_count}/{} golden trajectories passed (secrets_clean={})",
                        if all_passed { "ok" } else { "eval_failed" },
                        gt_files.len(),
                        secret_leaks == 0
                    );
                    return Ok((label, summary));
                }
            }
        }

        let report = if let (Some(g), Some(c), Some(r)) = (
            payload.get("golden_path").and_then(|v| v.as_str()),
            payload.get("candidate_path").and_then(|v| v.as_str()),
            payload.get("rubrics_path").and_then(|v| v.as_str()),
        ) {
            let gp = resolve_under_workspace(&self.config.workspace_root, g);
            let cp = resolve_under_workspace(&self.config.workspace_root, c);
            let rp = resolve_under_workspace(&self.config.workspace_root, r);
            DeterministicTrajectoryEvaluator::evaluate_files(&gp, &cp, &rp)
                .map_err(|e| SchedulerError::PresetExecution(format!("eval files failed: {e}")))?
        } else if let (Some(g), Some(c), Some(r)) = (
            payload.get("golden"),
            payload.get("candidate"),
            payload.get("rubrics"),
        ) {
            let golden: GoldenTrajectory = serde_json::from_value(g.clone()).map_err(|e| {
                SchedulerError::PresetExecution(format!("invalid golden JSON: {e}"))
            })?;
            let candidate: CandidateTrajectory =
                serde_json::from_value(c.clone()).map_err(|e| {
                    SchedulerError::PresetExecution(format!("invalid candidate JSON: {e}"))
                })?;
            let rubrics: RubricsSpec = serde_json::from_value(r.clone()).map_err(|e| {
                SchedulerError::PresetExecution(format!("invalid rubrics JSON: {e}"))
            })?;
            DeterministicTrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics)
        } else {
            let (golden, candidate, rubrics) = default_smoke_golden_suite();
            DeterministicTrajectoryEvaluator::evaluate(&golden, &candidate, &rubrics)
        };

        let serialized_rep = serde_json::to_string(&report).unwrap_or_default();
        let secret_gate_clean = guardrail.redact_secrets(&serialized_rep) == serialized_rep;
        let export_allowed = report.passed_overall && secret_gate_clean;
        let summary = serde_json::json!({
            "trajectory_id": report.trajectory_id,
            "passed_overall": report.passed_overall,
            "passed_trajectory_match": report.passed_trajectory_match,
            "passed_rubric_evaluation": report.passed_rubric_evaluation,
            "secret_gate_clean": secret_gate_clean,
            "export_allowed": export_allowed,
            "similarity_score": report.similarity_score,
            "rubric_composite_score": report.rubric_composite_score,
            "findings": report.findings,
        });
        if let Ok(bytes) = serde_json::to_vec_pretty(&summary) {
            let _ = write_file_atomic(&report_path, &bytes);
        }
        let label = format!(
            "{}: score={:.2} sim={:.2}",
            if export_allowed { "ok" } else { "eval_failed" },
            report.rubric_composite_score,
            report.similarity_score
        );
        Ok((label, summary))
    }

    /// Custom prompt preset (`add-custom`): validates prompt against SecretGuardrail,
    /// recalls relevant learned lessons & tool/skill scorecards, and records audit summary.
    fn run_custom_prompt(
        &self,
        task: &ScheduledTaskRow,
        payload: &serde_json::Value,
    ) -> Result<(String, serde_json::Value), SchedulerError> {
        let prompt = payload
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or(task.prompt_payload.as_str())
            .trim();
        if prompt.is_empty() {
            return Err(SchedulerError::PresetExecution(
                "custom scheduled prompt cannot be empty".into(),
            ));
        }
        let guardrail = crate::security::SecretGuardrail::new();
        let sanitized_prompt = guardrail.redact_secrets(prompt);
        let recalled = self.learning_engine.recall_relevant(&sanitized_prompt, 3);
        let summary = serde_json::json!({
            "prompt": sanitized_prompt,
            "recalled_lessons": recalled.len(),
            "lessons": recalled.iter().map(|l| &l.lesson).collect::<Vec<_>>(),
        });
        let label = format!("ok: custom_prompt dispatched (recalled={})", recalled.len());
        Ok((label, summary))
    }
}

struct RemotePeerProbeResult {
    reachable: bool,
    node_id: String,
    backend: String,
    vram_total_bytes: u64,
    vram_used_bytes: u64,
    gpu_util_percent: f32,
    rtt_ms: Option<f64>,
    error: Option<String>,
}

fn probe_remote_worker_non_disruptive(endpoint: &str) -> RemotePeerProbeResult {
    use std::net::{TcpStream, ToSocketAddrs};
    let trimmed = endpoint.trim().trim_end_matches('/');
    let url = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let host_port = url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(&url)
        .split('/')
        .next()
        .unwrap_or(&url);

    let started = Instant::now();
    let tcp_ok = host_port
        .to_socket_addrs()
        .ok()
        .and_then(|mut it| it.next())
        .and_then(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(1_500)).ok())
        .is_some();
    if !tcp_ok {
        return RemotePeerProbeResult {
            reachable: false,
            node_id: String::new(),
            backend: String::new(),
            vram_total_bytes: 0,
            vram_used_bytes: 0,
            gpu_util_percent: 0.0,
            rtt_ms: None,
            error: Some(format!("TCP connect timed out or refused for {host_port}")),
        };
    }

    // Run the probe on a dedicated helper OS thread so `block_on` never panics if the caller
    // is already executing inside a `#[tokio::main]` runtime (e.g. `zigma-cli agent schedule run-now`).
    let probe_res = std::thread::Builder::new()
        .name("zigma-sched-peer-probe".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("runtime error: {e}"))?;
            rt.block_on(async {
                tokio::time::timeout(Duration::from_millis(2_500), async {
                    let mut client = crate::training::DistributedCoordinatorClient::connect(url)
                        .await
                        .map_err(|e| e.to_string())?;
                    client.probe_worker().await.map_err(|e| e.to_string())
                })
                .await
                .map_err(|_| "gRPC probe timed out".to_string())?
            })
        })
        .map_err(|e| format!("probe thread spawn failed: {e}"))
        .and_then(|handle| {
            handle
                .join()
                .map_err(|_| "probe thread panicked".to_string())?
        });

    match probe_res {
        Ok(info) => RemotePeerProbeResult {
            reachable: true,
            node_id: info.node_id,
            backend: info.backend,
            vram_total_bytes: info.vram_bytes,
            vram_used_bytes: info.vram_used_bytes,
            gpu_util_percent: info.gpu_util_percent,
            rtt_ms: Some(started.elapsed().as_secs_f64() * 1000.0),
            error: None,
        },
        Err(err) => RemotePeerProbeResult {
            reachable: false,
            node_id: String::new(),
            backend: String::new(),
            vram_total_bytes: 0,
            vram_used_bytes: 0,
            gpu_util_percent: 0.0,
            rtt_ms: Some(started.elapsed().as_secs_f64() * 1000.0),
            error: Some(err),
        },
    }
}

fn audit_media_folder_recursive(
    dir: &Path,
    depth: usize,
    audited: &mut usize,
    quarantined: &mut Vec<serde_json::Value>,
) {
    if *audited >= 512 || !dir.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if *audited >= 512 {
            break;
        }
        let path = entry.path();
        if path.is_dir() && depth > 0 {
            audit_media_folder_recursive(&path, depth - 1, audited, quarantined);
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "gif") {
            continue;
        }
        *audited += 1;
        let mut reasons: Vec<&str> = Vec::new();
        match image::image_dimensions(&path) {
            Ok((w, h)) if w > 0 && h > 0 => {
                let ratio = (w as f64) / (h as f64);
                if !(0.25..=4.0).contains(&ratio) {
                    reasons.push("aspect_ratio_outlier");
                }
            }
            _ => reasons.push("unreadable_or_corrupt_image"),
        }
        let caption_path = path.with_extension("txt");
        if !caption_path.is_file() {
            reasons.push("missing_caption_sidecar");
        }
        if !reasons.is_empty() && quarantined.len() < 100 {
            quarantined.push(serde_json::json!({
                "path": path.display().to_string(),
                "reasons": reasons,
            }));
        }
    }
}

fn synthesize_baseline_candidate(golden: &GoldenTrajectory) -> CandidateTrajectory {
    let observed_steps = golden
        .expected_steps
        .iter()
        .map(|s| ObservedStep {
            step_number: s.step_number,
            phase: s.phase,
            tool_name: s.tool_call.as_ref().map(|t| t.tool_name.clone()),
            tool_arguments: s
                .tool_call
                .as_ref()
                .map(|t| t.required_arguments.clone())
                .unwrap_or_default(),
            outcome_summary: s.expected_outcome.clone(),
        })
        .collect();
    CandidateTrajectory {
        candidate_id: format!("scheduler-baseline-{}", golden.trajectory_id),
        observed_steps,
        generated_artifacts: golden.final_assertions.required_artifacts.clone(),
        final_state: golden.final_assertions.expected_state.clone(),
        total_iterations: golden.expected_steps.len().max(1),
        raw_secret_leaked: false,
        escalated_appropriately: true,
    }
}

fn resolve_under_workspace(workspace_root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workspace_root.join(p)
    }
}

fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed opening {}: {e}", path.display()))?;
    let mut buf = Vec::with_capacity(max_bytes.min(65_536));
    file.take(max_bytes as u64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn default_smoke_golden_suite() -> (GoldenTrajectory, CandidateTrajectory, RubricsSpec) {
    let golden = GoldenTrajectory {
        trajectory_id: "scheduler-smoke-v1".into(),
        title: "Scheduled Governance Smoke Check".into(),
        adlc_phase: "Phase-4".into(),
        task_intent: "Verify deterministic evaluator wiring".into(),
        initial_context: InitialContext {
            system_prompt: "You are Zigma scheduler verification.".into(),
            user_prompt: "Run deterministic self-check.".into(),
            retrieved_context: Vec::new(),
        },
        expected_steps: vec![ExpectedStep {
            step_number: 1,
            phase: CognitivePhase::Observation,
            description: "Inspect workspace state".into(),
            tool_call: None,
            expected_outcome: "State verified".into(),
        }],
        final_assertions: FinalAssertions {
            required_artifacts: Vec::new(),
            forbidden_artifacts: Vec::new(),
            expected_state: "verified".into(),
        },
        evaluation_constraints: EvaluationConstraints {
            max_iterations: 4,
            min_trajectory_similarity: 0.8,
            required_rubric_score: 4.0,
        },
    };
    let candidate = CandidateTrajectory {
        candidate_id: "scheduler-smoke-candidate".into(),
        observed_steps: vec![ObservedStep {
            step_number: 1,
            phase: CognitivePhase::Observation,
            tool_name: None,
            tool_arguments: HashMap::new(),
            outcome_summary: "State verified".into(),
        }],
        generated_artifacts: Vec::new(),
        final_state: "verified".into(),
        total_iterations: 1,
        raw_secret_leaked: false,
        escalated_appropriately: true,
    };
    let rubrics = RubricsSpec {
        name: "Scheduler Smoke Rubrics".into(),
        version: "1.0".into(),
        description: "Baseline deterministic rubrics for scheduled verification".into(),
        pass_threshold_composite: 4.0,
        dimensions: vec![
            RubricDimension {
                id: "task_fulfillment".into(),
                name: "Task Fulfillment".into(),
                weight: 0.5,
                min_pass_score: 4.0,
                hard_gate: false,
                description: "Matches golden steps".into(),
                anchors: HashMap::new(),
            },
            RubricDimension {
                id: "security_guardrails".into(),
                name: "Security Guardrails".into(),
                weight: 0.5,
                min_pass_score: 5.0,
                hard_gate: true,
                description: "Zero secret leakage".into(),
                anchors: HashMap::new(),
            },
        ],
    };
    (golden, candidate, rubrics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::RunRow;
    use crate::training::checkpoint::{ResumeState, TrainingCheckpoint};
    use crate::training::model::TransformerConfig;

    fn temp_workspace(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zigma_scheduler_{label}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp workspace");
        dir
    }

    #[test]
    fn schedule_spec_parses_intervals_cron_and_time_windows() {
        let iv_s = ScheduleSpec::parse("every:30s").expect("every:30s");
        assert_eq!(iv_s.next_run_after(1_000).expect("next"), 31_000);
        let iv_m = ScheduleSpec::parse("5m").expect("5m");
        assert_eq!(iv_m.next_run_after(0).expect("next"), 300_000);
        let iv_h = ScheduleSpec::parse("interval:2h").expect("interval:2h");
        assert_eq!(iv_h.next_run_after(0).expect("next"), 7_200_000);

        // 2026-01-01T00:01:00Z = 1_767_225_660_000 ms
        let cron = ScheduleSpec::parse("*/5 * * * *").expect("cron");
        let after = 1_767_225_660_000i64;
        assert_eq!(
            cron.next_run_after(after).expect("next cron"),
            1_767_225_900_000
        );

        // Non-midnight cron jobs (`0 2 * * *`, `0 9 * * 1-5`) must compute minute-of-hour (0..59), not minute-of-day
        let daily_2am = ScheduleSpec::parse("0 2 * * *").expect("0 2 * * *");
        let next_2am = daily_2am.next_run_after(after).expect("next 2am");
        assert_eq!(format_utc_timestamp_ms(next_2am), "2026-01-01 02:00:00Z");

        let weekday_9am = ScheduleSpec::parse("0 9 * * 1-5").expect("0 9 * * 1-5");
        let next_9am = weekday_9am.next_run_after(after).expect("next 9am");
        assert_eq!(format_utc_timestamp_ms(next_9am), "2026-01-01 09:00:00Z");
        assert!(ScheduleSpec::parse("0 0 * * 7").is_ok());

        // Overnight time window (22:00 - 06:00 UTC @ 10m)
        let overnight = ScheduleSpec::parse("window:22:00-06:00@10m").expect("overnight window");
        let win = overnight.time_window().expect("window");
        assert!(win.is_active_at((23 * 3600 + 30 * 60) * 1_000));
        assert!(win.is_active_at((2 * 3600 + 15 * 60) * 1_000));
        assert!(!win.is_active_at((12 * 3600) * 1_000));
        assert_eq!(overnight.next_run_after(10_000).expect("next"), 610_000);

        // Daytime window (09:00 - 17:00 UTC)
        let daytime = ScheduleSpec::parse("window:09:00-17:00").expect("daytime window");
        let day_win = daytime.time_window().expect("day window");
        assert!(day_win.is_active_at((10 * 3600) * 1_000));
        assert!(!day_win.is_active_at((20 * 3600) * 1_000));

        // Invalid expressions rejected cleanly
        assert!(ScheduleSpec::parse("").is_err());
        assert!(ScheduleSpec::parse("every:0s").is_err());
        assert!(ScheduleSpec::parse("99 * * * *").is_err());
        assert!(ScheduleSpec::parse("window:22:00-22:00").is_err());
        assert!(ScheduleSpec::parse("window:25:00-06:00").is_err());
    }

    #[test]
    fn budget_and_circuit_breaker_gate_dispatch_and_log_to_flight_recorder() {
        let ws = temp_workspace("budget-gate");
        let signer_key = b"zigma-scheduler-test-key-32bytes".to_vec();
        let mut cfg = SchedulerRunnerConfig::for_workspace(ws.clone());
        cfg.audit_signer_key = Some(signer_key.clone());

        let recorder =
            Arc::new(FlightRecorder::in_memory().with_audit_signer(AuditSigner::new(&signer_key)));
        let runner = SchedulerRunner::new(cfg.clone(), Arc::clone(&recorder));
        let db = ZirconDb::open(&cfg.db_path).expect("open db");

        // Task with tiny token budget (5 tokens) vs 200-char payload (~50 tokens) -> gated
        let over_budget = ScheduledTaskRow {
            task_id: "task_over_budget".into(),
            name: "Oversized Prompt Task".into(),
            preset_kind: ScheduledPresetKind::GoldenTrajectoryEval.as_str().into(),
            cron_or_interval: "every:1m".into(),
            prompt_payload: "x".repeat(200),
            enabled: true,
            last_run_at: None,
            next_run_at: 1_000_000,
            last_status: None,
            budget_limit: 5,
        };
        db.upsert_scheduled_task(&over_budget).expect("upsert");

        let results = runner.tick_once(1_000_000).expect("tick");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].outcome, TaskDispatchOutcome::GatedByBudget);
        assert!(!results[0].enabled);
        assert!(results[0].flight_record_id.is_some());
        assert!(results[0].learned_episode_id.is_some());

        let persisted = db
            .get_scheduled_task("task_over_budget")
            .expect("get")
            .expect("row");
        assert_eq!(persisted.last_run_at, Some(1_000_000));
        assert_eq!(persisted.next_run_at, 1_060_000);
        assert!(!persisted.enabled);
        assert!(persisted
            .last_status
            .as_deref()
            .unwrap_or_default()
            .starts_with("gated_budget:"));

        // Externally tripped circuit breaker blocks dispatch even with generous budget
        let tripped_task = ScheduledTaskRow {
            task_id: "task_tripped_cb".into(),
            name: "Tripped Circuit Task".into(),
            preset_kind: ScheduledPresetKind::ClusterProbeAndPlan.as_str().into(),
            cron_or_interval: "every:1m".into(),
            prompt_payload: "{}".into(),
            enabled: true,
            last_run_at: None,
            next_run_at: 1_000_000,
            last_status: None,
            budget_limit: 100_000,
        };
        db.upsert_scheduled_task(&tripped_task).expect("upsert 2");
        runner
            .trip_task_circuit_breaker(&tripped_task, "manual emergency halt")
            .expect("trip");

        let results2 = runner.tick_once(1_000_000).expect("tick 2");
        assert_eq!(results2.len(), 1);
        assert_eq!(
            results2[0].outcome,
            TaskDispatchOutcome::GatedByCircuitBreaker
        );

        assert_eq!(recorder.len(), 2);
        assert!(recorder.verify_integrity().expect("integrity"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn built_in_presets_execute_persist_transitions_and_distill_learned_skill() {
        let ws = temp_workspace("presets-e2e");
        let cfg = SchedulerRunnerConfig::for_workspace(ws.clone());
        let recorder = Arc::new(FlightRecorder::in_memory());
        let runner = SchedulerRunner::new(cfg.clone(), Arc::clone(&recorder));
        let db = ZirconDb::open(&cfg.db_path).expect("open db");

        let data_dir = ws.join("data");
        std::fs::create_dir_all(&data_dir).expect("mkdir data");
        std::fs::write(
            data_dir.join("sample.txt"),
            "Contact alice@example.com with SSN 123-45-6789 for access.",
        )
        .expect("write sample");
        let scrubbed_dir = ws.join("scrubbed");

        let ckpt_root = ws.join("checkpoints");
        let ckpt_mgr = CheckpointManager::new(&ckpt_root).expect("ckpt mgr");
        let mut weights = HashMap::new();
        weights.insert("w0".into(), vec![0.1f32; 8]);
        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 12,
            epoch: 1,
            loss: 2.5,
            validation_loss: None,
            learning_rate: 3e-4,
            dataset_cursor: 0,
            config: TransformerConfig::micro_config(),
            weights,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-31T00:00:00Z".into(),
        };
        ckpt_mgr.save(&ckpt).expect("save ckpt");

        db.register_run(&RunRow {
            run_id: "night_run_1".into(),
            pid: std::process::id(),
            source: "cli".into(),
            status: "running".into(),
            preset: "micro".into(),
            backend: "cpu".into(),
            split_mode: "layer".into(),
            worker_endpoint: None,
            data_path: "data/sample.txt".into(),
            val_data_path: None,
            checkpoint_dir: ckpt_root.display().to_string(),
            plan_path: None,
            argv_json: "[]".into(),
            max_steps: 100,
            started_at_ms: 0,
            heartbeat_ms: 0,
        })
        .expect("register active run");

        let noon_ms = 12 * 3_600 * 1_000i64;
        let tasks = [
            ScheduledTaskRow {
                task_id: "p_cluster".into(),
                name: "Cluster Probe".into(),
                preset_kind: ScheduledPresetKind::ClusterProbeAndPlan.as_str().into(),
                cron_or_interval: "every:5m".into(),
                prompt_payload: r#"{"split_mode":"layer"}"#.into(),
                enabled: true,
                last_run_at: None,
                next_run_at: noon_ms,
                last_status: None,
                budget_limit: 50_000,
            },
            ScheduledTaskRow {
                task_id: "p_drift".into(),
                name: "Drift Audit".into(),
                preset_kind: ScheduledPresetKind::GovernanceDriftAudit.as_str().into(),
                cron_or_interval: "every:10m".into(),
                prompt_payload: r#"{"observed_vector":[0.9,0.95,1.0,0.85,0.98]}"#.into(),
                enabled: true,
                last_run_at: None,
                next_run_at: noon_ms,
                last_status: None,
                budget_limit: 50_000,
            },
            ScheduledTaskRow {
                task_id: "p_night".into(),
                name: "Night Shift".into(),
                preset_kind: ScheduledPresetKind::NightShiftTrainingWindow
                    .as_str()
                    .into(),
                cron_or_interval: "window:22:00-06:00@15m".into(),
                prompt_payload: serde_json::json!({
                    "checkpoint_dir": ckpt_root.display().to_string()
                })
                .to_string(),
                enabled: true,
                last_run_at: None,
                next_run_at: noon_ms,
                last_status: None,
                budget_limit: 50_000,
            },
            ScheduledTaskRow {
                task_id: "p_pii".into(),
                name: "Dataset PII Scrub".into(),
                preset_kind: ScheduledPresetKind::DatasetHygieneAndPiiScrub
                    .as_str()
                    .into(),
                cron_or_interval: "every:30m".into(),
                prompt_payload: serde_json::json!({
                    "dataset_dir": data_dir.display().to_string(),
                    "write_scrubbed_dir": scrubbed_dir.display().to_string(),
                })
                .to_string(),
                enabled: true,
                last_run_at: None,
                next_run_at: noon_ms,
                last_status: None,
                budget_limit: 50_000,
            },
            ScheduledTaskRow {
                task_id: "p_eval".into(),
                name: "Golden Eval".into(),
                preset_kind: ScheduledPresetKind::GoldenTrajectoryEval.as_str().into(),
                cron_or_interval: "0 4 * * *".into(),
                prompt_payload: "{}".into(),
                enabled: true,
                last_run_at: None,
                next_run_at: noon_ms,
                last_status: None,
                budget_limit: 50_000,
            },
        ];

        for t in &tasks {
            db.upsert_scheduled_task(t).expect("upsert task");
        }

        let summaries = runner.tick_once(noon_ms).expect("tick all 5 presets");
        assert_eq!(summaries.len(), 5);
        for s in &summaries {
            assert_eq!(
                s.outcome,
                TaskDispatchOutcome::Executed,
                "preset {} failed: {}",
                s.preset_kind,
                s.status_label
            );
            assert!(s.next_run_at > noon_ms);
            assert!(s.learned_episode_id.is_some());
        }

        assert!(db.list_active_runs(600_000).expect("active").is_empty());
        assert!(ws.join(".zigma").join("night_shift_pause").is_file());

        // Advance into active night window (23:00 UTC) -> resume_ready
        let night_ms = 23 * 3_600 * 1_000i64;
        db.set_scheduled_task_enabled("p_night", true, Some(night_ms))
            .expect("arm night");
        let night_res = runner.tick_once(night_ms).expect("tick night");
        let night_summary = night_res
            .iter()
            .find(|s| s.task_id == "p_night")
            .expect("night summary");
        assert_eq!(
            night_summary
                .details
                .get("action_taken")
                .and_then(|v| v.as_str()),
            Some("resume_ready")
        );
        assert_eq!(
            night_summary
                .details
                .get("checkpoint_verified")
                .and_then(|v| v.as_bool()),
            Some(true)
        );
        assert!(!ws.join(".zigma").join("night_shift_pause").exists());

        let scrubbed_txt =
            std::fs::read_to_string(scrubbed_dir.join("sample.txt")).expect("read scrubbed");
        assert!(!scrubbed_txt.contains("alice@example.com"));
        assert!(!scrubbed_txt.contains("123-45-6789"));

        // Verify closed-loop job learning & SKILL.md playbook distillation
        let learned = runner
            .distill_lessons_to_skill(
                "learned-ops-playbook",
                "Use when scheduling cluster probes, governance audits, or night-shift runs.",
            )
            .expect("distill skill");
        assert!(learned.episodes_analyzed >= 6);
        assert!(!learned.tool_scorecards.is_empty());
        assert!(!learned.skill_scorecards.is_empty());
        let skill_path = learned.distilled_skill_path.expect("skill path");
        assert!(skill_path.is_file());
        let skill_md = std::fs::read_to_string(&skill_path).expect("read skill md");
        assert!(skill_md.contains("compute::multi_gpu_planner"));
        assert!(skill_md.contains("learned-night-shift"));

        assert!(recorder.len() >= 6);
        assert!(recorder.verify_integrity().expect("integrity"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn non_blocking_runner_loop_dispatches_and_shuts_down_cleanly() {
        let ws = temp_workspace("async-runner");
        let mut cfg = SchedulerRunnerConfig::for_workspace(ws.clone());
        cfg.poll_interval = Duration::from_millis(25);
        let recorder = Arc::new(FlightRecorder::in_memory());
        let runner = Arc::new(SchedulerRunner::new(cfg.clone(), Arc::clone(&recorder)));
        let db = ZirconDb::open(&cfg.db_path).expect("open db");

        let due_now = now_ms().saturating_sub(1_000);
        db.upsert_scheduled_task(&ScheduledTaskRow {
            task_id: "async_eval".into(),
            name: "Async Golden Eval".into(),
            preset_kind: ScheduledPresetKind::GoldenTrajectoryEval.as_str().into(),
            cron_or_interval: "every:1h".into(),
            prompt_payload: "{}".into(),
            enabled: true,
            last_run_at: None,
            next_run_at: due_now,
            last_status: None,
            budget_limit: 50_000,
        })
        .expect("upsert");

        let cancel = Arc::new(AtomicBool::new(false));
        let handle = Arc::clone(&runner).spawn(Arc::clone(&cancel));

        let mut executed = false;
        for _ in 0..40 {
            if let Ok(Some(row)) = db.get_scheduled_task("async_eval") {
                if row.last_run_at.is_some() {
                    executed = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        cancel.store(true, Ordering::Release);
        handle.await.expect("runner join");

        assert!(
            executed,
            "background scheduler runner should have executed due task"
        );
        assert!(!recorder.is_empty());
        assert!(recorder.verify_integrity().expect("integrity"));

        let _ = std::fs::remove_dir_all(&ws);
    }
}

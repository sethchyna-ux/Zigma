use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Recurrence or timing rule for a scheduled agent task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ScheduleKind {
    OneShot { fire_at_ms: i64 },
    Interval { every_seconds: u64 },
    Cron { expr: String },
}

/// Action executed when a scheduled task fires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ScheduledAction {
    AgentPrompt {
        prompt: String,
    },
    UiAction {
        action: String,
        #[serde(default)]
        params: serde_json::Value,
    },
}

/// One persisted scheduled task accessible to both the Zigma Agent and Studio UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledTask {
    pub id: String,
    pub name: String,
    pub kind: ScheduleKind,
    pub action: ScheduledAction,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub next_fire_ms: i64,
    #[serde(default)]
    pub max_runs: Option<u32>,
    #[serde(default)]
    pub run_count: u32,
    #[serde(default)]
    pub last_run_ms: Option<i64>,
    #[serde(default)]
    pub last_status: Option<String>,
    #[serde(default)]
    pub created_at_ms: i64,
}

fn default_true() -> bool {
    true
}

impl ScheduledTask {
    pub fn kind_summary(&self) -> String {
        match &self.kind {
            ScheduleKind::OneShot { .. } => "one-shot".to_string(),
            ScheduleKind::Interval { every_seconds } => format!("every {every_seconds}s"),
            ScheduleKind::Cron { expr } => format!("cron `{expr}` (UTC)"),
        }
    }

    pub fn action_summary(&self) -> String {
        match &self.action {
            ScheduledAction::AgentPrompt { prompt } => {
                let preview: String = prompt.chars().take(48).collect();
                if prompt.chars().count() > 48 {
                    format!("prompt: \"{preview}…\"")
                } else {
                    format!("prompt: \"{preview}\"")
                }
            }
            ScheduledAction::UiAction { action, .. } => format!("action: `{action}`"),
        }
    }
}

/// Persistent collection of scheduled tasks stored in `.zigma/agent_schedules.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentScheduleStore {
    #[serde(default)]
    pub tasks: Vec<ScheduledTask>,
}

impl AgentScheduleStore {
    pub fn default_path() -> PathBuf {
        crate::bridge::workspace_root().join(".zigma/agent_schedules.json")
    }

    pub fn load_default() -> Self {
        Self::load_from_path(&Self::default_path())
    }

    pub fn load_from_path(path: &Path) -> Self {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save_default(&self) {
        let _ = self.save_to_path(&Self::default_path());
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize schedules: {e}"))?;
        std::fs::write(path, json)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn has_enabled_tasks(&self) -> bool {
        self.tasks.iter().any(|t| t.enabled)
    }

    pub fn add_task(
        &mut self,
        name: String,
        kind: ScheduleKind,
        action: ScheduledAction,
        max_runs: Option<u32>,
        now_ms: i64,
    ) -> Result<ScheduledTask, String> {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            return Err("Schedule name cannot be empty.".into());
        }
        let (next_fire_ms, effective_max_runs) = match &kind {
            ScheduleKind::OneShot { fire_at_ms } => (*fire_at_ms, Some(1)),
            ScheduleKind::Interval { every_seconds } => {
                if *every_seconds == 0 {
                    return Err("every_seconds must be >= 1.".into());
                }
                let delta_ms = i64::try_from(*every_seconds)
                    .unwrap_or(86_400)
                    .saturating_mul(1_000);
                (now_ms.saturating_add(delta_ms), max_runs)
            }
            ScheduleKind::Cron { expr } => {
                let next_ms = next_cron_fire_ms(expr, now_ms)?;
                (next_ms, max_runs)
            }
        };

        let seq = self.tasks.len() + 1;
        let id = format!("sched_{now_ms}_{seq}");
        let task = ScheduledTask {
            id,
            name: clean_name.to_string(),
            kind,
            action,
            enabled: true,
            next_fire_ms,
            max_runs: effective_max_runs,
            run_count: 0,
            last_run_ms: None,
            last_status: None,
            created_at_ms: now_ms,
        };
        self.tasks.push(task.clone());
        Ok(task)
    }

    pub fn remove_task(&mut self, id: &str) -> usize {
        if id.eq_ignore_ascii_case("all") {
            let count = self.tasks.len();
            self.tasks.clear();
            return count;
        }
        let before = self.tasks.len();
        self.tasks.retain(|t| t.id != id);
        before.saturating_sub(self.tasks.len())
    }

    pub fn set_enabled(&mut self, id: &str, enabled: bool, now_ms: i64) -> Result<bool, String> {
        let Some(task) = self.tasks.iter_mut().find(|t| t.id == id) else {
            return Ok(false);
        };
        task.enabled = enabled;
        if enabled && task.next_fire_ms <= now_ms {
            task.next_fire_ms = match &task.kind {
                ScheduleKind::OneShot { .. } => now_ms.saturating_add(1_000),
                ScheduleKind::Interval { every_seconds } => {
                    let delta_ms = i64::try_from(*every_seconds)
                        .unwrap_or(60)
                        .saturating_mul(1_000);
                    now_ms.saturating_add(delta_ms)
                }
                ScheduleKind::Cron { expr } => next_cron_fire_ms(expr, now_ms)?,
            };
        }
        Ok(true)
    }

    /// Returns all enabled tasks whose `next_fire_ms <= now_ms`, advancing or disabling them.
    pub fn poll_due_tasks(&mut self, now_ms: i64) -> Vec<ScheduledTask> {
        let mut due = Vec::new();
        for task in &mut self.tasks {
            if !task.enabled || task.next_fire_ms > now_ms {
                continue;
            }
            task.run_count = task.run_count.saturating_add(1);
            task.last_run_ms = Some(now_ms);
            task.last_status = Some("triggered".to_string());

            let reached_cap = task.max_runs.is_some_and(|cap| task.run_count >= cap);

            match &task.kind {
                ScheduleKind::OneShot { .. } => {
                    task.enabled = false;
                }
                ScheduleKind::Interval { every_seconds } => {
                    if reached_cap {
                        task.enabled = false;
                    } else {
                        let delta_ms = i64::try_from(*every_seconds)
                            .unwrap_or(60)
                            .saturating_mul(1_000);
                        let mut next = task.next_fire_ms.saturating_add(delta_ms);
                        if next <= now_ms {
                            next = now_ms.saturating_add(delta_ms);
                        }
                        task.next_fire_ms = next;
                    }
                }
                ScheduleKind::Cron { expr } => {
                    if reached_cap {
                        task.enabled = false;
                    } else if let Ok(next) = next_cron_fire_ms(expr, now_ms) {
                        task.next_fire_ms = next;
                    } else {
                        task.enabled = false;
                        task.last_status = Some("invalid cron".to_string());
                    }
                }
            }
            due.push(task.clone());
        }
        due
    }
}

#[derive(Debug, Clone)]
struct CronField {
    allowed: Vec<bool>,
    min_val: u32,
}

impl CronField {
    fn parse(token: &str, min_val: u32, max_val: u32) -> Result<Self, String> {
        let span = (max_val - min_val + 1) as usize;
        let mut allowed = vec![false; span];
        for part in token.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err(format!("empty cron segment in '{token}'"));
            }
            let (range_part, step) = if let Some((lhs, rhs)) = part.split_once('/') {
                let step = rhs
                    .parse::<u32>()
                    .map_err(|_| format!("invalid cron step '{rhs}'"))?;
                if step == 0 {
                    return Err("cron step must be >= 1".into());
                }
                (lhs, step)
            } else {
                (part, 1)
            };

            let (start, end) = if range_part == "*" {
                (min_val, max_val)
            } else if let Some((a, b)) = range_part.split_once('-') {
                let sa = a
                    .parse::<u32>()
                    .map_err(|_| format!("invalid cron value '{a}'"))?;
                let sb = b
                    .parse::<u32>()
                    .map_err(|_| format!("invalid cron value '{b}'"))?;
                if sa < min_val || sb > max_val || sa > sb {
                    return Err(format!(
                        "cron range '{range_part}' out of bounds ({min_val}..={max_val})"
                    ));
                }
                (sa, sb)
            } else {
                let val = range_part
                    .parse::<u32>()
                    .map_err(|_| format!("invalid cron value '{range_part}'"))?;
                if val < min_val || val > max_val {
                    return Err(format!(
                        "cron value {val} out of bounds ({min_val}..={max_val})"
                    ));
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

#[derive(Debug, Clone)]
struct ParsedCron {
    minute: CronField,
    hour: CronField,
    dom: CronField,
    month: CronField,
    dow: CronField,
}

impl ParsedCron {
    fn parse(expr: &str) -> Result<Self, String> {
        let fields: Vec<&str> = expr.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(format!(
                "cron expression must have 5 fields (min hour dom mon dow), got {}",
                fields.len()
            ));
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
        let (year_day_sec, minute, hour) = {
            let secs = unix_min.saturating_mul(60);
            let days = secs.div_euclid(86_400);
            let rem = secs.rem_euclid(86_400);
            (days, ((rem % 3_600) / 60) as u32, (rem / 3600) as u32)
        };
        let (_year, month, dom, dow) = civil_from_days(year_day_sec);
        let dow_match = self.dow.matches(dow) || (dow == 0 && self.dow.matches(7));
        self.minute.matches(minute)
            && self.hour.matches(hour)
            && self.dom.matches(dom)
            && self.month.matches(month)
            && dow_match
    }
}

/// Validates a 5-field UTC cron expression (`min hour dom mon dow`).
#[cfg(test)]
pub fn validate_cron_expr(expr: &str) -> Result<(), String> {
    ParsedCron::parse(expr).map(|_| ())
}

/// Computes the next UTC fire timestamp in milliseconds strictly after `after_ms`.
pub fn next_cron_fire_ms(expr: &str, after_ms: i64) -> Result<i64, String> {
    let parsed = ParsedCron::parse(expr)?;
    let start_min = after_ms.div_euclid(60_000).saturating_add(1);
    // Search up to 366 days ahead (527,040 minutes).
    for offset in 0..527_040i64 {
        let candidate_min = start_min.saturating_add(offset);
        if parsed.matches_unix_minute(candidate_min) {
            return Ok(candidate_min.saturating_mul(60_000));
        }
    }
    Err(format!(
        "no matching UTC time found within 366 days for '{expr}'"
    ))
}

/// Howard Hinnant's civil-from-days algorithm (UTC). Returns `(year, month 1..=12, day 1..=31, dow 0=Sun..=6=Sat)`.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cron_step_and_weekday_parse() {
        assert!(validate_cron_expr("*/5 * * * *").is_ok());
        assert!(validate_cron_expr("0 9 * * 1-5").is_ok());
        assert!(validate_cron_expr("bad cron").is_err());
        assert!(validate_cron_expr("99 * * * *").is_err());

        // 2026-01-01T00:01:00Z = 1767225660000 ms
        let after_ms = 1_767_225_660_000i64;
        let next = next_cron_fire_ms("*/5 * * * *", after_ms).expect("valid cron");
        assert_eq!(next, 1_767_225_900_000i64); // 00:05:00Z
    }

    #[test]
    fn oneshot_and_interval_poll_behavior() {
        let mut store = AgentScheduleStore::default();
        let now = 1_000_000i64;
        let one = store
            .add_task(
                "One".into(),
                ScheduleKind::OneShot {
                    fire_at_ms: now + 5_000,
                },
                ScheduledAction::AgentPrompt {
                    prompt: "ping".into(),
                },
                None,
                now,
            )
            .expect("add one-shot");
        let rec = store
            .add_task(
                "Rec".into(),
                ScheduleKind::Interval { every_seconds: 10 },
                ScheduledAction::UiAction {
                    action: "probe_hardware".into(),
                    params: serde_json::json!({}),
                },
                Some(2),
                now,
            )
            .expect("add interval");

        assert!(store.poll_due_tasks(now + 4_000).is_empty());
        let due1 = store.poll_due_tasks(now + 5_000);
        assert_eq!(due1.len(), 1);
        assert_eq!(due1[0].id, one.id);
        assert!(!store.tasks[0].enabled);

        let due2 = store.poll_due_tasks(now + 10_000);
        assert_eq!(due2.len(), 1);
        assert_eq!(due2[0].id, rec.id);
        assert!(store.tasks[1].enabled);

        let due3 = store.poll_due_tasks(now + 20_000);
        assert_eq!(due3.len(), 1);
        assert!(!store.tasks[1].enabled);
    }

    #[test]
    fn store_round_trips_on_disk() {
        let dir = std::env::temp_dir().join(format!(
            "zigma_sched_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = dir.join("agent_schedules.json");
        let mut store = AgentScheduleStore::default();
        store
            .add_task(
                "Status".into(),
                ScheduleKind::Interval { every_seconds: 30 },
                ScheduledAction::AgentPrompt {
                    prompt: "check".into(),
                },
                None,
                100_000,
            )
            .expect("add");
        store.save_to_path(&path).expect("save");
        let loaded = AgentScheduleStore::load_from_path(&path);
        assert_eq!(loaded.tasks.len(), 1);
        assert_eq!(loaded.tasks[0].name, "Status");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Continuous learning engine for Zigma Agent.
//!
//! Captures everyday task executions (chats, MCP tool workflows, cargo checks,
//! training/export actions, and explicit user feedback), scrubs secrets, recalls
//! relevant lessons into future prompts, and distills high-scoring episodes into
//! SFT training corpora (`.zigma/continuous_learning/agent_sft.txt` + `.jsonl`)
//! so Zigma can continuously fine-tune its own weights.

use crate::mcp::skills::{parse_skill_document, sanitize_skill_id, DiagnosticSeverity};
use crate::security::SecretGuardrail;
use crate::training::write_file_atomic;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static EPISODE_SEQ: AtomicU64 = AtomicU64::new(1);

const STOP_WORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "when", "where", "which",
    "your", "about", "into", "just", "make", "like", "then", "than", "also", "some", "more",
    "very", "will", "would", "could", "should", "there", "their", "them", "been", "were", "here",
    "please", "help", "can", "you", "are", "was", "not", "but", "how", "why", "all", "any", "our",
];

/// A single recorded everyday task episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceEpisode {
    pub id: String,
    pub timestamp_ms: i64,
    pub task_kind: String,
    pub user_prompt: String,
    pub assistant_response: String,
    #[serde(default)]
    pub tools_used: Vec<String>,
    #[serde(default)]
    pub skills_used: Vec<String>,
    #[serde(default)]
    pub tool_errors: usize,
    pub outcome_score: f32,
    #[serde(default)]
    pub user_feedback: Option<i8>,
    #[serde(default)]
    pub distilled_lesson: String,
    #[serde(default)]
    pub keywords: Vec<String>,
}

/// A retrieved memory item ranked for prompt injection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedLesson {
    pub episode_id: String,
    pub task_kind: String,
    pub score: f32,
    pub is_caution: bool,
    pub lesson: String,
    pub tools_used: Vec<String>,
    #[serde(default)]
    pub skills_used: Vec<String>,
}

/// Aggregated reliability scorecard for a single tool or skill learned across past tasks & jobs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityScorecard {
    pub name: String,
    pub successes: usize,
    pub failures: usize,
    pub success_rate: f32,
    pub avg_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_caution: Option<String>,
}

/// Summary statistics for the Continuous Learning UI & MCP tools.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContinuousLearningStats {
    pub total_episodes: usize,
    pub positive_episodes: usize,
    pub negative_episodes: usize,
    pub golden_sft_ready: usize,
    pub tool_workflows_learned: usize,
    pub memory_path: String,
    pub sft_dataset_path: String,
}

/// Result of exporting high-scoring episodes into an SFT training corpus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SftExportSummary {
    pub examples_exported: usize,
    pub txt_path: PathBuf,
    pub jsonl_path: PathBuf,
    pub total_bytes: u64,
}

/// Input payload when capturing an everyday task episode.
#[derive(Debug, Clone)]
pub struct RecordEpisodeInput {
    pub task_kind: String,
    pub user_prompt: String,
    pub assistant_response: String,
    pub tools_used: Vec<String>,
    pub skills_used: Vec<String>,
    pub tool_errors: usize,
    pub explicit_lesson: Option<String>,
}

/// Persistent episodic memory + SFT dataset distiller rooted at a `.zigma` directory.
#[derive(Debug, Clone)]
pub struct ContinuousLearningEngine {
    memory_path: PathBuf,
    sft_dir: PathBuf,
}

impl ContinuousLearningEngine {
    /// Opens the default workspace continuous-learning store under `.zigma/`.
    pub fn open_default() -> Self {
        Self::new(PathBuf::from(".zigma"))
    }

    /// Creates an engine rooted at `zigma_dir` (e.g. `.zigma` or a test temp directory).
    pub fn new(zigma_dir: PathBuf) -> Self {
        let memory_path = zigma_dir.join("agent_memory.jsonl");
        let sft_dir = zigma_dir.join("continuous_learning");
        Self {
            memory_path,
            sft_dir,
        }
    }

    pub fn memory_path(&self) -> &Path {
        &self.memory_path
    }

    pub fn sft_txt_path(&self) -> PathBuf {
        self.sft_dir.join("agent_sft.txt")
    }

    pub fn sft_jsonl_path(&self) -> PathBuf {
        self.sft_dir.join("agent_sft.jsonl")
    }

    /// Loads all valid episodes from `.zigma/agent_memory.jsonl`, safely skipping
    /// any truncated or malformed trailing lines.
    pub fn load_episodes(&self) -> Vec<ExperienceEpisode> {
        let Ok(raw) = std::fs::read_to_string(&self.memory_path) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(ep) = serde_json::from_str::<ExperienceEpisode>(trimmed) {
                out.push(ep);
            }
        }
        out
    }

    /// Records an everyday task episode, scrubbing potential secrets before persisting.
    pub fn record_episode(&self, input: RecordEpisodeInput) -> Result<ExperienceEpisode, String> {
        let guardrail = SecretGuardrail::new();
        let clean_prompt = scrub_text(&guardrail, input.user_prompt.trim(), 2000);
        let clean_response = scrub_text(&guardrail, input.assistant_response.trim(), 4000);
        if clean_prompt.is_empty() || clean_response.is_empty() {
            return Err("Episode prompt and response must be non-empty".into());
        }

        let seq = EPISODE_SEQ.fetch_add(1, Ordering::Relaxed);
        let now = crate::db::now_ms();
        let id = format!("ep_{now}_{seq}");

        let outcome_score = if input.tool_errors > 0 {
            -0.5
        } else if !input.tools_used.is_empty() {
            0.85
        } else if input.task_kind == "manual_lesson" {
            1.0
        } else {
            0.70
        };

        let distilled_lesson = match input.explicit_lesson {
            Some(l) if !l.trim().is_empty() => scrub_text(&guardrail, l.trim(), 400),
            _ => distill_lesson(
                &input.task_kind,
                &clean_prompt,
                &clean_response,
                &input.tools_used,
                &input.skills_used,
                input.tool_errors,
            ),
        };

        let keywords = extract_keywords(&format!(
            "{clean_prompt} {distilled_lesson} {} {}",
            input.tools_used.join(" "),
            input.skills_used.join(" ")
        ));

        let episode = ExperienceEpisode {
            id,
            timestamp_ms: now,
            task_kind: input.task_kind,
            user_prompt: clean_prompt,
            assistant_response: clean_response,
            tools_used: input.tools_used,
            skills_used: input.skills_used,
            tool_errors: input.tool_errors,
            outcome_score,
            user_feedback: None,
            distilled_lesson,
            keywords,
        };

        if let Some(parent) = self.memory_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating memory dir {}: {e}", parent.display()))?;
            }
        }
        let mut line = serde_json::to_string(&episode)
            .map_err(|e| format!("Failed serializing episode: {e}"))?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.memory_path)
            .map_err(|e| format!("Failed opening {}: {e}", self.memory_path.display()))?;
        file.write_all(line.as_bytes())
            .map_err(|e| format!("Failed appending episode: {e}"))?;
        let _ = file.flush();

        Ok(episode)
    }

    /// Applies explicit user feedback (`+1` thumbs-up or `-1` thumbs-down) to an episode
    /// and atomically rewrites the memory log.
    pub fn apply_feedback(
        &self,
        episode_id: &str,
        positive: bool,
    ) -> Result<ExperienceEpisode, String> {
        let mut episodes = self.load_episodes();
        let mut updated: Option<ExperienceEpisode> = None;
        for ep in &mut episodes {
            if ep.id == episode_id {
                ep.user_feedback = Some(if positive { 1 } else { -1 });
                ep.outcome_score = if positive { 1.0 } else { -1.0 };
                updated = Some(ep.clone());
                break;
            }
        }
        let Some(ep) = updated else {
            return Err(format!("Episode '{episode_id}' not found in memory"));
        };
        self.rewrite_episodes_atomic(&episodes)?;
        Ok(ep)
    }

    /// Retrieves up to `top_k` relevant past lessons for `query`, prioritizing
    /// high-scoring keyword matches and recent tasks, plus up to 1 caution lesson
    /// when a matching past failure exists.
    pub fn recall_relevant(&self, query: &str, top_k: usize) -> Vec<RetrievedLesson> {
        if top_k == 0 {
            return Vec::new();
        }
        let q_tokens: HashSet<String> = extract_keywords(query).into_iter().collect();
        if q_tokens.is_empty() {
            return Vec::new();
        }
        let episodes = self.load_episodes();
        if episodes.is_empty() {
            return Vec::new();
        }
        let now = crate::db::now_ms();
        let mut positive_hits: Vec<RetrievedLesson> = Vec::new();
        let mut caution_hits: Vec<RetrievedLesson> = Vec::new();

        for ep in episodes {
            let overlap = ep
                .keywords
                .iter()
                .filter(|k| q_tokens.contains(k.as_str()))
                .count();
            if overlap == 0 {
                continue;
            }
            let denom = (q_tokens.len().min(8) as f32).max(1.0);
            let lexical = (overlap as f32 / denom).min(1.5);
            let age_days = ((now.saturating_sub(ep.timestamp_ms)).max(0) as f32) / 86_400_000.0;
            let recency = 1.0 / (1.0 + 0.05 * age_days);

            if ep.outcome_score >= 0.0 {
                let quality = 0.5 + 0.5 * ep.outcome_score.clamp(0.0, 1.0);
                let score = lexical * quality * recency;
                positive_hits.push(RetrievedLesson {
                    episode_id: ep.id,
                    task_kind: ep.task_kind,
                    score,
                    is_caution: false,
                    lesson: ep.distilled_lesson,
                    tools_used: ep.tools_used,
                    skills_used: ep.skills_used,
                });
            } else if overlap >= 2 {
                let score = lexical * recency;
                caution_hits.push(RetrievedLesson {
                    episode_id: ep.id,
                    task_kind: ep.task_kind,
                    score,
                    is_caution: true,
                    lesson: ep.distilled_lesson,
                    tools_used: ep.tools_used,
                    skills_used: ep.skills_used,
                });
            }
        }

        positive_hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        caution_hits.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut selected: Vec<RetrievedLesson> = positive_hits.into_iter().take(top_k).collect();
        if let Some(caution) = caution_hits.into_iter().next() {
            if selected.len() >= top_k && top_k > 1 {
                selected.truncate(top_k - 1);
            }
            if selected.len() < top_k {
                selected.push(caution);
            }
        }
        selected
    }

    /// Formats recalled lessons into a concise Markdown block for system-prompt injection.
    pub fn format_recall_prompt(&self, query: &str, top_k: usize) -> String {
        let lessons = self.recall_relevant(query, top_k);
        if lessons.is_empty() {
            return String::new();
        }
        let mut out = String::from(
            "\n\n## Learned Memory from Past Everyday Tasks\nUse these verified lessons from previous Zigma tasks when relevant:\n",
        );
        for item in lessons {
            let tag = if item.is_caution {
                "CAUTION (avoid repeating)"
            } else {
                "LEARNED"
            };
            let tools = if item.tools_used.is_empty() {
                String::new()
            } else {
                format!(" [tools: {}]", item.tools_used.join(", "))
            };
            let skills = if item.skills_used.is_empty() {
                String::new()
            } else {
                format!(" [skills: {}]", item.skills_used.join(", "))
            };
            out.push_str(&format!(
                "- [{tag} | {}]{tools}{skills} {}\n",
                item.task_kind, item.lesson
            ));
        }
        out
    }

    /// Computes per-tool and per-skill success/failure scorecards across all recorded episodes,
    /// revealing which tools and skills work reliably and which ones fail or require caution.
    pub fn compute_tool_and_skill_scorecards(
        &self,
    ) -> (Vec<CapabilityScorecard>, Vec<CapabilityScorecard>) {
        let episodes = self.load_episodes();
        let tool_cards = aggregate_scorecards(&episodes, |ep| ep.tools_used.as_slice());
        let skill_cards = aggregate_scorecards(&episodes, |ep| ep.skills_used.as_slice());
        (tool_cards, skill_cards)
    }

    /// Distills recorded task & job episodes (what worked vs. what didn't, ranked by tool & skill
    /// reliability) into a validated `SKILL.md` under `<zigma_dir>/skills/<skill_id>/SKILL.md`.
    pub fn distill_learned_skill(
        &self,
        skill_id: &str,
        trigger: &str,
        task_kind_filter: Option<&str>,
    ) -> Result<PathBuf, String> {
        let clean_id = sanitize_skill_id(skill_id);
        if clean_id.is_empty() {
            return Err("skill_id must contain at least one ASCII alphanumeric character".into());
        }
        let episodes: Vec<ExperienceEpisode> = self
            .load_episodes()
            .into_iter()
            .filter(|ep| task_kind_filter.is_none_or(|f| ep.task_kind.eq_ignore_ascii_case(f)))
            .collect();
        if episodes.is_empty() {
            return Err("No matching episodes available to distill into a learned skill".into());
        }

        let tool_cards = aggregate_scorecards(&episodes, |ep| ep.tools_used.as_slice());
        let skill_cards = aggregate_scorecards(&episodes, |ep| ep.skills_used.as_slice());
        let mut allowed_tools: Vec<String> = tool_cards
            .iter()
            .filter(|c| c.successes > 0)
            .map(|c| c.name.clone())
            .take(12)
            .collect();
        allowed_tools.sort();
        allowed_tools.dedup();

        let mut worked: Vec<&ExperienceEpisode> = episodes
            .iter()
            .filter(|ep| ep.outcome_score >= 0.5 && ep.tool_errors == 0)
            .collect();
        worked.sort_by(|a, b| {
            b.outcome_score
                .total_cmp(&a.outcome_score)
                .then_with(|| b.timestamp_ms.cmp(&a.timestamp_ms))
        });

        let mut failed: Vec<&ExperienceEpisode> = episodes
            .iter()
            .filter(|ep| ep.outcome_score < 0.0 || ep.tool_errors > 0)
            .collect();
        failed.sort_by_key(|a| std::cmp::Reverse(a.timestamp_ms));

        let mut md = String::new();
        md.push_str("---\n");
        md.push_str(&format!("id: {clean_id}\n"));
        md.push_str(&format!("name: Learned Playbook ({clean_id})\n"));
        md.push_str("version: 1.0.0\n");
        md.push_str("risk_tier: read_only\n");
        md.push_str(&format!(
            "description: Auto-distilled lessons from {} Zigma task/job episode(s).\n",
            episodes.len()
        ));
        md.push_str(&format!("trigger: {}\n", trigger.replace('\n', " ").trim()));
        if !allowed_tools.is_empty() {
            md.push_str("allowed_tools:\n");
            for tool in &allowed_tools {
                md.push_str(&format!("  - {tool}\n"));
            }
        }
        md.push_str(
            "output_contract: Apply proven tool/skill recipes and avoid documented failure modes.\n",
        );
        md.push_str("---\n\n");
        md.push_str(&format!("# Learned Playbook: `{clean_id}`\n\n"));

        md.push_str("## What Worked (Proven Recipes)\n");
        if worked.is_empty() {
            md.push_str("- No verified successful episodes recorded yet.\n");
        } else {
            for ep in worked.into_iter().take(10) {
                let tools = if ep.tools_used.is_empty() {
                    "none".to_string()
                } else {
                    ep.tools_used.join(", ")
                };
                md.push_str(&format!(
                    "- **{}** (score {:.2}, tools: `{}`): {}\n",
                    ep.task_kind, ep.outcome_score, tools, ep.distilled_lesson
                ));
            }
        }

        md.push_str("\n## What Did Not Work (Avoid Repeating)\n");
        if failed.is_empty() {
            md.push_str("- No failure cautions recorded yet.\n");
        } else {
            for ep in failed.into_iter().take(10) {
                let tools = if ep.tools_used.is_empty() {
                    "none".to_string()
                } else {
                    ep.tools_used.join(", ")
                };
                md.push_str(&format!(
                    "- **{}** ({} error(s), tools: `{}`): {}\n",
                    ep.task_kind, ep.tool_errors, tools, ep.distilled_lesson
                ));
            }
        }

        if !tool_cards.is_empty() || !skill_cards.is_empty() {
            md.push_str("\n## Tool & Skill Reliability Scorecard\n");
            for card in tool_cards.iter().take(10) {
                md.push_str(&format!(
                    "- Tool `{}`: {}/{} succeeded ({:.0}%)\n",
                    card.name,
                    card.successes,
                    card.successes + card.failures,
                    card.success_rate * 100.0
                ));
            }
            for card in skill_cards.iter().take(10) {
                md.push_str(&format!(
                    "- Skill `{}`: {}/{} succeeded ({:.0}%)\n",
                    card.name,
                    card.successes,
                    card.successes + card.failures,
                    card.success_rate * 100.0
                ));
            }
        }

        // Validate generated SKILL.md against zigma-governance SkillSchema before saving.
        let parsed = parse_skill_document(&md, &clean_id);
        let errors: Vec<String> = parsed
            .schema
            .validate()
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .map(|d| format!("{}: {}", d.field, d.message))
            .collect();
        if !errors.is_empty() {
            return Err(format!(
                "Distilled skill failed schema validation: {}",
                errors.join("; ")
            ));
        }

        let zigma_root = self
            .memory_path
            .parent()
            .unwrap_or_else(|| Path::new(".zigma"));
        let skill_path = zigma_root.join("skills").join(&clean_id).join("SKILL.md");
        write_file_atomic(&skill_path, md.as_bytes())
            .map_err(|e| format!("Failed writing {}: {e}", skill_path.display()))?;
        Ok(skill_path)
    }

    /// Returns aggregate statistics about recorded episodes and SFT readiness.
    pub fn stats(&self) -> ContinuousLearningStats {
        let episodes = self.load_episodes();
        let mut positive = 0usize;
        let mut negative = 0usize;
        let mut golden = 0usize;
        let mut tool_workflows = 0usize;
        for ep in &episodes {
            if ep.outcome_score >= 0.0 {
                positive += 1;
            } else {
                negative += 1;
            }
            if ep.outcome_score >= 0.7 {
                golden += 1;
            }
            if !ep.tools_used.is_empty() && ep.tool_errors == 0 && ep.outcome_score >= 0.0 {
                tool_workflows += 1;
            }
        }
        ContinuousLearningStats {
            total_episodes: episodes.len(),
            positive_episodes: positive,
            negative_episodes: negative,
            golden_sft_ready: golden,
            tool_workflows_learned: tool_workflows,
            memory_path: self.memory_path.display().to_string(),
            sft_dataset_path: self.sft_txt_path().display().to_string(),
        }
    }

    /// Distills high-scoring episodes (`outcome_score >= min_score`) into deduplicated
    /// `.zigma/continuous_learning/agent_sft.txt` and `agent_sft.jsonl` files for weight fine-tuning.
    pub fn export_sft_dataset(&self, min_score: f32) -> Result<SftExportSummary, String> {
        let episodes = self.load_episodes();
        let mut seen = HashSet::new();
        let mut txt_buf = String::new();
        let mut jsonl_buf = String::new();
        let mut count = 0usize;

        for ep in episodes {
            if ep.outcome_score < min_score {
                continue;
            }
            let dedup_key = format!(
                "{}::{}",
                ep.user_prompt.to_ascii_lowercase(),
                ep.assistant_response.chars().take(120).collect::<String>()
            );
            if !seen.insert(dedup_key) {
                continue;
            }
            txt_buf.push_str(&format!(
                "User: {}\nAssistant: {}\n\n",
                ep.user_prompt.trim(),
                ep.assistant_response.trim()
            ));
            let row = serde_json::json!({
                "id": ep.id,
                "task_kind": ep.task_kind,
                "prompt": ep.user_prompt,
                "response": ep.assistant_response,
                "tools": ep.tools_used,
                "score": ep.outcome_score,
            });
            if let Ok(line) = serde_json::to_string(&row) {
                jsonl_buf.push_str(&line);
                jsonl_buf.push('\n');
            }
            count += 1;
        }

        if count == 0 {
            return Err(format!(
                "No episodes with score >= {min_score:.2} available for SFT export yet"
            ));
        }

        std::fs::create_dir_all(&self.sft_dir)
            .map_err(|e| format!("Failed creating {}: {e}", self.sft_dir.display()))?;
        let txt_path = self.sft_txt_path();
        let jsonl_path = self.sft_jsonl_path();
        write_file_atomic(&txt_path, txt_buf.as_bytes())
            .map_err(|e| format!("Failed writing {}: {e}", txt_path.display()))?;
        write_file_atomic(&jsonl_path, jsonl_buf.as_bytes())
            .map_err(|e| format!("Failed writing {}: {e}", jsonl_path.display()))?;

        let total_bytes = (txt_buf.len() + jsonl_buf.len()) as u64;
        Ok(SftExportSummary {
            examples_exported: count,
            txt_path,
            jsonl_path,
            total_bytes,
        })
    }

    fn rewrite_episodes_atomic(&self, episodes: &[ExperienceEpisode]) -> Result<(), String> {
        let mut buf = String::new();
        for ep in episodes {
            let line = serde_json::to_string(ep)
                .map_err(|e| format!("Failed serializing episode: {e}"))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        write_file_atomic(&self.memory_path, buf.as_bytes())
            .map_err(|e| format!("Failed saving {}: {e}", self.memory_path.display()))
    }
}

fn scrub_text(guardrail: &SecretGuardrail, raw: &str, max_chars: usize) -> String {
    let scrubbed = if guardrail.validate_prompt_template(raw).is_err() {
        "[REDACTED: potential secret material removed by SecretGuardrail]".to_string()
    } else {
        raw.to_string()
    };
    scrubbed.chars().take(max_chars).collect()
}

fn aggregate_scorecards<F>(episodes: &[ExperienceEpisode], extract: F) -> Vec<CapabilityScorecard>
where
    F: Fn(&ExperienceEpisode) -> &[String],
{
    struct Acc {
        successes: usize,
        failures: usize,
        score_sum: f32,
        latest_caution: Option<(i64, String)>,
    }
    let mut map: HashMap<String, Acc> = HashMap::new();
    for ep in episodes {
        let is_failure = ep.outcome_score < 0.0 || ep.tool_errors > 0;
        let mut seen = HashSet::new();
        for raw_name in extract(ep) {
            let name = raw_name.trim();
            if name.is_empty() || !seen.insert(name.to_string()) {
                continue;
            }
            let entry = map.entry(name.to_string()).or_insert(Acc {
                successes: 0,
                failures: 0,
                score_sum: 0.0,
                latest_caution: None,
            });
            if is_failure {
                entry.failures += 1;
                if entry
                    .latest_caution
                    .as_ref()
                    .is_none_or(|(ts, _)| ep.timestamp_ms >= *ts)
                {
                    entry.latest_caution = Some((ep.timestamp_ms, ep.distilled_lesson.clone()));
                }
            } else {
                entry.successes += 1;
            }
            entry.score_sum += ep.outcome_score;
        }
    }
    let mut out: Vec<CapabilityScorecard> = map
        .into_iter()
        .map(|(name, acc)| {
            let total = (acc.successes + acc.failures).max(1) as f32;
            CapabilityScorecard {
                name,
                successes: acc.successes,
                failures: acc.failures,
                success_rate: acc.successes as f32 / total,
                avg_score: acc.score_sum / total,
                latest_caution: acc.latest_caution.map(|(_, s)| s),
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.success_rate
            .total_cmp(&a.success_rate)
            .then_with(|| (b.successes + b.failures).cmp(&(a.successes + a.failures)))
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

fn distill_lesson(
    task_kind: &str,
    prompt: &str,
    response: &str,
    tools_used: &[String],
    skills_used: &[String],
    tool_errors: usize,
) -> String {
    let p_short: String = prompt
        .replace('\n', " ")
        .chars()
        .take(120)
        .collect::<String>()
        .trim()
        .to_string();
    let r_short: String = response
        .replace('\n', " ")
        .chars()
        .take(200)
        .collect::<String>()
        .trim()
        .to_string();
    let skill_note = if skills_used.is_empty() {
        String::new()
    } else {
        format!(" skills [{}]", skills_used.join(", "))
    };
    if tool_errors > 0 {
        format!("Task '{p_short}'{skill_note} hit {tool_errors} tool error(s) -> {r_short}")
    } else if !tools_used.is_empty() {
        format!(
            "For '{p_short}' ({task_kind}), tools [{}]{skill_note} succeeded -> {r_short}",
            tools_used.join(", ")
        )
    } else {
        format!("For '{p_short}'{skill_note} -> {r_short}")
    }
}

/// Extracts deduplicated lowercase keywords (>= 3 chars, stop-words filtered).
pub fn extract_keywords(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for token in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let norm = token
            .trim_matches(|c: char| c == '_' || c == '-')
            .to_ascii_lowercase();
        if norm.len() < 3 || norm.len() > 40 {
            continue;
        }
        if STOP_WORDS.contains(&norm.as_str()) {
            continue;
        }
        if seen.insert(norm.clone()) {
            out.push(norm);
            if out.len() >= 32 {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_learning_records_recalls_feedback_and_exports_sft() {
        let dir = std::env::temp_dir().join(format!(
            "zigma_continuous_learning_test_{}",
            crate::db::now_ms()
        ));
        let engine = ContinuousLearningEngine::new(dir.clone());

        let ep1 = engine
            .record_episode(RecordEpisodeInput {
                task_kind: "tool_workflow".into(),
                user_prompt: "Check distributed training step time on GTX 1070 worker".into(),
                assistant_response:
                    "Rebalancing stage_split_layer to 5 balances Mac Metal and GTX 1070 VRAM."
                        .into(),
                tools_used: vec!["query_training_runs".into()],
                skills_used: vec!["cluster-tuning".into()],
                tool_errors: 0,
                explicit_lesson: None,
            })
            .expect("record ep1");
        assert!(ep1.outcome_score >= 0.8);

        let ep2 = engine
            .record_episode(RecordEpisodeInput {
                task_kind: "cargo_verify".into(),
                user_prompt: "Run cargo check on zigma-ui".into(),
                assistant_response: "Failed with missing import".into(),
                tools_used: vec!["cargo_check".into()],
                skills_used: vec!["build-check".into()],
                tool_errors: 1,
                explicit_lesson: None,
            })
            .expect("record ep2");
        assert!(ep2.outcome_score < 0.0);

        // Scorecards separate what worked vs what failed across tools and skills
        let (tool_cards, skill_cards) = engine.compute_tool_and_skill_scorecards();
        assert_eq!(tool_cards.len(), 2);
        assert_eq!(tool_cards[0].name, "query_training_runs");
        assert!((tool_cards[0].success_rate - 1.0).abs() < 1e-6);
        assert_eq!(skill_cards[0].name, "cluster-tuning");
        assert!(skill_cards
            .iter()
            .any(|c| c.name == "build-check" && c.failures == 1));

        // Distill validated SKILL.md capturing both proven recipes and failure cautions
        let skill_md_path = engine
            .distill_learned_skill(
                "learned-ops",
                "Use when planning cluster runs or checking builds.",
                None,
            )
            .expect("distill skill");
        assert!(skill_md_path.is_file());
        let skill_md = std::fs::read_to_string(&skill_md_path).expect("read skill");
        assert!(skill_md.contains("What Worked"));
        assert!(skill_md.contains("What Did Not Work"));
        assert!(skill_md.contains("query_training_runs"));
        assert!(skill_md.contains("cargo_check"));

        // Positive recall retrieves relevant GTX 1070 split lesson
        let hits = engine.recall_relevant("How do I tune GTX 1070 stage split?", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].episode_id, ep1.id);
        assert!(!hits[0].is_caution);

        // Feedback updates score and persists atomically
        let boosted = engine.apply_feedback(&ep1.id, true).expect("thumbs up");
        assert!((boosted.outcome_score - 1.0).abs() < 1e-6);

        // Export SFT corpus includes only high-scoring episode
        let export = engine.export_sft_dataset(0.7).expect("export sft");
        assert_eq!(export.examples_exported, 1);
        assert!(export.txt_path.is_file());
        assert!(export.jsonl_path.is_file());
        let txt = std::fs::read_to_string(&export.txt_path).unwrap();
        assert!(txt.contains("User: Check distributed training"));
        assert!(txt.contains("Assistant: Rebalancing stage_split_layer"));

        let stats = engine.stats();
        assert_eq!(stats.total_episodes, 2);
        assert_eq!(stats.golden_sft_ready, 1);
        assert_eq!(stats.tool_workflows_learned, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

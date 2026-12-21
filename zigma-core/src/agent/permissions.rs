//! 3-Tier Permission Guardrails for Zigma Agent automation.
//!
//! - **Tier 1 (Read-Only):** Auto-permitted (code/git inspection, ZirconDb queries, worker probes, pre-flight checks).
//! - **Tier 2 (Bounded Automation):** Configurable / approval-gated with explicit retry/step caps and non-destructive naming.
//! - **Tier 3 (Destructive / High-Impact):** Always requires explicit user confirmation.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Safety tier classifying every action the Zigma Agent can request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionTier {
    Tier1ReadOnly,
    Tier2BoundedAutomation,
    Tier3Destructive,
}

/// Concrete action requested by the Agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentAction {
    // Tier 1 — Read-Only
    ReadWorkspaceFile {
        path: String,
    },
    SearchWorkspace {
        query: String,
    },
    GitInspect,
    QueryZirconDb,
    ProbeWorker {
        endpoint: String,
    },
    RunPreflightCheck,
    InspectWatchdog,

    // Tier 2 — Bounded Automation
    StartTrainingRun {
        preset: String,
        steps: usize,
        output_path: Option<PathBuf>,
    },
    PauseOrCancelRun {
        run_id: String,
    },
    RunCargoVerify {
        subcommand: String,
    },
    TriggerCheckpointSave {
        run_id: String,
    },
    PushToImageStudio {
        mode: String,
    },

    // Tier 3 — Destructive / High-Impact
    DeleteCheckpoint {
        path: PathBuf,
    },
    DeleteDataset {
        path: PathBuf,
    },
    OverwriteArtifact {
        path: PathBuf,
    },
    ModifyAuthOrTls {
        detail: String,
    },

    // External MCP & Skill actions (conservative defaults; never auto-approve mutating/network/secret)
    InvokeMcpTool {
        server: String,
        tool: String,
        mutating: bool,
        network_egress: bool,
        touches_secrets: bool,
    },
    ActivateSkill {
        skill_id: String,
        risk_tier: crate::mcp::skills::SkillRiskTier,
    },
}

impl AgentAction {
    pub fn tier(&self) -> PermissionTier {
        match self {
            Self::ReadWorkspaceFile { .. }
            | Self::SearchWorkspace { .. }
            | Self::GitInspect
            | Self::QueryZirconDb
            | Self::ProbeWorker { .. }
            | Self::RunPreflightCheck
            | Self::InspectWatchdog => PermissionTier::Tier1ReadOnly,

            Self::StartTrainingRun { output_path, .. } => {
                // Escalate to Tier 3 if the target output file already exists on disk!
                if output_path.as_ref().is_some_and(|p| p.exists()) {
                    PermissionTier::Tier3Destructive
                } else {
                    PermissionTier::Tier2BoundedAutomation
                }
            }
            Self::PauseOrCancelRun { .. }
            | Self::RunCargoVerify { .. }
            | Self::TriggerCheckpointSave { .. }
            | Self::PushToImageStudio { .. } => PermissionTier::Tier2BoundedAutomation,

            Self::DeleteCheckpoint { .. }
            | Self::DeleteDataset { .. }
            | Self::OverwriteArtifact { .. }
            | Self::ModifyAuthOrTls { .. } => PermissionTier::Tier3Destructive,

            Self::InvokeMcpTool {
                mutating,
                network_egress,
                touches_secrets,
                ..
            } => {
                if *mutating || *network_egress || *touches_secrets {
                    PermissionTier::Tier3Destructive
                } else {
                    PermissionTier::Tier1ReadOnly
                }
            }
            Self::ActivateSkill { risk_tier, .. } => match risk_tier {
                crate::mcp::skills::SkillRiskTier::ReadOnly => PermissionTier::Tier1ReadOnly,
                crate::mcp::skills::SkillRiskTier::Mutating => {
                    PermissionTier::Tier2BoundedAutomation
                }
                crate::mcp::skills::SkillRiskTier::Privileged => PermissionTier::Tier3Destructive,
            },
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::ReadWorkspaceFile { path } => format!("Read workspace file '{path}'"),
            Self::SearchWorkspace { query } => format!("Search workspace for '{query}'"),
            Self::GitInspect => "Inspect git status / diff / log".into(),
            Self::QueryZirconDb => "Query ZirconDb runs & telemetry".into(),
            Self::ProbeWorker { endpoint } => format!("Probe worker '{endpoint}'"),
            Self::RunPreflightCheck => "Run pre-flight config & hardware check".into(),
            Self::InspectWatchdog => "Evaluate live telemetry watchdog".into(),
            Self::StartTrainingRun { preset, steps, .. } => {
                format!("Start bounded training run '{preset}' ({steps} steps)")
            }
            Self::PauseOrCancelRun { run_id } => format!("Pause/cancel run '{run_id}'"),
            Self::RunCargoVerify { subcommand } => format!("Run 'cargo {subcommand}' verification"),
            Self::TriggerCheckpointSave { run_id } => {
                format!("Trigger atomic checkpoint save for '{run_id}'")
            }
            Self::PushToImageStudio { mode } => format!("Push prompt to Image Studio ({mode})"),
            Self::DeleteCheckpoint { path } => {
                format!("DELETE checkpoint '{}'", path.display())
            }
            Self::DeleteDataset { path } => format!("DELETE dataset '{}'", path.display()),
            Self::OverwriteArtifact { path } => {
                format!("OVERWRITE existing artifact '{}'", path.display())
            }
            Self::ModifyAuthOrTls { detail } => format!("Modify auth/TLS settings ({detail})"),
            Self::InvokeMcpTool {
                server,
                tool,
                mutating,
                network_egress,
                touches_secrets,
            } => {
                let mut flags = Vec::new();
                if *mutating {
                    flags.push("mutating");
                }
                if *network_egress {
                    flags.push("network_egress");
                }
                if *touches_secrets {
                    flags.push("touches_secrets");
                }
                if flags.is_empty() {
                    format!("Invoke read-only MCP tool 'mcp.{server}.{tool}'")
                } else {
                    format!(
                        "Invoke MCP tool 'mcp.{server}.{tool}' [{}]",
                        flags.join(", ")
                    )
                }
            }
            Self::ActivateSkill {
                skill_id,
                risk_tier,
            } => format!("Activate skill '{skill_id}' (risk_tier={risk_tier})"),
        }
    }
}

/// Configurable bounds for Tier-2 automation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutomationBudget {
    pub allow_tier2_auto: bool,
    pub max_steps_per_run: usize,
    pub max_retries: usize,
    pub retries_used: usize,
}

impl Default for AutomationBudget {
    fn default() -> Self {
        Self {
            allow_tier2_auto: false,
            max_steps_per_run: 500,
            max_retries: 2,
            retries_used: 0,
        }
    }
}

/// Outcome of evaluating an `AgentAction` against `PermissionGate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionDecision {
    Allowed,
    NeedsApproval {
        tier: PermissionTier,
        reason: String,
    },
    Denied {
        reason: String,
    },
}

/// Evaluates actions against Zigma's 3-tier safety policy and automation budget.
#[derive(Debug, Clone, Default)]
pub struct PermissionGate {
    pub budget: AutomationBudget,
}

impl PermissionGate {
    pub fn new(budget: AutomationBudget) -> Self {
        Self { budget }
    }

    pub fn evaluate(&self, action: &AgentAction, explicitly_approved: bool) -> PermissionDecision {
        let tier = action.tier();
        match tier {
            PermissionTier::Tier1ReadOnly => PermissionDecision::Allowed,
            PermissionTier::Tier2BoundedAutomation => {
                if self.budget.retries_used >= self.budget.max_retries {
                    return PermissionDecision::Denied {
                        reason: format!(
                            "Tier-2 retry budget exhausted ({}/{})",
                            self.budget.retries_used, self.budget.max_retries
                        ),
                    };
                }
                if let AgentAction::StartTrainingRun { steps, .. } = action {
                    if *steps > self.budget.max_steps_per_run && !explicitly_approved {
                        return PermissionDecision::NeedsApproval {
                            tier,
                            reason: format!(
                                "Requested {steps} steps exceeds Tier-2 auto cap ({})",
                                self.budget.max_steps_per_run
                            ),
                        };
                    }
                }
                if self.budget.allow_tier2_auto || explicitly_approved {
                    PermissionDecision::Allowed
                } else {
                    PermissionDecision::NeedsApproval {
                        tier,
                        reason: format!(
                            "Bounded automation action '{}' requires user approval",
                            action.summary()
                        ),
                    }
                }
            }
            PermissionTier::Tier3Destructive => {
                if explicitly_approved {
                    PermissionDecision::Allowed
                } else {
                    PermissionDecision::NeedsApproval {
                        tier,
                        reason: format!(
                            "High-impact/destructive action '{}' requires explicit Tier-3 confirmation",
                            action.summary()
                        ),
                    }
                }
            }
        }
    }
}

/// Produces a non-destructive sibling path (e.g. `lora_v2.safetensors`, `lora_v3.safetensors`, ...)
/// if `target` already exists, falling back to a unique timestamped suffix so it never collides.
pub fn suggest_non_destructive_path(target: &Path) -> PathBuf {
    if !target.exists() {
        return target.to_path_buf();
    }
    let stem = target
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let ext = target.extension().and_then(|e| e.to_str());
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    for idx in 2..=999 {
        let name = match ext {
            Some(e) => format!("{stem}_v{idx}.{e}"),
            None => format!("{stem}_v{idx}"),
        };
        let candidate = parent.join(name);
        if !candidate.exists() {
            return candidate;
        }
    }
    let ts = crate::db::now_ms();
    let fallback_name = match ext {
        Some(e) => format!("{stem}_{ts}.{e}"),
        None => format!("{stem}_{ts}"),
    };
    parent.join(fallback_name)
}

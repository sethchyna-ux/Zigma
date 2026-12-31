//! Early-Warning Watchdog (Pre-Flight & Live Telemetry) and Repeated-Failure Escalation Engine.

use crate::agent::context::{AgentContextPacket, WorkerCapabilitySnapshot};
use crate::db::MetricPoint;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Severity level for watchdog diagnostics and pre-flight checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchdogSeverity {
    Info,
    Warning,
    Critical,
}

/// Specific anomaly category detected by the live telemetry watchdog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnomalyKind {
    NonFiniteMetric,
    LossSpike,
    LossPlateau,
    GradNormJump,
    StepTimeRegression,
    PreflightViolation,
}

/// Actionable diagnostic alert emitted by the watchdog.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WatchdogAlert {
    pub severity: WatchdogSeverity,
    pub kind: AnomalyKind,
    pub title: String,
    pub detail: String,
    pub recommendations: Vec<String>,
    pub step: Option<u64>,
}

/// Configuration snapshot validated before launching local or remote VLM / LoRA / LLM training.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreflightConfig {
    pub run_kind: String, // "text", "vlm", "image_lora", "video_lora"
    pub model_path: Option<PathBuf>,
    pub dataset_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub is_sdxl: bool,
    pub base_storage_f16: bool,
    pub allow_cuda_sdxl: bool,
    pub learning_rate: f64,
    pub grad_clip_norm: f64,
    pub micro_batches: usize,
    pub resolution: Option<usize>,
    pub worker: Option<WorkerCapabilitySnapshot>,
}

/// Outcome of pre-flight validation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreflightReport {
    pub passed: bool,
    pub alerts: Vec<WatchdogAlert>,
}

/// Validates training configuration, dataset integrity, Pascal (`sm_61`) / FP16 guardrails,
/// and remote worker auth/model-dir readiness before launching a run.
pub fn run_preflight_check(cfg: &PreflightConfig) -> PreflightReport {
    let mut alerts = Vec::new();

    if !cfg.learning_rate.is_finite() || cfg.learning_rate <= 0.0 {
        alerts.push(WatchdogAlert {
            severity: WatchdogSeverity::Critical,
            kind: AnomalyKind::PreflightViolation,
            title: "Invalid learning rate".into(),
            detail: format!("learning_rate={} must be finite and > 0", cfg.learning_rate),
            recommendations: vec![
                "Set --learning-rate (or --vision-lr / --llm-lr) to a positive value such as 1e-4."
                    .into(),
            ],
            step: None,
        });
    } else if cfg.learning_rate > 5e-3 {
        alerts.push(WatchdogAlert {
            severity: WatchdogSeverity::Warning,
            kind: AnomalyKind::PreflightViolation,
            title: "Aggressive learning rate may diverge".into(),
            detail: format!(
                "learning_rate={:.2e} is high for {} training",
                cfg.learning_rate, cfg.run_kind
            ),
            recommendations: vec![
                "Consider lowering LR to 1e-4..5e-4 and enabling --grad-clip 1.0.".into(),
            ],
            step: None,
        });
    }

    if cfg.grad_clip_norm <= 0.0 || !cfg.grad_clip_norm.is_finite() {
        alerts.push(WatchdogAlert {
            severity: WatchdogSeverity::Warning,
            kind: AnomalyKind::PreflightViolation,
            title: "Gradient clipping disabled".into(),
            detail: "Unclipped gradients can cause FP16 overflow on Metal and Pascal CUDA.".into(),
            recommendations: vec!["Set --grad-clip 1.0 (or 0.5 for VLM/LoRA).".into()],
            step: None,
        });
    }

    // Dataset validation
    if let Some(ref ds) = cfg.dataset_path {
        if !ds.exists() {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Critical,
                kind: AnomalyKind::PreflightViolation,
                title: "Dataset path missing".into(),
                detail: format!("Dataset '{}' does not exist.", ds.display()),
                recommendations: vec![
                    "Check --data / --vision-data / --image-dir / --video-dir path.".into(),
                ],
                step: None,
            });
        } else if ds.is_file() {
            let len = std::fs::metadata(ds).map(|m| m.len()).unwrap_or(0);
            if len == 0 {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Critical,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Empty dataset file".into(),
                    detail: format!("Dataset file '{}' is 0 bytes.", ds.display()),
                    recommendations: vec!["Regenerate or point to a populated dataset file.".into()],
                    step: None,
                });
            } else if ds
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
            {
                if let Ok(file) = std::fs::File::open(ds) {
                    use std::io::{BufRead, BufReader};
                    let mut bad_lines = 0usize;
                    for line in BufReader::new(file)
                        .lines()
                        .take(50)
                        .map_while(Result::ok)
                        .filter(|l| !l.trim().is_empty())
                    {
                        if serde_json::from_str::<serde_json::Value>(&line).is_err() {
                            bad_lines += 1;
                        }
                    }
                    if bad_lines > 0 {
                        alerts.push(WatchdogAlert {
                            severity: WatchdogSeverity::Critical,
                            kind: AnomalyKind::PreflightViolation,
                            title: "Corrupt JSONL dataset entries".into(),
                            detail: format!(
                                "Detected {bad_lines} malformed JSON line(s) in first 50 rows of '{}'.",
                                ds.display()
                            ),
                            recommendations: vec!["Repair or re-extract the JSONL dataset before training.".into()],
                            step: None,
                        });
                    }
                }
            }
        } else if ds.is_dir() {
            let count = std::fs::read_dir(ds)
                .map(|rd| rd.flatten().count())
                .unwrap_or(0);
            if count == 0 {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Critical,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Empty dataset directory".into(),
                    detail: format!("Directory '{}' contains no files.", ds.display()),
                    recommendations: vec![
                        "Add training samples or run scripts/prepare-starter-datasets.py.".into(),
                    ],
                    step: None,
                });
            }
        }
    }

    // Model path check (distinguish local coordinator path vs. remote worker --allowed-model-dir)
    let has_remote_worker = cfg
        .worker
        .as_ref()
        .and_then(|w| w.endpoint.as_ref())
        .is_some();
    if let Some(ref mp) = cfg.model_path {
        if !mp.is_file() {
            if has_remote_worker {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Info,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Model path resolved on remote worker".into(),
                    detail: format!(
                        "'{}' is not on the local coordinator; ensure it exists on the remote worker inside --allowed-model-dir.",
                        mp.display()
                    ),
                    recommendations: vec![
                        "Verify the path exists on the remote worker host and is permitted by --allowed-model-dir.".into(),
                    ],
                    step: None,
                });
            } else {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Critical,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Base model file missing".into(),
                    detail: format!("Base model '{}' not found on local disk.", mp.display()),
                    recommendations: vec![
                        "Verify --base-model path or download the checkpoint.".into()
                    ],
                    step: None,
                });
            }
        }
    }

    // Non-destructive output overwrite warning
    if let Some(ref out) = cfg.output_path {
        if out.exists() {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Warning,
                kind: AnomalyKind::PreflightViolation,
                title: "Output artifact already exists".into(),
                detail: format!(
                    "Target '{}' already exists; overwriting requires explicit Tier-3 confirmation.",
                    out.display()
                ),
                recommendations: vec![
                    "Pick a distinct output filename (e.g. append _v2) to preserve existing weights.".into(),
                ],
                step: None,
            });
        }
    }

    // Worker & Pascal sm_61 / FP16 / SDXL guardrails
    if let Some(ref w) = cfg.worker {
        if let Some(ref ep) = w.endpoint {
            if !w.reachable {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Critical,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Remote worker unreachable".into(),
                    detail: format!("Worker endpoint '{ep}' did not respond to probe."),
                    recommendations: vec![
                        "Verify zigma-node is running on the worker and firewall/port 50051 is open.".into(),
                        "Check ZIGMA_RPC_TOKEN matches worker auth configuration.".into(),
                    ],
                    step: None,
                });
            }
            if !w.rpc_token_configured {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Warning,
                    kind: AnomalyKind::PreflightViolation,
                    title: "ZIGMA_RPC_TOKEN not configured".into(),
                    detail: format!("Connecting to remote worker '{ep}' without ZIGMA_RPC_TOKEN."),
                    recommendations: vec!["Set ZIGMA_RPC_TOKEN if the worker enforces bearer auth, and verify --allowed-model-dir.".into()],
                    step: None,
                });
            }
        }

        let is_pascal = w.arch.as_deref().is_some_and(|a| {
            a.contains("sm_61")
                || a.to_ascii_lowercase().contains("pascal")
                || a.contains("1070")
                || a.contains("1080")
        }) || w.native_bf16 == Some(false);
        let low_vram = w.vram_mib.is_some_and(|v| v <= 8192);

        if is_pascal || low_vram {
            if !cfg.base_storage_f16 && matches!(cfg.run_kind.as_str(), "image_lora" | "video_lora")
            {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Warning,
                    kind: AnomalyKind::PreflightViolation,
                    title: "Pascal / 8 GiB VRAM: enable FP16 frozen storage + F32 compute".into(),
                    detail: format!(
                        "Worker arch={:?}, vram={:?} MiB lacks native BF16 and has tight VRAM.",
                        w.arch, w.vram_mib
                    ),
                    recommendations: vec![
                        "Enable --base-storage-f16 (FP16 frozen storage with F32 compute & finite clamping).".into(),
                    ],
                    step: None,
                });
            }
            if cfg.is_sdxl && !cfg.allow_cuda_sdxl {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Critical,
                    kind: AnomalyKind::PreflightViolation,
                    title: "SDXL guardrail triggered on <12 GiB Pascal GPU".into(),
                    detail: "SDXL LoRA training exceeds 8 GiB VRAM unless explicitly overridden.".into(),
                    recommendations: vec![
                        "Use SD 1.5 for 8 GiB Pascal, or pass --allow-cuda-sdxl with --base-storage-f16 and --micro-batches 1.".into(),
                    ],
                    step: None,
                });
            }
            if cfg.run_kind == "video_lora" && cfg.resolution.is_some_and(|r| r > 96) {
                alerts.push(WatchdogAlert {
                    severity: WatchdogSeverity::Warning,
                    kind: AnomalyKind::PreflightViolation,
                    title: "High Video LoRA resolution on 8 GiB VRAM".into(),
                    detail: format!(
                        "Resolution {:?} may OOM during 3D UNet backward on 8 GiB Pascal.",
                        cfg.resolution
                    ),
                    recommendations: vec![
                        "Use --resolution 64 --num-frames 4 --lora-rank 4 for reliable 8 GiB Video LoRA.".into(),
                    ],
                    step: None,
                });
            }
        }
    }

    let passed = !alerts
        .iter()
        .any(|a| a.severity == WatchdogSeverity::Critical);
    PreflightReport { passed, alerts }
}

/// Evaluates a live telemetry window (`MetricPoint`s ordered by ascending step) and returns
/// early-warning alerts for `NaN`/`Inf`, loss spikes, plateaus, grad-norm jumps, and step-time regressions.
pub fn evaluate_telemetry_window(points: &[MetricPoint]) -> Vec<WatchdogAlert> {
    let mut alerts = Vec::new();
    let Some(latest) = points.last() else {
        return alerts;
    };

    // 1. Non-finite metrics (NaN / Inf)
    if !latest.train_loss.is_finite()
        || !latest.grad_norm.is_finite()
        || latest.val_loss.is_some_and(|v| !v.is_finite())
    {
        alerts.push(WatchdogAlert {
            severity: WatchdogSeverity::Critical,
            kind: AnomalyKind::NonFiniteMetric,
            title: format!("Non-finite telemetry at step {}", latest.step),
            detail: format!(
                "train_loss={}, grad_norm={}, val_loss={:?}",
                latest.train_loss, latest.grad_norm, latest.val_loss
            ),
            recommendations: vec![
                "Halt run immediately and resume from last finite checkpoint.".into(),
                "Lower --learning-rate / --vision-lr / --llm-lr by 2x-5x and enforce --grad-clip 1.0.".into(),
                "On Pascal (sm_61) or Metal FP16, ensure FP32 compute accumulation and finite clamping.".into(),
            ],
            step: Some(latest.step),
        });
        return alerts;
    }

    if points.len() < 4 {
        return alerts;
    }

    let baseline_end = points.len().saturating_sub(2);
    let baseline = points.get(..baseline_end).unwrap_or(&[]);
    let recent = points.get(baseline_end..).unwrap_or(&[]);

    // 2. Sustained Loss Spike
    let finite_base_losses: Vec<f64> = baseline
        .iter()
        .map(|p| p.train_loss)
        .filter(|v| v.is_finite())
        .collect();
    if !finite_base_losses.is_empty() && !recent.is_empty() {
        let base_mean = finite_base_losses.iter().sum::<f64>() / finite_base_losses.len() as f64;
        let recent_mean = recent.iter().map(|p| p.train_loss).sum::<f64>() / recent.len() as f64;
        if base_mean > 0.05 && (recent_mean > base_mean * 1.8 || recent_mean - base_mean > 2.5) {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Warning,
                kind: AnomalyKind::LossSpike,
                title: format!("Sustained loss spike at step {}", latest.step),
                detail: format!(
                    "Recent loss mean {recent_mean:.4} jumped above baseline {base_mean:.4} (lr={:.2e}).",
                    latest.lr
                ),
                recommendations: vec![
                    "Reduce learning rate (--vision-lr / --llm-lr / --learning-rate) by 50%.".into(),
                    "Tighten --grad-clip and inspect recent batch samples for corrupt images/captions.".into(),
                ],
                step: Some(latest.step),
            });
        }
    }

    // 3. Loss Plateau (stalled learning over >= 12 steps)
    if points.len() >= 12 {
        let tail = points.get(points.len() - 12..).unwrap_or(&[]);
        let mean = tail.iter().map(|p| p.train_loss).sum::<f64>() / tail.len() as f64;
        let var = tail
            .iter()
            .map(|p| (p.train_loss - mean).powi(2))
            .sum::<f64>()
            / tail.len() as f64;
        if mean > 0.5 && var < 1e-5 {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Warning,
                kind: AnomalyKind::LossPlateau,
                title: format!(
                    "Loss plateau detected over last 12 steps (step {})",
                    latest.step
                ),
                detail: format!(
                    "Mean loss {mean:.4} with variance {var:.2e} (lr={:.2e}).",
                    latest.lr
                ),
                recommendations: vec![
                    "Check if --freeze-llm or LR warmup/decay has effectively zeroed updates."
                        .into(),
                    "Increase LR slightly or verify dataset shuffling / target diversity.".into(),
                ],
                step: Some(latest.step),
            });
        }
    }

    // 4. Gradient Norm Jump
    let base_grads: Vec<f64> = baseline
        .iter()
        .map(|p| p.grad_norm)
        .filter(|g| g.is_finite() && *g > 0.0)
        .collect();
    if !base_grads.is_empty() {
        let mean_grad = base_grads.iter().sum::<f64>() / base_grads.len() as f64;
        if latest.grad_norm > (mean_grad * 5.0).max(50.0) {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Warning,
                kind: AnomalyKind::GradNormJump,
                title: format!("Gradient norm jump at step {}", latest.step),
                detail: format!(
                    "grad_norm={:.2} vs baseline mean {:.2}.",
                    latest.grad_norm, mean_grad
                ),
                recommendations: vec![
                    "Lower --grad-clip (e.g. 0.5 - 1.0) and decrease learning rate.".into(),
                ],
                step: Some(latest.step),
            });
        }
    }

    // 5. Step-Time Regression (only average points with finite step_ms > 1.0 to handle sparse eval rows)
    let base_steps: Vec<f64> = baseline
        .iter()
        .map(|p| p.step_ms)
        .filter(|ms| ms.is_finite() && *ms > 1.0)
        .collect();
    let recent_steps: Vec<f64> = recent
        .iter()
        .map(|p| p.step_ms)
        .filter(|ms| ms.is_finite() && *ms > 1.0)
        .collect();
    if base_steps.len() >= 3 && !recent_steps.is_empty() {
        let base_ms = base_steps.iter().sum::<f64>() / base_steps.len() as f64;
        let recent_ms = recent_steps.iter().sum::<f64>() / recent_steps.len() as f64;
        if recent_ms > base_ms * 1.75 && recent_ms - base_ms > 50.0 {
            alerts.push(WatchdogAlert {
                severity: WatchdogSeverity::Warning,
                kind: AnomalyKind::StepTimeRegression,
                title: format!("Step-time regression at step {}", latest.step),
                detail: format!(
                    "Recent step_ms {recent_ms:.1} ms vs baseline {base_ms:.1} ms (rpc_ms={:.1} ms).",
                    latest.rpc_ms
                ),
                recommendations: vec![
                    "Check GPU thermal throttling, background VRAM pressure (clear SD cache), or --micro-batches.".into(),
                    "If distributed, inspect network latency (rpc_ms) to the worker node.".into(),
                ],
                step: Some(latest.step),
            });
        }
    }

    alerts
}

/// Normalizes an error string by stripping volatile numbers, hex addresses, and timestamps
/// so repeated failures of the same root cause map to an identical signature.
pub fn normalize_error_signature(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(160));
    let mut in_num = false;
    for ch in raw.trim().chars().take(240) {
        if ch.is_ascii_digit() {
            if !in_num {
                out.push('#');
                in_num = true;
            }
        } else {
            in_num = false;
            out.push(ch.to_ascii_lowercase());
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Forensic escalation report produced when repeated identical failures trigger the loop breaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureEscalationReport {
    pub action_class: String,
    pub normalized_signature: String,
    pub consecutive_count: usize,
    pub error_tail: Vec<String>,
    pub git_diff_stat: String,
    pub latest_metric: Option<MetricPoint>,
    pub diagnosis: String,
    pub fix_options: Vec<String>,
}

/// Tracks **strictly consecutive** identical error signatures per `scope` (e.g. `action_class` or
/// `action_class::run_id`) and halts blind retries without leaking streaks across unrelated runs or commands.
#[derive(Debug, Clone)]
pub struct RepeatedFailureDetector {
    threshold: usize,
    /// Maps `scope` -> `(last_normalized_signature, consecutive_error_tail)`.
    streaks: HashMap<String, (String, Vec<String>)>,
}

impl Default for RepeatedFailureDetector {
    fn default() -> Self {
        Self::new(2)
    }
}

impl RepeatedFailureDetector {
    pub fn new(threshold: usize) -> Self {
        Self {
            threshold: threshold.max(2),
            streaks: HashMap::new(),
        }
    }

    /// Resets failure streak for an action scope upon a successful execution.
    pub fn record_success(&mut self, action_scope: &str) {
        self.streaks.remove(action_scope);
    }

    /// Records a failure under `action_scope`. If the normalized error signature differs from the
    /// previous failure in the same scope, the streak resets to 1 (strictly consecutive).
    /// Returns `Some(FailureEscalationReport)` once `consecutive_count >= threshold`.
    pub fn record_failure(
        &mut self,
        action_scope: &str,
        raw_error: &str,
        ctx: Option<&AgentContextPacket>,
    ) -> Option<FailureEscalationReport> {
        let sig = normalize_error_signature(raw_error);
        let entry = self
            .streaks
            .entry(action_scope.to_string())
            .or_insert_with(|| (sig.clone(), Vec::new()));

        if entry.0 != sig {
            entry.0 = sig.clone();
            entry.1.clear();
        }
        entry.1.push(raw_error.trim().to_string());
        if entry.1.len() > 8 {
            let drain_n = entry.1.len() - 8;
            entry.1.drain(0..drain_n);
        }

        if entry.1.len() >= self.threshold {
            let (diagnosis, fix_options) = diagnose_failure_signature(&sig);
            return Some(FailureEscalationReport {
                action_class: action_scope.to_string(),
                normalized_signature: sig,
                consecutive_count: entry.1.len(),
                error_tail: entry.1.clone(),
                git_diff_stat: ctx.map(|c| c.git.diff_stat.clone()).unwrap_or_default(),
                latest_metric: ctx.and_then(|c| c.telemetry_window.last().cloned()),
                diagnosis,
                fix_options,
            });
        }
        None
    }
}

fn diagnose_failure_signature(sig: &str) -> (String, Vec<String>) {
    if sig.contains("out of memory") || sig.contains("oom") || sig.contains("alloc") {
        (
            "Repeated GPU/unified-memory exhaustion (OOM) during execution.".into(),
            vec![
                "Free cached diffusion weights (ClearDiffusionCache) before training.".into(),
                "Enable --base-storage-f16, reduce --resolution (e.g. 64 for Video LoRA, 256-512 for Image LoRA), or set --micro-batches 1.".into(),
            ],
        )
    } else if sig.contains("token") || sig.contains("unauthenticated") || sig.contains("permission")
    {
        (
            "Repeated RPC authentication or model-directory permission failure.".into(),
            vec![
                "Verify ZIGMA_RPC_TOKEN matches the remote zigma-node --auth-token.".into(),
                "Verify model path is inside the worker's --allowed-model-dir.".into(),
            ],
        )
    } else if sig.contains("header too large") || sig.contains("gguf") {
        (
            "Model container format mismatch (.gguf passed to safetensors loader or vice versa).".into(),
            vec![
                "Use a bundled SD1.5/SDXL .safetensors for Image Studio T2I, LTX-Video mode for LTX .gguf, or Agent Chat / Inference for LLM .gguf.".into(),
            ],
        )
    } else if sig.contains("connection refused")
        || sig.contains("transport")
        || sig.contains("timed out")
    {
        (
            "Repeated network/gRPC transport failure reaching the worker endpoint.".into(),
            vec![
                "Run ProbeWorker to verify zigma-node health and port reachability.".into(),
                "Switch execution target to local device if the remote worker is offline.".into(),
            ],
        )
    } else {
        (
            "Repeated identical failure detected; blind retries halted to prevent infinite loop."
                .into(),
            vec![
                "Inspect the error tail, recent git diff, and latest ZirconDb telemetry window."
                    .into(),
                "Modify configuration or apply a code fix before re-running.".into(),
            ],
        )
    }
}

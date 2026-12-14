use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::UiState;
use eframe::egui::{self, RichText, TextEdit};
use std::path::PathBuf;

fn normalize_display_tenant(tenant: &str) -> &str {
    if tenant.trim().eq_ignore_ascii_case("zircon-ui") {
        "zigma-ui"
    } else {
        tenant
    }
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    if state.security_tenant.trim().eq_ignore_ascii_case("zircon-ui") {
        state.security_tenant = "zigma-ui".into();
    }
    ui.heading("Security, governance & determinism");
    ui.label("Pre-flight SecretGuardrail + expected SHA-256 run before training launch (and CLI --expected-data-sha256); PII redaction, Laplace DP vector noise, HMAC ledger checks, and envelope verification operate as inspection/audit utilities.");

    ui.horizontal_wrapped(|ui| {
        if ui
            .checkbox(
                &mut state.preflight_security_gate,
                "Enable Pre-Flight Training Gate (scan text/JSONL datasets with SecretGuardrail + verify SHA-256 before launch)",
            )
            .on_hover_text("Blocks training launch if API keys/secrets are detected in text/JSONL corpora or if dataset SHA-256 verification fails")
            .changed()
        {
            state.to_persisted().save();
        }
    });
    ui.separator();

    if let Some(err) = state.last_error.clone() {
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(75, 25, 25))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("⚠ {err}"))
                            .color(egui::Color32::from_rgb(255, 175, 175))
                            .strong(),
                    );
                    if ui.small_button("Dismiss").clicked() {
                        state.last_error = None;
                    }
                });
            });
        ui.add_space(4.0);
    }

    ui.columns(2, |cols| {
        // =====================================================================
        // LEFT COLUMN: Tenant Config, Scratchpad & Categorized Action Toolbars
        // =====================================================================
        let left = &mut cols[0];
        fill_available_width(left);

        egui::ScrollArea::vertical()
            .id_salt("security_left_scroll")
            .auto_shrink([false, false])
            .show(left, |ui| {
                let left_inner_w = (ui.available_width() - 8.0).max(220.0);
                ui.set_width(left_inner_w);
                ui.set_max_width(left_inner_w);

                ui.horizontal(|ui| {
                    ui.label("Tenant");
                    ui.add(TextEdit::singleline(&mut state.security_tenant).desired_width(180.0));
                });

                ui.add_space(4.0);

                ui.collapsing("Differential privacy (Laplace vector noise)", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Epsilon (> 0)");
                        ui.add(TextEdit::singleline(&mut state.security_epsilon).desired_width(72.0));
                        ui.separator();
                        ui.label("L1 sensitivity (>= 0)");
                        ui.add(
                            TextEdit::singleline(&mut state.security_dp_sensitivity)
                                .desired_width(72.0),
                        );
                    });
                    ui.label("Float vector (comma-separated)");
                    ui.add(
                        TextEdit::singleline(&mut state.security_dp_vector)
                            .desired_width(f32::INFINITY)
                            .hint_text("1.0, 2.0, 3.0, 4.0"),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button("Perturb vector (Laplace DP)")
                            .on_hover_text("Samples calibrated Laplace(sensitivity / epsilon) noise and deducts persisted tenant budget in SQLite")
                            .clicked()
                        {
                            let tenant = state.security_tenant.trim();
                            let parsed_eps = state.security_epsilon.trim().parse::<f64>().ok();
                            let parsed_sens = state.security_dp_sensitivity.trim().parse::<f64>().ok();
                            let parsed_vec: Result<Vec<f32>, String> = state
                                .security_dp_vector
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(|s| {
                                    s.parse::<f32>()
                                        .map_err(|_| format!("Invalid float value '{s}' in DP vector"))
                                        .and_then(|v| {
                                            if v.is_finite() {
                                                Ok(v)
                                            } else {
                                                Err(format!("Non-finite float '{s}' in DP vector"))
                                            }
                                        })
                                })
                                .collect();

                            if tenant.is_empty() {
                                state.last_error =
                                    Some("Tenant name must not be empty for DP perturbation".into());
                            } else if !matches!(parsed_eps, Some(e) if e.is_finite() && e > 0.0) {
                                state.last_error =
                                    Some("DP epsilon must be a finite number > 0.0".into());
                            } else if !matches!(parsed_sens, Some(s) if s.is_finite() && s >= 0.0) {
                                state.last_error =
                                    Some("L1 sensitivity must be a finite number >= 0.0".into());
                            } else {
                                match parsed_vec {
                                    Ok(vector) if !vector.is_empty() => {
                                        state.last_error = None;
                                        bridge.send(BridgeCommand::ApplyLaplaceDp {
                                            tenant: tenant.to_string(),
                                            vector,
                                            epsilon: parsed_eps.unwrap_or(1.0),
                                            sensitivity: parsed_sens.unwrap_or(0.1),
                                        });
                                    }
                                    Ok(_) => {
                                        state.last_error = Some(
                                            "Enter at least one float in the DP vector".into(),
                                        );
                                    }
                                    Err(err) => {
                                        state.last_error = Some(err);
                                    }
                                }
                            }
                        }
                        if ui
                            .button("Reset tenant DP budget")
                            .on_hover_text("Resets the persisted tenant (epsilon, delta) budget in .zigma/zircon.db")
                            .clicked()
                        {
                            let tenant = state.security_tenant.trim();
                            if tenant.is_empty() {
                                state.last_error = Some("Tenant name must not be empty".into());
                            } else {
                                state.last_error = None;
                                bridge.send(BridgeCommand::ResetDpBudget {
                                    tenant: tenant.to_string(),
                                });
                            }
                        }
                    });
                });

                ui.add_space(4.0);

                ui.collapsing("Audit signature verification", |ui| {
                    ui.label("Payload");
                    ui.add(
                        TextEdit::multiline(&mut state.security_audit_payload)
                            .desired_width(f32::INFINITY)
                            .desired_rows(3),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Key");
                        ui.add(
                            TextEdit::singleline(&mut state.security_audit_key)
                                .desired_width(140.0)
                                .password(true),
                        );
                        ui.label("HMAC signature");
                        ui.add(
                            TextEdit::singleline(&mut state.security_audit_signature)
                                .desired_width(180.0),
                        );
                        if ui.button("Verify").clicked() {
                            if state.security_audit_key.trim().is_empty()
                                || state.security_audit_signature.trim().is_empty()
                            {
                                state.last_error = Some(
                                    "Enter both a Key and an HMAC signature before verifying."
                                        .into(),
                                );
                            } else {
                                state.last_error = None;
                                bridge.send(BridgeCommand::VerifyAuditSignature {
                                    payload: state.security_audit_payload.clone(),
                                    key: state.security_audit_key.clone(),
                                    signature: state.security_audit_signature.clone(),
                                });
                            }
                        }
                    });
                });

                ui.collapsing("Encrypted envelope verification", |ui| {
                    ui.label("Envelope JSON");
                    ui.add(
                        TextEdit::multiline(&mut state.security_envelope_json)
                            .desired_width(f32::INFINITY)
                            .desired_rows(4),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label("KEK ID");
                        ui.add(
                            TextEdit::singleline(&mut state.security_envelope_key_id)
                                .desired_width(140.0),
                        );
                        ui.label("KEK hex");
                        ui.add(
                            TextEdit::singleline(&mut state.security_envelope_key_hex)
                                .desired_width(180.0)
                                .password(true),
                        );
                        if ui.button("Verify envelope").clicked() {
                            if state.security_envelope_json.trim().is_empty()
                                || state.security_envelope_key_id.trim().is_empty()
                                || state.security_envelope_key_hex.trim().is_empty()
                            {
                                state.last_error = Some(
                                    "Enter Envelope JSON, KEK ID, and KEK hex before verifying."
                                        .into(),
                                );
                            } else {
                                state.last_error = None;
                                bridge.send(BridgeCommand::VerifyEnvelope {
                                    envelope_json: state.security_envelope_json.clone(),
                                    key_id: state.security_envelope_key_id.clone(),
                                    key_hex: state.security_envelope_key_hex.clone(),
                                });
                            }
                        }
                    });
                });

                ui.add_space(6.0);
                ui.label(RichText::new("Prompt / Dataset Inspection Scratchpad").strong());
                ui.add(
                    TextEdit::multiline(&mut state.security_input)
                        .desired_width(f32::INFINITY)
                        .desired_rows(8)
                        .code_editor()
                        .hint_text("Paste prompt text, JSONL dataset lines, API keys, or PII test vectors here to test SecretGuardrail and DP redaction…"),
                );

                ui.add_space(6.0);

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(RichText::new("1. Text & Dataset Guardrails").small().strong());
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button("🔍 Scan text")
                            .on_hover_text("Run SecretGuardrail regex/entropy scan on the scratchpad text above")
                            .clicked()
                        {
                            state.last_error = None;
                            bridge.send(BridgeCommand::ScanSecretText(state.security_input.clone()));
                        }
                        if ui
                            .button("🛡 Redact PII")
                            .on_hover_text("Deterministic regex/Luhn PII redaction (no differential-privacy noise)")
                            .clicked()
                        {
                            state.last_error = None;
                            bridge.send(BridgeCommand::RedactPii {
                                text: state.security_input.clone(),
                                tenant: state.security_tenant.clone(),
                            });
                        }
                        if ui
                            .button("📂 Scan dataset file…")
                            .on_hover_text("Pick any corpus file on disk to scan for leaked secrets or credentials")
                            .clicked()
                        {
                            crate::file_dialog::pick_file(
                                ui.ctx(),
                                "security.scan_dataset",
                                Some("Choose dataset file to scan"),
                                &[],
                            );
                        }
                        if let Some(path) = crate::file_dialog::take("security.scan_dataset") {
                            state.last_error = None;
                            bridge.send(BridgeCommand::ScanSecrets(path));
                        }
                        if !state.training.data.trim().is_empty()
                            && ui
                                .button("📄 Scan training data")
                                .on_hover_text("Run SecretGuardrail on the currently configured Training Studio dataset")
                                .clicked()
                        {
                            state.last_error = None;
                            bridge.send(BridgeCommand::ScanSecrets(PathBuf::from(
                                state.training.data.trim(),
                            )));
                        }
                    });
                });

                ui.add_space(4.0);

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(
                        RichText::new("2. Artifact & Determinism Verification")
                            .small()
                            .strong(),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("🔐 Audit checkpoint").clicked() {
                            let selected = if !state.inference_checkpoint.trim().is_empty() {
                                Some(PathBuf::from(state.inference_checkpoint.trim()))
                            } else if let Some(path) = state
                                .selected_checkpoint
                                .and_then(|index| state.checkpoints.get(index))
                                .map(|checkpoint| checkpoint.path.clone())
                            {
                                Some(path)
                            } else {
                                crate::file_dialog::pick_file(
                                    ui.ctx(),
                                    "security.audit_checkpoint",
                                    Some("Choose checkpoint to audit"),
                                    &[],
                                );
                                None
                            };
                            if let Some(path) = selected {
                                state.last_error = None;
                                state.inference_checkpoint = path.display().to_string();
                                bridge.send(BridgeCommand::InspectCheckpoint(path));
                            }
                        }
                        if ui.button("📂 Browse checkpoint…").clicked() {
                            crate::file_dialog::pick_file(
                                ui.ctx(),
                                "security.audit_checkpoint",
                                Some("Choose checkpoint to audit"),
                                &[],
                            );
                        }
                        if let Some(path) = crate::file_dialog::take("security.audit_checkpoint") {
                            state.last_error = None;
                            state.inference_checkpoint = path.display().to_string();
                            bridge.send(BridgeCommand::InspectCheckpoint(path));
                        }
                        if ui.button("⚡ Run CubeCL/WGSL parity probe").clicked() {
                            state.last_error = None;
                            state.probe_in_flight = true;
                            bridge.send(BridgeCommand::RunCubeclProbe);
                        }
                        if ui.button("🧪 Run deterministic suite").clicked() {
                            state.last_error = None;
                            state.probe_in_flight = true;
                            bridge.send(BridgeCommand::RunDeterministicSuite);
                        }
                    });
                });
            });

        // =====================================================================
        // RIGHT COLUMN: Live Security & Determinism Audit Report Terminal
        // =====================================================================
        let right = &mut cols[1];
        fill_available_width(right);

        right.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Verification & Audit Output").strong());
            if ui.small_button("Clear log").clicked() {
                state.last_error = None;
                state.security_output.clear();
            }
        });

        egui::Frame::canvas(right.style()).show(right, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("security-output-scroll")
                .auto_shrink([false, false])
                .max_height((ui.available_height() * 0.42).clamp(110.0, 260.0))
                .show(ui, |ui| {
                    fill_available_width(ui);
                    if state.security_output.trim().is_empty() {
                        ui.label(
                            RichText::new(
                                "No security scans or deterministic suite runs executed in this session yet.\n\n\
                                 • Use 'Scan text' or 'Redact PII' to inspect the scratchpad.\n\
                                 • Use 'Audit checkpoint' to verify snapshot hashes and metadata.\n\
                                 • Use 'Run deterministic suite' to verify bitwise reproducibility.",
                            )
                            .weak(),
                        );
                    } else {
                        ui.label(RichText::new(&state.security_output).monospace());
                    }
                });
        });

        right.add_space(8.0);
        right.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Persistent SQLite Audit Ledger (.zigma/zircon.db)").strong());
            if ui.small_button("✓ Verify ledger").clicked() {
                state.last_error = None;
                bridge.send(BridgeCommand::VerifySecurityAuditLedger);
            }
            if ui.small_button("⟳ Refresh").clicked() {
                state.last_error = None;
                bridge.send(BridgeCommand::LoadSecurityAudits);
            }
        });

        egui::Frame::group(right.style()).show(right, |ui| {
            if state.security_audit_history.is_empty() {
                ui.small("No persisted audit events recorded in .zigma/zircon.db yet.");
            } else {
                egui::ScrollArea::both()
                    .id_salt("security-ledger-scroll")
                    .auto_shrink([false, false])
                    .max_height((ui.available_height() - 16.0).max(120.0))
                    .show(ui, |ui| {
                        egui::Grid::new("security-ledger-grid")
                            .striped(true)
                            .num_columns(6)
                            .spacing([12.0, 4.0])
                            .min_col_width(48.0)
                            .show(ui, |ui| {
                                ui.strong("Action");
                                ui.strong("Verdict");
                                ui.strong("MAC");
                                ui.strong("Tenant");
                                ui.strong("DP ε");
                                ui.strong("Target");
                                ui.end_row();
                                for row in &state.security_audit_history {
                                    let verdict_color = match row.verdict.as_str() {
                                        "PASS" => egui::Color32::from_rgb(80, 200, 120),
                                        "REDACTED" => egui::Color32::from_rgb(235, 180, 70),
                                        _ => egui::Color32::from_rgb(235, 95, 85),
                                    };
                                    ui.label(RichText::new(&row.action_type).small());
                                    ui.colored_label(verdict_color, &row.verdict);
                                    let mac_hover = format!(
                                        "row_hash: {}\nhmac: {}",
                                        if row.row_hash.is_empty() {
                                            "legacy-unchained"
                                        } else {
                                            &row.row_hash
                                        },
                                        row.hmac_signature.as_deref().unwrap_or("unsigned")
                                    );
                                    if row.hmac_signature.is_some() {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(80, 200, 120),
                                            RichText::new("HMAC").small(),
                                        )
                                        .on_hover_text(mac_hover);
                                    } else {
                                        ui.label(RichText::new("—").weak().small())
                                            .on_hover_text(mac_hover);
                                    }
                                    ui.label(
                                        RichText::new(normalize_display_tenant(&row.tenant))
                                            .small(),
                                    );
                                    ui.label(
                                        RichText::new(format!("{:.2}", row.dp_epsilon)).small(),
                                    );
                                    let target_chars = row.target_ref.chars().count();
                                    let short_target = if target_chars > 28 {
                                        let suffix: String = row
                                            .target_ref
                                            .chars()
                                            .skip(target_chars - 27)
                                            .collect();
                                        format!("…{suffix}")
                                    } else {
                                        row.target_ref.clone()
                                    };
                                    ui.label(RichText::new(short_target).monospace().small())
                                        .on_hover_text(&row.details_json);
                                    ui.end_row();
                                }
                            });
                    });
            }
        });
    });
}

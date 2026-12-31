use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::UiState;
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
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
    if state
        .security_tenant
        .trim()
        .eq_ignore_ascii_case("zircon-ui")
    {
        state.security_tenant = "zigma-ui".into();
    }

    ui_kit::surface_header(
        ui,
        "DAY-ZERO GOVERNANCE & CRYPTOGRAPHIC AUDIT",
        "Security Center, Guardrails & Determinism",
        "SecretGuardrail pre-flight gate, PII differential privacy redaction, envelope encryption & HMAC SQLite audit ledger.",
        CardTone::EmeraldSecure,
        |ui| {
            ui_kit::status_pill(
                ui,
                if state.preflight_security_gate {
                    "PRE-FLIGHT GATE: ACTIVE"
                } else {
                    "PRE-FLIGHT GATE: BYPASSED"
                },
                if state.preflight_security_gate {
                    CardTone::EmeraldSecure
                } else {
                    CardTone::AmberWarn
                },
            );
            ui_kit::status_pill(
                ui,
                &format!("LEDGER ROWS: {}", state.security_audit_history.len()),
                CardTone::CyanNode,
            );
        },
    );

    ui_kit::section_card(ui, "", CardTone::Neutral, |ui| {
        if ui_kit::labeled_toggle_row(
            ui,
            "Enable Pre-Flight Training Security Gate (SecretGuardrail corpus scan + SHA-256 verification before launch)",
            &mut state.preflight_security_gate,
            "Blocks training launch if API keys/secrets are detected in text/JSONL corpora or if dataset SHA-256 verification fails",
        ) {
            state.to_persisted().save();
        }
    });
    ui.add_space(6.0);

    if let Some(err) = state.last_error.clone() {
        ui_kit::section_card(ui, "Security Alert", CardTone::CoralDanger, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("⚠ {err}"))
                        .color(palette::CORAL)
                        .strong(),
                );
                if ui.small_button("Dismiss").clicked() {
                    state.last_error = None;
                }
            });
        });
        ui.add_space(6.0);
    }

    ui.columns(2, |cols| {
        // LEFT COLUMN
        let left = &mut cols[0];
        fill_available_width(left);
        egui::ScrollArea::vertical()
            .id_salt("security_left_scroll")
            .auto_shrink([false, false])
            .show(left, |ui| {
                fill_available_width(ui);

                ui_kit::section_card(
                    ui,
                    "Tenant Context & Cryptographic Verifiers",
                    CardTone::VioletProgram,
                    |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Active Tenant:");
                            ui.add(
                                TextEdit::singleline(&mut state.security_tenant)
                                    .desired_width(190.0),
                            );
                        });
                        ui.add_space(4.0);

                        ui.collapsing("Differential Privacy (Laplace Vector Noise)", |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Epsilon (> 0)");
                                ui.add(
                                    TextEdit::singleline(&mut state.security_epsilon)
                                        .desired_width(72.0),
                                );
                                ui.separator();
                                ui.label("L1 Sensitivity (>= 0)");
                                ui.add(
                                    TextEdit::singleline(&mut state.security_dp_sensitivity)
                                        .desired_width(72.0),
                                );
                            });
                            ui.label("Float Vector (comma-separated)");
                            ui.add(
                                TextEdit::singleline(&mut state.security_dp_vector)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("1.0, 2.0, 3.0, 4.0"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Perturb Vector (Laplace DP)").clicked() {
                                    let tenant = state.security_tenant.trim();
                                    let parsed_eps =
                                        state.security_epsilon.trim().parse::<f64>().ok();
                                    let parsed_sens = state
                                        .security_dp_sensitivity
                                        .trim()
                                        .parse::<f64>()
                                        .ok();
                                    let parsed_vec: Result<Vec<f32>, String> = state
                                        .security_dp_vector
                                        .split(',')
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .map(|s| {
                                            s.parse::<f32>()
                                                .map_err(|_| {
                                                    format!("Invalid float '{s}' in DP vector")
                                                })
                                                .and_then(|v| {
                                                    if v.is_finite() {
                                                        Ok(v)
                                                    } else {
                                                        Err(format!(
                                                            "Non-finite float '{s}' in DP vector"
                                                        ))
                                                    }
                                                })
                                        })
                                        .collect();

                                    if tenant.is_empty() {
                                        state.last_error =
                                            Some("Tenant name must not be empty".into());
                                    } else if !matches!(parsed_eps, Some(e) if e.is_finite() && e > 0.0)
                                    {
                                        state.last_error = Some(
                                            "DP epsilon must be a finite number > 0.0".into(),
                                        );
                                    } else if !matches!(parsed_sens, Some(s) if s.is_finite() && s >= 0.0)
                                    {
                                        state.last_error =
                                            Some("L1 sensitivity must be >= 0.0".into());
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
                                                    "Enter at least one float in the DP vector"
                                                        .into(),
                                                );
                                            }
                                            Err(err) => state.last_error = Some(err),
                                        }
                                    }
                                }
                                if ui.button("Reset Tenant DP Budget").clicked() {
                                    let tenant = state.security_tenant.trim();
                                    if tenant.is_empty() {
                                        state.last_error =
                                            Some("Tenant name must not be empty".into());
                                    } else {
                                        state.last_error = None;
                                        bridge.send(BridgeCommand::ResetDpBudget {
                                            tenant: tenant.to_string(),
                                        });
                                    }
                                }
                            });
                        });

                        ui.collapsing("HMAC Audit Signature Verification", |ui| {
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
                                        .desired_width(135.0)
                                        .password(true),
                                );
                                ui.label("HMAC");
                                ui.add(
                                    TextEdit::singleline(&mut state.security_audit_signature)
                                        .desired_width(175.0),
                                );
                                if ui.button("Verify").clicked() {
                                    if state.security_audit_key.trim().is_empty()
                                        || state.security_audit_signature.trim().is_empty()
                                    {
                                        state.last_error = Some(
                                            "Enter both Key and HMAC signature.".into(),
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

                        ui.collapsing("Encrypted Envelope Verification", |ui| {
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
                                        .desired_width(130.0),
                                );
                                ui.label("KEK Hex");
                                ui.add(
                                    TextEdit::singleline(&mut state.security_envelope_key_hex)
                                        .desired_width(175.0)
                                        .password(true),
                                );
                                if ui.button("Verify Envelope").clicked() {
                                    if state.security_envelope_json.trim().is_empty()
                                        || state.security_envelope_key_id.trim().is_empty()
                                        || state.security_envelope_key_hex.trim().is_empty()
                                    {
                                        state.last_error = Some(
                                            "Provide Envelope JSON, KEK ID, and KEK hex.".into(),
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
                    },
                );

                ui.add_space(8.0);

                ui_kit::section_card(
                    ui,
                    "Prompt & Corpus Guardrail Scratchpad",
                    CardTone::CyanNode,
                    |ui| {
                        ui.add(
                            TextEdit::multiline(&mut state.security_input)
                                .desired_width(f32::INFINITY)
                                .desired_rows(7)
                                .code_editor()
                                .hint_text(
                                    "Paste prompt templates, JSONL rows, tokens, or PII test vectors…",
                                ),
                        );
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("🔍 Scan Secrets").clicked() {
                                state.last_error = None;
                                bridge.send(BridgeCommand::ScanSecretText(
                                    state.security_input.clone(),
                                ));
                            }
                            if ui.button("🛡 Redact PII").clicked() {
                                state.last_error = None;
                                bridge.send(BridgeCommand::RedactPii {
                                    text: state.security_input.clone(),
                                    tenant: state.security_tenant.clone(),
                                });
                            }
                            if ui.button("📂 Scan Dataset File…").clicked() {
                                crate::file_dialog::pick_file(
                                    ui.ctx(),
                                    "security.scan_dataset",
                                    Some("Choose dataset file to scan"),
                                    &[],
                                );
                            }
                            if let Some(path) =
                                crate::file_dialog::take("security.scan_dataset")
                            {
                                state.last_error = None;
                                bridge.send(BridgeCommand::ScanSecrets(path));
                            }
                            if !state.training.data.trim().is_empty()
                                && ui.button("📄 Scan Active Training Data").clicked()
                            {
                                state.last_error = None;
                                bridge.send(BridgeCommand::ScanSecrets(PathBuf::from(
                                    state.training.data.trim(),
                                )));
                            }
                        });

                        ui.add_space(4.0);
                        ui.separator();
                        ui.add_space(4.0);

                        ui.horizontal_wrapped(|ui| {
                            if ui.button("🔐 Audit Checkpoint").clicked() {
                                let selected =
                                    if !state.inference_checkpoint.trim().is_empty() {
                                        Some(PathBuf::from(state.inference_checkpoint.trim()))
                                    } else if let Some(path) = state
                                        .selected_checkpoint
                                        .and_then(|i| state.checkpoints.get(i))
                                        .map(|c| c.path.clone())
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
                            if ui.button("📂 Pick Checkpoint…").clicked() {
                                crate::file_dialog::pick_file(
                                    ui.ctx(),
                                    "security.audit_checkpoint",
                                    Some("Choose checkpoint to audit"),
                                    &[],
                                );
                            }
                            if let Some(path) =
                                crate::file_dialog::take("security.audit_checkpoint")
                            {
                                state.last_error = None;
                                state.inference_checkpoint = path.display().to_string();
                                bridge.send(BridgeCommand::InspectCheckpoint(path));
                            }
                            if ui.button("⚡ CubeCL/WGSL Parity").clicked() {
                                state.last_error = None;
                                state.probe_in_flight = true;
                                bridge.send(BridgeCommand::RunCubeclProbe);
                            }
                            if ui.button("🧪 Deterministic Suite").clicked() {
                                state.last_error = None;
                                state.probe_in_flight = true;
                                bridge.send(BridgeCommand::RunDeterministicSuite);
                            }
                        });
                    },
                );
            });

        // RIGHT COLUMN
        let right = &mut cols[1];
        fill_available_width(right);

        ui_kit::section_card(
            right,
            "Verification & Determinism Output Stream",
            CardTone::Neutral,
            |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("INSPECTION TELEMETRY")
                            .size(10.5)
                            .color(palette::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Clear Output").clicked() {
                            state.last_error = None;
                            state.security_output.clear();
                        }
                    });
                });
                ui.add_space(4.0);
                ui_kit::console_well(ui, None, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("security-output-scroll")
                        .auto_shrink([false, false])
                        .max_height(210.0)
                        .show(ui, |ui| {
                            fill_available_width(ui);
                            if state.security_output.trim().is_empty() {
                                ui.label(
                                    RichText::new(
                                        "Ready. Run SecretGuardrail, PII Redaction, Checkpoint Audit, or Deterministic Suite.",
                                    )
                                    .color(palette::TEXT_MUTED),
                                );
                            } else {
                                ui.label(
                                    RichText::new(&state.security_output)
                                        .monospace()
                                        .size(11.5)
                                        .color(palette::CYAN),
                                );
                            }
                        });
                });
            },
        );

        right.add_space(8.0);

        ui_kit::section_card(
            right,
            "Persistent Chained SQLite Audit Ledger (.zigma/zircon.db)",
            CardTone::Neutral,
            |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .small_button(
                            RichText::new("✓ Verify HMAC Chain").color(palette::EMERALD),
                        )
                        .clicked()
                    {
                        state.last_error = None;
                        bridge.send(BridgeCommand::VerifySecurityAuditLedger);
                    }
                    if ui.small_button("⟳ Refresh Ledger").clicked() {
                        state.last_error = None;
                        bridge.send(BridgeCommand::LoadSecurityAudits);
                    }
                });
                ui.add_space(4.0);
                ui_kit::console_well(ui, None, |ui| {
                    if state.security_audit_history.is_empty() {
                        ui.small("No persisted audit events recorded yet.");
                    } else {
                        egui::ScrollArea::both()
                            .id_salt("security-ledger-scroll")
                            .auto_shrink([false, false])
                            .max_height((ui.available_height() - 12.0).max(140.0))
                            .show(ui, |ui| {
                                egui::Grid::new("security-ledger-grid")
                                    .num_columns(6)
                                    .spacing([12.0, 5.0])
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
                                                "PASS" => palette::EMERALD,
                                                "REDACTED" => palette::AMBER,
                                                _ => palette::CORAL,
                                            };
                                            ui.label(RichText::new(&row.action_type).small());
                                            ui.colored_label(verdict_color, &row.verdict);
                                            if row.hmac_signature.is_some() {
                                                ui.colored_label(
                                                    palette::EMERALD,
                                                    RichText::new("HMAC").monospace().small(),
                                                );
                                            } else {
                                                ui.label(RichText::new("—").weak().small());
                                            }
                                            ui.label(
                                                RichText::new(normalize_display_tenant(
                                                    &row.tenant,
                                                ))
                                                .small(),
                                            );
                                            ui.label(
                                                RichText::new(format!("{:.2}", row.dp_epsilon))
                                                    .monospace()
                                                    .small(),
                                            );
                                            let tc = row.target_ref.chars().count();
                                            let short_t = if tc > 28 {
                                                let s: String = row
                                                    .target_ref
                                                    .chars()
                                                    .skip(tc - 27)
                                                    .collect();
                                                format!("…{s}")
                                            } else {
                                                row.target_ref.clone()
                                            };
                                            ui.label(
                                                RichText::new(short_t).monospace().small(),
                                            )
                                            .on_hover_text(&row.details_json);
                                            ui.end_row();
                                        }
                                    });
                            });
                    }
                });
            },
        );
    });
}

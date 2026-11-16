use super::drag_num;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::UiState;
use eframe::egui::{self, RichText, TextEdit};
use std::path::PathBuf;

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    ui.heading("Security, governance & determinism");
    ui.label("Run the same SecretGuardrail used by zigma-core against a prompt or dataset text.");

    ui.horizontal_wrapped(|ui| {
        if ui
            .checkbox(
                &mut state.preflight_security_gate,
                "Enable Pre-Flight Training Gate (scan dataset with SecretGuardrail + SHA-256 before launch)",
            )
            .changed()
        {
            state.to_persisted().save();
        }
    });
    ui.separator();

    ui.columns(2, |cols| {
        // =====================================================================
        // LEFT COLUMN: Tenant Config, Scratchpad & Categorized Action Toolbars
        // =====================================================================
        let left = &mut cols[0];

        left.horizontal(|ui| {
            ui.label("Tenant");
            ui.add(TextEdit::singleline(&mut state.security_tenant).desired_width(160.0));
            ui.separator();
            ui.label("DP epsilon cost");
            drag_num(
                ui,
                &mut state.security_epsilon,
                0.0..=100.0,
                0.05,
                Some(2),
                None,
            );
        });

        left.add_space(4.0);

        left.collapsing("Audit signature verification", |ui| {
            ui.label("Payload");
            ui.add(
                TextEdit::multiline(&mut state.security_audit_payload)
                    .desired_width(f32::INFINITY)
                    .desired_rows(3),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label("Key");
                ui.add(TextEdit::singleline(&mut state.security_audit_key).desired_width(140.0));
                ui.label("HMAC signature");
                ui.add(
                    TextEdit::singleline(&mut state.security_audit_signature).desired_width(180.0),
                );
                if ui.button("Verify").clicked() {
                    bridge.send(BridgeCommand::VerifyAuditSignature {
                        payload: state.security_audit_payload.clone(),
                        key: state.security_audit_key.clone(),
                        signature: state.security_audit_signature.clone(),
                    });
                }
            });
        });

        left.collapsing("Encrypted envelope verification", |ui| {
            ui.label("Envelope JSON");
            ui.add(
                TextEdit::multiline(&mut state.security_envelope_json)
                    .desired_width(f32::INFINITY)
                    .desired_rows(4),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label("KEK ID");
                ui.add(
                    TextEdit::singleline(&mut state.security_envelope_key_id).desired_width(140.0),
                );
                ui.label("KEK hex");
                ui.add(
                    TextEdit::singleline(&mut state.security_envelope_key_hex)
                        .desired_width(180.0)
                        .password(true),
                );
                if ui.button("Verify envelope").clicked() {
                    bridge.send(BridgeCommand::VerifyEnvelope {
                        envelope_json: state.security_envelope_json.clone(),
                        key_id: state.security_envelope_key_id.clone(),
                        key_hex: state.security_envelope_key_hex.clone(),
                    });
                }
            });
        });

        left.add_space(6.0);
        left.label(RichText::new("Prompt / Dataset Inspection Scratchpad").strong());
        left.add(
            TextEdit::multiline(&mut state.security_input)
                .desired_width(f32::INFINITY)
                .desired_rows(8)
                .code_editor()
                .hint_text("Paste prompt text, JSONL dataset lines, API keys, or PII test vectors here to test SecretGuardrail and DP redaction…"),
        );

        left.add_space(6.0);

        egui::Frame::group(left.style()).show(left, |ui| {
            ui.label(RichText::new("1. Text & Dataset Guardrails").small().strong());
            ui.horizontal_wrapped(|ui| {
                if ui.button("🔍 Scan text").clicked() {
                    bridge.send(BridgeCommand::ScanSecretText(state.security_input.clone()));
                }
                if ui.button("🛡 Redact PII").clicked() {
                    let epsilon = state
                        .security_epsilon
                        .parse::<f64>()
                        .ok()
                        .filter(|value| value.is_finite() && *value >= 0.0)
                        .unwrap_or(0.0);
                    bridge.send(BridgeCommand::RedactPii {
                        text: state.security_input.clone(),
                        tenant: state.security_tenant.clone(),
                        epsilon,
                    });
                }
                if ui.button("📂 Scan dataset file…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Choose dataset file to scan")
                        .pick_file()
                    {
                        bridge.send(BridgeCommand::ScanSecrets(path));
                    }
                }
                if !state.training.data.trim().is_empty()
                    && ui.button("📄 Scan training data").clicked()
                {
                    bridge.send(BridgeCommand::ScanSecrets(PathBuf::from(
                        state.training.data.trim(),
                    )));
                }
            });
        });

        left.add_space(4.0);

        egui::Frame::group(left.style()).show(left, |ui| {
            ui.label(
                RichText::new("2. Artifact & Determinism Verification")
                    .small()
                    .strong(),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("🔐 Audit checkpoint").clicked() {
                    let selected = if !state.inference_checkpoint.trim().is_empty() {
                        Some(state.inference_checkpoint.trim().to_string())
                    } else {
                        state
                            .selected_checkpoint
                            .and_then(|index| state.checkpoints.get(index))
                            .map(|checkpoint| checkpoint.path.display().to_string())
                    };
                    if let Some(path) = selected.filter(|path| !path.is_empty()) {
                        bridge.send(BridgeCommand::InspectCheckpoint(PathBuf::from(path)));
                    } else {
                        state.last_error = Some("select a checkpoint before auditing".into());
                    }
                }
                if ui.button("⚡ Run CubeCL/WGSL parity probe").clicked() {
                    state.probe_in_flight = true;
                    bridge.send(BridgeCommand::RunCubeclProbe);
                }
                if ui.button("🧪 Run deterministic suite").clicked() {
                    state.probe_in_flight = true;
                    bridge.send(BridgeCommand::RunDeterministicSuite);
                }
            });
        });

        // =====================================================================
        // RIGHT COLUMN: Live Security & Determinism Audit Report Terminal
        // =====================================================================
        let right = &mut cols[1];

        right.horizontal(|ui| {
            ui.label(RichText::new("Verification & Audit Output").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Clear log").clicked() {
                    state.security_output.clear();
                }
            });
        });

        egui::Frame::canvas(right.style()).show(right, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("security-output-scroll")
                .auto_shrink([false, false])
                .max_height((ui.available_height() - 28.0).max(260.0))
                .show(ui, |ui| {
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
    });
}

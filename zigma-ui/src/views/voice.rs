use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand, VoiceTranscribeFileRequest, VoiceTurnRequest};
use crate::state::UiState;
use crate::ui_kit::{self, CardTone};
use crate::voice_state::{VoiceLlmTarget, VoiceStudioTab, VoiceTtsBackend};
use eframe::egui::{self, Color32, CornerRadius, RichText, Stroke, TextEdit};
use std::path::PathBuf;

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);

    if !state.voice.env_probed {
        state.voice.env_probed = true;
        bridge.send(BridgeCommand::ProbeVoiceEnv);
    }

    let (pill_lbl, pill_tone) = if state.voice.is_recording {
        ("● RECORDING MIC", CardTone::CoralDanger)
    } else if state.voice.is_speaking {
        ("● CORA SPEAKING", CardTone::EmeraldSecure)
    } else if state.voice.is_processing {
        ("● INFERRING", CardTone::CyanNode)
    } else {
        ("● VOICE READY", CardTone::Neutral)
    };
    ui_kit::surface_header(
        ui,
        "MULTIMODAL SPEECH & NEURAL TTS",
        "Voice Studio — Talk to Cora",
        &state.voice.status_line,
        CardTone::VioletProgram,
        |ui| {
            if ui.small_button("🔄 Refresh Audio").clicked() {
                bridge.send(BridgeCommand::ProbeVoiceEnv);
            }
            ui_kit::status_pill(ui, pill_lbl, pill_tone);
        },
    );

    if let Some(ref err) = state.voice.error_line {
        ui.add_space(3.0);
        ui.colored_label(Color32::from_rgb(245, 100, 100), format!("⚠️ {err}"));
    }

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.voice.active_tab,
            VoiceStudioTab::TalkToCora,
            "💬 Talk to Cora",
        );
        ui.selectable_value(
            &mut state.voice.active_tab,
            VoiceStudioTab::VoiceCloning,
            "🧬 Voice Cloning & Neural TTS",
        );
        ui.selectable_value(
            &mut state.voice.active_tab,
            VoiceStudioTab::AudioDataset,
            "📝 Transcribe & Audio Dataset",
        );
    });
    ui.separator();
    ui.add_space(4.0);

    match state.voice.active_tab {
        VoiceStudioTab::TalkToCora => draw_talk_to_cora(ui, state, bridge),
        VoiceStudioTab::VoiceCloning => draw_voice_cloning(ui, state, bridge),
        VoiceStudioTab::AudioDataset => draw_audio_dataset(ui, state, bridge),
    }
}

const KOKORO_CORA_PRESETS: [&str; 7] = [
    "cora_celtic_1",
    "cora_celtic_2",
    "cora_celtic_3",
    "cora_sultry",
    "cora_velvet",
    "cora_warm",
    "cora_bright",
];

fn kokoro_lang_for_voice(voice: &str) -> &'static str {
    let trimmed = voice.trim();
    let effective = if trimmed.is_empty() {
        "cora_warm"
    } else {
        trimmed
    };
    let lower = effective.to_ascii_lowercase();
    if lower.starts_with('b') || lower.contains("celtic") || lower.contains("velvet") {
        "en-gb"
    } else {
        "en-us"
    }
}

fn active_tts_voice(state: &UiState) -> String {
    if state.voice.tts_backend == VoiceTtsBackend::CandleKokoro {
        state.voice.clone_kokoro_voice.clone()
    } else {
        state.voice.selected_voice.clone()
    }
}

fn draw_kokoro_lang_badge(ui: &mut egui::Ui, voice: &str) {
    let lang = kokoro_lang_for_voice(voice);
    ui.label(
        RichText::new(format!("Lang: {lang}"))
            .small()
            .strong()
            .color(Color32::from_rgb(125, 211, 252)),
    )
    .on_hover_text("Active Kokoro-82M phonemizer language inferred from the selected voice");
}

fn draw_talk_to_cora(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    ui.columns(2, |cols| {
        // =====================================================================
        // LEFT COLUMN: Mic, Whisper STT, Cora Brain, & TTS Engine Setup
        // =====================================================================
        let left = &mut cols[0];
        fill_available_width(left);

        egui::ScrollArea::vertical()
            .id_salt("voice_tab1_left_scroll")
            .auto_shrink([false, false])
            .show(left, |left| {
                fill_available_width(left);

                // Card 1: Microphone & Whisper STT
                egui::Frame::group(left.style()).show(left, |ui| {
                    fill_available_width(ui);
                    ui.label(
                        RichText::new("1. Microphone & Speech-to-Text (Whisper)")
                            .strong()
                            .color(Color32::from_rgb(110, 200, 250)),
                    );
                    ui.add_space(4.0);
                    let combo_w = (ui.available_width() - 120.0).clamp(160.0, 240.0);
                    egui::Grid::new("voice_stt_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Audio Input:");
                            let selected_mic_name = state
                                .voice
                                .mic_devices
                                .iter()
                                .find(|d| d.index == state.voice.selected_mic_index)
                                .map(|d| format!("[{}] {}", d.index, d.name))
                                .unwrap_or_else(|| {
                                    format!("Device :{}", state.voice.selected_mic_index)
                                });
                            egui::ComboBox::from_id_salt("voice_mic_combo")
                                .selected_text(selected_mic_name)
                                .width(combo_w)
                                .show_ui(ui, |ui| {
                                    let devs = state.voice.mic_devices.clone();
                                    for dev in devs {
                                        ui.selectable_value(
                                            &mut state.voice.selected_mic_index,
                                            dev.index,
                                            format!("[{}] {}", dev.index, dev.name),
                                        );
                                    }
                                });
                            ui.end_row();

                            ui.label("Whisper Model:");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut state.voice.whisper_model_path)
                                        .desired_width((combo_w - 60.0).max(120.0))
                                        .hint_text("models/whisper/ggml-base.en.bin"),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    crate::file_dialog::pick_file(
                                        ui.ctx(),
                                        "voice.whisper_model",
                                        Some("Select Whisper GGML .bin model"),
                                        &[("Whisper GGML Model", &["bin"])],
                                    );
                                }
                                if let Some(p) = crate::file_dialog::take("voice.whisper_model") {
                                    state.voice.whisper_model_path = p.display().to_string();
                                }
                            });
                            ui.end_row();
                        });

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        let model_exists =
                            PathBuf::from(state.voice.whisper_model_path.trim()).is_file();
                        if !model_exists {
                            let can_dl = !state.voice.downloading_whisper;
                            if ui
                                .add_enabled(
                                    can_dl,
                                    egui::Button::new("⬇ Download Whisper Base.en (148 MB)"),
                                )
                                .clicked()
                            {
                                state.voice.downloading_whisper = true;
                                state.voice.error_line = None;
                                state.voice.status_line =
                                    "Downloading Whisper ggml-base.en.bin…".into();
                                bridge.send(BridgeCommand::DownloadWhisperModel(PathBuf::from(
                                    state.voice.whisper_model_path.trim(),
                                )));
                            }
                        } else {
                            ui.colored_label(
                                Color32::from_rgb(90, 210, 140),
                                "✓ Whisper model ready",
                            );
                        }
                        let ff_badge = if state.voice.ffmpeg_available {
                            "✓ ffmpeg"
                        } else {
                            "✗ ffmpeg"
                        };
                        let wh_badge = if state.voice.whisper_available {
                            "✓ whisper-cli"
                        } else {
                            "✗ whisper-cli"
                        };
                        ui.small(format!("{ff_badge} · {wh_badge}"));
                    });
                });

                left.add_space(6.0);

                // Card 2: Cora Brain (LLM)
                egui::Frame::group(left.style()).show(left, |ui| {
                    fill_available_width(ui);
                    ui.label(
                        RichText::new("2. Cora Brain (LLM)")
                            .strong()
                            .color(Color32::from_rgb(175, 140, 255)),
                    );
                    ui.add_space(4.0);
                    let field_w = (ui.available_width() - 120.0).clamp(160.0, 240.0);
                    egui::Grid::new("voice_llm_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Backend:");
                            egui::ComboBox::from_id_salt("voice_llm_target")
                                .selected_text(state.voice.llm_target.label())
                                .width(field_w)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut state.voice.llm_target,
                                        VoiceLlmTarget::LocalGguf,
                                        VoiceLlmTarget::LocalGguf.label(),
                                    );
                                    ui.selectable_value(
                                        &mut state.voice.llm_target,
                                        VoiceLlmTarget::RemoteNode,
                                        VoiceLlmTarget::RemoteNode.label(),
                                    );
                                });
                            ui.end_row();

                            match state.voice.llm_target {
                                VoiceLlmTarget::LocalGguf => {
                                    ui.label("GGUF Model:");
                                    ui.add(
                                        TextEdit::singleline(&mut state.voice.local_model_path)
                                            .desired_width(field_w),
                                    );
                                    ui.end_row();
                                }
                                VoiceLlmTarget::RemoteNode => {
                                    ui.label("Cluster Node:");
                                    egui::ComboBox::from_id_salt("voice_remote_node")
                                        .selected_text(&state.voice.remote_node_endpoint)
                                        .width(field_w)
                                        .show_ui(ui, |ui| {
                                            let nodes: Vec<(String, String)> = state
                                                .cluster_nodes
                                                .iter()
                                                .filter(|n| !n.endpoint.trim().is_empty())
                                                .map(|n| {
                                                    (n.label.clone(), n.endpoint.trim().to_string())
                                                })
                                                .collect();
                                            for (label, ep) in nodes {
                                                ui.selectable_value(
                                                    &mut state.voice.remote_node_endpoint,
                                                    ep.clone(),
                                                    format!("📡 {label} ({ep})"),
                                                );
                                            }
                                        });
                                    ui.end_row();

                                    ui.label("Remote Model:");
                                    ui.add(
                                        TextEdit::singleline(&mut state.voice.remote_model_name)
                                            .desired_width(field_w),
                                    );
                                    ui.end_row();
                                }
                            }

                            ui.label("Persona:");
                            ui.add(
                                TextEdit::multiline(&mut state.voice.system_prompt)
                                    .desired_rows(2)
                                    .desired_width(field_w),
                            );
                            ui.end_row();
                        });
                });

                left.add_space(6.0);

                // Card 3: Voice Synthesis (TTS)
                egui::Frame::group(left.style()).show(left, |ui| {
                    fill_available_width(ui);
                    ui.label(
                        RichText::new("3. Voice Output (TTS Engine)")
                            .strong()
                            .color(Color32::from_rgb(90, 220, 165)),
                    );
                    ui.add_space(4.0);
                    let field_w = (ui.available_width() - 100.0).clamp(160.0, 240.0);
                    egui::Grid::new("voice_tts_engine_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Engine:");
                            egui::ComboBox::from_id_salt("voice_tts_backend")
                                .selected_text(state.voice.tts_backend.label())
                                .width(field_w)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut state.voice.tts_backend,
                                        VoiceTtsBackend::MacOsNative,
                                        VoiceTtsBackend::MacOsNative.label(),
                                    );
                                    ui.selectable_value(
                                        &mut state.voice.tts_backend,
                                        VoiceTtsBackend::CandleKokoro,
                                        VoiceTtsBackend::CandleKokoro.label(),
                                    );
                                    ui.selectable_value(
                                        &mut state.voice.tts_backend,
                                        VoiceTtsBackend::RemoteClusterNode,
                                        VoiceTtsBackend::RemoteClusterNode.label(),
                                    );
                                });
                            ui.end_row();
                        });

                    ui.add_space(4.0);
                    if state.voice.tts_backend == VoiceTtsBackend::CandleKokoro {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Voice:");
                            draw_kokoro_lang_badge(ui, &state.voice.clone_kokoro_voice);
                        });
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                            for preset in KOKORO_CORA_PRESETS {
                                ui.selectable_value(
                                    &mut state.voice.clone_kokoro_voice,
                                    preset.into(),
                                    preset,
                                );
                            }
                        });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label("Speed:");
                            ui.add(
                                egui::Slider::new(&mut state.voice.clone_speed, 0.7..=1.5)
                                    .fixed_decimals(2)
                                    .suffix("x"),
                            );
                        });
                    } else {
                        egui::Grid::new("voice_tts_native_grid")
                            .num_columns(2)
                            .spacing([10.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Voice:");
                                egui::ComboBox::from_id_salt("voice_name_combo")
                                    .selected_text(&state.voice.selected_voice)
                                    .width(field_w)
                                    .show_ui(ui, |ui| {
                                        let voices = state.voice.available_voices.clone();
                                        for v in voices {
                                            ui.selectable_value(
                                                &mut state.voice.selected_voice,
                                                v.clone(),
                                                v,
                                            );
                                        }
                                    });
                                ui.end_row();

                                if state.voice.tts_backend == VoiceTtsBackend::MacOsNative {
                                    ui.label("Rate (WPM):");
                                    ui.add(egui::Slider::new(
                                        &mut state.voice.speech_rate_wpm,
                                        110..=300,
                                    ));
                                } else {
                                    ui.label("Speed:");
                                    ui.add(
                                        egui::Slider::new(&mut state.voice.clone_speed, 0.7..=1.5)
                                            .fixed_decimals(2)
                                            .suffix("x"),
                                    );
                                }
                                ui.end_row();
                            });
                    }

                    ui.add_space(4.0);
                    ui.checkbox(
                        &mut state.voice.auto_speak_replies,
                        "Auto-speak Cora's replies",
                    );
                    if state.voice.tts_backend != VoiceTtsBackend::MacOsNative {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("TTS Node:");
                            ui.add(
                                TextEdit::singleline(&mut state.voice.tts_worker_endpoint)
                                    .desired_width(
                                        (ui.available_width() - 80.0).clamp(140.0, 220.0),
                                    )
                                    .hint_text("http://10.77.0.2:50051"),
                            );
                        });
                        if state.voice.tts_backend == VoiceTtsBackend::RemoteClusterNode
                            && !state.voice.reference_wav_path.trim().is_empty()
                        {
                            ui.small(
                                RichText::new(format!(
                                    "🧬 Cloned ref: {}",
                                    state.voice.reference_wav_path.trim()
                                ))
                                .color(Color32::from_rgb(130, 220, 170)),
                            );
                        }
                    }
                });
            });

        // =====================================================================
        // RIGHT COLUMN: Push-to-Talk Controls, Waveform, & Live Cora Voice Chat
        // =====================================================================
        let right = &mut cols[1];
        fill_available_width(right);

        // Push-to-Talk + Waveform Bar
        egui::Frame::group(right.style()).show(right, |ui| {
            fill_available_width(ui);
            ui.horizontal_wrapped(|ui| {
                if !state.voice.is_recording {
                    let can_record = !state.voice.is_processing && state.voice.ffmpeg_available;
                    let rec_btn = egui::Button::new(
                        RichText::new("🎙 Record Voice Message")
                            .strong()
                            .size(15.0)
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(45, 130, 210))
                    .min_size(egui::vec2(200.0, 36.0));
                    if ui.add_enabled(can_record, rec_btn).clicked() {
                        state.voice.error_line = None;
                        state.voice.status_line = "Starting microphone capture…".into();
                        bridge.send(BridgeCommand::VoiceStartRecording {
                            mic_index: state.voice.selected_mic_index,
                        });
                    }
                } else {
                    let stop_btn = egui::Button::new(
                        RichText::new("⏹ Stop & Send to Cora")
                            .strong()
                            .size(15.0)
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(215, 55, 65))
                    .min_size(egui::vec2(200.0, 36.0));
                    if ui.add(stop_btn).clicked() {
                        let req = build_voice_turn_request(
                            state,
                            state.voice.active_recording_path.clone(),
                            None,
                        );
                        state.voice.is_recording = false;
                        state.voice.is_processing = true;
                        state.voice.streaming_reply.clear();
                        state.voice.status_line = "Stopping mic & transcribing…".into();
                        bridge.send(BridgeCommand::VoiceSubmitTurn(Box::new(req)));
                    }
                }

                if ui
                    .add_enabled(
                        state.voice.is_speaking,
                        egui::Button::new("🔇 Stop Audio").min_size(egui::vec2(100.0, 36.0)),
                    )
                    .clicked()
                {
                    bridge.send(BridgeCommand::VoiceStopAudio);
                }

                if ui
                    .add_enabled(
                        !state.voice.turns.is_empty() && !state.voice.is_processing,
                        egui::Button::new("🧹 Clear").min_size(egui::vec2(72.0, 36.0)),
                    )
                    .clicked()
                {
                    state.voice.turns.clear();
                    state.voice.last_waveform.clear();
                    state.voice.streaming_reply.clear();
                }
            });

            ui.add_space(6.0);
            draw_waveform(
                ui,
                &state.voice.last_waveform,
                state.voice.is_recording,
                state.voice.is_speaking,
            );
        });

        right.add_space(6.0);

        // Conversation Transcript
        let avail_h = (right.available_height() - 112.0).max(140.0);
        egui::Frame::group(right.style()).show(right, |ui| {
            fill_available_width(ui);
            egui::ScrollArea::vertical()
                .max_height(avail_h)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    fill_available_width(ui);
                    if state.voice.turns.is_empty() && state.voice.streaming_reply.is_empty() {
                        ui.add_space(24.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new(
                                    "Press 🎙 Record Voice Message or type below to talk to Cora.",
                                )
                                .weak(),
                            );
                        });
                        ui.add_space(24.0);
                    }

                    let turns_snapshot = state.voice.turns.clone();
                    for turn in &turns_snapshot {
                        let (title, bg, border) = if turn.is_user {
                            (
                                "You",
                                Color32::from_rgba_unmultiplied(35, 65, 95, 130),
                                Color32::from_rgb(70, 140, 210),
                            )
                        } else {
                            (
                                "Cora",
                                Color32::from_rgba_unmultiplied(65, 40, 95, 130),
                                Color32::from_rgb(155, 110, 235),
                            )
                        };
                        egui::Frame::new()
                            .fill(bg)
                            .stroke(Stroke::new(1.0, border))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                fill_available_width(ui);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(title).strong().color(border));
                                    if !turn.meta.is_empty() {
                                        ui.small(RichText::new(&turn.meta).weak());
                                    }
                                    if let Some(ref wav) = turn.audio_path {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .small_button(format!(
                                                        "▶ Replay ({:.1}s)",
                                                        turn.duration_secs
                                                    ))
                                                    .clicked()
                                                {
                                                    if !turn.waveform.is_empty() {
                                                        state.voice.last_waveform =
                                                            turn.waveform.clone();
                                                    }
                                                    bridge.send(BridgeCommand::VoicePlayAudio(
                                                        wav.clone(),
                                                    ));
                                                }
                                            },
                                        );
                                    }
                                });
                                ui.add_space(2.0);
                                ui.label(&turn.text);
                            });
                        ui.add_space(5.0);
                    }

                    if !state.voice.streaming_reply.is_empty() {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(65, 40, 95, 90))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(155, 110, 235)))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                fill_available_width(ui);
                                ui.label(
                                    RichText::new("Cora (streaming…)")
                                        .strong()
                                        .color(Color32::from_rgb(175, 140, 255)),
                                );
                                ui.label(&state.voice.streaming_reply);
                            });
                    }
                });
        });

        right.add_space(6.0);

        // Quick Text Chat + Direct TTS / Export WAV Bar
        egui::Frame::group(right.style()).show(right, |ui| {
            fill_available_width(ui);
            let edit = ui.add(
                TextEdit::singleline(&mut state.voice.text_input)
                    .desired_width(f32::INFINITY)
                    .hint_text("Type to chat with Cora or synthesize speech…"),
            );
            let enter_pressed = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let has_text = !state.voice.text_input.trim().is_empty();
            let can_send = has_text && !state.voice.is_processing && !state.voice.is_recording;

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(can_send, egui::Button::new("💬 Ask Cora"))
                    .clicked()
                    || (enter_pressed && can_send)
                {
                    let typed = state.voice.text_input.trim().to_string();
                    state.voice.text_input.clear();
                    state.voice.error_line = None;
                    state.voice.is_processing = true;
                    state.voice.streaming_reply.clear();
                    let req = build_voice_turn_request(state, None, Some(typed));
                    bridge.send(BridgeCommand::VoiceSubmitTurn(Box::new(req)));
                }

                if ui
                    .add_enabled(has_text, egui::Button::new("🔊 Speak"))
                    .on_hover_text("Synthesize and play this text directly without asking Cora")
                    .clicked()
                {
                    let text = state.voice.text_input.trim().to_string();
                    state.voice.error_line = None;
                    let ref_wav = (!state.voice.reference_wav_path.trim().is_empty())
                        .then(|| PathBuf::from(state.voice.reference_wav_path.trim()));
                    bridge.send(BridgeCommand::VoiceSpeakOnly {
                        text,
                        tts_backend: state.voice.tts_backend,
                        tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
                        voice: active_tts_voice(state),
                        rate_wpm: state.voice.speech_rate_wpm,
                        speed: state.voice.clone_speed,
                        exaggeration: state.voice.clone_exaggeration,
                        cfg_weight: state.voice.clone_cfg_weight,
                        reference_wav: ref_wav,
                        reference_text: state.voice.reference_text.clone(),
                        export_path: None,
                    });
                }

                if ui
                    .add_enabled(has_text, egui::Button::new("💾 WAV"))
                    .on_hover_text("Export synthesized speech to a 24kHz WAV file")
                    .clicked()
                {
                    crate::file_dialog::save_file(
                        ui.ctx(),
                        "voice.export_wav",
                        Some("Export synthesized speech WAV"),
                        &[("WAV Audio", &["wav"])],
                    );
                }
                if let Some(wav_out) = crate::file_dialog::take("voice.export_wav") {
                    let text = state.voice.text_input.trim().to_string();
                    if !text.is_empty() {
                        let ref_wav = (!state.voice.reference_wav_path.trim().is_empty())
                            .then(|| PathBuf::from(state.voice.reference_wav_path.trim()));
                        bridge.send(BridgeCommand::VoiceSpeakOnly {
                            text,
                            tts_backend: state.voice.tts_backend,
                            tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
                            voice: active_tts_voice(state),
                            rate_wpm: state.voice.speech_rate_wpm,
                            speed: state.voice.clone_speed,
                            exaggeration: state.voice.clone_exaggeration,
                            cfg_weight: state.voice.clone_cfg_weight,
                            reference_wav: ref_wav,
                            reference_text: state.voice.reference_text.clone(),
                            export_path: Some(wav_out),
                        });
                    }
                }
            });
        });
    });
}

fn draw_voice_cloning(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    egui::ScrollArea::vertical()
        .id_salt("voice_tab2_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                fill_available_width(ui);
                ui.label(
                    RichText::new("🧬 Zero-Shot Voice Cloning & Neural TTS (Arch CUDA / Kokoro-82M)")
                        .strong()
                        .color(Color32::from_rgb(155, 130, 255)),
                );
                ui.label("Record or load a clean 5–15s reference WAV clip to clone any voice on your Arch GTX 1070 worker, or use Kokoro-82M studio voices.");
                ui.add_space(6.0);

                egui::Grid::new("voice_clone_top_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("TTS Worker Node:");
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("voice_clone_node_combo")
                                .selected_text(&state.voice.tts_worker_endpoint)
                                .width(220.0)
                                .show_ui(ui, |ui| {
                                    let nodes: Vec<(String, String)> = state
                                        .cluster_nodes
                                        .iter()
                                        .filter(|n| !n.endpoint.trim().is_empty())
                                        .map(|n| (n.label.clone(), n.endpoint.trim().to_string()))
                                        .collect();
                                    for (label, ep) in nodes {
                                        ui.selectable_value(
                                            &mut state.voice.tts_worker_endpoint,
                                            ep.clone(),
                                            format!("📡 {label} ({ep})"),
                                        );
                                    }
                                });
                            ui.add(
                                TextEdit::singleline(&mut state.voice.tts_worker_endpoint)
                                    .desired_width(180.0),
                            );
                        });
                        ui.end_row();

                        ui.label("Neural Engine:");
                        egui::ComboBox::from_id_salt("voice_clone_engine_combo")
                            .selected_text(state.voice.tts_backend.label())
                            .width(260.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut state.voice.tts_backend,
                                    VoiceTtsBackend::RemoteClusterNode,
                                    VoiceTtsBackend::RemoteClusterNode.label(),
                                );
                                ui.selectable_value(
                                    &mut state.voice.tts_backend,
                                    VoiceTtsBackend::CandleKokoro,
                                    VoiceTtsBackend::CandleKokoro.label(),
                                );
                                ui.selectable_value(
                                    &mut state.voice.tts_backend,
                                    VoiceTtsBackend::MacOsNative,
                                    VoiceTtsBackend::MacOsNative.label(),
                                );
                            });
                        ui.end_row();
                    });

                ui.add_space(6.0);
                // Keep voice pills outside egui::Grid so wrapped rows push subsequent controls down cleanly.
                ui.horizontal_wrapped(|ui| {
                    ui.label("Kokoro / Cora Voice:");
                    ui.add(
                        TextEdit::singleline(&mut state.voice.clone_kokoro_voice)
                            .desired_width(140.0),
                    );
                    draw_kokoro_lang_badge(ui, &state.voice.clone_kokoro_voice);
                });
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    for preset in KOKORO_CORA_PRESETS {
                        ui.selectable_value(
                            &mut state.voice.clone_kokoro_voice,
                            preset.into(),
                            preset,
                        );
                    }
                });
                ui.add_space(6.0);

                let ref_wav_w = (ui.available_width() - 390.0).clamp(180.0, 320.0);
                let transcript_w = (ui.available_width() - 180.0).clamp(220.0, 480.0);
                egui::Grid::new("voice_clone_bottom_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Reference Voice WAV:");
                        ui.horizontal(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.voice.reference_wav_path)
                                    .desired_width(ref_wav_w)
                                    .hint_text("5–15s clean reference .wav for voice cloning"),
                            );
                            if ui.button("Browse…").clicked() {
                                crate::file_dialog::pick_file(
                                    ui.ctx(),
                                    "voice.ref_wav",
                                    Some("Select reference voice WAV"),
                                    &[("Audio", &["wav", "mp3", "m4a"])],
                                );
                            }
                            if let Some(p) = crate::file_dialog::take("voice.ref_wav") {
                                state.voice.reference_wav_path = p.display().to_string();
                            }
                            if !state.voice.is_recording_reference {
                                if ui.button("🎙 Record Reference").clicked() {
                                    state.voice.is_recording_reference = true;
                                    state.voice.error_line = None;
                                    bridge.send(BridgeCommand::VoiceStartRecording {
                                        mic_index: state.voice.selected_mic_index,
                                    });
                                }
                            } else if ui
                                .add(
                                    egui::Button::new("⏹ Save Reference")
                                        .fill(Color32::from_rgb(215, 55, 65)),
                                )
                                .clicked()
                            {
                                state.voice.is_recording_reference = false;
                                if let Some(wav) = state.voice.active_recording_path.take() {
                                    bridge.send(BridgeCommand::VoiceStopReferenceRecording(wav));
                                } else {
                                    state.voice.is_recording = false;
                                    state.voice.status_line =
                                        "Reference recording cancelled before capture started."
                                            .into();
                                }
                            }
                        });
                        ui.end_row();

                        ui.label("Reference Transcript:");
                        ui.add(
                            TextEdit::singleline(&mut state.voice.reference_text)
                                .desired_width(transcript_w)
                                .hint_text("Optional exact transcript of the reference clip (improves F5-TTS/Chatterbox cloning)"),
                        );
                        ui.end_row();

                        ui.label("Speed:");
                        ui.add(
                            egui::Slider::new(&mut state.voice.clone_speed, 0.7..=1.5)
                                .fixed_decimals(2)
                                .suffix("x"),
                        );
                        ui.end_row();

                        ui.label("Exaggeration (Pitch):");
                        ui.add(
                            egui::Slider::new(&mut state.voice.clone_exaggeration, 0.0..=1.5)
                                .fixed_decimals(2),
                        )
                        .on_hover_text("Higher values (0.75–1.10) increase pitch fluctuations and vocal expressiveness on Chatterbox Voice Clone");
                        ui.end_row();

                        ui.label("CFG Weight (Cadence):");
                        ui.add(
                            egui::Slider::new(&mut state.voice.clone_cfg_weight, 0.0..=1.0)
                                .fixed_decimals(2),
                        )
                        .on_hover_text("Lower values (0.20–0.35) allow freer, more dynamic prosody vs sticking tightly to the reference clip");
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.label("Script to Synthesize:");
                ui.add(
                    TextEdit::multiline(&mut state.voice.clone_script_text)
                        .desired_rows(3)
                        .desired_width((ui.available_width() - 16.0).max(200.0)),
                );
                ui.add_space(6.0);
                draw_waveform(
                    ui,
                    &state.voice.last_waveform,
                    state.voice.is_recording_reference,
                    state.voice.is_speaking,
                );
                ui.add_space(6.0);

                ui.horizontal_wrapped(|ui| {
                    let has_script = !state.voice.clone_script_text.trim().is_empty();
                    if ui
                        .add_enabled(has_script, egui::Button::new("🔊 Synthesize & Play"))
                        .clicked()
                    {
                        let ref_wav = (!state.voice.reference_wav_path.trim().is_empty())
                            .then(|| PathBuf::from(state.voice.reference_wav_path.trim()));
                        state.voice.error_line = None;
                        bridge.send(BridgeCommand::VoiceSpeakOnly {
                            text: state.voice.clone_script_text.trim().to_string(),
                            tts_backend: state.voice.tts_backend,
                            tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
                            voice: active_tts_voice(state),
                            rate_wpm: state.voice.speech_rate_wpm,
                            speed: state.voice.clone_speed,
                            exaggeration: state.voice.clone_exaggeration,
                            cfg_weight: state.voice.clone_cfg_weight,
                            reference_wav: ref_wav,
                            reference_text: state.voice.reference_text.clone(),
                            export_path: None,
                        });
                    }
                    if ui
                        .add_enabled(has_script, egui::Button::new("💾 Export WAV…"))
                        .clicked()
                    {
                        crate::file_dialog::save_file(
                            ui.ctx(),
                            "voice.clone_export_wav",
                            Some("Export synthesized WAV"),
                            &[("WAV Audio", &["wav"])],
                        );
                    }
                    if let Some(wav_out) = crate::file_dialog::take("voice.clone_export_wav") {
                        let ref_wav = (!state.voice.reference_wav_path.trim().is_empty())
                            .then(|| PathBuf::from(state.voice.reference_wav_path.trim()));
                        bridge.send(BridgeCommand::VoiceSpeakOnly {
                            text: state.voice.clone_script_text.trim().to_string(),
                            tts_backend: state.voice.tts_backend,
                            tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
                            voice: active_tts_voice(state),
                            rate_wpm: state.voice.speech_rate_wpm,
                            speed: state.voice.clone_speed,
                            exaggeration: state.voice.clone_exaggeration,
                            cfg_weight: state.voice.clone_cfg_weight,
                            reference_wav: ref_wav,
                            reference_text: state.voice.reference_text.clone(),
                            export_path: Some(wav_out),
                        });
                    }
                    if ui.button("⭐ Use as Cora's Voice").clicked() {
                        state.voice.auto_speak_replies = true;
                        state.voice.active_tab = VoiceStudioTab::TalkToCora;
                        state.voice.status_line = format!(
                            "Active Cora voice set to {}",
                            state.voice.tts_backend.label()
                        );
                    }
                });
            });
        });
}

fn draw_audio_dataset(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    egui::ScrollArea::vertical()
        .id_salt("voice_tab3_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                fill_available_width(ui);
                ui.label(
                    RichText::new("📝 Audio Transcription & Training Dataset Builder")
                        .strong()
                        .color(Color32::from_rgb(90, 220, 165)),
                );
                ui.label("Convert .wav / .mp3 / .m4a / .flac / .mp4 files into clean .txt or .jsonl corpora using Whisper STT (local Mac or remote cluster node).");
                ui.add_space(6.0);

                egui::Grid::new("voice_transcribe_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Audio / Video Input:");
                        ui.horizontal(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.voice.transcribe_input_path)
                                    .desired_width(340.0)
                                    .hint_text("Select .wav, .mp3, .m4a, .flac, or .mp4"),
                            );
                            if ui.button("Browse…").clicked() {
                                crate::file_dialog::pick_file(
                                    ui.ctx(),
                                    "voice.transcribe_in",
                                    Some("Select audio or video file to transcribe"),
                                    &[("Audio/Video", &["wav", "mp3", "m4a", "flac", "ogg", "mp4", "mov"])],
                                );
                            }
                            if let Some(p) = crate::file_dialog::take("voice.transcribe_in") {
                                state.voice.transcribe_input_path = p.display().to_string();
                            }
                        });
                        ui.end_row();

                        ui.label("Output Corpus:");
                        ui.horizontal(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.voice.transcribe_output_path)
                                    .desired_width(340.0),
                            );
                            if ui.button("Save as…").clicked() {
                                crate::file_dialog::save_file(
                                    ui.ctx(),
                                    "voice.transcribe_out",
                                    Some("Save transcribed corpus"),
                                    &[("Corpus", &["jsonl", "txt"])],
                                );
                            }
                            if let Some(p) = crate::file_dialog::take("voice.transcribe_out") {
                                state.voice.transcribe_output_path = p.display().to_string();
                            }
                        });
                        ui.end_row();
                    });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut state.voice.transcribe_as_jsonl,
                        "Export as JSONL ({\"text\": ..., \"duration_secs\": ...})",
                    );
                    ui.checkbox(
                        &mut state.voice.transcribe_split_silence,
                        "Split into 15s segments",
                    );
                    ui.checkbox(
                        &mut state.voice.transcribe_use_remote,
                        "Offload Whisper to Remote Node",
                    );
                    if state.voice.transcribe_use_remote {
                        ui.add(
                            TextEdit::singleline(&mut state.voice.transcribe_remote_endpoint)
                                .desired_width(180.0),
                        );
                    }
                });

                ui.add_space(6.0);
                let can_run = !state.voice.transcribe_busy
                    && !state.voice.transcribe_input_path.trim().is_empty()
                    && !state.voice.transcribe_output_path.trim().is_empty();
                if ui
                    .add_enabled(can_run, egui::Button::new("⚡ Transcribe & Export Corpus"))
                    .clicked()
                {
                    state.voice.transcribe_busy = true;
                    state.voice.error_line = None;
                    state.voice.status_line = "Starting audio transcription…".into();
                    let req = VoiceTranscribeFileRequest {
                        input_path: PathBuf::from(state.voice.transcribe_input_path.trim()),
                        output_path: PathBuf::from(state.voice.transcribe_output_path.trim()),
                        as_jsonl: state.voice.transcribe_as_jsonl,
                        split_silence: state.voice.transcribe_split_silence,
                        whisper_model_path: PathBuf::from(state.voice.whisper_model_path.trim()),
                        remote_endpoint: state
                            .voice
                            .transcribe_use_remote
                            .then(|| state.voice.transcribe_remote_endpoint.trim().to_string())
                            .filter(|s| !s.is_empty()),
                    };
                    bridge.send(BridgeCommand::VoiceTranscribeFile(Box::new(req)));
                }

                if !state.voice.transcribe_preview.is_empty() {
                    ui.add_space(8.0);
                    ui.label(RichText::new("Output Preview:").strong());
                    egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                        fill_available_width(ui);
                        ui.monospace(&state.voice.transcribe_preview);
                    });
                }
            });
        });
}

fn build_voice_turn_request(
    state: &UiState,
    recorded_wav: Option<PathBuf>,
    typed_text: Option<String>,
) -> VoiceTurnRequest {
    let history = state
        .voice
        .turns
        .iter()
        .map(|t| (t.is_user, t.text.clone()))
        .collect();
    VoiceTurnRequest {
        recorded_wav,
        typed_text,
        whisper_model_path: PathBuf::from(state.voice.whisper_model_path.trim()),
        llm_target: state.voice.llm_target,
        local_model_path: PathBuf::from(state.voice.local_model_path.trim()),
        remote_endpoint: state.voice.remote_node_endpoint.clone(),
        remote_model_name: state.voice.remote_model_name.clone(),
        system_prompt: state.voice.system_prompt.clone(),
        history,
        max_tokens: state.voice.max_tokens as usize,
        temperature: state.voice.temperature,
        auto_speak: state.voice.auto_speak_replies,
        tts_backend: state.voice.tts_backend,
        tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
        reference_wav_path: (!state.voice.reference_wav_path.trim().is_empty())
            .then(|| PathBuf::from(state.voice.reference_wav_path.trim())),
        reference_text: state.voice.reference_text.clone(),
        voice_name: active_tts_voice(state),
        speech_rate_wpm: if state.voice.tts_backend == VoiceTtsBackend::MacOsNative {
            state.voice.speech_rate_wpm
        } else {
            (state.voice.clone_speed * 195.0)
                .round()
                .clamp(110.0, 300.0) as u32
        },
        exaggeration: state.voice.clone_exaggeration,
        cfg_weight: state.voice.clone_cfg_weight,
    }
}

fn draw_waveform(ui: &mut egui::Ui, bars: &[f32], is_recording: bool, is_speaking: bool) {
    let desired = egui::vec2(ui.available_width().max(180.0), 48.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(18, 22, 30));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgb(45, 55, 72)),
        egui::StrokeKind::Inside,
    );

    if is_recording {
        ui.ctx().request_repaint();
        let t = ui.ctx().input(|i| i.time);
        let n = 64usize;
        let step = rect.width() / n as f32;
        let mid = rect.center().y;
        for idx in 0..n {
            let phase = (t * 6.5 + idx as f64 * 0.35).sin().abs() as f32;
            let amp = (0.15 + 0.75 * phase) * (rect.height() * 0.42);
            let x = rect.left() + (idx as f32 + 0.5) * step;
            painter.line_segment(
                [egui::pos2(x, mid - amp), egui::pos2(x, mid + amp)],
                Stroke::new((step * 0.55).max(1.5), Color32::from_rgb(245, 85, 95)),
            );
        }
        return;
    }

    if bars.is_empty() {
        let mid = rect.center().y;
        painter.line_segment(
            [
                egui::pos2(rect.left() + 8.0, mid),
                egui::pos2(rect.right() - 8.0, mid),
            ],
            Stroke::new(1.0, Color32::from_rgb(55, 65, 85)),
        );
        return;
    }

    let step = rect.width() / bars.len() as f32;
    let mid = rect.center().y;
    for (idx, &amp_norm) in bars.iter().enumerate() {
        let frac = idx as f32 / bars.len().max(1) as f32;
        let color = if is_speaking {
            Color32::from_rgb(
                (70.0 + 110.0 * frac) as u8,
                (225.0 - 60.0 * frac) as u8,
                (190.0 + 55.0 * frac) as u8,
            )
        } else {
            Color32::from_rgb(
                (80.0 + 100.0 * frac) as u8,
                (170.0 - 40.0 * frac) as u8,
                245,
            )
        };
        let half_h = (amp_norm.clamp(0.05, 1.0) * rect.height() * 0.44).max(2.0);
        let x = rect.left() + (idx as f32 + 0.5) * step;
        painter.line_segment(
            [egui::pos2(x, mid - half_h), egui::pos2(x, mid + half_h)],
            Stroke::new((step * 0.58).max(1.5), color),
        );
    }
}

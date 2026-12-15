use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{TerminalLine, UiState};
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, Color32, Frame, Key, RichText, ScrollArea, TextEdit};

pub fn draw_compact_drawer(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    draw_terminal_surface(ui, state, bridge, true);
}

fn draw_terminal_surface(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    compact: bool,
) {
    ui.horizontal_wrapped(|ui| {
        if state.terminal_is_running {
            ui_kit::status_pill(ui, "● PTY RUNNING", CardTone::AmberWarn);
            ui.spinner();
            if ui
                .button(RichText::new("⏹ Ctrl+C").color(palette::CORAL))
                .on_hover_text("Send Ctrl+C (SIGINT / ETX) to the running PTY process")
                .clicked()
            {
                bridge.send(BridgeCommand::InterruptTerminalProcess);
            }
            if ui
                .small_button("Ctrl+D (EOF)")
                .on_hover_text("Send Ctrl+D (EOF) to cleanly exit SSH or interactive shells")
                .clicked()
            {
                bridge.send(BridgeCommand::SendTerminalInput("\x04".into()));
            }
        } else {
            ui_kit::status_pill(ui, "● SHELL IDLE", CardTone::EmeraldSecure);
        }

        ui.separator();
        ui.label(RichText::new("CWD:").size(11.5).color(palette::TEXT_MUTED));
        let cwd_str = state.terminal_cwd.display().to_string();
        let cwd_chars = cwd_str.chars().count();
        ui.label(
            RichText::new(if cwd_chars > 38 && compact {
                let suffix: String =
                    cwd_str.chars().skip(cwd_chars.saturating_sub(36)).collect();
                format!("…{suffix}")
            } else {
                cwd_str.clone()
            })
            .monospace()
            .size(11.5)
            .color(palette::CYAN),
        );

        if ui
            .small_button("📋 Copy")
            .on_hover_text("Copy current working directory path")
            .clicked()
        {
            ui.ctx().copy_text(cwd_str);
        }
        if ui
            .small_button("📂 CWD…")
            .on_hover_text("Change terminal working directory")
            .clicked()
        {
            crate::file_dialog::pick_folder(
                ui.ctx(),
                "terminal.cwd",
                Some("Choose Terminal Working Directory"),
            );
        }
        if let Some(folder) = crate::file_dialog::take("terminal.cwd") {
            state.terminal_cwd = folder.clone();
            bridge.send(BridgeCommand::RunTerminalCommand {
                command: format!("cd \"{}\"", folder.display()),
                cwd: folder,
            });
        }

        ui.separator();
        if ui
            .small_button("⌫ Clear")
            .on_hover_text("Clear terminal scrollback buffer")
            .clicked()
        {
            state.terminal_lines.clear();
        }
        ui.checkbox(&mut state.terminal_auto_scroll, "Auto-scroll");

        ui.separator();
        for (lbl, cmd) in [
            (
                "⚡ WGSL Probe",
                "./target/release/zigma-cli --cubecl-probe --dump-wgsl",
            ),
            ("🗄 Scan Datasets", "./target/release/zigma-cli --scan-datasets data/"),
            ("🔬 Core Tests", "CARGO_BUILD_JOBS=6 cargo test -p zigma-core"),
            ("🌿 Git Status", "git status -s"),
        ] {
            if ui.small_button(lbl).clicked() {
                execute_command(cmd.into(), state, bridge);
            }
        }
        if ui.small_button("🖥 Remote GPU").clicked() {
            let target =
                std::env::var("ZIGMA_WORKER_SSH").unwrap_or_else(|_| "worker".into());
            execute_command(
                format!("ssh -o BatchMode=yes {target} 'nvidia-smi'"),
                state,
                bridge,
            );
        }
    });

    ui.add_space(4.0);

    ui_kit::console_well(ui, Some(palette::BORDER_SUBTLE), |ui| {
        let max_height = if compact { 155.0 } else { f32::INFINITY };
        ScrollArea::vertical()
            .id_salt(if compact {
                "terminal_compact_scroll"
            } else {
                "terminal_full_scroll"
            })
            .auto_shrink([false, false])
            .max_height(max_height)
            .stick_to_bottom(state.terminal_auto_scroll)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.5;
                if let Some(ref alt_lines) = state.terminal_alt_screen {
                    for line in alt_lines {
                        render_ansi_text(ui, line, palette::TEXT_PRIMARY);
                    }
                } else {
                    for line in &state.terminal_lines {
                        render_terminal_line(ui, line);
                    }
                    if state.terminal_scroll_to_bottom {
                        ui.scroll_to_cursor(Some(egui::Align::BOTTOM));
                        state.terminal_scroll_to_bottom = false;
                    }
                }
            });

        ui.add_space(4.0);
        ui.separator();
        ui.add_space(2.0);

        ui.horizontal(|ui| {
            let prompt = if state.terminal_is_running {
                "zigma-pty… "
            } else {
                "zigma-cli> "
            };
            ui.label(
                RichText::new(prompt)
                    .monospace()
                    .strong()
                    .color(if state.terminal_is_running {
                        palette::AMBER
                    } else {
                        palette::CYAN
                    }),
            );

            let input_response = ui.add(
                TextEdit::singleline(&mut state.terminal_input)
                    .desired_width(f32::INFINITY)
                    .frame(Frame::NONE)
                    .hint_text(if state.terminal_is_running {
                        "Send stdin to running process…"
                    } else {
                        "Enter shell or zigma-cli command…"
                    })
                    .font(egui::TextStyle::Monospace),
            );

            if input_response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                if state.terminal_is_running {
                    let raw = std::mem::take(&mut state.terminal_input);
                    bridge.send(BridgeCommand::SendTerminalInput(format!("{raw}\n")));
                    state.terminal_scroll_to_bottom = true;
                } else {
                    let cmd = state.terminal_input.trim().to_string();
                    if !cmd.is_empty() {
                        execute_command(cmd, state, bridge);
                    }
                }
                input_response.request_focus();
            }

            if input_response.has_focus() {
                if ui.input(|i| i.key_pressed(Key::ArrowUp))
                    && !state.terminal_history.is_empty()
                {
                    let next_idx = match state.terminal_history_index {
                        Some(idx) => idx.saturating_sub(1),
                        None => state.terminal_history.len().saturating_sub(1),
                    };
                    state.terminal_history_index = Some(next_idx);
                    if let Some(cmd) = state.terminal_history.get(next_idx) {
                        state.terminal_input = cmd.clone();
                    }
                } else if ui.input(|i| i.key_pressed(Key::ArrowDown)) {
                    if let Some(idx) = state.terminal_history_index {
                        if idx + 1 < state.terminal_history.len() {
                            let next_idx = idx + 1;
                            state.terminal_history_index = Some(next_idx);
                            if let Some(cmd) = state.terminal_history.get(next_idx) {
                                state.terminal_input = cmd.clone();
                            }
                        } else {
                            state.terminal_history_index = None;
                            state.terminal_input.clear();
                        }
                    }
                }
            }
        });
    });

    if state.terminal_alt_screen.is_some() && state.terminal_is_running {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("TUI Keys:")
                    .small()
                    .strong()
                    .color(palette::CYAN),
            );
            for (lbl, seq) in [
                ("q (Quit)", "q"),
                ("Esc", "\x1b"),
                ("↑", "\x1b[A"),
                ("↓", "\x1b[B"),
                ("←", "\x1b[D"),
                ("→", "\x1b[C"),
                ("Tab", "\t"),
                ("Enter", "\r"),
            ] {
                if ui.small_button(lbl).clicked() {
                    bridge.send(BridgeCommand::SendTerminalInput(seq.into()));
                }
            }
        });
    }
}

fn execute_command(cmd: String, state: &mut UiState, bridge: &Bridge) {
    if cmd == "clear" || cmd == "cls" {
        state.terminal_lines.clear();
        state.terminal_input.clear();
        return;
    }
    state.terminal_history.push(cmd.clone());
    state.terminal_history_index = None;
    state.terminal_input.clear();
    state.terminal_lines.push_back(TerminalLine {
        text: format!("> {cmd}"),
        is_stderr: false,
        is_command: true,
        timestamp: current_time_str(),
    });
    state.terminal_is_running = true;
    state.terminal_scroll_to_bottom = true;
    bridge.send(BridgeCommand::RunTerminalCommand {
        command: cmd,
        cwd: state.terminal_cwd.clone(),
    });
}

fn render_terminal_line(ui: &mut egui::Ui, line: &TerminalLine) {
    ui.horizontal(|ui| {
        if !line.timestamp.is_empty() {
            ui.label(
                RichText::new(format!("[{}]", line.timestamp))
                    .monospace()
                    .size(10.5)
                    .color(palette::TEXT_MUTED),
            );
        }
        if line.is_command {
            ui.label(
                RichText::new(&line.text)
                    .monospace()
                    .strong()
                    .color(palette::CYAN),
            );
        } else if line.is_stderr {
            render_ansi_text(ui, &line.text, palette::CORAL);
        } else {
            render_ansi_text(ui, &line.text, palette::TEXT_PRIMARY);
        }
    });
}

fn render_ansi_text(ui: &mut egui::Ui, text: &str, default_color: Color32) {
    let mut current_color = default_color;
    let mut is_bold = false;
    let mut remaining = text;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        while let Some(esc_pos) = remaining.find("\x1b[") {
            let before = &remaining[..esc_pos];
            if !before.is_empty() {
                let mut rt = RichText::new(before).monospace().color(current_color);
                if is_bold {
                    rt = rt.strong();
                }
                ui.label(rt);
            }
            let after_esc = &remaining[esc_pos + 2..];
            if let Some(m_pos) = after_esc.find('m') {
                for code in after_esc[..m_pos].split(';') {
                    match code {
                        "0" | "" => {
                            current_color = default_color;
                            is_bold = false;
                        }
                        "1" => is_bold = true,
                        "31" | "91" => current_color = palette::CORAL,
                        "32" | "92" => current_color = palette::EMERALD,
                        "33" | "93" => current_color = palette::AMBER,
                        "34" | "94" | "36" | "96" => current_color = palette::CYAN,
                        "35" | "95" => current_color = palette::VIOLET,
                        "90" => current_color = palette::TEXT_MUTED,
                        _ => {}
                    }
                }
                remaining = &after_esc[m_pos + 1..];
            } else {
                remaining = after_esc;
            }
        }
        if !remaining.is_empty() {
            let mut rt = RichText::new(remaining).monospace().color(current_color);
            if is_bold {
                rt = rt.strong();
            }
            ui.label(rt);
        }
    });
}

fn current_time_str() -> String {
    use std::time::SystemTime;
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!(
        "{:02}:{:02}:{:02}",
        (now / 3600) % 24,
        (now / 60) % 60,
        now % 60
    )
}

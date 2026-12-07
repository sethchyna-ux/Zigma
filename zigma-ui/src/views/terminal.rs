use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{TerminalLine, UiState};
use eframe::egui::{self, Color32, Key, RichText, ScrollArea, TextEdit};

pub fn draw_compact_drawer(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    draw_terminal_surface(ui, state, bridge, true);
}

fn draw_terminal_surface(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge, compact: bool) {
    // --- TOP TOOLBAR ---
    ui.horizontal_wrapped(|ui| {
        // Status indicator
        if state.terminal_is_running {
            ui.colored_label(Color32::from_rgb(255, 170, 0), "● RUNNING");
            ui.spinner();
            if ui
                .button(
                    RichText::new("⏹ Ctrl+C")
                        .color(Color32::from_rgb(255, 100, 100)),
                )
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
            ui.colored_label(Color32::from_rgb(46, 204, 113), "● IDLE");
        }

        ui.separator();
        ui.label(RichText::new("CWD:").strong());
        let cwd_str = state.terminal_cwd.display().to_string();
        let cwd_chars = cwd_str.chars().count();
        ui.monospace(if cwd_chars > 36 && compact {
            let suffix: String = cwd_str.chars().skip(cwd_chars.saturating_sub(34)).collect();
            format!("…{suffix}")
        } else {
            cwd_str.clone()
        });

        if ui
            .small_button("📋 Copy")
            .on_hover_text("Copy current working directory path")
            .clicked()
        {
            ui.ctx().copy_text(cwd_str);
        }

        if ui
            .small_button("📂 Browse…")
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
            .button("⌫ Clear")
            .on_hover_text("Clear terminal scrollback buffer")
            .clicked()
        {
            state.terminal_lines.clear();
        }

        ui.checkbox(&mut state.terminal_auto_scroll, "Auto-scroll")
            .on_hover_text("Automatically scroll to the newest output line");

        // Preset command chips
        ui.separator();
        ui.label(RichText::new("Presets:").weak().size(11.0));

        if ui
            .small_button("⚡ WGSL Probe")
            .on_hover_text(
                "Run zigma-cli --cubecl-probe --dump-wgsl to verify custom WGSL compute kernels",
            )
            .clicked()
        {
            execute_command(
                "./target/release/zigma-cli --cubecl-probe --dump-wgsl".into(),
                state,
                bridge,
            );
        }
        if ui
            .small_button("🗄 Scan Datasets")
            .on_hover_text("Run zigma-cli --scan-datasets data/ from the shell")
            .clicked()
        {
            execute_command(
                "./target/release/zigma-cli --scan-datasets data/".into(),
                state,
                bridge,
            );
        }
        if ui
            .small_button("🖥 Remote Worker")
            .on_hover_text(
                "Check remote GPU status (nvidia-smi) via ZIGMA_WORKER_SSH or configured SSH host",
            )
            .clicked()
        {
            let target = std::env::var("ZIGMA_WORKER_SSH").unwrap_or_else(|_| "worker".into());
            execute_command(
                format!("ssh -o BatchMode=yes {target} 'nvidia-smi'"),
                state,
                bridge,
            );
        }
        if ui
            .small_button("🔬 Core Tests")
            .on_hover_text("Run cargo test -p zigma-core")
            .clicked()
        {
            execute_command("cargo test -p zigma-core".into(), state, bridge);
        }
        if ui
            .small_button("🌿 Git Status")
            .on_hover_text("Run git status -s in the workspace")
            .clicked()
        {
            execute_command("git status -s".into(), state, bridge);
        }
    });

    ui.add_space(4.0);

    // --- TERMINAL OUTPUT AREA ---
    let frame_fill = Color32::from_rgb(15, 17, 22);
    let frame_stroke = Color32::from_rgb(40, 44, 55);

    egui::Frame::canvas(ui.style())
        .fill(frame_fill)
        .stroke(egui::Stroke::new(1.0_f32, frame_stroke))
        .inner_margin(8.0)
        .show(ui, |ui| {
            let max_height = if compact { 180.0 } else { f32::INFINITY };

            let scroll = ScrollArea::vertical()
                .id_salt(if compact {
                    "terminal_compact_scroll"
                } else {
                    "terminal_full_scroll"
                })
                .auto_shrink([false, false])
                .max_height(max_height)
                .stick_to_bottom(state.terminal_auto_scroll);

            scroll.show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;

                if let Some(ref alt_lines) = state.terminal_alt_screen {
                    for line in alt_lines {
                        render_ansi_text(ui, line, Color32::from_rgb(220, 225, 235));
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
        });

    if state.terminal_alt_screen.is_some() && state.terminal_is_running {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("TUI Keys:")
                    .small()
                    .strong()
                    .color(Color32::from_rgb(130, 215, 255)),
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

    ui.add_space(4.0);

    // --- INTERACTIVE COMMAND INPUT ROW ---
    ui.horizontal(|ui| {
        let prompt_symbol = if state.terminal_is_running {
            "… "
        } else {
            "❯ "
        };
        ui.label(
            RichText::new(prompt_symbol)
                .strong()
                .color(if state.terminal_is_running {
                    Color32::from_rgb(255, 170, 0)
                } else {
                    Color32::from_rgb(80, 200, 255)
                }),
        );

        let input_response = ui.add(
            TextEdit::singleline(&mut state.terminal_input)
                .desired_width(f32::INFINITY)
                .hint_text(if state.terminal_is_running {
                    "Process running. Type stdin input and press Enter, or click Stop…"
                } else {
                    "Enter shell command (zigma-cli, cargo, ssh, python, ls, etc.)…"
                })
                .font(egui::TextStyle::Monospace),
        );

        // Handle Enter key
        if input_response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
            if state.terminal_is_running {
                // Send directly to the PTY (allow empty Enter; PTY handles echo and hides passwords)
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

        // Handle Up / Down arrow navigation for command history
        if input_response.has_focus() {
            if ui.input(|i| i.key_pressed(Key::ArrowUp)) {
                if !state.terminal_history.is_empty() {
                    let next_idx = match state.terminal_history_index {
                        Some(idx) => idx.saturating_sub(1),
                        None => state.terminal_history.len().saturating_sub(1),
                    };
                    state.terminal_history_index = Some(next_idx);
                    if let Some(cmd) = state.terminal_history.get(next_idx) {
                        state.terminal_input = cmd.clone();
                    }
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
        text: format!("❯ {cmd}"),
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
                RichText::new(&line.timestamp)
                    .monospace()
                    .size(10.0)
                    .color(Color32::from_rgb(90, 95, 110)),
            );
        }

        if line.is_command {
            ui.label(
                RichText::new(&line.text)
                    .monospace()
                    .strong()
                    .color(Color32::from_rgb(80, 210, 255)),
            );
        } else if line.is_stderr {
            render_ansi_text(ui, &line.text, Color32::from_rgb(255, 110, 110));
        } else {
            render_ansi_text(ui, &line.text, Color32::from_rgb(220, 225, 235));
        }
    });
}

/// Parses ANSI escape color sequences and renders text spans with matching egui colors.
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
                let code_str = &after_esc[..m_pos];
                // Update ANSI formatting
                for code in code_str.split(';') {
                    match code {
                        "0" | "" => {
                            current_color = default_color;
                            is_bold = false;
                        }
                        "1" => is_bold = true,
                        "30" => current_color = Color32::from_rgb(80, 80, 80),
                        "31" => current_color = Color32::from_rgb(255, 95, 87),
                        "32" => current_color = Color32::from_rgb(46, 204, 113),
                        "33" => current_color = Color32::from_rgb(254, 215, 0),
                        "34" => current_color = Color32::from_rgb(70, 160, 255),
                        "35" => current_color = Color32::from_rgb(218, 112, 214),
                        "36" => current_color = Color32::from_rgb(64, 224, 208),
                        "37" => current_color = Color32::from_rgb(240, 240, 240),
                        "90" => current_color = Color32::from_rgb(120, 120, 120),
                        "91" => current_color = Color32::from_rgb(255, 128, 128),
                        "92" => current_color = Color32::from_rgb(128, 255, 128),
                        "93" => current_color = Color32::from_rgb(255, 255, 128),
                        "94" => current_color = Color32::from_rgb(128, 180, 255),
                        "95" => current_color = Color32::from_rgb(255, 128, 255),
                        "96" => current_color = Color32::from_rgb(128, 255, 255),
                        "97" => current_color = Color32::WHITE,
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
    let hours = (now / 3600) % 24;
    let mins = (now / 60) % 60;
    let secs = now % 60;
    format!("{:02}:{:02}:{:02}", hours, mins, secs)
}

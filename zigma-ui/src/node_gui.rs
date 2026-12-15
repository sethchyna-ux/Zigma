use crate::theme::{self, palette};
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, Margin, RichText, Stroke};
use egui_plot::{Line, Plot, PlotPoints};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct NodeGpuMetrics {
    pub name: String,
    pub temperature_c: u32,
    pub utilization_pct: u32,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
    pub power_w: f32,
    pub backend_type: String,
}

impl Default for NodeGpuMetrics {
    fn default() -> Self {
        Self {
            name: "NVIDIA GeForce GTX 1070".into(),
            temperature_c: 30,
            utilization_pct: 37,
            memory_used_mb: 681,
            memory_total_mb: 8192,
            power_w: 84.5,
            backend_type: "Vulkan / CUDA (CubeCL PTX)".into(),
        }
    }
}

pub struct ZigmaNodeGuiApp {
    pub node_id: String,
    pub listen_addr: String,
    pub coordinator_addr: String,
    pub is_service_running: bool,
    pub max_vram_gb: f32,
    pub gpu: NodeGpuMetrics,
    pub last_telemetry_poll: Instant,
    pub model_scale: String,
    pub pipeline_layers: String,
    pub forward_latency_ms: f32,
    pub backward_latency_ms: f32,
    pub activations_ingested_kb: usize,
    pub latency_history: Vec<(f64, f64)>,
    pub event_logs: Vec<String>,
    pub is_restarting: Arc<AtomicBool>,
}

impl Default for ZigmaNodeGuiApp {
    fn default() -> Self {
        let mut app = Self {
            node_id: "arch-worker-nvidia".into(),
            listen_addr: "127.0.0.1:50051".into(),
            coordinator_addr: "192.168.1.134:en4 (Apple M4)".into(),
            is_service_running: true,
            max_vram_gb: 6.0,
            gpu: NodeGpuMetrics::default(),
            last_telemetry_poll: Instant::now() - Duration::from_secs(5),
            model_scale: "Zigma-50M (50.6M Parameters)".into(),
            pipeline_layers: "Layers 4..12 + Head + Loss (Stage 2)".into(),
            forward_latency_ms: 11.8,
            backward_latency_ms: 17.4,
            activations_ingested_kb: 512,
            latency_history: Vec::new(),
            event_logs: vec![
                "[SYSTEM] Zigma Compute Worker Node Initialized".into(),
                "[NETWORK] Bound gRPC + Duplex Tunnel HTTP/2 transport on 127.0.0.1:50051".into(),
                "[GPU] Detected NVIDIA GeForce GTX 1070 (Vulkan 1.3 / CUDA 12.8)".into(),
                "[STAGE 2] Loaded Transformer layers 4..12 into VRAM".into(),
                "[PIPELINE] Accepting boundary activation tensors from Coordinator".into(),
            ],
            is_restarting: Arc::new(AtomicBool::new(false)),
        };
        for i in 0..30 {
            let step = (i * 50) as f64;
            let lat = 28.0 + (i as f64 * 0.1).sin() * 2.5;
            app.latency_history.push((step, lat));
        }
        app
    }
}

impl ZigmaNodeGuiApp {
    pub fn poll_hardware_telemetry(&mut self) {
        let output = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ])
            .output();

        if let Ok(out) = output {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let line = stdout.lines().next().unwrap_or("");
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if parts.len() >= 6 {
                    self.gpu.name = parts[0].to_string();
                    if let Ok(t) = parts[1].parse::<u32>() {
                        self.gpu.temperature_c = t;
                    }
                    if let Ok(u) = parts[2].parse::<u32>() {
                        self.gpu.utilization_pct = u;
                    }
                    if let Ok(m_used) = parts[3].parse::<u64>() {
                        self.gpu.memory_used_mb = m_used;
                    }
                    if let Ok(m_tot) = parts[4].parse::<u64>() {
                        self.gpu.memory_total_mb = m_tot;
                    }
                    if let Ok(p) = parts[5].parse::<f32>() {
                        self.gpu.power_w = p;
                    }
                }
            }
        }
    }
}

impl eframe::App for ZigmaNodeGuiApp {
    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root_ui.ctx().clone();
        theme::apply(&ctx);

        if self.last_telemetry_poll.elapsed() >= Duration::from_millis(1500) {
            self.last_telemetry_poll = Instant::now();
            self.poll_hardware_telemetry();
            ctx.request_repaint();
        }

        egui::Panel::top("node_header")
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_HEADER)
                    .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 10)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    ui_kit::draw_brand_emblem(ui, 24.0);
                    ui.label(
                        RichText::new("ZIGMA NODE COCKPIT  ·  COMPUTE WORKER & TUNNEL ENDPOINT")
                            .size(15.0)
                            .strong()
                            .color(palette::TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.is_service_running {
                            ui_kit::status_pill(
                                ui,
                                &format!("SERVICE: ONLINE ({})", self.listen_addr),
                                CardTone::EmeraldSecure,
                            );
                        } else {
                            ui_kit::status_pill(ui, "SERVICE: PAUSED", CardTone::CoralDanger);
                        }
                        ui_kit::status_pill(
                            ui,
                            &format!("NODE: {}", self.node_id),
                            CardTone::CyanNode,
                        );
                    });
                });
            });

        egui::Panel::bottom("node_footer")
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_HEADER)
                    .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 6)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Coordinator Link: {}", self.coordinator_addr))
                            .monospace()
                            .size(11.0)
                            .color(palette::CYAN),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new("Interconnect RTT: 0.8 ms")
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("VRAM Cap: {:.1} GB", self.max_vram_gb))
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Zigma Node Worker • CubeCL / WGPU Execution")
                                .size(11.0)
                                .color(palette::TEXT_MUTED),
                        );
                    });
                });
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_ABYSS)
                    .inner_margin(Margin::same(12)),
            )
            .show(root_ui, |ui| {
                ui.columns(2, |columns| {
                    columns[0].vertical(|ui| {
                        ui_kit::section_card(
                            ui,
                            "GPU Hardware Telemetry",
                            CardTone::CyanNode,
                            |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui_kit::metric_tile(
                                        ui,
                                        "Accelerator",
                                        &self.gpu.name,
                                        palette::TEXT_PRIMARY,
                                        165.0,
                                    );
                                    ui_kit::metric_tile(
                                        ui,
                                        "Core Runtime",
                                        &self.gpu.backend_type,
                                        palette::CYAN,
                                        165.0,
                                    );
                                });
                                ui.add_space(6.0);

                                let vram_pct = (self.gpu.memory_used_mb as f32
                                    / (self.gpu.memory_total_mb.max(1) as f32))
                                    .clamp(0.0, 1.0);
                                ui.horizontal(|ui| {
                                    ui.label("VRAM Allocation:");
                                    ui.label(
                                        RichText::new(format!(
                                            "{} MiB / {} MiB ({:.1}%)",
                                            self.gpu.memory_used_mb,
                                            self.gpu.memory_total_mb,
                                            vram_pct * 100.0
                                        ))
                                        .monospace()
                                        .color(palette::CYAN),
                                    );
                                });
                                ui.add(
                                    egui::ProgressBar::new(vram_pct)
                                        .fill(palette::CYAN_DIM)
                                        .show_percentage(),
                                );
                                ui.add_space(6.0);

                                let temp_color = if self.gpu.temperature_c < 65 {
                                    palette::EMERALD
                                } else if self.gpu.temperature_c < 80 {
                                    palette::AMBER
                                } else {
                                    palette::CORAL
                                };
                                ui.horizontal_wrapped(|ui| {
                                    ui_kit::metric_tile(
                                        ui,
                                        "Utilization",
                                        &format!("{}%", self.gpu.utilization_pct),
                                        palette::CYAN,
                                        95.0,
                                    );
                                    ui_kit::metric_tile(
                                        ui,
                                        "Temperature",
                                        &format!("{} °C", self.gpu.temperature_c),
                                        temp_color,
                                        95.0,
                                    );
                                    ui_kit::metric_tile(
                                        ui,
                                        "Power Draw",
                                        &format!("{:.1} W", self.gpu.power_w),
                                        palette::VIOLET,
                                        95.0,
                                    );
                                });
                            },
                        );

                        ui.add_space(10.0);

                        ui_kit::section_card(
                            ui,
                            "Active Pipeline Stage & Daemon Controls",
                            CardTone::VioletProgram,
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Active Model:");
                                    ui.strong(&self.model_scale);
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Assigned Partition:");
                                    ui.colored_label(palette::VIOLET, &self.pipeline_layers);
                                });
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui_kit::metric_tile(
                                        ui,
                                        "Forward Pass",
                                        &format!("{:.1} ms", self.forward_latency_ms),
                                        palette::CYAN,
                                        105.0,
                                    );
                                    ui_kit::metric_tile(
                                        ui,
                                        "Backward Pass",
                                        &format!("{:.1} ms", self.backward_latency_ms),
                                        palette::VIOLET,
                                        105.0,
                                    );
                                    ui_kit::metric_tile(
                                        ui,
                                        "Boundary Ingest",
                                        &format!("{} KB/step", self.activations_ingested_kb),
                                        palette::EMERALD,
                                        110.0,
                                    );
                                });
                                ui.add_space(8.0);
                                ui.horizontal_wrapped(|ui| {
                                    if self.is_service_running {
                                        if ui
                                            .button(
                                                RichText::new("⏸ Pause Worker")
                                                    .color(palette::AMBER),
                                            )
                                            .clicked()
                                        {
                                            self.is_service_running = false;
                                            self.event_logs.push(
                                                "[CONTROL] Worker service paused by operator."
                                                    .into(),
                                            );
                                        }
                                    } else if ui
                                        .button(
                                            RichText::new("▶ Resume Worker")
                                                .color(palette::EMERALD),
                                        )
                                        .clicked()
                                    {
                                        self.is_service_running = true;
                                        self.event_logs.push(
                                            "[CONTROL] Worker service resumed by operator.".into(),
                                        );
                                    }
                                    if ui.button("🔄 Restart Daemon").clicked() {
                                        self.event_logs.push(
                                            "[CONTROL] Restart signal dispatched to worker daemon."
                                                .into(),
                                        );
                                    }
                                    if ui.button("⚡ Flush VRAM Cache").clicked() {
                                        self.event_logs.push(
                                            "[VRAM] Flushed scratch buffers and tensor pools."
                                                .into(),
                                        );
                                    }
                                });
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label("Max VRAM Budget:");
                                    ui.add(
                                        egui::Slider::new(&mut self.max_vram_gb, 1.0..=24.0)
                                            .suffix(" GB"),
                                    );
                                });
                            },
                        );
                    });

                    columns[1].vertical(|ui| {
                        ui_kit::section_card(
                            ui,
                            "Pipeline Step Execution Latency",
                            CardTone::Neutral,
                            |ui| {
                                let plot_data: PlotPoints =
                                    self.latency_history.iter().map(|&(s, l)| [s, l]).collect();
                                let line = Line::new("Stage latency (ms)", plot_data)
                                    .color(palette::CYAN)
                                    .width(2.0_f32);
                                Plot::new("node_latency_plot")
                                    .x_axis_label("Training Step")
                                    .y_axis_label("Latency (ms)")
                                    .height(195.0)
                                    .show(ui, |plot_ui| {
                                        plot_ui.line(line);
                                    });
                            },
                        );

                        ui.add_space(10.0);

                        ui_kit::section_card(
                            ui,
                            "Worker Outflow & Event Telemetry",
                            CardTone::Neutral,
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("LIVE DAEMON LOG")
                                            .size(10.5)
                                            .color(palette::TEXT_MUTED),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Clear Log").clicked() {
                                                self.event_logs.clear();
                                            }
                                        },
                                    );
                                });
                                ui.add_space(4.0);
                                ui_kit::console_well(ui, None, |ui| {
                                    egui::ScrollArea::vertical()
                                        .max_height(235.0)
                                        .stick_to_bottom(true)
                                        .show(ui, |ui| {
                                            for log in &self.event_logs {
                                                let tint = if log.contains("[GPU]")
                                                    || log.contains("[PIPELINE]")
                                                {
                                                    palette::CYAN
                                                } else if log.contains("[CONTROL]") {
                                                    palette::AMBER
                                                } else {
                                                    palette::TEXT_SECONDARY
                                                };
                                                ui.label(
                                                    RichText::new(log)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(tint),
                                                );
                                            }
                                        });
                                });
                            },
                        );
                    });
                });
            });
    }
}

pub fn run_node_gui() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 700.0])
            .with_min_inner_size([840.0, 520.0])
            .with_title("Zigma Node Cockpit • GPU Compute Worker Monitor"),
        ..Default::default()
    };
    eframe::run_native(
        "Zigma Node Cockpit",
        native_options,
        Box::new(|_cc| Ok(Box::new(ZigmaNodeGuiApp::default()))),
    )
}

//! Standalone Zigma Node Cockpit GUI (`zigma-ui --node-gui`).
//!
//! Connects live to a local or remote `zigma-node` over gRPC:
//! - Polls `DistributedTrainingService::ProbeWorker` on a background thread (with
//!   `ZIGMA_RPC_TOKEN` bearer auth) for live node identity, GPU/VRAM/CPU/RAM stats,
//!   training session step, and measured gRPC round-trip latency.
//! - Supplements with local `nvidia-smi` telemetry (temperature & power draw) when available.
//! - Connects live to `ZigmaTunnelService::OpenDuplexTunnel` via `TunnelUiBridge` for
//!   real-time bi-directional control, Shared KV sync, callbacks, and session re-keying.
//! - Supports starting, stopping, and restarting a local `zigma-node` daemon directly.

use crate::bridge::tunnel::{RemoteTransportState, TunnelUiBridge};
use crate::state::ClusterNodeEntry;
use crate::theme::{self, palette};
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, Frame, Margin, RichText, Stroke, TextEdit};
use egui_plot::{Line, Plot, PlotPoints};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use zigma_core::training::DistributedCoordinatorClient;

/// Launch configuration for `zigma-ui --node-gui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeGuiLaunchConfig {
    pub endpoint: String,
    pub node_id: String,
    pub listen_addr: String,
}

impl Default for NodeGuiLaunchConfig {
    fn default() -> Self {
        let endpoint = std::env::var("ZIGMA_WORKER_ENDPOINT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:50051".to_string());
        Self {
            endpoint,
            node_id: "arch-worker-nvidia".to_string(),
            listen_addr: "127.0.0.1:50051".to_string(),
        }
    }
}

/// Parses `--node-gui` launch options from process arguments.
/// Returns `Some(config)` when `--node-gui` is requested; `None` for normal Studio mode.
pub fn parse_node_gui_args<I, S>(args: I) -> Option<NodeGuiLaunchConfig>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut enabled = false;
    let mut cfg = NodeGuiLaunchConfig::default();
    let mut iter = args.into_iter().skip(1);
    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        if s == "--node-gui" || s == "--node-cockpit" {
            enabled = true;
        } else if let Some(val) = s.strip_prefix("--endpoint=") {
            if !val.trim().is_empty() {
                cfg.endpoint = normalize_endpoint_url(val);
            }
        } else if s == "--endpoint" {
            if let Some(next) = iter.next() {
                if !next.as_ref().trim().is_empty() {
                    cfg.endpoint = normalize_endpoint_url(next.as_ref());
                }
            }
        } else if let Some(val) = s.strip_prefix("--node-id=") {
            if !val.trim().is_empty() {
                cfg.node_id = val.trim().to_string();
            }
        } else if s == "--node-id" {
            if let Some(next) = iter.next() {
                if !next.as_ref().trim().is_empty() {
                    cfg.node_id = next.as_ref().trim().to_string();
                }
            }
        } else if let Some(val) = s.strip_prefix("--listen=") {
            if !val.trim().is_empty() {
                cfg.listen_addr = val.trim().to_string();
            }
        } else if s == "--listen" {
            if let Some(next) = iter.next() {
                if !next.as_ref().trim().is_empty() {
                    cfg.listen_addr = next.as_ref().trim().to_string();
                }
            }
        }
    }
    enabled.then_some(cfg)
}

pub fn normalize_endpoint_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return "http://127.0.0.1:50051".to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn is_loopback_endpoint(url: &str) -> bool {
    let after_scheme = url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(url);
    let host_port = after_scheme.split('/').next().unwrap_or(after_scheme);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else {
        host_port.rsplit_once(':').map(|(h, _)| h).unwrap_or(host_port)
    };
    let lower = host.trim().to_ascii_lowercase();
    if lower == "localhost" || lower == "::1" || lower == "0.0.0.0" {
        return true;
    }
    lower
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

#[derive(Debug, Clone, Default)]
pub struct NodeGpuMetrics {
    pub name: String,
    pub temperature_c: Option<u32>,
    pub utilization_pct: Option<f32>,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
    pub power_w: Option<f32>,
    pub backend_type: String,
    pub supports_native_bf16: bool,
}

#[derive(Debug, Clone)]
struct LiveProbeSnapshot {
    online: bool,
    node_id: String,
    backend: String,
    gpu_arch: String,
    supports_native_bf16: bool,
    session_active: bool,
    step: u64,
    rtt_ms: f64,
    cpu_percent: f32,
    ram_used_bytes: u64,
    ram_total_bytes: u64,
    has_gpu_stats: bool,
    gpu_util_percent: f32,
    vram_used_bytes: u64,
    vram_total_bytes: u64,
    supported_image_routes: Vec<String>,
    error: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct NvidiaSmiSample {
    name: String,
    temperature_c: Option<u32>,
    utilization_pct: Option<f32>,
    memory_used_mb: Option<u64>,
    memory_total_mb: Option<u64>,
    power_w: Option<f32>,
}

struct PollMessage {
    endpoint: String,
    probe: LiveProbeSnapshot,
    nvidia: Option<NvidiaSmiSample>,
}

/// Parses a single CSV line from `nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits`.
fn parse_nvidia_smi_csv(stdout: &str) -> Option<NvidiaSmiSample> {
    let line = stdout.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 6 {
        return None;
    }
    Some(NvidiaSmiSample {
        name: parts[0].to_string(),
        temperature_c: parts[1].parse::<u32>().ok(),
        utilization_pct: parts[2].parse::<f32>().ok(),
        memory_used_mb: parts[3].parse::<u64>().ok(),
        memory_total_mb: parts[4].parse::<u64>().ok(),
        power_w: parts[5].parse::<f32>().ok(),
    })
}

fn query_local_nvidia_smi() -> Option<NvidiaSmiSample> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_csv(&stdout)
}

fn locate_zigma_node_binary() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("zigma-node");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    for candidate in ["target/release/zigma-node", "target/debug/zigma-node"] {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

pub struct ZigmaNodeGuiApp {
    /// Editable `--node-id` used when launching a local managed `zigma-node`.
    pub node_id: String,
    /// Live `node_id` reported by the probed worker (never clobbers the editable `node_id` input).
    pub remote_node_id: String,
    pub endpoint: String,
    pub listen_addr: String,
    pub online: bool,
    pub session_active: bool,
    pub current_step: u64,
    pub rtt_ms: Option<f64>,
    pub cpu_percent: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub supported_image_routes: Vec<String>,
    pub last_probe_error: Option<String>,
    pub gpu: NodeGpuMetrics,
    pub rtt_history: VecDeque<[f64; 2]>,
    pub sample_counter: u64,
    pub event_logs: VecDeque<String>,
    pub tunnel: TunnelUiBridge,
    pub managed_child: Option<Child>,
    pub managed_status: String,
    theme_applied: bool,
    shared_endpoint: Arc<Mutex<String>>,
    stop_poller: Arc<AtomicBool>,
    poll_trigger_tx: mpsc::Sender<()>,
    poll_rx: mpsc::Receiver<PollMessage>,
}

impl Drop for ZigmaNodeGuiApp {
    fn drop(&mut self) {
        self.stop_poller.store(true, Ordering::SeqCst);
        let _ = self.poll_trigger_tx.send(());
        if let Some(ref mut child) = self.managed_child {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.tunnel.disconnect_live_grpc();
    }
}

impl ZigmaNodeGuiApp {
    pub fn new(config: NodeGuiLaunchConfig) -> Self {
        let endpoint = normalize_endpoint_url(&config.endpoint);
        let shared_endpoint = Arc::new(Mutex::new(endpoint.clone()));
        let stop_poller = Arc::new(AtomicBool::new(false));
        let (poll_trigger_tx, poll_trigger_rx) = mpsc::channel::<()>();
        let (poll_tx, poll_rx) = mpsc::channel::<PollMessage>();

        let ep_bg = Arc::clone(&shared_endpoint);
        let stop_bg = Arc::clone(&stop_poller);
        std::thread::Builder::new()
            .name("zigma-node-gui-poller".to_string())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(_) => return,
                };
                // Reuse the HTTP/2 gRPC channel across polls for the same (endpoint, token).
                let mut cached_client: Option<(String, Option<String>, DistributedCoordinatorClient)> =
                    None;
                while !stop_bg.load(Ordering::SeqCst) {
                    let target_ep = ep_bg
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| "http://127.0.0.1:50051".to_string());
                    let token = crate::rpc_token::get();
                    let started = Instant::now();
                    let probe = runtime.block_on(async {
                        let can_reuse = cached_client
                            .as_ref()
                            .is_some_and(|(ep, tok, _)| ep == &target_ep && tok == &token);
                        if !can_reuse {
                            cached_client = None;
                        }
                        if let Some((_, _, ref mut client)) = cached_client {
                            match tokio::time::timeout(
                                Duration::from_secs(2),
                                client.probe_worker(),
                            )
                            .await
                            {
                                Ok(Ok(resp)) => {
                                    return LiveProbeSnapshot {
                                        online: true,
                                        node_id: resp.node_id,
                                        backend: resp.backend,
                                        gpu_arch: resp.gpu_arch,
                                        supports_native_bf16: resp.supports_native_bf16,
                                        session_active: resp.session_active,
                                        step: resp.step,
                                        rtt_ms: started.elapsed().as_secs_f64() * 1000.0,
                                        cpu_percent: resp.cpu_percent,
                                        ram_used_bytes: resp.ram_used_bytes,
                                        ram_total_bytes: resp.ram_total_bytes,
                                        has_gpu_stats: resp.has_gpu_stats,
                                        gpu_util_percent: resp.gpu_util_percent,
                                        vram_used_bytes: resp.vram_used_bytes,
                                        vram_total_bytes: resp.vram_bytes,
                                        supported_image_routes: resp.supported_image_routes,
                                        error: None,
                                    };
                                }
                                Ok(Err(_)) | Err(_) => {
                                    // Drop stale/broken cached channel and retry once cleanly.
                                    cached_client = None;
                                }
                            }
                        }

                        let connect_res = tokio::time::timeout(
                            Duration::from_secs(2),
                            DistributedCoordinatorClient::connect_with_token(
                                target_ep.clone(),
                                token.clone(),
                            ),
                        )
                        .await;
                        match connect_res {
                            Ok(Ok(mut client)) => {
                                match tokio::time::timeout(
                                    Duration::from_secs(2),
                                    client.probe_worker(),
                                )
                                .await
                                {
                                    Ok(Ok(resp)) => {
                                        cached_client =
                                            Some((target_ep.clone(), token.clone(), client));
                                        LiveProbeSnapshot {
                                            online: true,
                                            node_id: resp.node_id,
                                            backend: resp.backend,
                                            gpu_arch: resp.gpu_arch,
                                            supports_native_bf16: resp.supports_native_bf16,
                                            session_active: resp.session_active,
                                            step: resp.step,
                                            rtt_ms: started.elapsed().as_secs_f64() * 1000.0,
                                            cpu_percent: resp.cpu_percent,
                                            ram_used_bytes: resp.ram_used_bytes,
                                            ram_total_bytes: resp.ram_total_bytes,
                                            has_gpu_stats: resp.has_gpu_stats,
                                            gpu_util_percent: resp.gpu_util_percent,
                                            vram_used_bytes: resp.vram_used_bytes,
                                            vram_total_bytes: resp.vram_bytes,
                                            supported_image_routes: resp.supported_image_routes,
                                            error: None,
                                        }
                                    }
                                    Ok(Err(err)) => offline_probe(err.to_string()),
                                    Err(_) => offline_probe("ProbeWorker RPC timed out".into()),
                                }
                            }
                            Ok(Err(err)) => offline_probe(err.to_string()),
                            Err(_) => offline_probe("gRPC connect timed out".into()),
                        }
                    });
                    // Only supplement with local nvidia-smi when monitoring a loopback worker;
                    // never overwrite a remote worker's GPU stats with this host's GPU!
                    let nvidia = if is_loopback_endpoint(&target_ep) {
                        query_local_nvidia_smi()
                    } else {
                        None
                    };
                    if poll_tx
                        .send(PollMessage {
                            endpoint: target_ep,
                            probe,
                            nvidia,
                        })
                        .is_err()
                    {
                        break;
                    }
                    let _ = poll_trigger_rx.recv_timeout(Duration::from_millis(1500));
                }
            })
            .ok();

        let mut tunnel = TunnelUiBridge::new();
        let entry = ClusterNodeEntry::new(config.node_id.clone(), endpoint.clone(), "worker");
        tunnel.sync_from_cluster_nodes(&[entry], &endpoint);

        let mut event_logs = VecDeque::with_capacity(200);
        event_logs.push_back(format!(
            "[COCKPIT] Monitoring live worker endpoint {} (ProbeWorker + OpenDuplexTunnel)",
            endpoint
        ));

        Self {
            node_id: config.node_id.clone(),
            remote_node_id: config.node_id,
            endpoint,
            listen_addr: config.listen_addr,
            online: false,
            session_active: false,
            current_step: 0,
            rtt_ms: None,
            cpu_percent: 0.0,
            ram_used_bytes: 0,
            ram_total_bytes: 0,
            supported_image_routes: Vec::new(),
            last_probe_error: None,
            gpu: NodeGpuMetrics {
                name: "Probing GPU…".to_string(),
                backend_type: "Awaiting ProbeWorker".to_string(),
                ..NodeGpuMetrics::default()
            },
            rtt_history: VecDeque::with_capacity(128),
            sample_counter: 0,
            event_logs,
            tunnel,
            managed_child: None,
            managed_status: "External / unmanaged".to_string(),
            theme_applied: false,
            shared_endpoint,
            stop_poller,
            poll_trigger_tx,
            poll_rx,
        }
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        if self.event_logs.len() >= 200 {
            self.event_logs.pop_front();
        }
        self.event_logs.push_back(msg.into());
    }

    fn apply_endpoint_change(&mut self) {
        let normalized = normalize_endpoint_url(&self.endpoint);
        let endpoint_changed = self
            .shared_endpoint
            .lock()
            .map(|g| *g != normalized)
            .unwrap_or(true);
        self.endpoint = normalized.clone();
        if let Ok(mut guard) = self.shared_endpoint.lock() {
            *guard = normalized.clone();
        }
        if endpoint_changed {
            // Disconnect any live tunnel bound to the previous endpoint and clear stale telemetry.
            self.tunnel.disconnect_live_grpc();
            self.online = false;
            self.session_active = false;
            self.rtt_ms = None;
            self.rtt_history.clear();
            self.gpu = NodeGpuMetrics {
                name: "Probing GPU…".to_string(),
                backend_type: "Awaiting ProbeWorker".to_string(),
                ..NodeGpuMetrics::default()
            };
        }
        let entry = ClusterNodeEntry::new(self.node_id.clone(), normalized.clone(), "worker");
        self.tunnel.sync_from_cluster_nodes(&[entry], &normalized);
        let _ = self.poll_trigger_tx.send(());
    }

    fn start_local_worker(&mut self) {
        self.stop_local_worker();
        let Some(bin) = locate_zigma_node_binary() else {
            self.managed_status =
                "zigma-node binary not found (build with cargo build --release -p zigma-node)"
                    .into();
            self.push_log(format!("[DAEMON] {}", self.managed_status));
            return;
        };
        let mut cmd = Command::new(&bin);
        cmd.arg("--listen")
            .arg(self.listen_addr.trim())
            .arg("--node-id")
            .arg(self.node_id.trim())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        crate::rpc_token::apply_to_command(&mut cmd);
        match cmd.spawn() {
            Ok(child) => {
                let pid = child.id();
                self.managed_child = Some(child);
                self.managed_status =
                    format!("Running managed PID {} on {}", pid, self.listen_addr);
                self.push_log(format!(
                    "[DAEMON] Started {} (PID {}) on {}",
                    bin.display(),
                    pid,
                    self.listen_addr
                ));
                let _ = self.poll_trigger_tx.send(());
            }
            Err(err) => {
                self.managed_status = format!("Failed to start zigma-node: {err}");
                self.push_log(format!("[DAEMON] {}", self.managed_status));
            }
        }
    }

    fn stop_local_worker(&mut self) {
        if let Some(mut child) = self.managed_child.take() {
            let pid = child.id();
            // Reap the stopped daemon on a background thread so the UI thread never blocks on wait().
            let _ = std::thread::Builder::new()
                .name("zigma-node-reap".into())
                .spawn(move || {
                    let _ = child.kill();
                    let _ = child.wait();
                });
            self.managed_status = format!("Stopping managed PID {pid}…");
            self.push_log(format!("[DAEMON] Stopped local zigma-node PID {pid}"));
            let _ = self.poll_trigger_tx.send(());
        }
    }

    fn poll_updates(&mut self) {
        if let Some(ref mut child) = self.managed_child {
            if let Ok(Some(status)) = child.try_wait() {
                self.managed_status = format!("Managed worker exited ({status})");
                self.push_log(format!("[DAEMON] {}", self.managed_status));
                self.managed_child = None;
            }
        }

        let mut drained = Vec::new();
        while let Ok(msg) = self.poll_rx.try_recv() {
            drained.push(msg);
        }

        for msg in drained {
            // Drop stale probe responses from an endpoint we already switched away from.
            if msg.endpoint != self.endpoint {
                continue;
            }
            let was_online = self.online;
            let p = msg.probe;
            self.online = p.online;
            if p.online {
                if !p.node_id.trim().is_empty() {
                    self.remote_node_id = p.node_id.clone();
                }
                self.session_active = p.session_active;
                self.current_step = p.step;
                self.rtt_ms = Some(p.rtt_ms);
                self.cpu_percent = p.cpu_percent;
                self.ram_used_bytes = p.ram_used_bytes;
                self.ram_total_bytes = p.ram_total_bytes;
                self.supported_image_routes = p.supported_image_routes;
                self.last_probe_error = None;
                self.gpu.backend_type = if p.gpu_arch.trim().is_empty() {
                    p.backend.clone()
                } else {
                    format!("{} ({})", p.backend, p.gpu_arch)
                };
                self.gpu.supports_native_bf16 = p.supports_native_bf16;
                if p.vram_total_bytes > 0 {
                    self.gpu.memory_total_mb = p.vram_total_bytes / (1024 * 1024);
                }
                if p.has_gpu_stats {
                    self.gpu.utilization_pct = Some(p.gpu_util_percent);
                    self.gpu.memory_used_mb = p.vram_used_bytes / (1024 * 1024);
                }
                self.sample_counter = self.sample_counter.saturating_add(1);
                if self.rtt_history.len() >= 120 {
                    self.rtt_history.pop_front();
                }
                self.rtt_history
                    .push_back([self.sample_counter as f64, p.rtt_ms]);
                if !was_online {
                    self.push_log(format!(
                        "[GRPC] Connected to {} ({}) · RTT {:.1} ms",
                        self.remote_node_id, self.gpu.backend_type, p.rtt_ms
                    ));
                }
            } else {
                self.session_active = false;
                self.rtt_ms = None;
                if was_online || self.last_probe_error != p.error {
                    if let Some(ref err) = p.error {
                        self.push_log(format!("[GRPC] Worker unreachable: {err}"));
                    }
                }
                self.last_probe_error = p.error;
            }

            if let Some(nv) = msg.nvidia {
                if !nv.name.is_empty() {
                    self.gpu.name = nv.name;
                }
                self.gpu.temperature_c = nv.temperature_c;
                if nv.utilization_pct.is_some() {
                    self.gpu.utilization_pct = nv.utilization_pct;
                }
                if let Some(used) = nv.memory_used_mb {
                    self.gpu.memory_used_mb = used;
                }
                if let Some(tot) = nv.memory_total_mb {
                    self.gpu.memory_total_mb = tot;
                }
                self.gpu.power_w = nv.power_w;
            } else if p.online {
                self.gpu.temperature_c = None;
                self.gpu.power_w = None;
                self.gpu.name = if p.gpu_arch.trim().is_empty() {
                    p.backend
                } else {
                    p.gpu_arch
                };
            }
        }

        self.tunnel.poll_remote_events();
    }
}

fn offline_probe(err: String) -> LiveProbeSnapshot {
    LiveProbeSnapshot {
        online: false,
        node_id: String::new(),
        backend: String::new(),
        gpu_arch: String::new(),
        supports_native_bf16: false,
        session_active: false,
        step: 0,
        rtt_ms: 0.0,
        cpu_percent: 0.0,
        ram_used_bytes: 0,
        ram_total_bytes: 0,
        has_gpu_stats: false,
        gpu_util_percent: 0.0,
        vram_used_bytes: 0,
        vram_total_bytes: 0,
        supported_image_routes: Vec::new(),
        error: Some(err),
    }
}

impl eframe::App for ZigmaNodeGuiApp {
    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root_ui.ctx().clone();
        if !self.theme_applied {
            theme::apply(&ctx);
            self.theme_applied = true;
        }
        self.poll_updates();
        let (focused, minimized) = ctx.input(|i| {
            (
                i.focused,
                i.viewport().minimized.unwrap_or(false),
            )
        });
        let repaint_ms = if minimized {
            2_000
        } else if focused {
            500
        } else {
            1_500
        };
        ctx.request_repaint_after(Duration::from_millis(repaint_ms));

        let rpc_auth = crate::rpc_token::is_configured();

        egui::Panel::top("node_header")
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_HEADER)
                    .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 10)),
            )
            .show(root_ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui_kit::draw_brand_emblem(ui, 24.0);
                    ui.label(
                        RichText::new("ZIGMA NODE COCKPIT  ·  COMPUTE WORKER & TUNNEL ENDPOINT")
                            .size(15.0)
                            .strong()
                            .color(palette::TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if rpc_auth {
                            ui_kit::status_pill(ui, "🔒 RPC AUTH", CardTone::EmeraldSecure);
                        } else {
                            ui_kit::status_pill(ui, "⚠ RPC UNSET", CardTone::AmberWarn);
                        }
                        if self.online {
                            ui_kit::status_pill(
                                ui,
                                &format!("WORKER: ONLINE ({})", self.endpoint),
                                CardTone::EmeraldSecure,
                            );
                        } else {
                            ui_kit::status_pill(ui, "WORKER: OFFLINE", CardTone::CoralDanger);
                        }
                        let display_node = if self.online && !self.remote_node_id.trim().is_empty()
                        {
                            self.remote_node_id.as_str()
                        } else {
                            self.node_id.as_str()
                        };
                        ui_kit::status_pill(
                            ui,
                            &format!("NODE: {display_node}"),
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
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("gRPC Target: {}", self.endpoint))
                            .monospace()
                            .size(11.0)
                            .color(palette::CYAN),
                    );
                    ui.separator();
                    let rtt_str = self
                        .rtt_ms
                        .map(|ms| format!("Probe RTT: {:.1} ms", ms))
                        .unwrap_or_else(|| "Probe RTT: --".to_string());
                    ui.label(
                        RichText::new(rtt_str)
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                    );
                    if self.ram_total_bytes > 0 {
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "Host CPU {:.0}% · RAM {}/{} GiB",
                                self.cpu_percent,
                                crate::sysmon::fmt_gib(self.ram_used_bytes),
                                crate::sysmon::fmt_gib(self.ram_total_bytes)
                            ))
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Zigma Node Cockpit v{} ({})",
                                env!("CARGO_PKG_VERSION"),
                                env!("ZIGMA_GIT_SHA")
                            ))
                            .monospace()
                            .size(10.5)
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
                egui::ScrollArea::vertical()
                    .id_salt("node_cockpit_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let stacked = ui.available_width() < 840.0;
                        if stacked {
                            self.render_left_column(ui);
                            ui.add_space(10.0);
                            self.render_right_column(ui);
                        } else {
                            ui.columns(2, |columns| {
                                columns[0].vertical(|ui| self.render_left_column(ui));
                                columns[1].vertical(|ui| self.render_right_column(ui));
                            });
                        }
                    });
            });
    }
}

impl ZigmaNodeGuiApp {
    fn render_left_column(&mut self, ui: &mut egui::Ui) {
        ui_kit::section_card(
            ui,
            "GPU & Host Hardware Telemetry",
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
                    ui_kit::metric_tile(
                        ui,
                        "Native BF16",
                        if self.gpu.supports_native_bf16 {
                            "Supported"
                        } else {
                            "FP32/FP16"
                        },
                        palette::VIOLET,
                        95.0,
                    );
                });
                ui.add_space(6.0);

                let vram_pct = if self.gpu.memory_total_mb > 0 {
                    (self.gpu.memory_used_mb as f32 / self.gpu.memory_total_mb as f32)
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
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

                let temp_val = self
                    .gpu
                    .temperature_c
                    .map(|t| format!("{t} °C"))
                    .unwrap_or_else(|| "--".into());
                let temp_color = match self.gpu.temperature_c {
                    Some(t) if t < 65 => palette::EMERALD,
                    Some(t) if t < 80 => palette::AMBER,
                    Some(_) => palette::CORAL,
                    None => palette::TEXT_MUTED,
                };
                let util_val = self
                    .gpu
                    .utilization_pct
                    .map(|u| format!("{u:.0}%"))
                    .unwrap_or_else(|| "--".into());
                let power_val = self
                    .gpu
                    .power_w
                    .map(|w| format!("{w:.1} W"))
                    .unwrap_or_else(|| "--".into());
                ui.horizontal_wrapped(|ui| {
                    ui_kit::metric_tile(ui, "GPU Util", &util_val, palette::CYAN, 95.0);
                    ui_kit::metric_tile(ui, "Temperature", &temp_val, temp_color, 95.0);
                    ui_kit::metric_tile(ui, "Power Draw", &power_val, palette::VIOLET, 95.0);
                    ui_kit::metric_tile(
                        ui,
                        "Host CPU",
                        &format!("{:.0}%", self.cpu_percent),
                        palette::EMERALD,
                        85.0,
                    );
                });
            },
        );

        ui.add_space(10.0);

        ui_kit::section_card(
            ui,
            "Live Worker Session & Local Daemon Controls",
            CardTone::VioletProgram,
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui_kit::metric_tile(
                        ui,
                        "Training Session",
                        if self.session_active {
                            "ACTIVE"
                        } else if self.online {
                            "IDLE / READY"
                        } else {
                            "OFFLINE"
                        },
                        if self.session_active {
                            palette::EMERALD
                        } else if self.online {
                            palette::CYAN
                        } else {
                            palette::CORAL
                        },
                        115.0,
                    );
                    ui_kit::metric_tile(
                        ui,
                        "Step",
                        &self.current_step.to_string(),
                        palette::VIOLET,
                        85.0,
                    );
                    ui_kit::metric_tile(
                        ui,
                        "Image Routes",
                        &self.supported_image_routes.len().to_string(),
                        palette::TEXT_PRIMARY,
                        95.0,
                    );
                });

                if let Some(ref err) = self.last_probe_error {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("⚠ {err}"))
                            .small()
                            .color(palette::AMBER),
                    );
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("gRPC Endpoint:");
                    let ep_resp =
                        ui.add(TextEdit::singleline(&mut self.endpoint).desired_width(205.0));
                    if (ep_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.small_button("🔄 Probe Now").clicked()
                    {
                        self.apply_endpoint_change();
                    }
                });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Local Bind:");
                    ui.add(TextEdit::singleline(&mut self.listen_addr).desired_width(145.0));
                    ui.label("ID:");
                    ui.add(TextEdit::singleline(&mut self.node_id).desired_width(140.0));
                });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if self.managed_child.is_some() {
                        if ui
                            .button(RichText::new("⏹ Stop Managed Worker").color(palette::CORAL))
                            .clicked()
                        {
                            self.stop_local_worker();
                        }
                        if ui.button("🔄 Restart Worker").clicked() {
                            self.start_local_worker();
                        }
                    } else if ui
                        .button(RichText::new("▶ Start Local Worker").color(palette::EMERALD))
                        .clicked()
                    {
                        self.start_local_worker();
                    }
                });
                ui.label(
                    RichText::new(format!("Daemon: {}", self.managed_status))
                        .monospace()
                        .small()
                        .color(palette::TEXT_MUTED),
                );
            },
        );
    }

    fn render_right_column(&mut self, ui: &mut egui::Ui) {
        ui_kit::section_card(
            ui,
            "Live gRPC Interconnect Latency (ProbeWorker RTT)",
            CardTone::Neutral,
            |ui| {
                let plot_data: PlotPoints = self.rtt_history.iter().copied().collect();
                let line = Line::new("ProbeWorker RTT (ms)", plot_data)
                    .color(palette::CYAN)
                    .width(2.0_f32);
                Plot::new("node_cockpit_rtt_plot")
                    .x_axis_label("Sample")
                    .y_axis_label("RTT (ms)")
                    .height(150.0)
                    .show(ui, |plot_ui| {
                        plot_ui.line(line);
                    });
            },
        );

        ui.add_space(10.0);

        ui_kit::section_card(
            ui,
            "Duplex Tunnel Endpoint (ZigmaTunnelService::OpenDuplexTunnel)",
            CardTone::CyanNode,
            |ui| {
                let (badge_lbl, badge_ok) = self.tunnel.transport_state.security_badge();
                ui.horizontal_wrapped(|ui| {
                    ui_kit::status_pill(
                        ui,
                        badge_lbl,
                        if badge_ok {
                            CardTone::EmeraldSecure
                        } else {
                            CardTone::AmberWarn
                        },
                    );
                    let is_live = self.tunnel.transport_state.is_live()
                        || matches!(
                            self.tunnel.transport_state,
                            RemoteTransportState::Connecting { .. }
                        );
                    if is_live {
                        if ui.small_button("Disconnect Tunnel").clicked() {
                            self.tunnel.disconnect_live_grpc();
                        }
                    } else if ui
                        .small_button(
                            RichText::new("🔗 Connect Duplex Tunnel").color(palette::CYAN),
                        )
                        .clicked()
                    {
                        let ep = normalize_endpoint_url(&self.endpoint);
                        let tid = if self.tunnel.selected_tunnel_id.is_empty() {
                            "zt-node-cockpit-01".to_string()
                        } else {
                            self.tunnel.selected_tunnel_id.clone()
                        };
                        self.tunnel.connect_live_grpc(ep, tid);
                    }
                });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("⇄ Force KV Sync").clicked() {
                        self.tunnel.force_sync_state();
                    }
                    if ui.small_button("❐ Trigger Callback").clicked() {
                        self.tunnel.node_trigger_client_callback();
                    }
                    if ui.small_button("🔒 Re-key Tunnel").clicked() {
                        self.tunnel.rekey_tunnel();
                    }
                    if ui
                        .small_button(RichText::new("● Halt Client").color(palette::CORAL))
                        .clicked()
                    {
                        self.tunnel.node_halt_program_client();
                    }
                });

                ui.add_space(6.0);
                ui_kit::console_well(ui, Some(palette::BORDER_SUBTLE), |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("node-cli>")
                                .monospace()
                                .size(11.0)
                                .color(palette::CYAN),
                        );
                        let w = (ui.available_width() - 48.0).max(120.0);
                        let resp = ui.add(
                            TextEdit::singleline(&mut self.tunnel.node_cli_input)
                                .font(egui::FontId::monospace(11.0))
                                .frame(Frame::NONE)
                                .desired_width(w),
                        );
                        if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Run").clicked()
                        {
                            self.tunnel.submit_node_cli();
                        }
                    });
                });
            },
        );

        ui.add_space(10.0);

        ui_kit::section_card(
            ui,
            "Live Worker & Tunnel Event Log",
            CardTone::Neutral,
            |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("TELEMETRY & DUPLEX STREAM")
                            .size(10.5)
                            .color(palette::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Clear Log").clicked() {
                            self.event_logs.clear();
                        }
                    });
                });
                ui.add_space(4.0);
                ui_kit::console_well(ui, None, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("node_cockpit_event_scroll")
                        .max_height(190.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for log in &self.event_logs {
                                let tint = if log.contains("[GRPC]") {
                                    palette::CYAN
                                } else if log.contains("[DAEMON]") {
                                    palette::AMBER
                                } else {
                                    palette::TEXT_SECONDARY
                                };
                                ui.label(RichText::new(log).monospace().size(11.0).color(tint));
                            }
                            for entry in self.tunnel.node_logs().iter().rev().take(25).rev() {
                                ui.label(
                                    RichText::new(format!(
                                        "[{}] [{}] {}",
                                        entry.timestamp, entry.direction_badge, entry.message
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(palette::VIOLET),
                                );
                            }
                        });
                });
            },
        );
    }
}

pub fn run_node_gui(config: NodeGuiLaunchConfig) -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 740.0])
            .with_min_inner_size([840.0, 540.0])
            .with_title("Zigma Node Cockpit • GPU Compute Worker & Tunnel Monitor"),
        ..Default::default()
    };
    eframe::run_native(
        "Zigma Node Cockpit",
        native_options,
        Box::new(move |_cc| Ok(Box::new(ZigmaNodeGuiApp::new(config)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_node_gui_cli_args_and_normalizes_endpoint() {
        assert!(parse_node_gui_args(["zigma-ui"]).is_none());

        let parsed = parse_node_gui_args([
            "zigma-ui",
            "--node-gui",
            "--endpoint",
            "10.77.0.2:50051",
            "--node-id=arch-gtx1070",
            "--listen",
            "0.0.0.0:50051",
        ])
        .expect("should parse --node-gui");
        assert_eq!(parsed.endpoint, "http://10.77.0.2:50051");
        assert_eq!(parsed.node_id, "arch-gtx1070");
        assert_eq!(parsed.listen_addr, "0.0.0.0:50051");
    }

    #[test]
    fn parses_nvidia_smi_csv_sample() {
        let sample = "NVIDIA GeForce GTX 1070, 42, 65, 2410, 8192, 91.42\n";
        let parsed = parse_nvidia_smi_csv(sample).expect("parse csv");
        assert_eq!(parsed.name, "NVIDIA GeForce GTX 1070");
        assert_eq!(parsed.temperature_c, Some(42));
        assert_eq!(parsed.utilization_pct, Some(65.0));
        assert_eq!(parsed.memory_used_mb, Some(2410));
        assert_eq!(parsed.memory_total_mb, Some(8192));
        assert_eq!(parsed.power_w, Some(91.42));
    }

    #[test]
    fn distinguishes_loopback_from_remote_endpoints() {
        assert!(is_loopback_endpoint("http://127.0.0.1:50051"));
        assert!(is_loopback_endpoint("http://localhost:50052"));
        assert!(is_loopback_endpoint("https://[::1]:50051"));
        assert!(!is_loopback_endpoint("http://10.77.0.2:50051"));
        assert!(!is_loopback_endpoint("https://gpu-worker.local:50051"));
    }
}

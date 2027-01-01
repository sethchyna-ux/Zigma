use super::paths::cli_path;
use super::security_probes::{record_security_audit_and_emit, SecurityAuditEvent};
use super::UiEvent;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use zigma_core::compute::{GpuAdapterSummary, WgpuEngine};
use zigma_core::training::DistributedCoordinatorClient;

pub(super) fn handle_probe_hardware(tx: mpsc::Sender<UiEvent>) {
    let total_ram_gib = system_total_ram_gib();
    let result = pollster::block_on(WgpuEngine::new())
        .map(|engine| format_adapter_summary(&engine.adapter_info, total_ram_gib))
        .or_else(|error| {
            let adapters = pollster::block_on(WgpuEngine::adapter_names());
            if adapters.is_empty() {
                Err(error.to_string())
            } else {
                Ok(format!(
                    "{} (adapter enumeration; engine unavailable: {})",
                    adapters.join(", "),
                    error
                ))
            }
        });
    match result {
        Ok(value) => {
            let _ = tx.send(UiEvent::Hardware(value));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("hardware probe: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

pub(super) fn normalize_worker_endpoint(raw: &str) -> (String, String) {
    let trimmed = raw.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let normalized_url = if lower.starts_with("http://") || lower.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let after_scheme = normalized_url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(normalized_url.as_str());
    let tcp_target = after_scheme
        .split('/')
        .next()
        .unwrap_or(after_scheme)
        .to_string();
    (normalized_url, tcp_target)
}

pub(super) fn handle_probe_node(endpoint: String, tx: mpsc::Sender<UiEvent>) {
    let (normalized_url, target) = normalize_worker_endpoint(&endpoint);
    let started = Instant::now();
    let link_class = endpoint_link_class(&target);
    let tcp_result = target
        .to_socket_addrs()
        .and_then(|mut addrs| {
            addrs.next().ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "resolved to no address")
            })
        })
        .and_then(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(3)));
    let message = match tcp_result {
        Ok(_) => match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
            .and_then(|runtime| {
                runtime.block_on(async {
                    tokio::time::timeout(Duration::from_secs(5), async {
                        let mut client = DistributedCoordinatorClient::connect_with_token(
                            normalized_url.clone(),
                            crate::rpc_token::get(),
                        )
                        .await
                        .map_err(|error| error.to_string())?;
                        client
                            .probe_worker()
                            .await
                            .map_err(|error| error.to_string())
                    })
                    .await
                    .map_err(|_| "gRPC probe timed out after 5s".to_string())?
                })
            }) {
            Ok(info) => format!(
                "{} ({}) | session={} step={} | {:.1} ms TCP, endpoint {}",
                info.node_id,
                info.backend,
                if info.session_active {
                    "active"
                } else {
                    "idle"
                },
                info.step,
                started.elapsed().as_secs_f64() * 1000.0,
                normalized_url
            ),
            Err(error) => {
                let diagnostic = if error.contains("Unauthenticated")
                    || error.contains("missing Authorization")
                {
                    format!("{error} (worker requires bearer auth; set ZIGMA_RPC_TOKEN)")
                } else if error.contains("PermissionDenied") || error.contains("mismatch") {
                    format!("{error} (ZIGMA_RPC_TOKEN does not match worker)")
                } else {
                    error
                };
                format!(
                    "TCP reachable ({:.1} ms), gRPC probe failed: {diagnostic}",
                    started.elapsed().as_secs_f64() * 1000.0
                )
            }
        },
        Err(err) => {
            #[cfg(target_os = "macos")]
            let hint = if err.raw_os_error() == Some(65)
                || err.kind() == std::io::ErrorKind::PermissionDenied
            {
                " — check macOS System Settings -> Privacy & Security -> Local Network for Zigma"
            } else {
                ""
            };
            #[cfg(not(target_os = "macos"))]
            let hint = "";
            format!("unreachable: {normalized_url} ({err}){hint}")
        }
    };
    let _ = tx.send(UiEvent::Worker(format!("{message} | link: {link_class}")));
    let _ = tx.send(UiEvent::ProbeFinished);
}

pub(super) fn handle_probe_cluster_node(endpoint: String, tx: mpsc::Sender<UiEvent>) {
    let (normalized_url, target) = normalize_worker_endpoint(&endpoint);
    let started = Instant::now();
    let link_class = endpoint_link_class(&target);
    let tcp_result = target
        .to_socket_addrs()
        .and_then(|mut addrs| {
            addrs.next().ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "resolved to no address")
            })
        })
        .and_then(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(3)));

    match tcp_result {
        Ok(_) => match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
            .and_then(|runtime| {
                runtime.block_on(async {
                    tokio::time::timeout(Duration::from_secs(5), async {
                        let mut client = DistributedCoordinatorClient::connect_with_token(
                            normalized_url.clone(),
                            crate::rpc_token::get(),
                        )
                        .await
                        .map_err(|error| error.to_string())?;
                        client
                            .probe_worker()
                            .await
                            .map_err(|error| error.to_string())
                    })
                    .await
                    .map_err(|_| "gRPC probe timed out after 5s".to_string())?
                })
            }) {
            Ok(info) => {
                let rtt_ms = started.elapsed().as_secs_f64() * 1000.0;
                let _ = tx.send(UiEvent::ClusterNodeProbed {
                    endpoint,
                    online: true,
                    node_id: info.node_id,
                    backend: info.backend,
                    session_active: info.session_active,
                    step: info.step,
                    rtt_ms: Some(rtt_ms),
                    detail: format!("Connected ({link_class})"),
                    vram_bytes: info.vram_bytes,
                    vram_used_bytes: info.vram_used_bytes,
                    gpu_arch: info.gpu_arch,
                    supports_native_bf16: info.supports_native_bf16,
                    ram_total_bytes: info.ram_total_bytes,
                });
            }
            Err(error) => {
                let rtt_ms = started.elapsed().as_secs_f64() * 1000.0;
                let _ = tx.send(UiEvent::ClusterNodeProbed {
                    endpoint,
                    online: false,
                    node_id: String::new(),
                    backend: String::new(),
                    session_active: false,
                    step: 0,
                    rtt_ms: Some(rtt_ms),
                    detail: format!("gRPC error: {error}"),
                    vram_bytes: 0,
                    vram_used_bytes: 0,
                    gpu_arch: String::new(),
                    supports_native_bf16: false,
                    ram_total_bytes: 0,
                });
            }
        },
        Err(err) => {
            let _ = tx.send(UiEvent::ClusterNodeProbed {
                endpoint,
                online: false,
                node_id: String::new(),
                backend: String::new(),
                session_active: false,
                step: 0,
                rtt_ms: None,
                detail: format!("Unreachable ({err})"),
                vram_bytes: 0,
                vram_used_bytes: 0,
                gpu_arch: String::new(),
                supports_native_bf16: false,
                ram_total_bytes: 0,
            });
        }
    }
}

pub(super) fn system_total_ram_gib() -> Option<f64> {
    #[cfg(unix)]
    {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let total_pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        if page_size > 0 && total_pages > 0 {
            let gib = 1024_f64 * 1024.0 * 1024.0;
            return Some((page_size as f64 * total_pages as f64) / gib);
        }
    }
    None
}

pub fn format_adapter_summary(info: &GpuAdapterSummary, total_ram_gib: Option<f64>) -> String {
    let is_apple_unified = info.backend == "Metal" && info.device_type == "IntegratedGpu";
    if is_apple_unified {
        match total_ram_gib {
            Some(ram) => {
                // Metal recommended max working set on Apple Silicon is ~75% of Unified RAM.
                let metal_working_set_gib = ram * 0.75;
                format!(
                    "{} | Metal (Unified GPU) | Unified RAM: {:.1} GiB total (~{:.1} GiB Metal budget)",
                    info.name, ram, metal_working_set_gib
                )
            }
            None => format!(
                "{} | Metal (Unified GPU) | Unified RAM telemetry unavailable",
                info.name
            ),
        }
    } else {
        let ram_text = total_ram_gib
            .map(|ram| format!("System RAM: {:.1} GiB", ram))
            .unwrap_or_else(|| "System RAM telemetry unavailable".into());
        format!(
            "{} | {} | {} | PCI {:04x}:{:04x} | {}",
            info.name, info.backend, info.device_type, info.vendor, info.device, ram_text
        )
    }
}

pub(super) fn run_cubecl_probe(tx: mpsc::Sender<UiEvent>) {
    match Command::new(cli_path()).arg("--cubecl-probe").output() {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zigma-ui",
                    action_type: "cubecl_probe",
                    target_ref: "wgpu",
                    verdict: if output.status.success() {
                        "PASS"
                    } else {
                        "VIOLATION"
                    },
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "success": output.status.success() })
                        .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(report));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("CubeCL probe: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

pub(super) fn run_kernel_probe(tx: mpsc::Sender<UiEvent>) {
    match Command::new(cli_path())
        .args(["--cubecl-probe", "--dump-wgsl"])
        .output()
    {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            let _ = tx.send(UiEvent::KernelReport(report));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("kernel parity probe: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

pub(super) fn run_deterministic_suite(tx: mpsc::Sender<UiEvent>) {
    let mut command = super::agent::build_cargo_command();
    command
        .args([
            "test",
            "-p",
            "zigma-core",
            "--test",
            "correct_training",
            "--test",
            "pausable_training_test",
            "--",
            "--nocapture",
        ])
        .current_dir(
            std::env::var_os("ZIGMA_WORKSPACE_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(".")),
        );
    match command.output() {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zigma-ui",
                    action_type: "det_suite",
                    target_ref: "correct_training+pausable_training_test",
                    verdict: if output.status.success() {
                        "PASS"
                    } else {
                        "VIOLATION"
                    },
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "success": output.status.success() })
                        .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(format!(
                "Deterministic suite {}\n{}",
                if output.status.success() {
                    "passed"
                } else {
                    "failed"
                },
                report
            )));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("deterministic suite: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

pub(super) fn endpoint_link_class(endpoint: &str) -> &'static str {
    let host = endpoint
        .rsplit_once(':')
        .map(|(host, _)| host)
        .unwrap_or(endpoint)
        .trim_matches(['[', ']']);
    if host.starts_with("169.254.") {
        "link-local/direct Ethernet"
    } else if host.starts_with("10.")
        || host.starts_with("192.168.")
        || (host.starts_with("172.")
            && host
                .split('.')
                .nth(1)
                .and_then(|part| part.parse::<u8>().ok())
                .is_some_and(|octet| (16..=31).contains(&octet)))
    {
        "RFC1918/private network"
    } else {
        "non-private endpoint"
    }
}

struct CachedWorkerPoller {
    endpoint: String,
    token: Option<String>,
    client: DistributedCoordinatorClient,
}

fn worker_poll_runtime() -> Option<&'static tokio::runtime::Runtime> {
    static RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| err.to_string())
    })
    .as_ref()
    .ok()
}

fn worker_poll_client_slot() -> &'static Mutex<Option<CachedWorkerPoller>> {
    static SLOT: OnceLock<Mutex<Option<CachedWorkerPoller>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

static WORKER_STATS_POLL_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct PollInFlightGuard;
impl Drop for PollInFlightGuard {
    fn drop(&mut self) {
        WORKER_STATS_POLL_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

pub(super) fn handle_poll_worker_stats(endpoint: String, tx: mpsc::Sender<UiEvent>) {
    // Prevent thread pileup if a slow/hanging worker takes longer than the UI poll interval.
    if WORKER_STATS_POLL_IN_FLIGHT.swap(true, Ordering::SeqCst) {
        return;
    }
    let _in_flight = PollInFlightGuard;

    let (normalized_url, target) = normalize_worker_endpoint(&endpoint);
    let token = crate::rpc_token::get();

    let snapshot = worker_poll_runtime().and_then(|runtime| {
        let mut slot = worker_poll_client_slot().lock().ok()?;

        // Fast path: reuse the existing HTTP/2 gRPC channel if endpoint & token match,
        // with a strict 4s timeout (never inherit the 300s training RPC timeout).
        let reused_probe = match slot.as_mut() {
            Some(cached) if cached.endpoint == normalized_url && cached.token == token => {
                runtime
                    .block_on(tokio::time::timeout(
                        Duration::from_secs(4),
                        cached.client.probe_worker(),
                    ))
                    .ok()
                    .and_then(Result::ok)
            }
            _ => None,
        };

        let info = if let Some(info) = reused_probe {
            Some(info)
        } else {
            *slot = None;
            let reachable = target
                .to_socket_addrs()
                .ok()
                .and_then(|mut addrs| addrs.next())
                .and_then(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok())
                .is_some();
            if !reachable {
                None
            } else {
                runtime
                    .block_on(tokio::time::timeout(Duration::from_secs(4), async {
                        let mut client = DistributedCoordinatorClient::connect_with_token(
                            normalized_url.clone(),
                            token.clone(),
                        )
                        .await
                        .ok()?;
                        let info = client.probe_worker().await.ok()?;
                        *slot = Some(CachedWorkerPoller {
                            endpoint: normalized_url.clone(),
                            token,
                            client,
                        });
                        Some(info)
                    }))
                    .ok()
                    .flatten()
            }
        };

        info.filter(|info| info.ram_total_bytes > 0)
            .map(|info| super::WorkerStatsSnapshot {
                node_id: info.node_id,
                cpu_percent: info.cpu_percent,
                ram_used_bytes: info.ram_used_bytes,
                ram_total_bytes: info.ram_total_bytes,
                gpu: info.has_gpu_stats.then_some((
                    info.gpu_util_percent,
                    info.vram_used_bytes,
                    info.vram_bytes,
                )),
            })
    });
    let _ = tx.send(UiEvent::WorkerStats { endpoint, snapshot });
}

//! Dependency-free host resource sampling for worker nodes (Linux / Android
//! via `/proc` + `nvidia-smi`, macOS via Mach/sysctl + Metal).
//!
//! `sample_cached()` serves recent readings in sub-microsecond time and refreshes
//! subprocess-backed GPU counters (`nvidia-smi`) asynchronously on a single background
//! thread so latency-sensitive RPC handlers (e.g. `ProbeWorker`) never block the
//! Tokio executor.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct HostStats {
    pub cpu_percent: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpu: Option<GpuStats>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuStats {
    pub util_percent: f32,
    pub vram_used_bytes: u64,
}

static LAST_CPU: Mutex<Option<(u64, u64)>> = Mutex::new(None);
static CACHED_STATS: OnceLock<RwLock<Option<(Instant, HostStats)>>> = OnceLock::new();
static REFRESH_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

const CACHE_TTL: Duration = Duration::from_secs(2);

fn cache_slot() -> &'static RwLock<Option<(Instant, HostStats)>> {
    CACHED_STATS.get_or_init(|| RwLock::new(None))
}

/// Samples CPU, RAM, and GPU stats synchronously (may spawn `nvidia-smi` on Linux).
pub fn sample() -> HostStats {
    let mut stats = sample_fast();
    if stats.gpu.is_none() {
        stats.gpu = read_external_gpu_stats();
    }
    stats
}

/// Non-blocking host resource sampling safe to call from Tokio async RPC handlers.
/// Returns a cached snapshot within `CACHE_TTL` and triggers at most one background
/// refresh thread when stale, avoiding synchronous `nvidia-smi` stalls during probes.
pub fn sample_cached() -> HostStats {
    if let Ok(guard) = cache_slot().read() {
        if let Some((ts, ref stats)) = *guard {
            if ts.elapsed() < CACHE_TTL {
                return stats.clone();
            }
            let stale = stats.clone();
            drop(guard);
            trigger_background_refresh();
            return stale;
        }
    }
    let fast = sample_fast();
    if let Ok(mut guard) = cache_slot().write() {
        if guard.is_none() {
            *guard = Some((Instant::now(), fast.clone()));
        }
    }
    // Kick off an async refresh to populate subprocess-backed GPU stats on non-macOS.
    if fast.gpu.is_none() {
        trigger_background_refresh();
    }
    fast
}

fn trigger_background_refresh() {
    if REFRESH_IN_FLIGHT
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("zigma-host-stats".into())
        .spawn(|| {
            let fresh = sample();
            if let Ok(mut guard) = cache_slot().write() {
                *guard = Some((Instant::now(), fresh));
            }
            REFRESH_IN_FLIGHT.store(false, Ordering::Release);
        });
    if spawned.is_err() {
        REFRESH_IN_FLIGHT.store(false, Ordering::Release);
    }
}

/// Sub-millisecond sampling using only in-process kernel APIs (no subprocess spawns).
fn sample_fast() -> HostStats {
    let (ram_used_bytes, ram_total_bytes) = read_meminfo().unwrap_or((0, 0));
    HostStats {
        cpu_percent: read_cpu_percent().unwrap_or(0.0),
        ram_used_bytes,
        ram_total_bytes,
        gpu: read_in_process_gpu_stats(),
    }
}

#[cfg(target_os = "macos")]
fn read_cpu_percent() -> Option<f32> {
    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    let mut info: libc::host_cpu_load_info_data_t = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<libc::host_cpu_load_info_data_t>()
        / std::mem::size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
    let kr = unsafe {
        libc::host_statistics(
            host,
            libc::HOST_CPU_LOAD_INFO,
            (&mut info as *mut libc::host_cpu_load_info_data_t) as libc::host_info_t,
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    let user = u64::from(info.cpu_ticks[libc::CPU_STATE_USER as usize]);
    let sys = u64::from(info.cpu_ticks[libc::CPU_STATE_SYSTEM as usize]);
    let idle = u64::from(info.cpu_ticks[libc::CPU_STATE_IDLE as usize]);
    let nice = u64::from(info.cpu_ticks[libc::CPU_STATE_NICE as usize]);
    let total = user
        .saturating_add(sys)
        .saturating_add(idle)
        .saturating_add(nice);
    update_cpu_delta(idle, total)
}

#[cfg(not(target_os = "macos"))]
fn read_cpu_percent() -> Option<f32> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let line = text.lines().next()?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    if vals.len() < 5 {
        return None;
    }
    let idle = vals[3].saturating_add(vals[4]);
    let total: u64 = vals.iter().sum();
    update_cpu_delta(idle, total)
}

fn update_cpu_delta(idle: u64, total: u64) -> Option<f32> {
    let mut last = LAST_CPU.lock().ok()?;
    let pct = match *last {
        Some((pidle, ptotal)) if total > ptotal => {
            let dt = (total - ptotal) as f32;
            let di = idle.saturating_sub(pidle) as f32;
            ((dt - di) / dt * 100.0).clamp(0.0, 100.0)
        }
        _ => 0.0,
    };
    *last = Some((idle, total));
    Some(pct)
}

#[cfg(target_os = "macos")]
fn read_meminfo() -> Option<(u64, u64)> {
    let mut total: u64 = 0;
    let mut total_size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut total as *mut u64).cast(),
            &mut total_size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || total == 0 {
        return None;
    }

    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    let mut vm_stat: libc::vm_statistics64_data_t = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<libc::vm_statistics64_data_t>()
        / std::mem::size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
    let kr = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut vm_stat as *mut libc::vm_statistics64_data_t) as libc::host_info64_t,
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return Some((0, total));
    }
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_bytes = if page_size > 0 { page_size as u64 } else { 4096 };
    // Match Activity Monitor / sysinfo macOS memory accounting:
    // (internal - purgeable + wired + compressed) * page_size.
    let active_pages = u64::from(vm_stat.internal_page_count)
        .saturating_sub(u64::from(vm_stat.purgeable_count))
        .saturating_add(u64::from(vm_stat.wire_count))
        .saturating_add(u64::from(vm_stat.compressor_page_count));
    let used = active_pages.saturating_mul(page_bytes).min(total);
    Some((used, total))
}

#[cfg(not(target_os = "macos"))]
fn read_meminfo() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |key: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(key))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
            .map(|kb| kb.saturating_mul(1024))
    };
    let total = field("MemTotal:")?;
    let avail = field("MemAvailable:")?;
    Some((total.saturating_sub(avail), total))
}

#[cfg(target_os = "macos")]
fn read_in_process_gpu_stats() -> Option<GpuStats> {
    use objc2_metal::MTLDevice as _;
    let dev = objc2_metal::MTLCreateSystemDefaultDevice()?;
    Some(GpuStats {
        util_percent: 0.0,
        vram_used_bytes: dev.currentAllocatedSize() as u64,
    })
}

#[cfg(not(target_os = "macos"))]
fn read_in_process_gpu_stats() -> Option<GpuStats> {
    None
}

#[cfg(target_os = "macos")]
fn read_external_gpu_stats() -> Option<GpuStats> {
    None
}

#[cfg(not(target_os = "macos"))]
fn read_external_gpu_stats() -> Option<GpuStats> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut parts = text.lines().next()?.split(',').map(str::trim);
    let util_percent = parts.next()?.parse::<f32>().ok()?;
    let used_mib = parts.next()?.parse::<u64>().ok()?;
    Some(GpuStats {
        util_percent,
        vram_used_bytes: used_mib.saturating_mul(1024 * 1024),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_cached_returns_real_host_memory_on_supported_os() {
        let stats = sample_cached();
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            assert!(
                stats.ram_total_bytes > 0,
                "expected non-zero host RAM on macOS/Linux"
            );
            assert!(stats.ram_used_bytes <= stats.ram_total_bytes);
        }
    }
}

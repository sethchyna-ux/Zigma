//! Dependency-free host resource sampling for worker nodes (Linux / Android
//! via `/proc`, NVIDIA GPUs via `nvidia-smi`). Other platforms report zeros.

use std::sync::Mutex;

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

pub fn sample() -> HostStats {
    let (ram_used_bytes, ram_total_bytes) = read_meminfo().unwrap_or((0, 0));
    HostStats {
        cpu_percent: read_cpu_percent().unwrap_or(0.0),
        ram_used_bytes,
        ram_total_bytes,
        gpu: read_nvidia_smi(),
    }
}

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

fn read_nvidia_smi() -> Option<GpuStats> {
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

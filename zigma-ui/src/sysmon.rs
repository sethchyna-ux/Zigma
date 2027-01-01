//! Lightweight host & process resource monitor (CPU / RAM / GPU / VRAM)
//! sampled on a background thread so the UI thread never blocks on `sysinfo` or `ioreg`.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct SysSample {
    /// System-wide host CPU usage (0..=100%).
    pub cpu_percent: f32,
    /// System-wide host RAM used, in bytes.
    pub ram_used_bytes: u64,
    /// System-wide host RAM total, in bytes.
    pub ram_total_bytes: u64,
    /// Current Zigma UI process physical memory footprint, in bytes.
    pub process_mem_bytes: u64,
    /// Current Zigma UI process CPU utilization (% of a single core).
    pub process_cpu_percent: f32,
    /// `None` when the platform exposes no GPU counters.
    pub gpu_percent: Option<f32>,
    /// GPU-resident / unified memory in use by the GPU, in bytes.
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub gpu_name: String,
}

#[derive(Clone)]
pub struct SysMonitor {
    shared: Arc<Mutex<SysSample>>,
}

impl SysMonitor {
    pub fn spawn() -> Self {
        let shared = Arc::new(Mutex::new(SysSample::default()));
        let writer = Arc::clone(&shared);
        let spawned = std::thread::Builder::new()
            .name("zigma-sysmon".into())
            .spawn(move || run(writer));
        if let Err(err) = spawned {
            eprintln!("zigma-ui: system monitor unavailable: {err}");
        }
        Self { shared }
    }

    pub fn snapshot(&self) -> SysSample {
        self.shared.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

fn run(shared: Arc<Mutex<SysSample>>) {
    let mut sys = sysinfo::System::new();
    let mut last_gpu: Option<GpuReading> = None;
    let mut prev_proc_cpu = read_process_cpu_secs();
    let mut prev_wall = Instant::now();
    let mut tick: u64 = 0;

    loop {
        sys.refresh_cpu_usage();
        sys.refresh_memory();

        // Sample GPU subprocess (`ioreg` / `nvidia-smi`) every 2nd tick (4s) to halve process spawns.
        if tick.is_multiple_of(2) || last_gpu.is_none() {
            last_gpu = read_gpu();
        }

        let now = Instant::now();
        let cur_proc_cpu = read_process_cpu_secs();
        let wall_secs = now.duration_since(prev_wall).as_secs_f64();
        let process_cpu_percent = match (prev_proc_cpu, cur_proc_cpu) {
            (Some(prev), Some(cur)) if wall_secs > 0.05 && cur >= prev => {
                (((cur - prev) / wall_secs) * 100.0) as f32
            }
            _ => 0.0,
        };
        prev_proc_cpu = cur_proc_cpu;
        prev_wall = now;

        let process_mem_bytes = read_process_mem_bytes();

        let sample = SysSample {
            cpu_percent: sys.global_cpu_usage(),
            ram_used_bytes: sys.used_memory(),
            ram_total_bytes: sys.total_memory(),
            process_mem_bytes,
            process_cpu_percent,
            gpu_percent: last_gpu.as_ref().map(|g| g.percent),
            vram_used_bytes: last_gpu.as_ref().and_then(|g| g.used),
            vram_total_bytes: last_gpu.as_ref().and_then(|g| g.total),
            gpu_name: last_gpu
                .as_ref()
                .map(|g| g.name.clone())
                .unwrap_or_default(),
        };
        if let Ok(mut slot) = shared.lock() {
            *slot = sample;
        }
        tick = tick.wrapping_add(1);
        std::thread::sleep(Duration::from_millis(2000));
    }
}

/// Returns cumulative user + system CPU time (in seconds) consumed by this process.
fn read_process_cpu_secs() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a valid writable `libc::rusage` pointer for `RUSAGE_SELF`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc == 0 {
            let u = unsafe { usage.assume_init() };
            let user = u.ru_utime.tv_sec as f64 + (u.ru_utime.tv_usec as f64 * 1e-6);
            let sys = u.ru_stime.tv_sec as f64 + (u.ru_stime.tv_usec as f64 * 1e-6);
            return Some(user + sys);
        }
    }
    None
}

/// Returns this process's physical memory footprint in bytes (matching Activity Monitor on macOS).
fn read_process_mem_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `info` is sized for `RUSAGE_INFO_V4` and `std::process::id()` is this process.
        let rc = unsafe {
            libc::proc_pid_rusage(
                std::process::id() as libc::c_int,
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr() as *mut libc::rusage_info_t,
            )
        };
        if rc == 0 {
            let info = unsafe { info.assume_init() };
            return info.ri_phys_footprint;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(rss_pages) = statm
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
            {
                let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                if page_size > 0 {
                    return rss_pages.saturating_mul(page_size as u64);
                }
            }
        }
        0
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

#[derive(Clone)]
struct GpuReading {
    percent: f32,
    used: Option<u64>,
    total: Option<u64>,
    name: String,
}

fn read_gpu() -> Option<GpuReading> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ioreg")
            .args(["-r", "-d", "1", "-w0", "-c", "IOAccelerator"])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let percent = ioreg_u64(&text, "\"Device Utilization %\"=")? as f32;
        let used = ioreg_u64(&text, "\"In use system memory\"=");
        // Apple GPUs share unified memory: report against recommended working set proxy = RAM.
        Some(GpuReading {
            percent,
            used,
            total: None,
            name: "Apple GPU".into(),
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().next()?;
        let mut parts = line.split(',').map(str::trim);
        let name = parts.next()?.to_string();
        let percent = parts.next()?.parse::<f32>().ok()?;
        let used = parts
            .next()?
            .parse::<u64>()
            .ok()?
            .saturating_mul(1024 * 1024);
        let total = parts
            .next()?
            .parse::<u64>()
            .ok()?
            .saturating_mul(1024 * 1024);
        Some(GpuReading {
            percent,
            used: Some(used),
            total: Some(total),
            name,
        })
    }
}

#[cfg(target_os = "macos")]
fn ioreg_u64(text: &str, key: &str) -> Option<u64> {
    let start = text.find(key)? + key.len();
    let digits: String = text[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

pub fn fmt_gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

pub fn fmt_mem(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.0} MiB", b / MIB)
    }
}

#[cfg(test)]
mod tests {
    use super::{fmt_mem, read_process_mem_bytes};

    #[test]
    fn formats_mib_and_gib_cleanly() {
        assert_eq!(fmt_mem(397 * 1024 * 1024), "397 MiB");
        assert_eq!(fmt_mem(2 * 1024 * 1024 * 1024), "2.00 GiB");
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn reads_nonzero_process_memory_footprint() {
        assert!(read_process_mem_bytes() > 0);
    }
}

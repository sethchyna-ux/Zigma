//! Lightweight host resource monitor (CPU / RAM / GPU / VRAM) sampled on a
//! background thread so the UI thread never blocks on `sysinfo` or `ioreg`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct SysSample {
    pub cpu_percent: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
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
    loop {
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let gpu = read_gpu();
        let sample = SysSample {
            cpu_percent: sys.global_cpu_usage(),
            ram_used_bytes: sys.used_memory(),
            ram_total_bytes: sys.total_memory(),
            gpu_percent: gpu.as_ref().map(|g| g.percent),
            vram_used_bytes: gpu.as_ref().and_then(|g| g.used),
            vram_total_bytes: gpu.as_ref().and_then(|g| g.total),
            gpu_name: gpu.map(|g| g.name).unwrap_or_default(),
        };
        if let Ok(mut slot) = shared.lock() {
            *slot = sample;
        }
        std::thread::sleep(Duration::from_millis(2000));
    }
}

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

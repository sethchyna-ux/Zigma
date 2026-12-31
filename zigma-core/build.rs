// build.rs for zigma-core – compiles gRPC bindings, Zig SIMD kernels,
// macOS native Metal/MPS + FlashAttention-2 stage, and Linux native CUDA/cuBLAS stage.
#![cfg_attr(test, allow(dead_code))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(not(test))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rustc-check-cfg=cfg(has_zig_kernels)");
    println!("cargo:rustc-check-cfg=cfg(has_native_metal)");
    println!("cargo:rustc-check-cfg=cfg(has_native_cuda)");
    println!("cargo:rerun-if-changed=../proto/zgeneration.proto");
    println!("cargo:rerun-if-changed=zig/kernels.zig");
    println!("cargo:rerun-if-changed=native/native_stage.h");
    println!("cargo:rerun-if-changed=native/metal_stage.mm");
    println!("cargo:rerun-if-changed=native/shaders/transformer_kernels.metal");
    println!("cargo:rerun-if-changed=native/cuda_stage.cu");
    println!("cargo:rerun-if-env-changed=ZIG");
    println!("cargo:rerun-if-env-changed=ZIGMA_DISABLE_ZIG");
    println!("cargo:rerun-if-env-changed=ZIGMA_ZIG_PORTABLE");
    println!("cargo:rerun-if-env-changed=ZIGMA_DISABLE_NATIVE_METAL");
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=ZIGMA_CUDA_GENCODE");

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["../proto/zgeneration.proto"], &["../proto"])?;

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR")?);
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    build_zig_kernels(
        &manifest_dir,
        &out_dir,
        &target_arch,
        &target_os,
        &target_env,
    )?;

    if target_os == "macos"
        && !std::env::var_os("ZIGMA_DISABLE_NATIVE_METAL").is_some_and(|v| v == "1")
    {
        build_native_metal(&manifest_dir, &out_dir)?;
    }

    if std::env::var_os("CARGO_FEATURE_NATIVE_CUDA").is_some() {
        if target_os == "macos" {
            return Err(
                "feature `native-cuda` is only supported on CUDA-capable Linux/Windows targets"
                    .into(),
            );
        }
        build_native_cuda(&manifest_dir, &out_dir, &target_os)?;
    }

    Ok(())
}

fn build_zig_kernels(
    manifest_dir: &Path,
    out_dir: &Path,
    target_arch: &str,
    target_os: &str,
    target_env: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("ZIGMA_DISABLE_ZIG").is_some_and(|v| v == "1") {
        return Ok(());
    }

    let zig_src = manifest_dir.join("zig/kernels.zig");
    let lib_out = out_dir.join("libzigma_kernels.a");
    let cache_dir = out_dir.join("zig-cache");
    let global_cache_dir = out_dir.join("zig-global-cache");
    let zig_bin = std::env::var("ZIG").unwrap_or_else(|_| "zig".to_string());

    let mut cmd = Command::new(&zig_bin);
    cmd.arg("build-lib")
        .arg(&zig_src)
        .arg("-O")
        .arg("ReleaseFast")
        .arg("-static")
        .arg("-fPIC")
        .arg(format!("-femit-bin={}", lib_out.display()))
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--global-cache-dir")
        .arg(&global_cache_dir);

    let host_matches_target =
        target_arch == std::env::consts::ARCH && target_os == std::env::consts::OS;
    let portable = std::env::var_os("ZIGMA_ZIG_PORTABLE").is_some_and(|v| v == "1");

    if host_matches_target && !portable {
        cmd.arg("-mcpu=native");
    } else {
        let (zig_os, zig_abi) = match (target_os, target_env) {
            ("macos" | "darwin", _) => ("macos", ""),
            ("android", _) => ("linux", "-android"),
            ("linux", "gnu") => ("linux", "-gnu"),
            ("linux", "musl") => ("linux", "-musl"),
            ("linux", _) => ("linux", ""),
            ("windows", "gnu") => ("windows", "-gnu"),
            ("windows", "msvc") => ("windows", "-msvc"),
            ("windows", _) => ("windows", ""),
            (other, _) => (other, ""),
        };
        cmd.arg("-target");
        cmd.arg(format!("{target_arch}-{zig_os}{zig_abi}"));
    }

    match cmd.output() {
        Ok(output) => {
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                return Err(format!(
                    "zig build-lib failed ({}):\nstdout: {stdout}\nstderr: {stderr}",
                    output.status
                )
                .into());
            }
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=static=zigma_kernels");
            println!("cargo:rustc-cfg=has_zig_kernels");
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            println!(
                "cargo:warning=zig compiler not found; building zigma-core with pure-Rust CPU fallbacks"
            );
        }
        Err(err) => {
            return Err(format!("failed to invoke `{zig_bin}`: {err}").into());
        }
    }

    Ok(())
}

fn build_native_metal(
    manifest_dir: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let native_dir = manifest_dir.join("native");
    let mm_src = native_dir.join("metal_stage.mm");
    let msl_src = native_dir.join("shaders/transformer_kernels.metal");
    if !mm_src.is_file() || !msl_src.is_file() {
        return Ok(());
    }

    // Embed the Metal Shading Language source directly as a byte array header so
    // the compiled binary has zero external runtime shader path dependencies.
    let msl_bytes = std::fs::read(&msl_src)?;
    let embedded_header = out_dir.join("metal_kernels_embedded.h");
    let mut header_src = String::with_capacity(msl_bytes.len() * 5 + 256);
    header_src.push_str(
        "#pragma once\n#include <stddef.h>\nstatic const char ZIGMA_METAL_KERNELS_SRC[] = {\n",
    );
    for (idx, chunk) in msl_bytes.chunks(16).enumerate() {
        if idx > 0 {
            header_src.push('\n');
        }
        header_src.push_str("  ");
        for &b in chunk {
            header_src.push_str(&format!("0x{b:02x}, "));
        }
    }
    header_src.push_str("\n  0x00\n};\n");
    std::fs::write(&embedded_header, header_src)?;

    let obj_out = out_dir.join("metal_stage.o");
    let lib_out = out_dir.join("libzigma_native_metal.a");

    // Prefer Apple's system clang++ so Objective-C++ + macOS Frameworks resolve cleanly
    // even when Homebrew LLVM is earlier on PATH.
    let clang_bin = if Path::new("/usr/bin/clang++").is_file() {
        "/usr/bin/clang++"
    } else {
        "clang++"
    };

    let output = Command::new(clang_bin)
        .arg("-ObjC++")
        .arg("-std=c++17")
        .arg("-O3")
        .arg("-fobjc-arc")
        .arg("-fPIC")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Wno-unused-parameter")
        .arg(format!("-I{}", native_dir.display()))
        .arg(format!("-I{}", out_dir.display()))
        .arg("-c")
        .arg(&mm_src)
        .arg("-o")
        .arg(&obj_out)
        .output()?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "clang++ failed compiling native Metal stage ({}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status
        )
        .into());
    }

    let ar_out = Command::new("ar")
        .arg("rcs")
        .arg(&lib_out)
        .arg(&obj_out)
        .output()?;
    if !ar_out.status.success() {
        let stderr = String::from_utf8_lossy(&ar_out.stderr);
        return Err(format!("ar failed creating libzigma_native_metal.a: {stderr}").into());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=zigma_native_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-cfg=has_native_metal");
    Ok(())
}

// ============================================================================
// Native CUDA Toolkit Discovery, Host Compiler Verification & Compilation
// ============================================================================

const DEFAULT_CUDA_GENCODE_FLAGS: [&str; 2] = [
    "-gencode=arch=compute_61,code=sm_61",
    "-gencode=arch=compute_61,code=compute_61",
];

const CONDA_HOME_DIRS: [&str; 6] = [
    "anaconda3",
    "miniconda3",
    "mambaforge",
    "miniforge3",
    "micromamba",
    ".conda",
];

/// Parses `ZIGMA_CUDA_GENCODE` (or falls back to Pascal `sm_61` + PTX `compute_61`
/// when unset or blank) and returns `(gencode_flags, needs_cuda_lt_13)`.
fn parse_gencode_flags(raw: Option<&str>) -> (Vec<String>, bool) {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        let defaults = DEFAULT_CUDA_GENCODE_FLAGS
            .iter()
            .map(|flag| (*flag).to_string())
            .collect();
        return (defaults, true);
    }

    let flags: Vec<String> = trimmed.split_whitespace().map(str::to_string).collect();
    let needs_lt_13 = gencode_needs_cuda_lt_13(&flags);
    (flags, needs_lt_13)
}

/// Returns true if any flag references a pre-Turing architecture removed in CUDA 13+
/// (`compute_5x`/`compute_6x`/`compute_70`/`compute_72`/`sm_5x`/`sm_6x`/`sm_70`/`sm_72`,
/// or anything older with numeric compute capability `< 75`).
fn gencode_needs_cuda_lt_13(flags: &[String]) -> bool {
    for flag in flags {
        let lower = flag.to_ascii_lowercase();
        for prefix in ["compute_", "sm_"] {
            let mut search_start = 0;
            while let Some(rel_idx) = lower[search_start..].find(prefix) {
                let start = search_start + rel_idx;
                let boundary_ok = start == 0
                    || !lower.as_bytes()[start - 1].is_ascii_alphanumeric()
                        && lower.as_bytes()[start - 1] != b'_';
                let digits_start = start + prefix.len();
                if boundary_ok {
                    let digits: String = lower[digits_start..]
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(arch_num) = digits.parse::<u32>() {
                        if arch_num < 75 {
                            return true;
                        }
                    }
                }
                search_start = digits_start;
            }
        }
    }
    false
}

/// Parses `nvcc --version` output into `(major, minor)`.
/// Matches e.g. `Cuda compilation tools, release 12.6, V12.6.85`.
fn parse_nvcc_version(stdout: &str) -> Option<(u32, u32)> {
    let idx = stdout.find("release ")?;
    let rest = &stdout[idx + "release ".len()..];
    let ver_token = rest
        .split(|c: char| c == ',' || c.is_whitespace())
        .next()?
        .trim();
    let mut parts = ver_token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn probe_nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let output = Command::new(nvcc).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvcc_version(&stdout)
}

/// Maps CUDA `nvcc` `(major, minor)` to the maximum supported GCC major version.
fn max_supported_gcc_major(nvcc_ver: (u32, u32)) -> u32 {
    if nvcc_ver <= (12, 3) {
        12
    } else if nvcc_ver <= (12, 6) {
        13
    } else {
        14
    }
}

/// Parses `g++ -dumpversion` output (e.g. `"13"`, `"13.3.0"`, `"14.2.1 20250207"`)
/// into the GCC major version number.
fn parse_gcc_major_version(stdout: &str) -> Option<u32> {
    let first_token = stdout.split_whitespace().next()?;
    let major_part = first_token.split('.').next()?;
    let digits: String = major_part
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn probe_gcc_major_version(compiler: &Path) -> Option<u32> {
    let output = Command::new(compiler).arg("-dumpversion").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_gcc_major_version(&stdout)
}

fn is_clang_compiler(compiler: &Path) -> bool {
    compiler
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().contains("clang"))
}

fn dir_has_shared_lib(dir: &Path, stem: &str) -> bool {
    let exact = format!("{stem}.so");
    let versioned_prefix = format!("{stem}.so.");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if (name == exact || name.starts_with(&versioned_prefix)) && entry.path().is_file() {
            return true;
        }
    }
    false
}

fn dir_has_versioned_shared_lib(dir: &Path, stem: &str) -> bool {
    let versioned_prefix = format!("{stem}.so.");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if name.starts_with(&versioned_prefix) && entry.path().is_file() {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ToolkitCompleteness {
    has_cuda_runtime_h: bool,
    has_cublas_v2_h: bool,
    has_libcudart: bool,
    has_libcublas: bool,
}

impl ToolkitCompleteness {
    fn score(self) -> u8 {
        u8::from(self.has_cuda_runtime_h)
            + u8::from(self.has_cublas_v2_h)
            + u8::from(self.has_libcudart)
            + u8::from(self.has_libcublas)
    }

    fn is_complete(self) -> bool {
        self.score() == 4
    }
}

fn toolkit_completeness(root: &Path) -> ToolkitCompleteness {
    let inc_dirs = ["targets/x86_64-linux/include", "include"];
    let lib_dirs = ["targets/x86_64-linux/lib", "lib64", "lib"];

    let has_cuda_runtime_h = inc_dirs
        .iter()
        .any(|sub| root.join(sub).join("cuda_runtime.h").is_file());
    let has_cublas_v2_h = inc_dirs
        .iter()
        .any(|sub| root.join(sub).join("cublas_v2.h").is_file());
    let has_libcudart = lib_dirs
        .iter()
        .any(|sub| dir_has_shared_lib(&root.join(sub), "libcudart"));
    let has_libcublas = lib_dirs
        .iter()
        .any(|sub| dir_has_shared_lib(&root.join(sub), "libcublas"));

    ToolkitCompleteness {
        has_cuda_runtime_h,
        has_cublas_v2_h,
        has_libcudart,
        has_libcublas,
    }
}

/// Returns CUDA include directories under `root`, prioritizing
/// `targets/x86_64-linux/include` before `include` and only adding directories
/// that supply CUDA headers not already supplied by an earlier directory.
fn collect_cuda_include_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen_canonical = HashSet::new();
    let mut found_runtime = false;
    let mut found_cublas = false;
    let mut found_fp16 = false;

    for sub in ["targets/x86_64-linux/include", "include"] {
        let dir = root.join(sub);
        if !dir.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if !seen_canonical.insert(canon) {
            continue;
        }
        let has_runtime = dir.join("cuda_runtime.h").is_file();
        let has_cublas = dir.join("cublas_v2.h").is_file();
        let has_fp16 = dir.join("cuda_fp16.h").is_file();

        let adds_needed = (!found_runtime && has_runtime)
            || (!found_cublas && has_cublas)
            || (!found_fp16 && has_fp16);
        if adds_needed {
            found_runtime |= has_runtime;
            found_cublas |= has_cublas;
            found_fp16 |= has_fp16;
            dirs.push(dir);
        }
    }

    dirs
}

/// Returns CUDA library directories under `root`, prioritizing
/// `targets/x86_64-linux/lib`, then `lib64`, then `lib`, and only adding
/// directories that supply link-time (`libcudart.so`, `libcublas.so`) or runtime
/// (`libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so*`) libraries not already
/// supplied by an earlier directory (preventing `$CONDA_PREFIX/lib` from
/// shadowing Arch's system `libstdc++.so.6` when `targets/x86_64-linux/lib`
/// already supplies both link-time and runtime CUDA libraries).
fn collect_cuda_lib_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen_canonical = HashSet::new();
    let mut found_cudart_link = false;
    let mut found_cublas_link = false;
    let mut found_cudart_rt = false;
    let mut found_cublas_rt = false;
    let mut found_cublas_lt = false;

    for sub in ["targets/x86_64-linux/lib", "lib64", "lib"] {
        let dir = root.join(sub);
        if !dir.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if !seen_canonical.insert(canon) {
            continue;
        }
        let has_cudart_link = dir.join("libcudart.so").is_file();
        let has_cublas_link = dir.join("libcublas.so").is_file();
        let has_cudart_rt = dir_has_versioned_shared_lib(&dir, "libcudart");
        let has_cublas_rt = dir_has_versioned_shared_lib(&dir, "libcublas");
        let has_cublas_lt = dir_has_shared_lib(&dir, "libcublasLt");

        let adds_needed = (!found_cudart_link && has_cudart_link)
            || (!found_cublas_link && has_cublas_link)
            || (!found_cudart_rt && has_cudart_rt)
            || (!found_cublas_rt && has_cublas_rt)
            || (!found_cublas_lt && has_cublas_lt);
        if adds_needed {
            found_cudart_link |= has_cudart_link;
            found_cublas_link |= has_cublas_link;
            found_cudart_rt |= has_cudart_rt;
            found_cublas_rt |= has_cublas_rt;
            found_cublas_lt |= has_cublas_lt;
            dirs.push(dir);
        }
    }

    dirs
}

fn parse_cuda_dir_version(name: &str) -> Option<(u32, u32, u32)> {
    let suffix = name.strip_prefix("cuda-")?;
    let mut parts = suffix.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let patch = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor, patch))
}

/// Scans `parent` (e.g. `/opt` or `/usr/local`) for `cuda-12*` directories
/// sorted in descending version order (e.g. `cuda-12.8` before `cuda-12.6` before `cuda-12`).
fn scan_cuda12_dirs(parent: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut found: Vec<((u32, u32, u32), String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !name.starts_with("cuda-12") {
            continue;
        }
        let ver = parse_cuda_dir_version(name).unwrap_or((12, 0, 0));
        found.push((ver, name.to_string(), path));
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    found.into_iter().map(|(_, _, p)| p).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateSource {
    EnvVar(&'static str),
    CondaPrefix,
    Path,
    ScannedCuda12,
    CondaEnv,
    SystemDefault,
}

impl CandidateSource {
    fn is_explicit(self) -> bool {
        matches!(
            self,
            CandidateSource::EnvVar(_) | CandidateSource::CondaPrefix
        )
    }

    fn env_var_name(self) -> Option<&'static str> {
        match self {
            CandidateSource::EnvVar(name) => Some(name),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct CudaCandidate {
    root: PathBuf,
    nvcc_bin: PathBuf,
    source: CandidateSource,
}

#[derive(Debug, Clone)]
struct CudaDiscoveryEnv {
    nvcc: Option<String>,
    cuda_home: Option<String>,
    cuda_path: Option<String>,
    conda_prefix: Option<String>,
    path_dirs: Vec<PathBuf>,
    home: Option<PathBuf>,
    system_scan_parents: Vec<PathBuf>,
    fixed_fallbacks: Vec<PathBuf>,
}

impl CudaDiscoveryEnv {
    fn from_process_env() -> Self {
        let path_dirs = std::env::var_os("PATH")
            .map(|raw| std::env::split_paths(&raw).collect())
            .unwrap_or_default();
        Self {
            nvcc: std::env::var("NVCC").ok(),
            cuda_home: std::env::var("CUDA_HOME").ok(),
            cuda_path: std::env::var("CUDA_PATH").ok(),
            conda_prefix: std::env::var("CONDA_PREFIX").ok(),
            path_dirs,
            home: std::env::var_os("HOME").map(PathBuf::from),
            system_scan_parents: vec![PathBuf::from("/opt"), PathBuf::from("/usr/local")],
            fixed_fallbacks: vec![PathBuf::from("/opt/cuda"), PathBuf::from("/usr/local/cuda")],
        }
    }
}

fn push_cuda_candidate(
    candidates: &mut Vec<CudaCandidate>,
    seen: &mut HashSet<PathBuf>,
    root: PathBuf,
    nvcc_bin: PathBuf,
    source: CandidateSource,
) {
    if !nvcc_bin.is_file() {
        return;
    }
    let canon = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    if seen.insert(canon) {
        candidates.push(CudaCandidate {
            root,
            nvcc_bin,
            source,
        });
    }
}

fn push_cuda_root_candidate(
    candidates: &mut Vec<CudaCandidate>,
    seen: &mut HashSet<PathBuf>,
    root: PathBuf,
    source: CandidateSource,
) {
    let nvcc_bin = root.join("bin/nvcc");
    push_cuda_candidate(candidates, seen, root, nvcc_bin, source);
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn resolve_nvcc_candidate_with_cwd(
    nvcc_raw: &str,
    path_dirs: &[PathBuf],
    cwd: Option<&Path>,
) -> Option<(PathBuf, PathBuf)> {
    let trimmed = nvcc_raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed);
    let mut resolved_nvcc = if path.components().count() > 1 {
        let candidate = if path.is_relative() {
            match cwd {
                Some(base) => base.join(&path),
                None => path,
            }
        } else {
            path
        };
        if candidate.is_file() {
            candidate
        } else {
            return None;
        }
    } else {
        path_dirs
            .iter()
            .map(|dir| dir.join(&path))
            .find(|candidate| candidate.is_file())?
    };

    if resolved_nvcc.is_relative() {
        if let Some(base) = cwd {
            resolved_nvcc = base.join(&resolved_nvcc);
        }
    }
    resolved_nvcc = normalize_lexical_path(&resolved_nvcc);

    let bin_dir = resolved_nvcc
        .parent()
        .filter(|p| !p.as_os_str().is_empty())?;
    let root = bin_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(bin_dir)
        .to_path_buf();
    Some((root, resolved_nvcc))
}

fn resolve_nvcc_candidate(nvcc_raw: &str, path_dirs: &[PathBuf]) -> Option<(PathBuf, PathBuf)> {
    let cwd = std::env::current_dir().ok();
    resolve_nvcc_candidate_with_cwd(nvcc_raw, path_dirs, cwd.as_deref())
}

fn collect_cuda_candidates(env: &CudaDiscoveryEnv) -> Vec<CudaCandidate> {
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();

    if let Some(ref nvcc_raw) = env.nvcc {
        if let Some((root, nvcc_bin)) = resolve_nvcc_candidate(nvcc_raw, &env.path_dirs) {
            push_cuda_candidate(
                &mut candidates,
                &mut seen,
                root,
                nvcc_bin,
                CandidateSource::EnvVar("NVCC"),
            );
        }
    }

    if let Some(ref cuda_home) = env.cuda_home {
        let trimmed = cuda_home.trim();
        if !trimmed.is_empty() {
            push_cuda_root_candidate(
                &mut candidates,
                &mut seen,
                PathBuf::from(trimmed),
                CandidateSource::EnvVar("CUDA_HOME"),
            );
        }
    }

    if let Some(ref cuda_path) = env.cuda_path {
        let trimmed = cuda_path.trim();
        if !trimmed.is_empty() {
            push_cuda_root_candidate(
                &mut candidates,
                &mut seen,
                PathBuf::from(trimmed),
                CandidateSource::EnvVar("CUDA_PATH"),
            );
        }
    }

    if let Some(ref conda_prefix) = env.conda_prefix {
        let trimmed = conda_prefix.trim();
        if !trimmed.is_empty() {
            push_cuda_root_candidate(
                &mut candidates,
                &mut seen,
                PathBuf::from(trimmed),
                CandidateSource::CondaPrefix,
            );
        }
    }

    for dir in &env.path_dirs {
        let nvcc_bin = dir.join("nvcc");
        if nvcc_bin.is_file() {
            if let Some(root) = dir.parent() {
                push_cuda_candidate(
                    &mut candidates,
                    &mut seen,
                    root.to_path_buf(),
                    nvcc_bin,
                    CandidateSource::Path,
                );
            }
        }
    }

    for parent in &env.system_scan_parents {
        for cuda12_dir in scan_cuda12_dirs(parent) {
            push_cuda_root_candidate(
                &mut candidates,
                &mut seen,
                cuda12_dir,
                CandidateSource::ScannedCuda12,
            );
        }
    }

    if let Some(ref home_dir) = env.home {
        for conda_dir in CONDA_HOME_DIRS {
            let base = home_dir.join(conda_dir);
            let envs_dir = base.join("envs");
            if let Ok(entries) = std::fs::read_dir(&envs_dir) {
                let mut env_paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|p| p.is_dir())
                    .collect();
                env_paths.sort();
                for env_path in env_paths {
                    push_cuda_root_candidate(
                        &mut candidates,
                        &mut seen,
                        env_path,
                        CandidateSource::CondaEnv,
                    );
                }
            }
            push_cuda_root_candidate(&mut candidates, &mut seen, base, CandidateSource::CondaEnv);
        }
    }

    for fixed in &env.fixed_fallbacks {
        push_cuda_root_candidate(
            &mut candidates,
            &mut seen,
            fixed.clone(),
            CandidateSource::SystemDefault,
        );
    }

    candidates
}

#[derive(Debug, Clone)]
struct SelectedCudaToolkit {
    root: PathBuf,
    nvcc_bin: PathBuf,
    nvcc_version: Option<(u32, u32)>,
    #[cfg(test)]
    completeness: ToolkitCompleteness,
    warnings: Vec<String>,
}

fn select_cuda_toolkit<F>(
    env: &CudaDiscoveryEnv,
    needs_cuda_lt_13: bool,
    probe_version: F,
) -> Result<SelectedCudaToolkit, String>
where
    F: Fn(&Path) -> Option<(u32, u32)>,
{
    let candidates = collect_cuda_candidates(env);
    let mut warnings = Vec::new();
    let mut skipped_cuda_13: Vec<(PathBuf, (u32, u32))> = Vec::new();

    struct EvaluatedCandidate {
        idx: usize,
        candidate: CudaCandidate,
        version: Option<(u32, u32)>,
        completeness: ToolkitCompleteness,
    }

    let mut eligible: Vec<EvaluatedCandidate> = Vec::new();

    for (idx, candidate) in candidates.into_iter().enumerate() {
        let version = probe_version(&candidate.nvcc_bin);
        if needs_cuda_lt_13 {
            if let Some((maj, min)) = version {
                if maj >= 13 {
                    if let Some(var_name) = candidate.source.env_var_name() {
                        warnings.push(format!(
                            "skipping {var_name}={} (CUDA {maj}.{min}) because target gencode requires CUDA < 13 (Pascal sm_61 / Volta <= sm_72 were removed in CUDA 13); searching for a CUDA 12.x toolkit",
                            candidate.root.display()
                        ));
                    }
                    skipped_cuda_13.push((candidate.root, (maj, min)));
                    continue;
                }
            }
        }

        let completeness = toolkit_completeness(&candidate.root);
        eligible.push(EvaluatedCandidate {
            idx,
            candidate,
            version,
            completeness,
        });
    }

    if let Some(best) = eligible.into_iter().max_by_key(|ev| {
        let known_ver = ev.version.is_some();
        (
            ev.completeness.is_complete(),
            ev.completeness.score(),
            known_ver,
            ev.candidate.source.is_explicit(),
            std::cmp::Reverse(ev.idx),
        )
    }) {
        if !best.completeness.is_complete() {
            warnings.push(format!(
                "selected CUDA toolkit {} is missing some expected headers/libraries (score {}/4: cuda_runtime.h={}, cublas_v2.h={}, libcudart={}, libcublas={})",
                best.candidate.root.display(),
                best.completeness.score(),
                best.completeness.has_cuda_runtime_h,
                best.completeness.has_cublas_v2_h,
                best.completeness.has_libcudart,
                best.completeness.has_libcublas,
            ));
        }
        return Ok(SelectedCudaToolkit {
            root: best.candidate.root,
            nvcc_bin: best.candidate.nvcc_bin,
            nvcc_version: best.version,
            #[cfg(test)]
            completeness: best.completeness,
            warnings,
        });
    }

    if needs_cuda_lt_13 && !skipped_cuda_13.is_empty() {
        let skipped_list: Vec<String> = skipped_cuda_13
            .iter()
            .map(|(root, (maj, min))| format!("{} (CUDA {maj}.{min})", root.display()))
            .collect();
        return Err(format!(
            "target CUDA gencode requires CUDA < 13 (Maxwell/Pascal sm_61/Volta <= sm_72 were removed in CUDA 13), \
             but only CUDA >= 13 toolkits were found: [{}]. \
             Install a CUDA 12.x toolkit (e.g. Conda `cuda-toolkit=12.6` with `gxx_linux-64=13` and set `CUDA_PATH=\"$CONDA_PREFIX\"`), \
             or set `ZIGMA_CUDA_GENCODE` for Turing+ GPUs (e.g. `ZIGMA_CUDA_GENCODE=\"-gencode=arch=compute_75,code=sm_75\"`).",
            skipped_list.join(", ")
        ));
    }

    Err(
        "could not locate a CUDA toolkit containing `bin/nvcc`. \
         Set `CUDA_PATH` (or `NVCC`) to a valid CUDA installation (for Pascal sm_61, use CUDA 12.x)."
            .to_string(),
    )
}

#[derive(Debug, Clone)]
struct CcbinSelection {
    compiler: Option<PathBuf>,
    warnings: Vec<String>,
}

fn find_system_compilers(
    names: &[&str],
    path_dirs: &[PathBuf],
    system_bin_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();

    for name in names {
        for dir in path_dirs.iter().chain(system_bin_dirs.iter()) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                let canon = std::fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
                if seen.insert(canon) {
                    found.push(candidate);
                }
            }
        }
    }

    found
}

fn select_ccbin<F>(
    nvcc_ccbin_env: Option<&str>,
    cuda_root: &Path,
    nvcc_ver: Option<(u32, u32)>,
    path_dirs: &[PathBuf],
    probe_gcc_major: F,
) -> Result<CcbinSelection, String>
where
    F: Fn(&Path) -> Option<u32>,
{
    let system_bin_dirs = [PathBuf::from("/usr/bin"), PathBuf::from("/usr/local/bin")];
    select_ccbin_with_sys_dirs(
        nvcc_ccbin_env,
        cuda_root,
        nvcc_ver,
        path_dirs,
        &system_bin_dirs,
        probe_gcc_major,
    )
}

fn select_ccbin_with_sys_dirs<F>(
    nvcc_ccbin_env: Option<&str>,
    cuda_root: &Path,
    nvcc_ver: Option<(u32, u32)>,
    path_dirs: &[PathBuf],
    system_bin_dirs: &[PathBuf],
    probe_gcc_major: F,
) -> Result<CcbinSelection, String>
where
    F: Fn(&Path) -> Option<u32>,
{
    let max_gcc = nvcc_ver.map(max_supported_gcc_major);
    let mut warnings = Vec::new();
    let mut rejected: Vec<(PathBuf, u32)> = Vec::new();

    // Ordered host compiler candidates:
    // 1. Explicit NVCC_CCBIN
    // 2. Conda sysroot compiler (<root>/bin/x86_64-conda-linux-gnu-g++)
    // 3. Bundled compiler (<root>/bin/g++)
    // 4. System versioned GCC compilers (g++-14 if allowed, g++-13, g++-12, g++-11)
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    let mut seen = HashSet::new();

    let mut push_compiler = |path: PathBuf, is_explicit: bool| {
        if !path.is_file() {
            return;
        }
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen.insert(canon) {
            candidates.push((path, is_explicit));
        }
    };

    if let Some(raw) = nvcc_ccbin_env {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.components().count() > 1 {
                if p.is_file() {
                    push_compiler(p, true);
                } else {
                    warnings.push(format!(
                        "NVCC_CCBIN={} does not exist; searching fallback host compilers",
                        p.display()
                    ));
                }
            } else if let Some(found) = path_dirs.iter().map(|d| d.join(&p)).find(|c| c.is_file()) {
                push_compiler(found, true);
            } else {
                warnings.push(format!(
                    "NVCC_CCBIN={trimmed} not found on PATH; searching fallback host compilers"
                ));
            }
        }
    }

    push_compiler(cuda_root.join("bin/x86_64-conda-linux-gnu-g++"), false);
    push_compiler(cuda_root.join("bin/g++"), false);

    let versioned_names: &[&str] = match max_gcc {
        Some(m) if m >= 14 => &["g++-14", "g++-13", "g++-12", "g++-11"],
        Some(13) => &["g++-13", "g++-12", "g++-11"],
        Some(_) => &["g++-12", "g++-11"],
        None => &["g++-13", "g++-12", "g++-11"],
    };
    for sys_compiler in find_system_compilers(versioned_names, path_dirs, system_bin_dirs) {
        push_compiler(sys_compiler, false);
    }

    for (compiler, is_explicit) in candidates {
        if is_clang_compiler(&compiler) {
            return Ok(CcbinSelection {
                compiler: Some(compiler),
                warnings,
            });
        }
        match (max_gcc, probe_gcc_major(&compiler)) {
            (Some(max), Some(major)) if major <= max => {
                return Ok(CcbinSelection {
                    compiler: Some(compiler),
                    warnings,
                });
            }
            (Some(max), Some(major)) => {
                if is_explicit {
                    warnings.push(format!(
                        "NVCC_CCBIN={} reports GCC {major}, which exceeds max supported GCC {max} for CUDA {}; searching for a compatible host compiler",
                        compiler.display(),
                        nvcc_ver
                            .map(|(a, b)| format!("{a}.{b}"))
                            .unwrap_or_else(|| "unknown".to_string())
                    ));
                }
                rejected.push((compiler, major));
            }
            (None, _) => {
                return Ok(CcbinSelection {
                    compiler: Some(compiler),
                    warnings,
                });
            }
            (Some(_), None) if is_explicit => {
                return Ok(CcbinSelection {
                    compiler: Some(compiler),
                    warnings,
                });
            }
            (Some(_), None) => {}
        }
    }

    // No explicit or versioned candidate matched; inspect default `g++` before letting nvcc invoke it.
    if let Some(max) = max_gcc {
        let default_gxx = find_system_compilers(&["g++"], path_dirs, system_bin_dirs)
            .into_iter()
            .next();
        if let Some(default_bin) = default_gxx {
            if let Some(major) = probe_gcc_major(&default_bin) {
                if major <= max {
                    return Ok(CcbinSelection {
                        compiler: None,
                        warnings,
                    });
                }
                rejected.push((default_bin, major));
            }
        }

        if !rejected.is_empty() {
            let cuda_label = nvcc_ver
                .map(|(a, b)| format!("{a}.{b}"))
                .unwrap_or_else(|| "unknown".to_string());
            let found_summary: Vec<String> = rejected
                .iter()
                .map(|(p, maj)| format!("{} (GCC {maj})", p.display()))
                .collect();
            return Err(format!(
                "no host C++ compiler compatible with CUDA {cuda_label} (requires GCC <= {max}) was found; \
                 rejected: [{}]. Install Conda's `gxx_linux-64={max}` so `<cuda_root>/bin/x86_64-conda-linux-gnu-g++` is available \
                 (on Arch Linux with glibc 2.41+, Conda's `x86_64-conda-linux-gnu-g++` is strongly preferred over system `g++-13` \
                 to avoid `bits/mathcalls.h` noexcept conflicts), or set `NVCC_CCBIN` to a supported compiler.",
                found_summary.join(", ")
            ));
        }
    }

    Ok(CcbinSelection {
        compiler: None,
        warnings,
    })
}

fn build_native_cuda(
    manifest_dir: &Path,
    out_dir: &Path,
    target_os: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let native_dir = manifest_dir.join("native");
    let cu_src = native_dir.join("cuda_stage.cu");
    if !cu_src.is_file() {
        return Err(format!("Missing native CUDA source {}", cu_src.display()).into());
    }

    let raw_gencode = std::env::var("ZIGMA_CUDA_GENCODE").ok();
    let (gencode_flags, needs_cuda_lt_13) = parse_gencode_flags(raw_gencode.as_deref());

    let discovery_env = CudaDiscoveryEnv::from_process_env();
    let selected = select_cuda_toolkit(&discovery_env, needs_cuda_lt_13, probe_nvcc_version)?;
    for warning in &selected.warnings {
        println!("cargo:warning={warning}");
    }

    let raw_ccbin = std::env::var("NVCC_CCBIN").ok();
    let ccbin = select_ccbin(
        raw_ccbin.as_deref(),
        &selected.root,
        selected.nvcc_version,
        &discovery_env.path_dirs,
        probe_gcc_major_version,
    )?;
    for warning in &ccbin.warnings {
        println!("cargo:warning={warning}");
    }

    let obj_out = out_dir.join("cuda_stage.o");
    let lib_out = out_dir.join("libzigma_native_cuda.a");

    let mut cmd = Command::new(&selected.nvcc_bin);
    // Pin CUDA_PATH and CUDA_HOME on the nvcc subprocess so Arch's exported
    // CUDA_PATH=/opt/cuda (CUDA 13+) cannot leak into CUDA 12 compilations.
    cmd.env("CUDA_PATH", &selected.root)
        .env("CUDA_HOME", &selected.root)
        .arg("-std=c++17")
        .arg("-O3")
        .arg("-Xcompiler")
        .arg("-fPIC")
        .arg(format!("-I{}", native_dir.display()));

    if let Some(ref compiler) = ccbin.compiler {
        cmd.arg("-ccbin").arg(compiler);
    }

    for inc_dir in collect_cuda_include_dirs(&selected.root) {
        cmd.arg(format!("-I{}", inc_dir.display()));
    }

    for flag in &gencode_flags {
        cmd.arg(flag);
    }

    let output = cmd
        .arg("-c")
        .arg(&cu_src)
        .arg("-o")
        .arg(&obj_out)
        .output()
        .map_err(|err| {
            format!(
                "failed to execute nvcc `{}`: {err}",
                selected.nvcc_bin.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "nvcc `{}` failed compiling native CUDA stage ({}):\nstdout: {stdout}\nstderr: {stderr}",
            selected.nvcc_bin.display(),
            output.status
        )
        .into());
    }

    let ar_out = Command::new("ar")
        .arg("rcs")
        .arg(&lib_out)
        .arg(&obj_out)
        .output()
        .map_err(|err| format!("failed to execute `ar`: {err}"))?;
    if !ar_out.status.success() {
        let stderr = String::from_utf8_lossy(&ar_out.stderr);
        return Err(format!("ar failed creating libzigma_native_cuda.a: {stderr}").into());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());

    let lib_dirs = collect_cuda_lib_dirs(&selected.root);
    if !lib_dirs.is_empty() {
        if target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
        }
        for lib_dir in &lib_dirs {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            if target_os == "linux" {
                println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", lib_dir.display());
            }
        }
        if let Ok(joined) = std::env::join_paths(&lib_dirs) {
            if let Some(joined_str) = joined.to_str() {
                println!("cargo:cuda_rpaths={joined_str}");
            }
        }
    }

    println!("cargo:rustc-link-lib=static=zigma_native_cuda");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=has_native_cuda");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "zigma_cuda_build_test_{}_{}_{}",
                std::process::id(),
                id,
                label
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn touch_file(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, b"").expect("write mock file");
    }

    fn make_complete_cuda_root(root: &Path, conda_layout: bool) {
        touch_file(&root.join("bin/nvcc"));
        if conda_layout {
            touch_file(&root.join("targets/x86_64-linux/include/cuda_runtime.h"));
            touch_file(&root.join("targets/x86_64-linux/include/cublas_v2.h"));
            touch_file(&root.join("targets/x86_64-linux/include/cuda_fp16.h"));
            touch_file(&root.join("targets/x86_64-linux/lib/libcudart.so"));
            touch_file(&root.join("targets/x86_64-linux/lib/libcudart.so.12"));
            touch_file(&root.join("targets/x86_64-linux/lib/libcublas.so"));
            touch_file(&root.join("targets/x86_64-linux/lib/libcublas.so.12"));
            touch_file(&root.join("targets/x86_64-linux/lib/libcublasLt.so.12"));
        } else {
            touch_file(&root.join("include/cuda_runtime.h"));
            touch_file(&root.join("include/cublas_v2.h"));
            touch_file(&root.join("include/cuda_fp16.h"));
            touch_file(&root.join("lib64/libcudart.so"));
            touch_file(&root.join("lib64/libcublas.so"));
            touch_file(&root.join("lib64/libcublasLt.so"));
        }
    }

    #[test]
    fn test_parse_gencode_flags_and_needs_cuda_lt_13() {
        let (flags_none, lt13_none) = parse_gencode_flags(None);
        assert_eq!(flags_none.len(), 2);
        assert!(flags_none[0].contains("sm_61"));
        assert!(lt13_none);

        let (flags_empty, lt13_empty) = parse_gencode_flags(Some(""));
        assert_eq!(flags_empty, flags_none);
        assert!(lt13_empty);

        let (flags_ws, lt13_ws) = parse_gencode_flags(Some("   \t\n  "));
        assert_eq!(flags_ws, flags_none);
        assert!(lt13_ws);

        let (_, lt13_sm61) = parse_gencode_flags(Some("-gencode=arch=compute_61,code=sm_61"));
        assert!(lt13_sm61);

        let (_, lt13_compute61) = parse_gencode_flags(Some("-arch=compute_61"));
        assert!(lt13_compute61);

        let (_, lt13_sm52) = parse_gencode_flags(Some("-gencode=arch=compute_52,code=sm_52"));
        assert!(lt13_sm52);

        let (_, lt13_sm70) = parse_gencode_flags(Some("-gencode=arch=compute_70,code=sm_70"));
        assert!(lt13_sm70);

        let (_, lt13_sm72) = parse_gencode_flags(Some("-gencode=arch=compute_72,code=sm_72"));
        assert!(lt13_sm72);

        let (_, lt13_sm75) = parse_gencode_flags(Some("-gencode=arch=compute_75,code=sm_75"));
        assert!(!lt13_sm75);

        let (_, lt13_sm86) = parse_gencode_flags(Some("-gencode=arch=compute_86,code=sm_86"));
        assert!(!lt13_sm86);

        let (_, lt13_mixed) = parse_gencode_flags(Some(
            "-gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_61,code=sm_61",
        ));
        assert!(lt13_mixed);
    }

    #[test]
    fn test_parse_nvcc_version_and_max_gcc_mapping() {
        let v12_3 = parse_nvcc_version(
            "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.3, V12.3.107\n",
        );
        assert_eq!(v12_3, Some((12, 3)));
        assert_eq!(max_supported_gcc_major((12, 0)), 12);
        assert_eq!(max_supported_gcc_major((12, 3)), 12);

        let v12_4 = parse_nvcc_version("Cuda compilation tools, release 12.4, V12.4.131");
        assert_eq!(v12_4, Some((12, 4)));
        assert_eq!(max_supported_gcc_major((12, 4)), 13);

        let v12_6 = parse_nvcc_version("Cuda compilation tools, release 12.6, V12.6.85");
        assert_eq!(v12_6, Some((12, 6)));
        assert_eq!(max_supported_gcc_major((12, 6)), 13);

        let v12_7 = parse_nvcc_version("Cuda compilation tools, release 12.7, V12.7.0");
        assert_eq!(v12_7, Some((12, 7)));
        assert_eq!(max_supported_gcc_major((12, 7)), 14);

        let v13_5 = parse_nvcc_version("Cuda compilation tools, release 13.5, V13.5.37");
        assert_eq!(v13_5, Some((13, 5)));
        assert_eq!(max_supported_gcc_major((13, 5)), 14);

        assert_eq!(parse_nvcc_version("no version here"), None);
    }

    #[test]
    fn test_parse_gcc_major_version() {
        assert_eq!(parse_gcc_major_version("13\n"), Some(13));
        assert_eq!(parse_gcc_major_version("13.3.0\n"), Some(13));
        assert_eq!(parse_gcc_major_version("14.2.1 20250207"), Some(14));
        assert_eq!(parse_gcc_major_version("15.1.1"), Some(15));
        assert_eq!(parse_gcc_major_version("12.3.0"), Some(12));
        assert_eq!(parse_gcc_major_version(""), None);
        assert_eq!(parse_gcc_major_version("not-a-version"), None);
    }

    #[test]
    fn test_toolkit_completeness_scoring_prefers_complete_over_nvcc_only() {
        let tmp = TempDir::new("completeness");
        let home = tmp.path().join("home");
        let env_a = home.join("miniconda3/envs/aaa_nvcc_only");
        let env_b = home.join("miniconda3/envs/pytorch_3.11");

        // Alphabetically earlier env has nvcc only (score 0).
        touch_file(&env_a.join("bin/nvcc"));
        assert_eq!(toolkit_completeness(&env_a).score(), 0);
        assert!(!toolkit_completeness(&env_a).is_complete());

        // Later env is complete (score 4).
        make_complete_cuda_root(&env_b, true);
        assert_eq!(toolkit_completeness(&env_b).score(), 4);
        assert!(toolkit_completeness(&env_b).is_complete());

        let env = CudaDiscoveryEnv {
            nvcc: None,
            cuda_home: None,
            cuda_path: None,
            conda_prefix: None,
            path_dirs: Vec::new(),
            home: Some(home),
            system_scan_parents: Vec::new(),
            fixed_fallbacks: Vec::new(),
        };

        let selected = select_cuda_toolkit(&env, true, |_| Some((12, 6)))
            .expect("should select complete conda toolkit");
        assert_eq!(selected.root, env_b);
        assert!(selected.completeness.is_complete());
    }

    #[test]
    fn test_arch_cuda_path_v13_skipped_for_conda_cuda_12_6() {
        let tmp = TempDir::new("arch_skip_13");
        let opt_cuda = tmp.path().join("opt/cuda");
        let home = tmp.path().join("home");
        let conda_env = home.join("miniconda3/envs/pytorch_3.11");

        make_complete_cuda_root(&opt_cuda, false);
        make_complete_cuda_root(&conda_env, true);

        let mut versions = HashMap::new();
        versions.insert(opt_cuda.join("bin/nvcc"), (13, 5));
        versions.insert(conda_env.join("bin/nvcc"), (12, 6));

        let env = CudaDiscoveryEnv {
            nvcc: None,
            cuda_home: None,
            cuda_path: Some(opt_cuda.display().to_string()),
            conda_prefix: None,
            path_dirs: Vec::new(),
            home: Some(home),
            system_scan_parents: Vec::new(),
            fixed_fallbacks: vec![opt_cuda.clone()],
        };

        // When targeting Pascal sm_61 (needs_cuda_lt_13 = true), CUDA_PATH=/opt/cuda (v13.5)
        // must be skipped with a warning in favor of Conda CUDA 12.6.
        let selected = select_cuda_toolkit(&env, true, |nvcc| versions.get(nvcc).copied())
            .expect("should fall back to CUDA 12.6");
        assert_eq!(selected.root, conda_env);
        assert_eq!(selected.nvcc_version, Some((12, 6)));
        assert!(
            selected
                .warnings
                .iter()
                .any(|w| w.contains("CUDA_PATH") && w.contains("13.5")),
            "expected warning about skipped CUDA_PATH 13.5, got: {:?}",
            selected.warnings
        );

        // When targeting Turing+/Ampere (needs_cuda_lt_13 = false), CUDA_PATH=/opt/cuda (v13.5) is accepted.
        let selected_sm86 = select_cuda_toolkit(&env, false, |nvcc| versions.get(nvcc).copied())
            .expect("should accept CUDA 13.5 for sm_86");
        assert_eq!(selected_sm86.root, opt_cuda);
        assert_eq!(selected_sm86.nvcc_version, Some((13, 5)));
    }

    #[test]
    fn test_error_when_only_cuda_13_installed_and_needs_lt_13() {
        let tmp = TempDir::new("only_cuda_13");
        let opt_cuda = tmp.path().join("opt/cuda");
        make_complete_cuda_root(&opt_cuda, false);

        let env = CudaDiscoveryEnv {
            nvcc: None,
            cuda_home: None,
            cuda_path: Some(opt_cuda.display().to_string()),
            conda_prefix: None,
            path_dirs: Vec::new(),
            home: None,
            system_scan_parents: Vec::new(),
            fixed_fallbacks: vec![opt_cuda],
        };

        let err = select_cuda_toolkit(&env, true, |_| Some((13, 5)))
            .expect_err("must error when only CUDA 13+ is installed for sm_61");
        assert!(err.contains("CUDA < 13"), "err={}", err);
        assert!(err.contains("13.5"), "err={}", err);
        assert!(err.contains("ZIGMA_CUDA_GENCODE"), "err={}", err);
    }

    #[test]
    fn test_targets_lib_and_include_ordering_avoids_conda_lib_shadowing() {
        let tmp = TempDir::new("conda_ordering");
        let root = tmp.path().join("conda_cuda12");

        // Conda env has both link-time (.so) and runtime (.so.12) CUDA libs in
        // targets/x86_64-linux/lib AND duplicates + libstdc++ in lib/.
        make_complete_cuda_root(&root, true);
        touch_file(&root.join("lib/libcudart.so"));
        touch_file(&root.join("lib/libcudart.so.12"));
        touch_file(&root.join("lib/libcublas.so"));
        touch_file(&root.join("lib/libcublas.so.12"));
        touch_file(&root.join("lib/libcublasLt.so.12"));
        touch_file(&root.join("lib/libstdc++.so.6"));
        touch_file(&root.join("include/cuda_runtime.h"));
        touch_file(&root.join("include/cublas_v2.h"));
        touch_file(&root.join("include/cuda_fp16.h"));

        // Because targets/x86_64-linux/lib already supplies link-time & runtime CUDA libs, lib/ is NOT added.
        let lib_dirs = collect_cuda_lib_dirs(&root);
        assert_eq!(lib_dirs, vec![root.join("targets/x86_64-linux/lib")]);

        // Because targets/x86_64-linux/include already supplies all 3 CUDA headers, include/ is NOT added.
        let inc_dirs = collect_cuda_include_dirs(&root);
        assert_eq!(inc_dirs, vec![root.join("targets/x86_64-linux/include")]);

        // Split layout: targets/x86_64-linux/lib has cudart, lib/ has cublas + cublasLt.
        let split_root = tmp.path().join("split_cuda12");
        touch_file(&split_root.join("targets/x86_64-linux/lib/libcudart.so"));
        touch_file(&split_root.join("targets/x86_64-linux/lib/libcudart.so.12"));
        touch_file(&split_root.join("lib/libcublas.so"));
        touch_file(&split_root.join("lib/libcublas.so.12"));
        touch_file(&split_root.join("lib/libcublasLt.so.12"));
        let split_libs = collect_cuda_lib_dirs(&split_root);
        assert_eq!(
            split_libs,
            vec![
                split_root.join("targets/x86_64-linux/lib"),
                split_root.join("lib"),
            ]
        );

        // Split link-time vs runtime layout: targets/x86_64-linux/lib has versioned .so.12,
        // while unversioned libcudart.so / libcublas.so symlinks live in lib/.
        let split_link_rt = tmp.path().join("split_link_vs_rt");
        touch_file(&split_link_rt.join("targets/x86_64-linux/lib/libcudart.so.12"));
        touch_file(&split_link_rt.join("targets/x86_64-linux/lib/libcublas.so.12"));
        touch_file(&split_link_rt.join("targets/x86_64-linux/lib/libcublasLt.so.12"));
        touch_file(&split_link_rt.join("lib/libcudart.so"));
        touch_file(&split_link_rt.join("lib/libcublas.so"));
        let split_link_rt_libs = collect_cuda_lib_dirs(&split_link_rt);
        assert_eq!(
            split_link_rt_libs,
            vec![
                split_link_rt.join("targets/x86_64-linux/lib"),
                split_link_rt.join("lib"),
            ]
        );
    }

    #[test]
    fn test_scan_cuda12_dirs_sorted_descending() {
        let tmp = TempDir::new("scan_cuda12");
        let opt = tmp.path().join("opt");
        fs::create_dir_all(opt.join("cuda-12")).expect("mkdir cuda-12");
        fs::create_dir_all(opt.join("cuda-12.4")).expect("mkdir cuda-12.4");
        fs::create_dir_all(opt.join("cuda-12.6")).expect("mkdir cuda-12.6");
        fs::create_dir_all(opt.join("cuda-12.10")).expect("mkdir cuda-12.10");
        fs::create_dir_all(opt.join("cuda-13.5")).expect("mkdir cuda-13.5");
        fs::create_dir_all(opt.join("cuda")).expect("mkdir cuda");

        let scanned = scan_cuda12_dirs(&opt);
        assert_eq!(
            scanned,
            vec![
                opt.join("cuda-12.10"),
                opt.join("cuda-12.6"),
                opt.join("cuda-12.4"),
                opt.join("cuda-12"),
            ]
        );
    }

    #[test]
    fn test_nvcc_env_derives_root_and_empty_nvcc_falls_back() {
        let tmp = TempDir::new("nvcc_env");
        let custom_cuda = tmp.path().join("custom_cuda12");
        let conda_cuda = tmp.path().join("conda_cuda12");
        make_complete_cuda_root(&custom_cuda, false);
        make_complete_cuda_root(&conda_cuda, true);

        let env = CudaDiscoveryEnv {
            nvcc: Some(custom_cuda.join("bin/nvcc").display().to_string()),
            cuda_home: None,
            cuda_path: Some(conda_cuda.display().to_string()),
            conda_prefix: None,
            path_dirs: Vec::new(),
            home: None,
            system_scan_parents: Vec::new(),
            fixed_fallbacks: Vec::new(),
        };
        let selected = select_cuda_toolkit(&env, true, |_| Some((12, 6)))
            .expect("NVCC env should derive custom_cuda root");
        assert_eq!(selected.root, custom_cuda);
        assert_eq!(selected.nvcc_bin, custom_cuda.join("bin/nvcc"));

        // Empty NVCC="" must fall back to CUDA_PATH rather than failing.
        let env_empty_nvcc = CudaDiscoveryEnv {
            nvcc: Some("   ".to_string()),
            cuda_home: None,
            cuda_path: Some(conda_cuda.display().to_string()),
            conda_prefix: None,
            path_dirs: Vec::new(),
            home: None,
            system_scan_parents: Vec::new(),
            fixed_fallbacks: Vec::new(),
        };
        let selected_fallback = select_cuda_toolkit(&env_empty_nvcc, true, |_| Some((12, 6)))
            .expect("empty NVCC should fall back to CUDA_PATH");
        assert_eq!(selected_fallback.root, conda_cuda);

        // Relative NVCC paths ("bin/nvcc" and "./nvcc") must resolve to a non-empty absolute root.
        let (rel_root, rel_nvcc) =
            resolve_nvcc_candidate_with_cwd("bin/nvcc", &[], Some(&custom_cuda))
                .expect("relative bin/nvcc should resolve");
        assert_eq!(rel_root, custom_cuda);
        assert!(!rel_root.as_os_str().is_empty());
        assert_eq!(rel_nvcc, custom_cuda.join("bin/nvcc"));

        let bin_dir = custom_cuda.join("bin");
        let (dot_root, dot_nvcc) = resolve_nvcc_candidate_with_cwd("./nvcc", &[], Some(&bin_dir))
            .expect("relative ./nvcc should resolve");
        assert_eq!(dot_root, custom_cuda);
        assert!(!dot_root.as_os_str().is_empty());
        assert_eq!(dot_nvcc, custom_cuda.join("bin/nvcc"));
    }

    #[test]
    fn test_ccbin_selection_checks_gcc_version_and_errors_on_unsupported() {
        let tmp = TempDir::new("ccbin");
        let root = tmp.path().join("cuda126");
        let conda_gxx = root.join("bin/x86_64-conda-linux-gnu-g++");
        let sys_bin = tmp.path().join("sysbin");
        let gxx_13 = sys_bin.join("g++-13");
        let gxx_15 = sys_bin.join("g++");
        touch_file(&conda_gxx);
        touch_file(&gxx_15);

        let mut gcc_versions = HashMap::new();
        gcc_versions.insert(conda_gxx.clone(), 13);
        gcc_versions.insert(gxx_15.clone(), 15);

        // CUDA 12.6 (max GCC 13) picks Conda's GCC 13 x86_64-conda-linux-gnu-g++.
        let sel = select_ccbin_with_sys_dirs(
            None,
            &root,
            Some((12, 6)),
            std::slice::from_ref(&sys_bin),
            &[],
            |p| gcc_versions.get(p).copied(),
        )
        .expect("should select conda gcc 13");
        assert_eq!(sel.compiler.as_deref(), Some(conda_gxx.as_path()));

        // If Conda g++ is GCC 14 (too new for CUDA 12.6) and system g++ is GCC 15, return actionable error.
        let mut too_new_versions = HashMap::new();
        too_new_versions.insert(conda_gxx.clone(), 14);
        too_new_versions.insert(gxx_15.clone(), 15);
        let err = select_ccbin_with_sys_dirs(
            None,
            &root,
            Some((12, 6)),
            std::slice::from_ref(&sys_bin),
            &[],
            |p| too_new_versions.get(p).copied(),
        )
        .expect_err("must reject GCC 14/15 for CUDA 12.6");
        assert!(err.contains("GCC <= 13"), "err={}", err);
        assert!(err.contains("x86_64-conda-linux-gnu-g++"), "err={}", err);
        assert!(err.contains("glibc 2.41+"), "err={}", err);

        // If no Conda g++ exists and system g++-13 is available, fall back to g++-13.
        let root_no_gxx = tmp.path().join("cuda126_no_gxx");
        fs::create_dir_all(root_no_gxx.join("bin")).expect("mkdir bin");
        touch_file(&gxx_13);
        too_new_versions.insert(gxx_13.clone(), 13);
        let sel_sys = select_ccbin_with_sys_dirs(
            None,
            &root_no_gxx,
            Some((12, 6)),
            std::slice::from_ref(&sys_bin),
            &[],
            |p| too_new_versions.get(p).copied(),
        )
        .expect("should fall back to g++-13");
        assert_eq!(sel_sys.compiler.as_deref(), Some(gxx_13.as_path()));

        // If no Conda g++ and no g++-13, only default g++ (GCC 15), return actionable error.
        fs::remove_file(&gxx_13).expect("remove g++-13");
        let err_default_only = select_ccbin_with_sys_dirs(
            None,
            &root_no_gxx,
            Some((12, 6)),
            std::slice::from_ref(&sys_bin),
            &[],
            |p| too_new_versions.get(p).copied(),
        )
        .expect_err("must reject default-only GCC 15 for CUDA 12.6");
        assert!(
            err_default_only.contains("GCC 15"),
            "err={}",
            err_default_only
        );
        assert!(
            err_default_only.contains("x86_64-conda-linux-gnu-g++"),
            "err={}",
            err_default_only
        );
    }
}

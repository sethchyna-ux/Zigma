// build.rs for zigma-core – compiles gRPC bindings, Zig SIMD kernels,
// macOS native Metal/MPS + FlashAttention-2 stage, and Linux native CUDA/cuBLAS stage.
use std::path::{Path, PathBuf};
use std::process::Command;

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
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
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
        build_native_cuda(&manifest_dir, &out_dir)?;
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
        let zig_os = match target_os {
            "macos" | "darwin" => "macos",
            "linux" => "linux",
            "windows" => "windows",
            other => other,
        };
        let zig_abi = match (zig_os, target_env) {
            ("linux", "gnu") => "-gnu",
            ("linux", "musl") => "-musl",
            ("windows", "gnu") => "-gnu",
            ("windows", "msvc") => "-msvc",
            _ => "",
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

fn nvcc_major_version(nvcc: &Path) -> Option<u32> {
    let output = Command::new(nvcc).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Matches "... release 12.6, V12.6.85" or "... release 13.5, V13.5.37"
    let idx = stdout.find("release ")?;
    let rest = &stdout[idx + "release ".len()..];
    let major_str = rest.split('.').next()?.trim();
    major_str.parse::<u32>().ok()
}

fn push_cuda_candidate(candidates: &mut Vec<PathBuf>, root: PathBuf) {
    if root.join("bin/nvcc").is_file() && !candidates.iter().any(|p| p == &root) {
        candidates.push(root);
    }
}

fn detect_cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(val) = std::env::var(var) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                return Some(p);
            }
        }
    }

    let mut candidates = Vec::new();

    if let Ok(conda_prefix) = std::env::var("CONDA_PREFIX") {
        push_cuda_candidate(&mut candidates, PathBuf::from(conda_prefix));
    }

    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            if dir.join("nvcc").is_file() {
                if let Some(root) = dir.parent() {
                    push_cuda_candidate(&mut candidates, root.to_path_buf());
                }
            }
        }
    }

    for fixed in [
        "/usr/local/cuda-12.6",
        "/usr/local/cuda-12",
        "/opt/cuda-12",
    ] {
        push_cuda_candidate(&mut candidates, PathBuf::from(fixed));
    }

    if let Ok(home) = std::env::var("HOME") {
        let home_dir = PathBuf::from(home);
        for conda_dir in ["anaconda3", "miniconda3", "mambaforge", "miniforge3"] {
            let envs_dir = home_dir.join(conda_dir).join("envs");
            if let Ok(entries) = std::fs::read_dir(&envs_dir) {
                let mut env_paths: Vec<PathBuf> =
                    entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
                env_paths.sort();
                for env_path in env_paths {
                    push_cuda_candidate(&mut candidates, env_path);
                }
            }
        }
    }

    for fixed in ["/opt/cuda", "/usr/local/cuda"] {
        push_cuda_candidate(&mut candidates, PathBuf::from(fixed));
    }

    if candidates.is_empty() {
        return ["/opt/cuda", "/usr/local/cuda"]
            .iter()
            .map(PathBuf::from)
            .find(|p| p.is_dir());
    }

    // Default gencode targets Pascal sm_61 / compute_61, which CUDA 13+ removed.
    // Unless ZIGMA_CUDA_GENCODE overrides the target, prefer a CUDA < 13 toolkit.
    if std::env::var_os("ZIGMA_CUDA_GENCODE").is_none() {
        if let Some(cuda12) = candidates
            .iter()
            .find(|root| nvcc_major_version(&root.join("bin/nvcc")).is_some_and(|v| v < 13))
        {
            return Some(cuda12.clone());
        }
    }

    candidates.into_iter().next()
}

fn build_native_cuda(
    manifest_dir: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let native_dir = manifest_dir.join("native");
    let cu_src = native_dir.join("cuda_stage.cu");
    if !cu_src.is_file() {
        return Err(format!("Missing native CUDA source {}", cu_src.display()).into());
    }

    let cuda_root = detect_cuda_root();

    let nvcc_bin = std::env::var("NVCC").unwrap_or_else(|_| {
        cuda_root
            .as_ref()
            .map(|r| r.join("bin/nvcc"))
            .filter(|p| p.is_file())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "nvcc".to_string())
    });

    let obj_out = out_dir.join("cuda_stage.o");
    let lib_out = out_dir.join("libzigma_native_cuda.a");

    let mut cmd = Command::new(&nvcc_bin);
    cmd.arg("-std=c++17")
        .arg("-O3")
        .arg("-Xcompiler")
        .arg("-fPIC")
        .arg(format!("-I{}", native_dir.display()));

    if let Ok(ccbin) = std::env::var("NVCC_CCBIN") {
        if !ccbin.trim().is_empty() {
            cmd.arg("-ccbin").arg(ccbin);
        }
    } else if let Some(ref root) = cuda_root {
        let conda_gxx = root.join("bin/x86_64-conda-linux-gnu-g++");
        let bundled_gxx = root.join("bin/g++");
        if conda_gxx.is_file() {
            cmd.arg("-ccbin").arg(conda_gxx);
        } else if bundled_gxx.is_file() {
            cmd.arg("-ccbin").arg(bundled_gxx);
        }
    }

    if let Some(ref root) = cuda_root {
        for inc_sub in ["include", "targets/x86_64-linux/include"] {
            let inc_dir = root.join(inc_sub);
            if inc_dir.is_dir() {
                cmd.arg(format!("-I{}", inc_dir.display()));
            }
        }
    }

    if let Ok(custom_gencode) = std::env::var("ZIGMA_CUDA_GENCODE") {
        for flag in custom_gencode.split_whitespace() {
            cmd.arg(flag);
        }
    } else {
        // Default targets Pascal sm_61 (GTX 1070 / 1080) natively PLUS PTX compute_61
        // so Turing/Ampere/Ada/Hopper GPUs JIT-compile seamlessly from the same binary.
        cmd.arg("-gencode=arch=compute_61,code=sm_61")
            .arg("-gencode=arch=compute_61,code=compute_61");
    }

    let output = cmd
        .arg("-c")
        .arg(&cu_src)
        .arg("-o")
        .arg(&obj_out)
        .output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "nvcc failed compiling native CUDA stage ({}):\nstdout: {stdout}\nstderr: {stderr}",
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
        return Err(format!("ar failed creating libzigma_native_cuda.a: {stderr}").into());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Some(root) = cuda_root {
        for sub in ["lib64", "lib", "targets/x86_64-linux/lib"] {
            let lib_dir = root.join(sub);
            if lib_dir.is_dir() {
                println!("cargo:rustc-link-search=native={}", lib_dir.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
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

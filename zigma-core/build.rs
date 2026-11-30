// build.rs for zigma-core – compiles gRPC bindings from protobuf and the Zig native SIMD kernel library.
use std::path::PathBuf;
use std::process::Command;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rustc-check-cfg=cfg(has_zig_kernels)");
    println!("cargo:rerun-if-changed=../proto/zgeneration.proto");
    println!("cargo:rerun-if-changed=zig/kernels.zig");
    println!("cargo:rerun-if-env-changed=ZIG");
    println!("cargo:rerun-if-env-changed=ZIGMA_DISABLE_ZIG");
    println!("cargo:rerun-if-env-changed=ZIGMA_ZIG_PORTABLE");

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["../proto/zgeneration.proto"], &["../proto"])?;

    if std::env::var_os("ZIGMA_DISABLE_ZIG").is_some_and(|v| v == "1") {
        return Ok(());
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR")?);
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

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let host_matches_target =
        target_arch == std::env::consts::ARCH && target_os == std::env::consts::OS;
    let portable = std::env::var_os("ZIGMA_ZIG_PORTABLE").is_some_and(|v| v == "1");

    if host_matches_target && !portable {
        cmd.arg("-mcpu=native");
    } else {
        let zig_arch = target_arch.as_str();
        let zig_os = match target_os.as_str() {
            "macos" | "darwin" => "macos",
            "linux" => "linux",
            "windows" => "windows",
            other => other,
        };
        let zig_abi = match (zig_os, target_env.as_str()) {
            ("linux", "gnu") => "-gnu",
            ("linux", "musl") => "-musl",
            ("windows", "gnu") => "-gnu",
            ("windows", "msvc") => "-msvc",
            _ => "",
        };
        cmd.arg("-target");
        cmd.arg(format!("{zig_arch}-{zig_os}{zig_abi}"));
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
            println!("cargo:warning=zig compiler not found; building zigma-core with pure-Rust CPU fallbacks");
        }
        Err(err) => {
            return Err(format!("failed to invoke `{zig_bin}`: {err}").into());
        }
    }

    Ok(())
}

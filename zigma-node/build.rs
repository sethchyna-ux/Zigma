// build.rs for zigma-node – propagates CUDA runtime rpaths to the final binary
// when built with `--features native-cuda`, since `cargo:rustc-link-arg` in
// library crates (`zigma-core`) does not propagate to downstream binaries.
//
// `zigma-core` (`links = "zigma_native"`) is the single source of truth for
// CUDA toolkit detection and emits `cargo:cuda_rpaths=<dirs>`, which Cargo
// exposes here as `DEP_ZIGMA_NATIVE_CUDA_RPATHS`.

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_ZIGMA_NATIVE_CUDA_RPATHS");

    if std::env::var_os("CARGO_FEATURE_NATIVE_CUDA").is_none() {
        return;
    }
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        return;
    }

    let Some(raw_rpaths) = std::env::var_os("DEP_ZIGMA_NATIVE_CUDA_RPATHS") else {
        return;
    };

    let dirs: Vec<std::path::PathBuf> = std::env::split_paths(&raw_rpaths)
        .filter(|dir| !dir.as_os_str().is_empty())
        .collect();
    if dirs.is_empty() {
        return;
    }

    if target_os == "linux" {
        // Use DT_RPATH (transitive) so `libcublas.so.12 -> libcublasLt.so.12`
        // resolves inside the selected CUDA 12 directory before `/etc/ld.so.conf.d`.
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
    }

    for dir in &dirs {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        if target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", dir.display());
        }
    }
}

// build.rs for zigma-node – propagates CUDA runtime rpaths to the final binary
// when built with `--features native-cuda`, since `cargo:rustc-link-arg` in
// library crates (`zigma-core`) does not propagate to downstream binaries.
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=ZIGMA_CUDA_GENCODE");

    if std::env::var_os("CARGO_FEATURE_NATIVE_CUDA").is_none() {
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        return;
    }

    if let Some(root) = detect_cuda_root() {
        for sub in ["lib64", "lib", "targets/x86_64-linux/lib"] {
            let lib_dir = root.join(sub);
            if lib_dir.is_dir() {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            }
        }
    }
}

fn nvcc_major_version(nvcc: &Path) -> Option<u32> {
    let output = Command::new(nvcc).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let idx = stdout.find("release ")?;
    let rest = &stdout[idx + "release ".len()..];
    rest.split('.').next()?.trim().parse::<u32>().ok()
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
    for fixed in ["/usr/local/cuda-12.6", "/usr/local/cuda-12", "/opt/cuda-12"] {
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

use std::path::{Path, PathBuf};
use std::process::Command;

fn git_output(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn resolve_git_dir() -> Option<PathBuf> {
    let dot_git = Path::new("../.git");
    if dot_git.is_dir() {
        return Some(dot_git.to_path_buf());
    }
    if dot_git.is_file() {
        let content = std::fs::read_to_string(dot_git).ok()?;
        let raw = content.trim().strip_prefix("gitdir:")?.trim();
        let path = PathBuf::from(raw);
        return Some(if path.is_absolute() {
            path
        } else {
            Path::new("..").join(path)
        });
    }
    None
}

fn emit_cuda_rpaths() {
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

fn main() {
    emit_cuda_rpaths();

    if let Some(git_dir) = resolve_git_dir() {
        let head_path = git_dir.join("HEAD");
        if head_path.exists() {
            println!("cargo:rerun-if-changed={}", head_path.display());
        }
        if let Ok(head) = std::fs::read_to_string(&head_path) {
            if let Some(ref_path) = head.trim().strip_prefix("ref: ") {
                let full_ref = git_dir.join(ref_path);
                if full_ref.exists() {
                    println!("cargo:rerun-if-changed={}", full_ref.display());
                } else {
                    let common_dir = git_dir
                        .join("commondir")
                        .exists()
                        .then(|| std::fs::read_to_string(git_dir.join("commondir")).ok())
                        .flatten()
                        .map(|s| git_dir.join(s.trim()));
                    if let Some(common) = common_dir {
                        let common_ref = common.join(ref_path);
                        if common_ref.exists() {
                            println!("cargo:rerun-if-changed={}", common_ref.display());
                        }
                    }
                }
            }
        }
    }

    let sha = git_output(&["rev-parse", "--short=7", "HEAD"]).unwrap_or_else(|| "dev".into());
    let dirty =
        git_output(&["status", "--porcelain"]).is_some_and(|status| !status.trim().is_empty());
    let full_sha = if dirty && sha != "dev" {
        format!("{sha}-dirty")
    } else {
        sha
    };
    let build_date = git_output(&["show", "-s", "--format=%cs", "HEAD"])
        .unwrap_or_else(|| "unknown-date".into());
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into());

    println!("cargo:rustc-env=ZIGMA_GIT_SHA={full_sha}");
    println!("cargo:rustc-env=ZIGMA_BUILD_DATE={build_date}");
    println!("cargo:rustc-env=ZIGMA_BUILD_PROFILE={profile}");
}

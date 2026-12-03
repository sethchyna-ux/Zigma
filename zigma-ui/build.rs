use std::path::Path;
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

fn main() {
    println!("cargo:rerun-if-changed=../.git/HEAD");
    if let Ok(head) = std::fs::read_to_string("../.git/HEAD") {
        if let Some(ref_path) = head.trim().strip_prefix("ref: ") {
            let full_ref = Path::new("../.git").join(ref_path);
            if full_ref.exists() {
                println!("cargo:rerun-if-changed={}", full_ref.display());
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

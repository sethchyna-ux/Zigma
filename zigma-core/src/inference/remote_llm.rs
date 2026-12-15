//! Remote worker LLM text inference offload over gRPC (`GenerateTextStream` / `GenerateText`),
//! with automatic CPU-only Zigma checkpoint → `Q8_0` GGUF caching and Android USB ADB auto-staging
//! (e.g., Pixel 10 Pro running `com.zigma.node` over `http://127.0.0.1:50052`).

use crate::inference::model_exporter::{
    export_checkpoint_to_model, ExportFormat, ModelExportRequest,
};
use crate::training::{CheckpointManager, DistributedCoordinatorClient, DistributedError};
use crate::zgeneration::GenerateTextRequest;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Parameters for offloading text LLM generation to a remote Zigma worker node over gRPC.
#[derive(Debug, Clone)]
pub struct RemoteLlmParams {
    pub endpoint: String,
    pub model_or_checkpoint_path: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_sequence: Option<String>,
    pub repeat_penalty: f32,
    pub adb_auto_stage: bool,
}

/// Completed remote text generation outcome and telemetry from the worker node.
#[derive(Debug, Clone)]
pub struct RemoteLlmOutcome {
    pub text: String,
    pub tokens_generated: u32,
    pub ttft_ms: f64,
    pub tok_per_sec: f64,
    pub node_id: String,
    pub worker_backend: String,
    pub device_label: String,
    pub model_label: String,
    pub stop_reason: Option<String>,
    pub remote_model_name: String,
    pub staged_via_adb: bool,
}

/// Local model & optional tokenizer files prepared for execution on a remote worker.
#[derive(Debug, Clone)]
pub struct PreparedRemoteArtifacts {
    pub local_model_file: PathBuf,
    pub remote_model_name: String,
    pub local_tokenizer_file: Option<PathBuf>,
    pub remote_tokenizer_name: Option<String>,
    pub exported_from_checkpoint: bool,
}

fn sanitize_slug(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "zigma_model".to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_safe_remote_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Failed opening {} for hashing: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)
        .map_err(|e| format!("Failed hashing {}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn is_gguf_or_safetensors(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("safetensors")
        })
}

fn scan_dir_for_matching_tokenizer(
    dir: &Path,
    expected_sha: &str,
    depth: usize,
) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth > 0 {
                subdirs.push(path);
            }
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".json")
            || name == "checkpoint.json"
            || name.ends_with(".meta.json")
            || name.ends_with(".dataset.json")
        {
            continue;
        }
        if let Ok(actual) = sha256_file_hex(&path) {
            if actual == expected_sha {
                return Some(path);
            }
        }
    }
    for sub in subdirs {
        if let Some(found) = scan_dir_for_matching_tokenizer(&sub, expected_sha, depth - 1) {
            return Some(found);
        }
    }
    None
}

fn discover_checkpoint_tokenizer_json(
    ckpt_dir: &Path,
    dataset_path: Option<&str>,
    expected_sha: Option<&str>,
) -> Option<PathBuf> {
    let expected = expected_sha?.trim();
    if expected.is_empty() {
        return None;
    }

    let mut search_roots: Vec<(PathBuf, usize)> = Vec::new();
    search_roots.push((ckpt_dir.to_path_buf(), 0));
    if let Some(parent) = ckpt_dir.parent() {
        search_roots.push((parent.to_path_buf(), 0));
    }
    if let Some(ds) = dataset_path {
        let ds_path = Path::new(ds);
        if let Some(ds_parent) = ds_path.parent() {
            if ds_parent.is_dir() {
                search_roots.push((ds_parent.to_path_buf(), 0));
            }
        }
    }
    let data_root = PathBuf::from("data");
    if data_root.is_dir() {
        search_roots.push((data_root, 2));
    }
    let models_root = PathBuf::from("models");
    if models_root.is_dir() {
        search_roots.push((models_root, 2));
    }

    for (root, depth) in search_roots {
        if let Some(found) = scan_dir_for_matching_tokenizer(&root, expected, depth) {
            return Some(found);
        }
    }
    None
}

fn resolve_concrete_checkpoint_dir(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        let is_ckpt_file =
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "checkpoint.json")
                || path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("zbin") || e.eq_ignore_ascii_case("zigma")
                });
        if is_ckpt_file {
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("zigma"))
            {
                return Ok(path.to_path_buf());
            }
            return path
                .parent()
                .map(Path::to_path_buf)
                .ok_or_else(|| format!("Checkpoint file has no parent dir: {}", path.display()));
        }
    }
    if path.join("checkpoint.json").is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let mgr = CheckpointManager::new(path)
            .map_err(|e| format!("Failed opening checkpoint dir {}: {e}", path.display()))?;
        return mgr
            .latest_dir()
            .map_err(|e| format!("Failed scanning checkpoint dir {}: {e}", path.display()))?
            .ok_or_else(|| format!("No checkpoints found in {}", path.display()));
    }
    Err(format!(
        "Model or checkpoint path does not exist: {}",
        path.display()
    ))
}

fn copy_if_different(src: &Path, dst: &Path) -> Result<(), String> {
    let src_len = std::fs::metadata(src)
        .map_err(|e| format!("Failed reading metadata for {}: {e}", src.display()))?
        .len();
    let needs_copy = std::fs::metadata(dst)
        .map(|m| m.len() != src_len)
        .unwrap_or(true);
    if needs_copy {
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed creating remote model cache dir {}: {e}",
                    parent.display()
                )
            })?;
        }
        std::fs::copy(src, dst)
            .map_err(|e| format!("Failed caching {} to {}: {e}", src.display(), dst.display()))?;
    }
    Ok(())
}

/// Prepares local model/tokenizer artifacts for remote worker execution, exporting Zigma
/// checkpoints on CPU to a cached `Q8_0` GGUF inside `.zigma/remote_models/` when needed.
pub fn prepare_remote_llm_artifacts(
    path: &Path,
    explicit_tokenizer: Option<&Path>,
    on_status: impl FnMut(&str),
) -> Result<PreparedRemoteArtifacts, String> {
    prepare_remote_llm_artifacts_in_dir(
        path,
        explicit_tokenizer,
        Path::new(".zigma/remote_models"),
        on_status,
    )
}

/// Same as [`prepare_remote_llm_artifacts`], with an explicit cache directory (useful for tests).
pub fn prepare_remote_llm_artifacts_in_dir(
    path: &Path,
    explicit_tokenizer: Option<&Path>,
    cache_dir: &Path,
    mut on_status: impl FnMut(&str),
) -> Result<PreparedRemoteArtifacts, String> {
    // Case A: standalone .gguf or .safetensors file (local or already on worker).
    if is_gguf_or_safetensors(path) {
        let remote_model_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("Invalid model filename: {}", path.display()))?
            .to_string();
        let model_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_slug)
            .unwrap_or_else(|| "model".to_string());

        let resolved_tok = if let Some(tok) = explicit_tokenizer {
            if tok.is_file() {
                Some(tok.to_path_buf())
            } else {
                return Err(format!("Tokenizer file not found: {}", tok.display()));
            }
        } else if let Some(parent) = path.parent() {
            let mut candidates = Vec::new();
            candidates.push(parent.join(format!("{model_stem}_tokenizer.json")));
            if remote_model_name.to_ascii_lowercase().contains("cora_qwen") {
                candidates.push(parent.join("cora_qwen_tokenizer.json"));
            }
            candidates.push(parent.join("tokenizer.json"));
            candidates.into_iter().find(|c| c.is_file())
        } else {
            None
        };

        let (local_tokenizer_file, remote_tokenizer_name) = if let Some(tok_path) = resolved_tok {
            let file_name = tok_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("tokenizer.json")
                .to_string();
            if file_name.eq_ignore_ascii_case("tokenizer.json") {
                let unique_name = format!("{model_stem}_tokenizer.json");
                let cached_tok = cache_dir.join(&unique_name);
                copy_if_different(&tok_path, &cached_tok)?;
                (Some(cached_tok), Some(unique_name))
            } else {
                (Some(tok_path), Some(file_name))
            }
        } else {
            (None, None)
        };

        return Ok(PreparedRemoteArtifacts {
            local_model_file: path.to_path_buf(),
            remote_model_name,
            local_tokenizer_file,
            remote_tokenizer_name,
            exported_from_checkpoint: false,
        });
    }

    // Case B: Zigma training checkpoint directory / checkpoint.json -> cached CPU Q8_0 GGUF.
    let ckpt_dir = resolve_concrete_checkpoint_dir(path)?;
    let meta = CheckpointManager::load_metadata(&ckpt_dir).map_err(|e| {
        format!(
            "Failed reading checkpoint metadata from {}: {e}",
            ckpt_dir.display()
        )
    })?;

    let run_slug = ckpt_dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(sanitize_slug)
        .unwrap_or_else(|| "zigma_ckpt".to_string());
    let short_sha = meta
        .tensors_sha256
        .as_deref()
        .map(|s| s.trim_start_matches("sha256:"))
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(8).collect::<String>())
        .unwrap_or_else(|| "nosha".to_string());
    let slug = format!("{run_slug}_step_{:08}_{short_sha}", meta.step);

    std::fs::create_dir_all(cache_dir).map_err(|e| {
        format!(
            "Failed creating remote model cache dir {}: {e}",
            cache_dir.display()
        )
    })?;

    let resolved_tok = if let Some(tok) = explicit_tokenizer {
        if !tok.is_file() {
            return Err(format!("Tokenizer file not found: {}", tok.display()));
        }
        Some(tok.to_path_buf())
    } else {
        discover_checkpoint_tokenizer_json(
            &ckpt_dir,
            meta.dataset_path.as_deref(),
            meta.trainer
                .as_ref()
                .and_then(|t| t.tokenizer_sha256.as_deref()),
        )
    };

    let (local_tokenizer_file, remote_tokenizer_name) = if let Some(ref tok_src) = resolved_tok {
        let tok_name = format!("{slug}_tokenizer.json");
        let cached_tok = cache_dir.join(&tok_name);
        copy_if_different(tok_src, &cached_tok)?;
        (Some(cached_tok), Some(tok_name))
    } else {
        (None, None)
    };

    let remote_model_name = format!("{slug}_q8_0.gguf");
    let cached_gguf = cache_dir.join(&remote_model_name);
    let cache_valid = std::fs::metadata(&cached_gguf)
        .map(|m| m.len() > 0)
        .unwrap_or(false);

    if !cache_valid {
        on_status(&format!(
            "Exporting checkpoint step {} to Q8_0 GGUF for remote worker (CPU)...",
            meta.step
        ));
        export_checkpoint_to_model(&ModelExportRequest {
            checkpoint_path: ckpt_dir,
            output_path: cached_gguf.clone(),
            model_name: slug,
            format: ExportFormat::GgufQ8_0,
            tokenizer_path: resolved_tok,
            overwrite: true,
        })?;
    } else {
        on_status(&format!(
            "Using cached Q8_0 GGUF ({remote_model_name}) for remote worker..."
        ));
    }

    Ok(PreparedRemoteArtifacts {
        local_model_file: cached_gguf,
        remote_model_name,
        local_tokenizer_file,
        remote_tokenizer_name,
        exported_from_checkpoint: true,
    })
}

#[cfg(not(target_os = "android"))]
fn parse_endpoint_host_port(endpoint: &str) -> Option<(String, u16)> {
    let stripped = endpoint
        .trim()
        .strip_prefix("http://")
        .or_else(|| endpoint.trim().strip_prefix("https://"))
        .unwrap_or(endpoint.trim());
    let authority = stripped.split('/').next()?;
    let (host, port_str) = authority.rsplit_once(':')?;
    let port = port_str.parse::<u16>().ok()?;
    Some((host.to_ascii_lowercase(), port))
}

#[cfg(not(target_os = "android"))]
fn detect_usb_adb_device() -> Option<String> {
    let output = std::process::Command::new("adb")
        .args(["devices", "-l"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut fallback: Option<String> = None;
    for line in stdout.lines().skip(1) {
        let mut parts = line.split_whitespace();
        let Some(serial) = parts.next() else {
            continue;
        };
        let Some(state) = parts.next() else {
            continue;
        };
        if state != "device" {
            continue;
        }
        let rest = line;
        if rest.contains("usb:") {
            return Some(serial.to_string());
        }
        if fallback.is_none() {
            fallback = Some(serial.to_string());
        }
    }
    fallback
}

#[cfg(not(target_os = "android"))]
fn ensure_adb_forward_if_localhost(endpoint: &str) -> Result<Option<String>, String> {
    let Some((host, port)) = parse_endpoint_host_port(endpoint) else {
        return Ok(None);
    };
    if (host == "127.0.0.1" || host == "localhost") && port != 50051 {
        let Some(serial) = detect_usb_adb_device() else {
            return Ok(None);
        };
        let out = std::process::Command::new("adb")
            .args([
                "-s",
                &serial,
                "forward",
                &format!("tcp:{port}"),
                "tcp:50051",
            ])
            .output()
            .map_err(|e| format!("Failed running adb forward for {serial}: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "adb forward tcp:{port} -> tcp:50051 failed on {serial}: {}",
                stderr.trim()
            ));
        }
        return Ok(Some(serial));
    }
    Ok(None)
}

#[cfg(not(target_os = "android"))]
fn stage_file_to_android_app(
    serial: Option<&str>,
    local_path: &Path,
    remote_file_name: &str,
) -> Result<bool, String> {
    if !is_safe_remote_filename(remote_file_name) {
        return Err(format!(
            "Refusing to stage unsafe remote filename '{remote_file_name}'"
        ));
    }
    if !local_path.is_file() {
        return Err(format!(
            "Local artifact not found for Android staging: {}",
            local_path.display()
        ));
    }
    let local_len = std::fs::metadata(local_path)
        .map_err(|e| format!("Failed stating {}: {e}", local_path.display()))?
        .len();

    let mut check_cmd = std::process::Command::new("adb");
    if let Some(s) = serial {
        check_cmd.args(["-s", s]);
    }
    check_cmd.args([
        "shell",
        &format!(
            "run-as com.zigma.node sh -c 'wc -c < files/models/{remote_file_name} 2>/dev/null'"
        ),
    ]);
    if let Ok(out) = check_cmd.output() {
        if out.status.success() {
            let remote_len = String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<u64>()
                .ok();
            if remote_len == Some(local_len) {
                return Ok(false);
            }
        }
    }

    let mut push_cmd = std::process::Command::new("adb");
    if let Some(s) = serial {
        push_cmd.args(["-s", s]);
    }
    push_cmd
        .args([
            "shell",
            &format!(
                "run-as com.zigma.node sh -c 'mkdir -p files/models && cat > files/models/{remote_file_name}.tmp && mv files/models/{remote_file_name}.tmp files/models/{remote_file_name}'"
            ),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    let mut child = push_cmd
        .spawn()
        .map_err(|e| format!("Failed spawning adb stage process: {e}"))?;

    let copy_res = (|| -> Result<(), String> {
        let mut src = std::fs::File::open(local_path)
            .map_err(|e| format!("Failed opening {}: {e}", local_path.display()))?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed taking stdin pipe for adb staging".to_string())?;
        std::io::copy(&mut src, &mut stdin).map_err(|e| {
            format!(
                "Failed streaming {} to Pixel via adb: {e}",
                local_path.display()
            )
        })?;
        drop(stdin);
        Ok(())
    })();

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting on adb staging process: {e}"))?;
    copy_res?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "Failed staging '{remote_file_name}' into com.zigma.node files/models: {} {}",
            stderr.trim(),
            stdout.trim()
        ));
    }
    Ok(true)
}

/// Offloads text LLM generation to a remote Zigma worker node over gRPC (`GenerateTextStream`),
/// auto-exporting Zigma checkpoints on CPU and auto-staging artifacts over USB ADB when targeting
/// an Android node (such as Pixel 10 Pro at `http://127.0.0.1:50052`).
pub async fn run_remote_llm_generation<S, F>(
    params: &RemoteLlmParams,
    mut on_status: S,
    mut on_token: F,
) -> Result<RemoteLlmOutcome, String>
where
    S: FnMut(&str),
    F: FnMut(&str),
{
    let endpoint = params.endpoint.trim();
    if endpoint.is_empty() {
        return Err("Remote inference worker endpoint is empty".to_string());
    }

    let artifacts = prepare_remote_llm_artifacts(
        &params.model_or_checkpoint_path,
        params.tokenizer_path.as_deref(),
        &mut on_status,
    )?;

    #[cfg(not(target_os = "android"))]
    let adb_serial = if params.adb_auto_stage {
        ensure_adb_forward_if_localhost(endpoint)?
    } else {
        None
    };

    on_status(&format!("Connecting to remote worker {endpoint}..."));
    let mut client = DistributedCoordinatorClient::connect(endpoint)
        .await
        .map_err(|e| format!("Failed connecting to remote worker {endpoint}: {e}"))?;
    let probe = client
        .probe_worker()
        .await
        .map_err(|e| format!("Remote worker probe failed on {endpoint}: {e}"))?;

    let mut staged_via_adb = false;
    #[cfg(not(target_os = "android"))]
    if params.adb_auto_stage {
        let is_android_worker = probe.gpu_arch.to_ascii_lowercase().contains("android")
            || probe.node_id.to_ascii_lowercase().contains("android")
            || adb_serial.is_some();
        if is_android_worker {
            let serial = adb_serial.or_else(detect_usb_adb_device);
            if serial.is_some() && artifacts.local_model_file.is_file() {
                let model_size_mb = std::fs::metadata(&artifacts.local_model_file)
                    .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                    .unwrap_or(0.0);
                on_status(&format!(
                    "Checking/staging {} ({:.1} MiB) on {} via USB ADB...",
                    artifacts.remote_model_name, model_size_mb, probe.node_id
                ));
                let pushed_model = stage_file_to_android_app(
                    serial.as_deref(),
                    &artifacts.local_model_file,
                    &artifacts.remote_model_name,
                )?;
                let mut pushed_tok = false;
                if let (Some(ref tok_local), Some(ref tok_remote)) = (
                    &artifacts.local_tokenizer_file,
                    &artifacts.remote_tokenizer_name,
                ) {
                    pushed_tok =
                        stage_file_to_android_app(serial.as_deref(), tok_local, tok_remote)?;
                }
                staged_via_adb = pushed_model || pushed_tok;
                if staged_via_adb {
                    on_status(&format!(
                        "Staged artifacts onto {} (files/models/{})",
                        probe.node_id, artifacts.remote_model_name
                    ));
                }
            }
        }
    }

    on_status(&format!(
        "Streaming '{}' on {} ({})...",
        artifacts.remote_model_name, probe.node_id, probe.backend
    ));

    let req = GenerateTextRequest {
        model_path: artifacts.remote_model_name.clone(),
        tokenizer_path: artifacts.remote_tokenizer_name.clone().unwrap_or_default(),
        prompt: params.prompt.clone(),
        system_prompt: params.system_prompt.clone().unwrap_or_default(),
        max_new_tokens: params.max_new_tokens.clamp(1, 2048) as u32,
        temperature: params.temperature,
        top_k: params.top_k as u32,
        top_p: params.top_p,
        seed: params.seed,
        stop_sequence: params.stop_sequence.clone().unwrap_or_default(),
        repeat_penalty: params.repeat_penalty,
        repeat_last_n: 64,
    };

    match client.generate_text_stream(req.clone()).await {
        Ok(mut stream) => {
            let mut full_text = String::new();
            let mut tokens_generated = 0u32;
            let mut ttft_ms = 0.0f64;
            let mut tok_per_sec = 0.0f64;
            let mut device_label = probe.backend.clone();
            let mut model_label = artifacts.remote_model_name.clone();
            let mut stop_reason = None;

            while let Some(ev) = stream
                .message()
                .await
                .map_err(|e| format!("Remote GenerateTextStream error on {endpoint}: {e}"))?
            {
                if !ev.token.is_empty() {
                    full_text.push_str(&ev.token);
                    on_token(&ev.token);
                }
                if ev.done {
                    tokens_generated = ev.tokens_generated;
                    ttft_ms = ev.ttft_ms;
                    tok_per_sec = ev.tok_per_sec;
                    if !ev.device_label.is_empty() {
                        device_label = ev.device_label;
                    }
                    if !ev.model_label.is_empty() {
                        model_label = ev.model_label;
                    }
                    if !ev.stop_reason.is_empty() {
                        stop_reason = Some(ev.stop_reason);
                    }
                    break;
                }
            }

            Ok(RemoteLlmOutcome {
                text: full_text,
                tokens_generated,
                ttft_ms,
                tok_per_sec,
                node_id: probe.node_id,
                worker_backend: probe.backend,
                device_label,
                model_label,
                stop_reason,
                remote_model_name: artifacts.remote_model_name,
                staged_via_adb,
            })
        }
        Err(DistributedError::Status(status)) if status.code() == tonic::Code::Unimplemented => {
            let resp = client
                .generate_text(req)
                .await
                .map_err(|e| format!("Remote GenerateText fallback failed on {endpoint}: {e}"))?;
            if !resp.text.is_empty() {
                on_token(&resp.text);
            }
            Ok(RemoteLlmOutcome {
                text: resp.text,
                tokens_generated: resp.tokens_generated,
                ttft_ms: resp.ttft_ms,
                tok_per_sec: resp.tok_per_sec,
                node_id: probe.node_id,
                worker_backend: probe.backend,
                device_label: resp.device_label,
                model_label: resp.model_label,
                stop_reason: (!resp.stop_reason.is_empty()).then_some(resp.stop_reason),
                remote_model_name: artifacts.remote_model_name,
                staged_via_adb,
            })
        }
        Err(err) => Err(format!(
            "Remote GenerateTextStream RPC failed on {endpoint}: {err}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{
        CheckpointManager, DistributedTrainingServiceServer, DistributedTrainingWorkerService,
        TrainerConfig, TrainingCheckpoint, TransformerConfig, TransformerLm,
    };
    use std::collections::HashMap;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tonic::transport::Server;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("zigma_remote_llm_{tag}_{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn prepare_remote_artifacts_exports_zigma_checkpoint_and_discovers_tokenizer() {
        let root = temp_test_dir("prep");
        let run_dir = root.join("tiny_run");
        let cache_dir = root.join("cache");
        let tok_path = run_dir.join("custom_tok.json");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(&tok_path, r#"{"version":"1.0","model":{"type":"BPE"}}"#).unwrap();
        let tok_sha = sha256_file_hex(&tok_path).unwrap();

        let cfg = TransformerConfig::micro_config();
        let lm = TransformerLm::new_seeded(cfg.clone(), 17);
        let mut ckpt = TrainingCheckpoint {
            resume: Default::default(),
            step: 12,
            epoch: 0,
            loss: 2.5,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: cfg,
            weights: lm.export_weights(),
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-13T00:00:00Z".into(),
        };
        ckpt.resume.trainer = Some(TrainerConfig {
            tokenizer_sha256: Some(tok_sha),
            ..Default::default()
        });
        let mgr = CheckpointManager::new(&run_dir).unwrap();
        let ckpt_dir = mgr.save(&ckpt).unwrap();

        let mut statuses = Vec::new();
        let first = prepare_remote_llm_artifacts_in_dir(&ckpt_dir, None, &cache_dir, |s| {
            statuses.push(s.to_string());
        })
        .expect("first export must succeed");
        assert!(first.exported_from_checkpoint);
        assert!(first.local_model_file.is_file());
        assert!(first.remote_model_name.ends_with("_q8_0.gguf"));
        assert!(first
            .local_tokenizer_file
            .as_ref()
            .is_some_and(|p| p.is_file()));
        assert!(first
            .remote_tokenizer_name
            .as_deref()
            .is_some_and(|n| n.ends_with("_tokenizer.json")));

        let mut second_statuses = Vec::new();
        let second = prepare_remote_llm_artifacts_in_dir(&ckpt_dir, None, &cache_dir, |s| {
            second_statuses.push(s.to_string());
        })
        .expect("cached export must succeed");
        assert_eq!(first.local_model_file, second.local_model_file);
        assert!(second_statuses
            .iter()
            .any(|s| s.contains("Using cached Q8_0 GGUF")));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn remote_llm_streams_from_loopback_worker_service() {
        let root = temp_test_dir("loopback");
        let run_dir = root.join("micro_run");
        let models_dir = root.join("worker_models");
        std::fs::create_dir_all(&models_dir).unwrap();

        let cfg = TransformerConfig::micro_config();
        let lm = TransformerLm::new_seeded(cfg.clone(), 9);
        let ckpt = TrainingCheckpoint {
            resume: Default::default(),
            step: 4,
            epoch: 0,
            loss: 3.1,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: cfg,
            weights: lm.export_weights(),
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-13T00:00:00Z".into(),
        };
        let mgr = CheckpointManager::new(&run_dir).unwrap();
        let ckpt_dir = mgr.save(&ckpt).unwrap();

        // Export directly into worker's allowed models dir with embedded vocab tokens
        let gguf_path = models_dir.join("micro_test_q8_0.gguf");
        export_checkpoint_to_model(&ModelExportRequest {
            checkpoint_path: ckpt_dir,
            output_path: gguf_path.clone(),
            model_name: "micro-test".into(),
            format: ExportFormat::GgufQ8_0,
            tokenizer_path: None,
            overwrite: true,
        })
        .unwrap();

        // Write a tiny valid HF WordLevel tokenizer matching micro_config vocab_size=128
        let mut vocab_map = serde_json::Map::new();
        for i in 0..128usize {
            let tok = match i {
                0 => "<unk>".to_string(),
                1 => "hello".to_string(),
                2 => "world".to_string(),
                _ => format!("t{i}"),
            };
            vocab_map.insert(tok, serde_json::Value::Number(i.into()));
        }
        let hf_tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab_map,
                "unk_token": "<unk>"
            }
        });
        let tok_path = models_dir.join("micro_test_q8_0_tokenizer.json");
        std::fs::write(&tok_path, serde_json::to_vec(&hf_tok_json).unwrap()).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = tonic::transport::server::TcpIncoming::from(listener);

        let worker = DistributedTrainingWorkerService::new("test-pixel-node")
            .with_allowed_model_dirs(vec![models_dir.clone()]);
        let server_handle = tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(DistributedTrainingServiceServer::new(worker))
                .serve_with_incoming(incoming)
                .await;
        });

        let mut streamed_pieces = Vec::new();
        let outcome = run_remote_llm_generation(
            &RemoteLlmParams {
                endpoint: format!("http://{addr}"),
                model_or_checkpoint_path: gguf_path,
                tokenizer_path: Some(tok_path),
                prompt: "hello world".into(),
                system_prompt: None,
                max_new_tokens: 16,
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                seed: 42,
                stop_sequence: None,
                repeat_penalty: 1.12,
                adb_auto_stage: false,
            },
            |_| {},
            |piece| streamed_pieces.push(piece.to_string()),
        )
        .await
        .expect("remote loopback generation must succeed");

        assert_eq!(outcome.node_id, "test-pixel-node");
        assert!(outcome.tokens_generated > 0);
        assert!(outcome.ttft_ms >= 0.0);
        assert!(!streamed_pieces.is_empty());

        server_handle.abort();
        let _ = std::fs::remove_dir_all(&root);
    }
}

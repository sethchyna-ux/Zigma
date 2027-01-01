const MAX_WORKER_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_VAE_DECODE_LATENT_SIDE: u32 = 512;

pub(super) fn validate_vae_decode_payload(
    latent_height: u32,
    latent_width: u32,
    latent_f32: &[u8],
) -> Result<(), tonic::Status> {
    if latent_height == 0
        || latent_width == 0
        || latent_height > MAX_VAE_DECODE_LATENT_SIDE
        || latent_width > MAX_VAE_DECODE_LATENT_SIDE
    {
        return Err(tonic::Status::invalid_argument(format!(
            "VAE decode latent dimensions must be in 1..={MAX_VAE_DECODE_LATENT_SIDE}, got {latent_height}x{latent_width}"
        )));
    }
    let expected_len = (latent_height as usize)
        .checked_mul(latent_width as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| tonic::Status::invalid_argument("VAE decode latent size overflow"))?;
    if latent_f32.len() != expected_len {
        return Err(tonic::Status::invalid_argument(format!(
            "VAE decode latent payload has {} bytes; expected {expected_len}",
            latent_f32.len()
        )));
    }
    Ok(())
}

pub enum DiffusionBackend {
    Candle {
        unet: Box<crate::inference::sdxl_unet::SdxlUNet2D>,
        neg_emb: candle::Tensor,
        neg_pooled: Option<candle::Tensor>,
        time_ids: Option<candle::Tensor>,
        device: candle::Device,
        dtype: candle::DType,
    },
    CudaPythonHelper {
        child: std::process::Child,
        stdin: std::process::ChildStdin,
        stdout: std::process::ChildStdout,
    },
}

pub struct DiffusionWorkerSession {
    pub session_id: String,
    pub backend: DiffusionBackend,
    pub device_label: String,
}

impl Drop for DiffusionWorkerSession {
    fn drop(&mut self) {
        if let DiffusionBackend::CudaPythonHelper { child, stdin, .. } = &mut self.backend {
            let _ = write_worker_frame(stdin, b"QUIT");
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn write_worker_frame<W: std::io::Write>(w: &mut W, payload: &[u8]) -> std::io::Result<()> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "worker frame payload exceeds u32 length",
        )
    })?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

pub(super) fn read_worker_frame<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    r.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header) as usize;
    if len > MAX_WORKER_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("worker frame length {len} exceeds maximum {MAX_WORKER_FRAME_BYTES}"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

struct ChildKillGuard(Option<std::process::Child>);

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn try_spawn_cuda_unet_helper(
    model_path: &std::path::Path,
    lora_path: Option<&std::path::Path>,
    lora_scale: f32,
    neg_emb_f32: &[u8],
) -> Option<(DiffusionBackend, String)> {
    let mut script_candidates = Vec::new();
    if let Some(env_script) = std::env::var_os("ZIGMA_CUDA_HELPER_SCRIPT") {
        script_candidates.push(std::path::PathBuf::from(env_script));
    }
    script_candidates.push(std::path::PathBuf::from("scripts/cuda_unet_worker.py"));
    let script = script_candidates.into_iter().find(|p| p.is_file())?;

    let mut python_candidates = Vec::new();
    if let Some(env_py) = std::env::var_os("ZIGMA_CUDA_PYTHON") {
        python_candidates.push(std::path::PathBuf::from(env_py));
    }
    python_candidates.push(std::path::PathBuf::from("python3"));
    let python = python_candidates
        .into_iter()
        .find(|p| p.as_os_str() == "python3" || p.is_file())?;

    let child = std::process::Command::new(python)
        .arg("-u")
        .arg(script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .ok()?;
    // RAII guard kills + reaps the Python subprocess on ANY early `?` / error return.
    let mut child_guard = ChildKillGuard(Some(child));

    let mut stdin = child_guard.0.as_mut()?.stdin.take()?;
    let mut stdout = child_guard.0.as_mut()?.stdout.take()?;
    let lora_str = lora_path
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    if write_worker_frame(&mut stdin, b"INIT").is_err()
        || write_worker_frame(&mut stdin, model_path.to_string_lossy().as_bytes()).is_err()
        || write_worker_frame(&mut stdin, lora_str.as_bytes()).is_err()
        || write_worker_frame(&mut stdin, &lora_scale.to_le_bytes()).is_err()
        || write_worker_frame(&mut stdin, neg_emb_f32).is_err()
    {
        return None;
    }

    let reply = read_worker_frame(&mut stdout).ok()?;
    let reply_str = String::from_utf8_lossy(&reply);
    let dev_name = reply_str.strip_prefix("OK:")?;
    if dev_name == "CPU" {
        let _ = write_worker_frame(&mut stdin, b"QUIT");
        return None;
    }

    let child = child_guard.0.take()?;
    Some((
        DiffusionBackend::CudaPythonHelper {
            child,
            stdin,
            stdout,
        },
        format!("{dev_name} (CUDA FP16)"),
    ))
}

pub(super) fn default_allowed_model_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = vec![
        std::path::PathBuf::from("models"),
        std::path::PathBuf::from("checkpoints"),
        std::path::PathBuf::from("data"),
    ];
    if let Some(raw) = std::env::var_os("ZIGMA_ALLOWED_MODEL_DIRS") {
        dirs.extend(std::env::split_paths(&raw));
    }
    dirs
}

fn has_safetensors_extension(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

pub(super) fn resolve_worker_safetensors_path(
    raw: &str,
    allowed_dirs: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }

    let raw_path = std::path::Path::new(trimmed);
    if raw_path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }

    let allowed_roots: Vec<std::path::PathBuf> = allowed_dirs
        .iter()
        .filter_map(|dir| std::fs::canonicalize(dir).ok().filter(|p| p.is_dir()))
        .collect();
    if allowed_roots.is_empty() {
        return None;
    }

    let validate_allowed = |candidate: &std::path::Path| -> Option<std::path::PathBuf> {
        let canon = std::fs::canonicalize(candidate).ok()?;
        if canon.is_file()
            && has_safetensors_extension(&canon)
            && allowed_roots.iter().any(|root| canon.starts_with(root))
        {
            Some(canon)
        } else {
            None
        }
    };

    if raw_path.is_absolute() {
        return validate_allowed(raw_path);
    }

    if raw_path.is_file() {
        if let Some(accepted) = validate_allowed(raw_path) {
            return Some(accepted);
        }
        return None;
    }

    for root in &allowed_roots {
        if let Some(accepted) = validate_allowed(&root.join(raw_path)) {
            return Some(accepted);
        }
    }

    // Also accept a workspace-relative logical reference such as
    // `models/checkpoint.safetensors` when the worker was started from the
    // workspace root. This keeps coordinator and worker paths independent
    // while preserving the allowlist check above.
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(accepted) = validate_allowed(&cwd.join(raw_path)) {
            return Some(accepted);
        }
    }

    if raw_path.components().count() == 1 {
        let file_name = raw_path.file_name()?;
        if has_safetensors_extension(std::path::Path::new(file_name)) {
            for root in &allowed_roots {
                if let Some(accepted) = validate_allowed(&root.join(file_name)) {
                    return Some(accepted);
                }
            }
        }
    }

    None
}

pub(super) fn init_diffusion_worker_session(
    req: crate::zgeneration::InitDiffusionWorkerRequest,
    allowed_model_dirs: &[std::path::PathBuf],
) -> Result<
    (
        DiffusionWorkerSession,
        crate::zgeneration::InitDiffusionWorkerResponse,
    ),
    tonic::Status,
> {
    let resolved_model = resolve_worker_safetensors_path(&req.model_path, allowed_model_dirs)
        .ok_or_else(|| {
            tonic::Status::not_found(format!(
                "Safetensors checkpoint '{}' not found in allowed worker directories {:?} (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS); copy the .safetensors file under one of these directories on the worker, keeping the same relative layout the coordinator sent",
                req.model_path, allowed_model_dirs
            ))
        })?;
    let resolved_lora = if req.lora_path.trim().is_empty() {
        None
    } else {
        Some(
            resolve_worker_safetensors_path(&req.lora_path, allowed_model_dirs).ok_or_else(
                || {
                    tonic::Status::not_found(format!(
                        "Safetensors LoRA '{}' not found in allowed worker directories {:?} (see --allowed-model-dir / ZIGMA_ALLOWED_MODEL_DIRS)",
                        req.lora_path, allowed_model_dirs
                    ))
                },
            )?,
        )
    };

    let seq_len = if req.neg_emb_seq_len > 0 {
        req.neg_emb_seq_len as usize
    } else {
        77
    };
    let emb_dim = if req.neg_emb_dim > 0 {
        req.neg_emb_dim as usize
    } else {
        768
    };
    let is_sdxl_req = emb_dim > 1024 || !req.neg_pooled_emb_f32.is_empty();

    // SD 1.5 Python CUDA helper expects exactly [1, 77, 768]; SD 2.x (emb_dim == 1024) and SDXL use Candle.
    let (backend, device_label) = if !is_sdxl_req && seq_len == 77 && emb_dim == 768 {
        if let Some((cuda_backend, cuda_label)) = try_spawn_cuda_unet_helper(
            &resolved_model,
            resolved_lora.as_deref(),
            req.lora_scale,
            &req.neg_emb_f32,
        ) {
            (cuda_backend, cuda_label)
        } else {
            let (device, dtype, label) = crate::inference::sd_pipeline::select_worker_device();
            let unet = crate::inference::sd_pipeline::load_sdxl_unet_from_safetensors(
                &resolved_model,
                resolved_lora.as_deref(),
                req.lora_scale,
                &device,
                dtype,
            )
            .map_err(tonic::Status::internal)?;
            let neg_emb = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                &req.neg_emb_f32,
                &[1, seq_len, emb_dim],
                &device,
                dtype,
            )
            .map_err(tonic::Status::invalid_argument)?;
            (
                DiffusionBackend::Candle {
                    unet: Box::new(unet),
                    neg_emb,
                    neg_pooled: None,
                    time_ids: None,
                    device,
                    dtype,
                },
                label.to_string(),
            )
        }
    } else {
        let (device, dtype, label) = crate::inference::sd_pipeline::select_worker_device();
        let unet = crate::inference::sd_pipeline::load_sdxl_unet_from_safetensors(
            &resolved_model,
            resolved_lora.as_deref(),
            req.lora_scale,
            &device,
            dtype,
        )
        .map_err(tonic::Status::internal)?;
        let neg_emb = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
            &req.neg_emb_f32,
            &[1, seq_len, emb_dim],
            &device,
            dtype,
        )
        .map_err(tonic::Status::invalid_argument)?;
        let neg_pooled = if !req.neg_pooled_emb_f32.is_empty() {
            let pooled_dim = req.neg_pooled_emb_f32.len() / 4;
            Some(
                crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                    &req.neg_pooled_emb_f32,
                    &[1, pooled_dim],
                    &device,
                    dtype,
                )
                .map_err(tonic::Status::invalid_argument)?,
            )
        } else {
            None
        };
        let time_ids = if !req.time_ids_f32.is_empty() {
            let tid_len = req.time_ids_f32.len() / 4;
            Some(
                crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                    &req.time_ids_f32,
                    &[1, tid_len],
                    &device,
                    dtype,
                )
                .map_err(tonic::Status::invalid_argument)?,
            )
        } else {
            None
        };
        (
            DiffusionBackend::Candle {
                unet: Box::new(unet),
                neg_emb,
                neg_pooled,
                time_ids,
                device,
                dtype,
            },
            if is_sdxl_req {
                format!("{label} (SDXL)")
            } else {
                label.to_string()
            },
        )
    };

    let session = DiffusionWorkerSession {
        session_id: req.session_id,
        backend,
        device_label: device_label.clone(),
    };
    let resp = crate::zgeneration::InitDiffusionWorkerResponse {
        ready: true,
        device_label: device_label.clone(),
        message: format!("UNet loaded on {device_label}"),
    };
    Ok((session, resp))
}

pub(super) fn step_diffusion_unet_session(
    session: &mut DiffusionWorkerSession,
    req: crate::zgeneration::StepDiffusionUnetRequest,
) -> Result<crate::zgeneration::StepDiffusionUnetResponse, tonic::Status> {
    let t0 = std::time::Instant::now();
    if req.session_id != session.session_id {
        return Err(tonic::Status::failed_precondition(
            "diffusion session mismatch",
        ));
    }
    if !req.timestep.is_finite()
        || req.batch == 0
        || req.channels == 0
        || req.height == 0
        || req.width == 0
        || req.batch > 16
        || req.channels > 32
        || req.height > MAX_VAE_DECODE_LATENT_SIDE
        || req.width > MAX_VAE_DECODE_LATENT_SIDE
    {
        return Err(tonic::Status::invalid_argument(format!(
            "invalid diffusion UNet step parameters (timestep={}, shape={}x{}x{}x{})",
            req.timestep, req.batch, req.channels, req.height, req.width
        )));
    }
    let expected_bytes = (req.batch as usize)
        .checked_mul(req.channels as usize)
        .and_then(|v| v.checked_mul(req.height as usize))
        .and_then(|v| v.checked_mul(req.width as usize))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| tonic::Status::invalid_argument("diffusion latent size overflow"))?;
    if req.latent_f32.len() != expected_bytes {
        return Err(tonic::Status::invalid_argument(format!(
            "diffusion latent_f32 has {} bytes, expected {expected_bytes}",
            req.latent_f32.len()
        )));
    }
    if req
        .latent_f32
        .as_chunks::<4>()
        .0
        .iter()
        .any(|c| !f32::from_le_bytes(*c).is_finite())
    {
        return Err(tonic::Status::invalid_argument(
            "diffusion latent_f32 contains non-finite values",
        ));
    }

    let noise_pred_f32 = match &mut session.backend {
        DiffusionBackend::CudaPythonHelper { stdin, stdout, .. } => {
            let mut meta = Vec::with_capacity(24);
            meta.extend_from_slice(&req.timestep.to_le_bytes());
            meta.extend_from_slice(&req.batch.to_le_bytes());
            meta.extend_from_slice(&req.channels.to_le_bytes());
            meta.extend_from_slice(&req.height.to_le_bytes());
            meta.extend_from_slice(&req.width.to_le_bytes());
            write_worker_frame(stdin, b"STEP")
                .and_then(|_| write_worker_frame(stdin, &meta))
                .and_then(|_| write_worker_frame(stdin, &req.latent_f32))
                .map_err(|e| tonic::Status::internal(format!("CUDA helper write error: {e}")))?;
            read_worker_frame(stdout)
                .map_err(|e| tonic::Status::internal(format!("CUDA helper read error: {e}")))?
        }
        DiffusionBackend::Candle {
            unet,
            neg_emb,
            neg_pooled,
            time_ids,
            device,
            dtype,
        } => {
            let latent = crate::inference::sd_pipeline::f32_le_bytes_to_tensor(
                &req.latent_f32,
                &[
                    req.batch as usize,
                    req.channels as usize,
                    req.height as usize,
                    req.width as usize,
                ],
                device,
                *dtype,
            )
            .map_err(tonic::Status::invalid_argument)?;

            let added_cond = neg_pooled.as_ref().zip(time_ids.as_ref());
            let pred = unet
                .forward(&latent, req.timestep, neg_emb, added_cond)
                .map_err(|e| tonic::Status::internal(format!("Worker UNet forward failed: {e}")))?;
            let bytes = crate::inference::sd_pipeline::tensor_to_f32_le_bytes(&pred)
                .map_err(tonic::Status::internal)?;
            #[cfg(target_os = "macos")]
            if matches!(device, candle::Device::Metal(_)) {
                let _ = device.synchronize();
            }
            bytes
        }
    };

    if noise_pred_f32.len() != expected_bytes
        || noise_pred_f32
            .as_chunks::<4>()
            .0
            .iter()
            .any(|c| !f32::from_le_bytes(*c).is_finite())
    {
        return Err(tonic::Status::failed_precondition(
            "NON_FINITE: diffusion worker produced non-finite or malformed noise prediction",
        ));
    }

    Ok(crate::zgeneration::StepDiffusionUnetResponse {
        noise_pred_f32,
        step_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vae_decode_payload_checks_shape_and_exact_f32_byte_count() {
        assert!(validate_vae_decode_payload(1, 1, &[0; 16]).is_ok());
        assert!(validate_vae_decode_payload(0, 1, &[]).is_err());
        assert!(validate_vae_decode_payload(513, 1, &[]).is_err());
        assert!(validate_vae_decode_payload(1, 1, &[0; 15]).is_err());
    }
}

use super::paths::resolve_workspace_path;
use super::UiEvent;
use crate::voice_state::{AudioInputDevice, VoiceLlmTarget, VoiceTtsBackend};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct VoiceTurnRequest {
    pub recorded_wav: Option<PathBuf>,
    pub typed_text: Option<String>,
    pub whisper_model_path: PathBuf,
    pub llm_target: VoiceLlmTarget,
    pub local_model_path: PathBuf,
    pub remote_endpoint: String,
    pub remote_model_name: String,
    pub system_prompt: String,
    pub history: Vec<(bool, String)>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub auto_speak: bool,
    pub tts_backend: VoiceTtsBackend,
    pub tts_worker_endpoint: String,
    pub reference_wav_path: Option<PathBuf>,
    pub reference_text: String,
    pub voice_name: String,
    pub speech_rate_wpm: u32,
}

#[derive(Debug, Clone)]
pub struct VoiceTranscribeFileRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub as_jsonl: bool,
    pub split_silence: bool,
    pub whisper_model_path: PathBuf,
    pub remote_endpoint: Option<String>,
}

fn unique_stamp() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn find_tool(name: &str) -> Option<PathBuf> {
    for candidate in [
        format!("/opt/homebrew/bin/{name}"),
        format!("/usr/local/bin/{name}"),
        format!("/usr/bin/{name}"),
    ] {
        let p = PathBuf::from(&candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn list_linux_pulse_sources() -> Vec<(String, String)> {
    let mut sources = Vec::new();
    if let Some(pactl) = find_tool("pactl") {
        if let Ok(out) = Command::new(pactl)
            .args(["list", "short", "sources"])
            .output()
        {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let cols: Vec<&str> = line.split('\t').collect();
                    if cols.len() >= 2 {
                        let name = cols[1].trim();
                        if !name.is_empty() && !name.ends_with(".monitor") {
                            sources.push((name.to_string(), name.to_string()));
                        }
                    }
                }
            }
        }
    }
    if sources.is_empty() {
        sources.push(("default".into(), "Default PipeWire/PulseAudio Input".into()));
    }
    sources
}

pub(super) fn handle_probe_voice_env(tx: mpsc::Sender<UiEvent>) {
    std::thread::spawn(move || {
        let ffmpeg = find_tool("ffmpeg");
        let whisper = find_tool("whisper-cli");

        let mic_devices = if let Some(ref ff) = ffmpeg {
            #[cfg(target_os = "macos")]
            {
                let output = Command::new(ff)
                    .args(["-f", "avfoundation", "-list_devices", "true", "-i", ""])
                    .output();
                match output {
                    Ok(out) => {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        parse_avfoundation_audio_devices(&stderr)
                    }
                    Err(_) => Vec::new(),
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = ff;
                list_linux_pulse_sources()
                    .into_iter()
                    .enumerate()
                    .map(|(index, (_id, label))| AudioInputDevice { index, name: label })
                    .collect()
            }
        } else {
            Vec::new()
        };

        let voices = if let Some(say) = find_tool("say") {
            match Command::new(say).args(["-v", "?"]).output() {
                Ok(out) => parse_macos_voices(&String::from_utf8_lossy(&out.stdout)),
                Err(_) => Vec::new(),
            }
        } else if find_tool("espeak-ng").is_some() {
            vec!["en".into(), "en-gb".into(), "en-us".into()]
        } else {
            Vec::new()
        };

        let whisper_model = resolve_workspace_path(Path::new("models/whisper/ggml-base.en.bin"));
        let detected_whisper_model = if whisper_model.is_file() {
            Some(whisper_model)
        } else {
            let dir = resolve_workspace_path(Path::new("models/whisper"));
            std::fs::read_dir(&dir)
                .ok()
                .and_then(|entries| {
                    entries
                        .filter_map(|e| e.ok().map(|x| x.path()))
                        .find(|p| p.extension().is_some_and(|e| e == "bin"))
                })
        };

        let _ = tx.send(UiEvent::VoiceEnvProbed {
            ffmpeg_available: ffmpeg.is_some(),
            whisper_available: whisper.is_some(),
            mic_devices,
            voices,
            detected_whisper_model,
        });
    });
}

pub(super) fn handle_download_whisper_model(dest: PathBuf, tx: mpsc::Sender<UiEvent>) {
    std::thread::spawn(move || {
        let resolved = resolve_workspace_path(&dest);
        if let Some(parent) = resolved.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let _ = tx.send(UiEvent::VoiceError(format!(
                    "Failed to create whisper model directory: {e}"
                )));
                return;
            }
        }
        let _ = tx.send(UiEvent::VoiceStatus(
            "Downloading Whisper ggml-base.en.bin (~148 MB) from HuggingFace…".into(),
        ));
        let url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin";
        let tmp = resolved.with_extension("bin.part");
        let curl_bin = find_tool("curl").unwrap_or_else(|| PathBuf::from("curl"));
        let status = Command::new(curl_bin)
            .args(["-fSL", "--retry", "2", "-o"])
            .arg(&tmp)
            .arg(url)
            .status();
        match status {
            Ok(s) if s.success() => {
                if let Err(e) = std::fs::rename(&tmp, &resolved) {
                    let _ = std::fs::remove_file(&tmp);
                    let _ = tx.send(UiEvent::VoiceError(format!(
                        "Failed finalizing Whisper model: {e}"
                    )));
                } else {
                    let _ = tx.send(UiEvent::VoiceWhisperDownloaded(resolved));
                }
            }
            Ok(s) => {
                let _ = std::fs::remove_file(&tmp);
                let _ = tx.send(UiEvent::VoiceError(format!(
                    "Whisper download failed (curl exit {s})"
                )));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                let _ = tx.send(UiEvent::VoiceError(format!(
                    "Failed to launch curl for Whisper download: {e}"
                )));
            }
        }
    });
}

pub(super) fn handle_start_recording(
    mic_index: usize,
    record_slot: Arc<Mutex<Option<Child>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        let _ = tx.send(UiEvent::VoiceError(
            "ffmpeg not found in PATH or standard binary directories".into(),
        ));
        return;
    };
    let voice_dir = resolve_workspace_path(Path::new(".zigma/voice"));
    if let Err(e) = std::fs::create_dir_all(&voice_dir) {
        let _ = tx.send(UiEvent::VoiceError(format!(
            "Failed to create .zigma/voice directory: {e}"
        )));
        return;
    }
    let wav_path = voice_dir.join(format!("mic_{}.wav", unique_stamp()));

    // Kill any leftover recording process first.
    if let Ok(mut guard) = record_slot.lock() {
        if let Some(mut old) = guard.take() {
            let _ = old.kill();
            let _ = old.wait();
        }
    }

    let mut cmd = Command::new(ffmpeg);
    #[cfg(target_os = "macos")]
    {
        let input_spec = format!(":{mic_index}");
        cmd.args(["-y", "-f", "avfoundation", "-i", &input_spec]);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let sources = list_linux_pulse_sources();
        let source_id = sources
            .get(mic_index)
            .map(|(id, _)| id.as_str())
            .unwrap_or("default");
        cmd.args(["-y", "-f", "pulse", "-i", source_id]);
    }

    match cmd
        .args([
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&wav_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => {
            if let Ok(mut guard) = record_slot.lock() {
                *guard = Some(child);
            }
            let _ = tx.send(UiEvent::VoiceRecordingStarted(wav_path));
        }
        Err(e) => {
            let _ = tx.send(UiEvent::VoiceError(format!(
                "Failed to start mic recording via ffmpeg: {e}"
            )));
        }
    }
}

pub(super) fn stop_recording_and_wait(record_slot: &Arc<Mutex<Option<Child>>>) {
    if let Ok(mut guard) = record_slot.lock() {
        if let Some(mut child) = guard.take() {
            #[cfg(unix)]
            unsafe {
                // SIGINT tells ffmpeg to flush and finalize the WAV header cleanly.
                let _ = libc::kill(child.id() as libc::pid_t, libc::SIGINT);
            }
            let deadline = Instant::now() + std::time::Duration::from_secs(2);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
        }
    }
}

pub(super) fn handle_stop_audio(play_slot: &Arc<Mutex<Option<Child>>>, tx: &mpsc::Sender<UiEvent>) {
    if let Ok(mut guard) = play_slot.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let _ = tx.send(UiEvent::VoicePlaybackFinished);
}

pub(super) fn handle_play_audio(
    wav_path: PathBuf,
    play_slot: Arc<Mutex<Option<Child>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        play_wav_file(&wav_path, &play_slot, &tx);
    });
}

fn play_wav_file(
    wav_path: &Path,
    play_slot: &Arc<Mutex<Option<Child>>>,
    tx: &mpsc::Sender<UiEvent>,
) {
    let player_cmd: Option<(PathBuf, Vec<&'static str>)> = if cfg!(target_os = "macos") {
        find_tool("afplay").map(|p| (p, Vec::new()))
    } else {
        find_tool("pw-play")
            .map(|p| (p, Vec::new()))
            .or_else(|| find_tool("paplay").map(|p| (p, Vec::new())))
            .or_else(|| find_tool("aplay").map(|p| (p, vec!["-q"])))
            .or_else(|| {
                find_tool("ffplay").map(|p| (p, vec!["-nodisp", "-autoexit", "-loglevel", "quiet"]))
            })
    };
    let Some((player_bin, extra_args)) = player_cmd else {
        let _ = tx.send(UiEvent::VoiceError(
            if cfg!(target_os = "macos") {
                "afplay not found on macOS"
            } else {
                "No Linux audio player found (install pipewire/pw-play, paplay, aplay, or ffplay)"
            }
            .into(),
        ));
        return;
    };
    if let Ok(mut guard) = play_slot.lock() {
        if let Some(mut old) = guard.take() {
            let _ = old.kill();
            let _ = old.wait();
        }
    }
    let _ = tx.send(UiEvent::VoicePlaybackStarted);
    match Command::new(&player_bin)
        .args(&extra_args)
        .arg(wav_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => {
            if let Ok(mut guard) = play_slot.lock() {
                *guard = Some(child);
            }
            loop {
                let done = if let Ok(mut guard) = play_slot.lock() {
                    match guard.as_mut() {
                        Some(c) => matches!(c.try_wait(), Ok(Some(_)) | Err(_)),
                        None => true,
                    }
                } else {
                    true
                };
                if done {
                    if let Ok(mut guard) = play_slot.lock() {
                        *guard = None;
                    }
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
        }
        Err(e) => {
            let _ = tx.send(UiEvent::VoiceError(format!(
                "Failed to play audio with {}: {e}",
                player_bin.display()
            )));
        }
    }
    let _ = tx.send(UiEvent::VoicePlaybackFinished);
}

fn synthesize_macos_wav(text: &str, voice: &str, rate_wpm: u32, out_wav: &Path) -> Result<f64, String> {
    let started = Instant::now();
    let cleaned = text
        .replace("**", "")
        .replace('`', "")
        .replace('#', "")
        .trim()
        .to_string();
    if cleaned.is_empty() {
        return Err("Nothing to speak".into());
    }
    if let Some(say) = find_tool("say") {
        let mut cmd = Command::new(say);
        if !voice.trim().is_empty() {
            cmd.arg("-v").arg(voice.trim());
        }
        cmd.arg("-r")
            .arg(rate_wpm.clamp(90, 360).to_string())
            .arg("-o")
            .arg(out_wav)
            .arg("--data-format=LEI16@24000")
            .arg(&cleaned);
        let out = cmd
            .output()
            .map_err(|e| format!("Failed launching macOS say: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!("macOS say failed: {}", stderr.trim()));
        }
        return Ok(started.elapsed().as_secs_f64() * 1000.0);
    }
    if let Some(espeak) = find_tool("espeak-ng") {
        let mut cmd = Command::new(espeak);
        if !voice.trim().is_empty() && !matches!(voice.trim(), "Samantha" | "Daniel" | "Karen" | "Moira" | "Alex") {
            cmd.arg("-v").arg(voice.trim());
        }
        cmd.arg("-s")
            .arg(rate_wpm.clamp(80, 320).to_string())
            .arg("-w")
            .arg(out_wav)
            .arg(&cleaned);
        let out = cmd
            .output()
            .map_err(|e| format!("Failed launching espeak-ng: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!("espeak-ng failed: {}", stderr.trim()));
        }
        return Ok(started.elapsed().as_secs_f64() * 1000.0);
    }
    Err("No system TTS binary (`say` on macOS or `espeak-ng` on Linux) found".into())
}

fn resolve_rpc_token() -> Option<String> {
    std::env::var("ZIGMA_RPC_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .and_then(|h| std::fs::read_to_string(PathBuf::from(h).join(".zigma/rpc_token")).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

fn synthesize_local_kokoro_wav(
    text: &str,
    voice: &str,
    speed: f32,
    out_wav: &Path,
) -> Result<(f64, String), String> {
    let py = resolve_workspace_path(Path::new(".zigma/voice-venv/bin/python"));
    let script = resolve_workspace_path(Path::new("scripts/tts_worker.py"));
    if !py.is_file() || !script.is_file() {
        return Err(
            "Local Kokoro-82M runtime not found (.zigma/voice-venv/bin/python or scripts/tts_worker.py)"
                .into(),
        );
    }
    let started = Instant::now();
    let cleaned = text
        .replace("**", "")
        .replace('`', "")
        .replace('#', "")
        .trim()
        .to_string();
    if cleaned.is_empty() {
        return Err("Nothing to speak".into());
    }
    let out = Command::new(&py)
        .arg(&script)
        .arg("--engine")
        .arg("kokoro")
        .arg("--voice")
        .arg(if voice.trim().is_empty() {
            "cora_warm"
        } else {
            voice.trim()
        })
        .arg("--speed")
        .arg(format!("{:.2}", speed.clamp(0.6, 1.6)))
        .arg("--text")
        .arg(&cleaned)
        .arg("--out")
        .arg(out_wav)
        .output()
        .map_err(|e| format!("Failed launching local Kokoro-82M: {e}"))?;
    if !out.status.success() || !out_wav.is_file() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Local Kokoro-82M failed: {}", stderr.trim()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let label = stdout
        .lines()
        .find_map(|l| l.strip_prefix("ENGINE:"))
        .map(str::trim)
        .unwrap_or("kokoro-onnx")
        .to_string();
    Ok((started.elapsed().as_secs_f64() * 1000.0, label))
}

fn synthesize_remote_wav(
    endpoint: &str,
    text: &str,
    engine: &str,
    voice: &str,
    speed: f32,
    reference_wav: Option<&Path>,
    reference_text: &str,
    out_wav: &Path,
) -> Result<(f64, String), String> {
    let ref_bytes = match reference_wav {
        Some(p) if p.is_file() => std::fs::read(p)
            .map_err(|e| format!("Failed reading reference WAV {}: {e}", p.display()))?,
        _ => Vec::new(),
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Tokio runtime error: {e}"))?;
    let ep = endpoint.trim().to_string();
    let token = resolve_rpc_token();
    let payload = zigma_core::zgeneration::SynthesizeSpeechRequest {
        text: text.to_string(),
        engine: engine.to_string(),
        voice: voice.to_string(),
        speed,
        reference_wav: ref_bytes,
        reference_text: reference_text.to_string(),
    };
    let resp = rt.block_on(async move {
        let mut client = zigma_core::training::distributed::DistributedCoordinatorClient::connect_with_token(
            ep.clone(),
            token,
        )
        .await
        .map_err(|e| format!("Failed connecting to TTS node {ep}: {e}"))?;
        client
            .synthesize_speech(payload)
            .await
            .map_err(|e| format!("Remote SynthesizeSpeech failed on {ep}: {e}"))
    })?;
    if resp.wav_bytes.is_empty() {
        return Err("Remote SynthesizeSpeech returned empty audio".into());
    }
    if let Some(parent) = out_wav.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(out_wav, &resp.wav_bytes)
        .map_err(|e| format!("Failed writing remote WAV {}: {e}", out_wav.display()))?;
    Ok((
        resp.elapsed_ms,
        format!("{} on {}", resp.engine_used, resp.device_label),
    ))
}

pub(super) fn handle_speak_only(
    text: String,
    tts_backend: VoiceTtsBackend,
    tts_worker_endpoint: String,
    voice: String,
    rate_wpm: u32,
    speed: f32,
    reference_wav: Option<PathBuf>,
    reference_text: String,
    export_path: Option<PathBuf>,
    play_slot: Arc<Mutex<Option<Child>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        let voice_dir = resolve_workspace_path(Path::new(".zigma/voice"));
        let _ = std::fs::create_dir_all(&voice_dir);
        let out_wav = export_path
            .map(|p| resolve_workspace_path(&p))
            .unwrap_or_else(|| voice_dir.join(format!("tts_{}.wav", unique_stamp())));
        let _ = tx.send(UiEvent::VoiceStatus(format!(
            "Synthesizing speech via {}…",
            tts_backend.label()
        )));
        let synth_res: Result<(f64, String), String> = match tts_backend {
            VoiceTtsBackend::MacOsNative => synthesize_macos_wav(&text, &voice, rate_wpm, &out_wav)
                .map(|ms| (ms, format!("macOS {voice}"))),
            VoiceTtsBackend::CandleKokoro => {
                if resolve_workspace_path(Path::new(".zigma/voice-venv/bin/python")).is_file() {
                    synthesize_local_kokoro_wav(&text, &voice, speed, &out_wav)
                } else {
                    synthesize_remote_wav(
                        &tts_worker_endpoint,
                        &text,
                        "kokoro",
                        &voice,
                        speed,
                        None,
                        "",
                        &out_wav,
                    )
                }
            }
            VoiceTtsBackend::RemoteClusterNode => synthesize_remote_wav(
                &tts_worker_endpoint,
                &text,
                "voice_clone",
                &voice,
                speed,
                reference_wav.as_deref(),
                &reference_text,
                &out_wav,
            ),
        };
        match synth_res {
            Ok((tts_ms, engine_label)) => {
                let (waveform, duration_secs) = compute_wav_waveform(&out_wav, 96);
                let _ = tx.send(UiEvent::VoiceTtsReady {
                    text: format!("[{engine_label}] {text}"),
                    audio_path: out_wav.clone(),
                    waveform,
                    duration_secs,
                    tts_ms,
                });
                play_wav_file(&out_wav, &play_slot, &tx);
            }
            Err(e) => {
                let _ = tx.send(UiEvent::VoiceError(e));
            }
        }
    });
}

pub(super) fn handle_stop_reference_recording(
    wav_path: PathBuf,
    record_slot: Arc<Mutex<Option<Child>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        stop_recording_and_wait(&record_slot);
        if wav_path.is_file() {
            let (wf, dur) = compute_wav_waveform(&wav_path, 96);
            let _ = tx.send(UiEvent::VoiceReferenceReady {
                wav_path,
                waveform: wf,
                duration_secs: dur,
            });
        } else {
            let _ = tx.send(UiEvent::VoiceError(
                "Reference recording failed — no WAV file captured.".into(),
            ));
        }
    });
}

pub(super) fn handle_transcribe_file(
    req: VoiceTranscribeFileRequest,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        let in_path = resolve_workspace_path(&req.input_path);
        let out_path = resolve_workspace_path(&req.output_path);
        if !in_path.is_file() {
            let _ = tx.send(UiEvent::VoiceError(format!(
                "Audio file not found: {}",
                in_path.display()
            )));
            return;
        }
        let Some(ffmpeg) = find_tool("ffmpeg") else {
            let _ = tx.send(UiEvent::VoiceError(
                "ffmpeg not found (expected /opt/homebrew/bin/ffmpeg)".into(),
            ));
            return;
        };

        let tmp_dir = resolve_workspace_path(Path::new(".zigma/voice"))
            .join(format!("transcribe_{}", unique_stamp()));
        if let Err(e) = std::fs::create_dir_all(&tmp_dir) {
            let _ = tx.send(UiEvent::VoiceError(format!("Failed creating temp dir: {e}")));
            return;
        }

        let norm_wav = tmp_dir.join("normalized_16k.wav");
        let _ = tx.send(UiEvent::VoiceStatus(format!(
            "Normalizing {} to 16 kHz mono WAV…",
            in_path.display()
        )));
        let norm_ok = Command::new(&ffmpeg)
            .args(["-y", "-i"])
            .arg(&in_path)
            .args(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"])
            .arg(&norm_wav)
            .status();
        if !matches!(norm_ok, Ok(s) if s.success()) || !norm_wav.is_file() {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            let _ = tx.send(UiEvent::VoiceError(
                "ffmpeg failed converting input audio to 16 kHz WAV.".into(),
            ));
            return;
        }

        // Collect segments (either whole normalized WAV or silence-split chunks).
        let segment_paths: Vec<PathBuf> = if req.split_silence {
            let _ = tx.send(UiEvent::VoiceStatus(
                "Splitting audio into 15s segments…".into(),
            ));
            let seg_pattern = tmp_dir.join("seg_%04d.wav");
            let _ = Command::new(&ffmpeg)
                .args(["-y", "-i"])
                .arg(&norm_wav)
                .args(["-f", "segment", "-segment_time", "15", "-c", "copy"])
                .arg(&seg_pattern)
                .status();
            let mut segs: Vec<PathBuf> = std::fs::read_dir(&tmp_dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("seg_") && n.ends_with(".wav"))
                })
                .collect();
            segs.sort();
            if segs.is_empty() {
                vec![norm_wav.clone()]
            } else {
                segs
            }
        } else {
            vec![norm_wav.clone()]
        };

        let mut records: Vec<(String, f32)> = Vec::new();
        for (idx, seg) in segment_paths.iter().enumerate() {
            let _ = tx.send(UiEvent::VoiceStatus(format!(
                "Transcribing segment {}/{}…",
                idx + 1,
                segment_paths.len()
            )));
            let (_, dur) = compute_wav_waveform(seg, 16);
            let transcript_res: Result<String, String> =
                if let Some(ref ep) = req.remote_endpoint {
                    (|| -> Result<String, String> {
                        let wav_bytes = std::fs::read(seg)
                            .map_err(|e| format!("Failed reading segment WAV: {e}"))?;
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .map_err(|e| format!("Tokio runtime error: {e}"))?;
                        let ep_str = ep.clone();
                        let tok = resolve_rpc_token();
                        rt.block_on(async move {
                            let mut client = zigma_core::training::distributed::DistributedCoordinatorClient::connect_with_token(
                                ep_str.clone(),
                                tok,
                            )
                            .await
                            .map_err(|e| format!("Connect failed ({ep_str}): {e}"))?;
                            let resp = client
                                .transcribe_audio(zigma_core::zgeneration::TranscribeAudioRequest {
                                    wav_bytes,
                                    model_path: String::new(),
                                    language: "en".into(),
                                })
                                .await
                                .map_err(|e| format!("Remote TranscribeAudio failed: {e}"))?;
                            Ok(resp.text)
                        })
                    })()
                } else {
                    let Some(whisper_cli) = find_tool("whisper-cli") else {
                        let _ = std::fs::remove_dir_all(&tmp_dir);
                        let _ = tx.send(UiEvent::VoiceError(
                            "whisper-cli not found (install via `brew install whisper-cpp`)".into(),
                        ));
                        return;
                    };
                    let model = resolve_workspace_path(&req.whisper_model_path);
                    if !model.is_file() {
                        let _ = std::fs::remove_dir_all(&tmp_dir);
                        let _ = tx.send(UiEvent::VoiceError(format!(
                            "Whisper model not found at {} — download Base.en first.",
                            model.display()
                        )));
                        return;
                    }
                    match Command::new(whisper_cli)
                        .args(["-m"])
                        .arg(&model)
                        .args(["-f"])
                        .arg(seg)
                        .args(["--no-timestamps", "-nt"])
                        .output()
                    {
                        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout)
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .collect::<Vec<_>>()
                            .join(" ")),
                        Ok(o) => Err(format!(
                            "whisper-cli failed: {}",
                            String::from_utf8_lossy(&o.stderr).trim()
                        )),
                        Err(e) => Err(format!("Failed running whisper-cli: {e}")),
                    }
                };
            match transcript_res {
                Ok(t) if !t.trim().is_empty() => records.push((t.trim().to_string(), dur)),
                Ok(_) => {}
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    let _ = tx.send(UiEvent::VoiceError(e));
                    return;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);

        if records.is_empty() {
            let _ = tx.send(UiEvent::VoiceError(
                "Transcription produced no speech text.".into(),
            ));
            return;
        }

        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut out_content = String::new();
        for (idx, (text, dur)) in records.iter().enumerate() {
            if req.as_jsonl {
                let obj = serde_json::json!({
                    "text": text,
                    "source": in_path.display().to_string(),
                    "segment": idx,
                    "duration_secs": (dur * 100.0).round() / 100.0,
                });
                out_content.push_str(&obj.to_string());
                out_content.push('\n');
            } else {
                out_content.push_str(text);
                out_content.push_str("\n\n");
            }
        }
        if let Err(e) = std::fs::write(&out_path, &out_content) {
            let _ = tx.send(UiEvent::VoiceError(format!(
                "Failed saving transcript to {}: {e}",
                out_path.display()
            )));
            return;
        }
        let preview = out_content.chars().take(1500).collect();
        let _ = tx.send(UiEvent::VoiceTranscribeFinished {
            output_path: out_path,
            segments: records.len(),
            preview,
        });
    });
}

pub(super) fn handle_voice_turn(
    req: VoiceTurnRequest,
    record_slot: Arc<Mutex<Option<Child>>>,
    play_slot: Arc<Mutex<Option<Child>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        // Ensure active recording is cleanly finalized before reading WAV.
        stop_recording_and_wait(&record_slot);

        let (user_text, user_wav, user_waveform, user_duration, stt_ms) =
            if let Some(typed) = req.typed_text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                (typed.to_string(), None, Vec::new(), 0.0f32, 0.0f64)
            } else if let Some(wav_path) = req.recorded_wav.clone() {
                if !wav_path.is_file() {
                    let _ = tx.send(UiEvent::VoiceError(
                        "No recorded audio file found — check microphone permissions for Zigma.".into(),
                    ));
                    return;
                }
                let (wf, dur) = compute_wav_waveform(&wav_path, 96);
                let Some(whisper_cli) = find_tool("whisper-cli") else {
                    let _ = tx.send(UiEvent::VoiceError(
                        "whisper-cli not found (install via `brew install whisper-cpp`)".into(),
                    ));
                    return;
                };
                let model_path = resolve_workspace_path(&req.whisper_model_path);
                if !model_path.is_file() {
                    let _ = tx.send(UiEvent::VoiceError(format!(
                        "Whisper model not found at {} — click '⬇ Download Whisper Base.en' first.",
                        model_path.display()
                    )));
                    return;
                }
                let _ = tx.send(UiEvent::VoiceStatus("Transcribing speech with Whisper…".into()));
                let stt_start = Instant::now();
                let out = Command::new(whisper_cli)
                    .args(["-m"])
                    .arg(&model_path)
                    .args(["-f"])
                    .arg(&wav_path)
                    .args(["--no-timestamps", "-nt"])
                    .output();
                let transcript = match out {
                    Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(" "),
                    Ok(o) => {
                        let err = String::from_utf8_lossy(&o.stderr);
                        let _ = tx.send(UiEvent::VoiceError(format!(
                            "Whisper transcription failed: {}",
                            err.trim()
                        )));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(UiEvent::VoiceError(format!(
                            "Failed to launch whisper-cli: {e}"
                        )));
                        return;
                    }
                };
                let stt_elapsed = stt_start.elapsed().as_secs_f64() * 1000.0;
                if transcript.trim().is_empty() {
                    let _ = tx.send(UiEvent::VoiceError(
                        "Whisper heard silence — try speaking closer to the mic or check the selected audio input.".into(),
                    ));
                    return;
                }
                (transcript, Some(wav_path), wf, dur, stt_elapsed)
            } else {
                let _ = tx.send(UiEvent::VoiceError("No audio or text provided.".into()));
                return;
            };

        let user_wav_for_log = user_wav.clone();
        let _ = tx.send(UiEvent::VoiceUserTurn {
            text: user_text.clone(),
            audio_path: user_wav,
            waveform: user_waveform,
            duration_secs: user_duration,
            stt_ms,
        });

        // Format complete ChatML prompt for Cora.
        let mut prompt = String::new();
        if !req.system_prompt.trim().is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(req.system_prompt.trim());
            prompt.push_str("<|im_end|>\n");
        }
        for (is_user, msg) in req.history.iter().rev().take(8).rev() {
            if *is_user {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(msg.trim());
                prompt.push_str("<|im_end|>\n");
            } else {
                prompt.push_str("<|im_start|>assistant\n");
                prompt.push_str(msg.trim());
                prompt.push_str("<|im_end|>\n");
            }
        }
        prompt.push_str("<|im_start|>user\n");
        prompt.push_str(user_text.trim());
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");

        let llm_start = Instant::now();
        let _ = tx.send(UiEvent::VoiceStatus("Cora is thinking…".into()));

        let llm_result: Result<(String, String), String> = match req.llm_target {
            VoiceLlmTarget::LocalGguf => {
                let model_path = resolve_workspace_path(&req.local_model_path);
                let params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                    model_path,
                    tokenizer_path: None,
                    prompt,
                    system_prompt: None,
                    max_new_tokens: req.max_tokens.clamp(32, 1024),
                    temperature: req.temperature.clamp(0.0, 2.0),
                    top_k: 40,
                    top_p: 0.9,
                    seed: 42,
                    stop_sequence: Some("<|im_end|>".into()),
                };
                let tx_tok = tx.clone();
                zigma_core::inference::gguf_loader::run_gguf_llm_generation_streaming(
                    &params,
                    move |piece| {
                        let _ = tx_tok.send(UiEvent::VoiceLlmToken(piece.to_string()));
                        true
                    },
                )
                .map(|out| {
                    (
                        out.text,
                        format!("{:.1} tok/s ({})", out.tok_per_sec, out.device_label),
                    )
                })
            }
            VoiceLlmTarget::RemoteNode => {
                let endpoint = req.remote_endpoint.trim().to_string();
                let model_name = req.remote_model_name.trim().to_string();
                let auth_token = std::env::var("ZIGMA_RPC_TOKEN")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        std::env::var("HOME")
                            .ok()
                            .and_then(|h| {
                                std::fs::read_to_string(PathBuf::from(h).join(".zigma/rpc_token"))
                                    .ok()
                            })
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                    });
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = tx.send(UiEvent::VoiceError(format!(
                            "Failed creating async runtime: {e}"
                        )));
                        return;
                    }
                };
                let tx_tok = tx.clone();
                rt.block_on(async move {
                    let mut client = zigma_core::training::distributed::DistributedCoordinatorClient::connect_with_token(
                        endpoint.clone(),
                        auth_token,
                    )
                    .await
                    .map_err(|e| format!("Failed connecting to {endpoint}: {e}"))?;
                    let payload = zigma_core::zgeneration::GenerateTextRequest {
                        model_path: model_name,
                        tokenizer_path: String::new(),
                        prompt,
                        system_prompt: String::new(),
                        max_new_tokens: req.max_tokens.clamp(32, 1024) as u32,
                        temperature: req.temperature.clamp(0.0, 2.0),
                        top_k: 40,
                        top_p: 0.9,
                        seed: 42,
                        stop_sequence: "<|im_end|>".into(),
                    };
                    match client.generate_text_stream(payload.clone()).await {
                        Ok(mut stream) => {
                            let mut full = String::new();
                            let mut meta = endpoint.clone();
                            while let Some(ev) = stream
                                .message()
                                .await
                                .map_err(|e| format!("Remote stream error: {e}"))?
                            {
                                if !ev.token.is_empty() {
                                    full.push_str(&ev.token);
                                    let _ = tx_tok.send(UiEvent::VoiceLlmToken(ev.token));
                                }
                                if ev.done {
                                    meta = format!("{:.1} tok/s ({})", ev.tok_per_sec, ev.device_label);
                                    break;
                                }
                            }
                            Ok((full, meta))
                        }
                        Err(_) => {
                            let resp = client
                                .generate_text(payload)
                                .await
                                .map_err(|e| format!("Remote GenerateText failed: {e}"))?;
                            let _ = tx_tok.send(UiEvent::VoiceLlmToken(resp.text.clone()));
                            Ok((
                                resp.text,
                                format!("{:.1} tok/s ({})", resp.tok_per_sec, resp.device_label),
                            ))
                        }
                    }
                })
            }
        };

        let llm_ms = llm_start.elapsed().as_secs_f64() * 1000.0;
        let (reply_text, llm_meta) = match llm_result {
            Ok((t, m)) => (t.trim().to_string(), m),
            Err(e) => {
                let _ = tx.send(UiEvent::VoiceError(format!("Cora generation failed: {e}")));
                return;
            }
        };

        let (reply_wav, reply_wf, reply_dur, tts_ms) = if req.auto_speak && !reply_text.is_empty() {
            let voice_dir = resolve_workspace_path(Path::new(".zigma/voice"));
            let _ = std::fs::create_dir_all(&voice_dir);
            let out_wav = voice_dir.join(format!("cora_{}.wav", unique_stamp()));
            let _ = tx.send(UiEvent::VoiceStatus(format!(
                "Synthesizing Cora's voice ({})…",
                req.tts_backend.label()
            )));
            let synth_res = match req.tts_backend {
                VoiceTtsBackend::MacOsNative => {
                    synthesize_macos_wav(&reply_text, &req.voice_name, req.speech_rate_wpm, &out_wav)
                }
                VoiceTtsBackend::CandleKokoro => {
                    let spd = (req.speech_rate_wpm as f32 / 195.0).clamp(0.6, 1.6);
                    if resolve_workspace_path(Path::new(".zigma/voice-venv/bin/python")).is_file() {
                        synthesize_local_kokoro_wav(&reply_text, &req.voice_name, spd, &out_wav)
                            .map(|(ms, _)| ms)
                    } else {
                        synthesize_remote_wav(
                            &req.tts_worker_endpoint,
                            &reply_text,
                            "kokoro",
                            &req.voice_name,
                            spd,
                            None,
                            "",
                            &out_wav,
                        )
                        .map(|(ms, _)| ms)
                    }
                }
                VoiceTtsBackend::RemoteClusterNode => synthesize_remote_wav(
                    &req.tts_worker_endpoint,
                    &reply_text,
                    "voice_clone",
                    &req.voice_name,
                    (req.speech_rate_wpm as f32 / 195.0).clamp(0.6, 1.6),
                    req.reference_wav_path.as_deref(),
                    &req.reference_text,
                    &out_wav,
                )
                .map(|(ms, _)| ms),
            };
            match synth_res {
                Ok(ms) => {
                    let (wf, dur) = compute_wav_waveform(&out_wav, 96);
                    (Some(out_wav), wf, dur, ms)
                }
                Err(e) => {
                    let _ = tx.send(UiEvent::VoiceError(format!("TTS failed: {e}")));
                    (None, Vec::new(), 0.0, 0.0)
                }
            }
        } else {
            (None, Vec::new(), 0.0, 0.0)
        };

        let meta = if tts_ms > 0.0 {
            format!("{llm_meta} · LLM {:.0}ms · TTS {:.0}ms", llm_ms, tts_ms)
        } else {
            format!("{llm_meta} · LLM {:.0}ms", llm_ms)
        };

        append_voice_turn_to_alm_dataset(
            user_wav_for_log.as_deref(),
            &user_text,
            reply_wav.as_deref(),
            &reply_text,
        );

        let _ = tx.send(UiEvent::VoiceAssistantTurn {
            text: reply_text,
            audio_path: reply_wav.clone(),
            waveform: reply_wf,
            duration_secs: reply_dur,
            meta,
        });

        if let Some(wav) = reply_wav {
            play_wav_file(&wav, &play_slot, &tx);
        }
    });
}

/// Appends Voice Studio `(audio, text)` turns to `data/cora_voice_turns.jsonl` so Cora's
/// Audio-Language Model (`zigma-cli --train-audio --audio-data data/cora_voice_turns.jsonl`)
/// can learn directly from Voice Studio generations and spoken conversations.
fn append_voice_turn_to_alm_dataset(
    user_wav: Option<&Path>,
    user_text: &str,
    cora_wav: Option<&Path>,
    cora_text: &str,
) {
    use std::io::Write;
    let out_path = resolve_workspace_path(Path::new("data/cora_voice_turns.jsonl"));
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
    else {
        return;
    };
    if let Some(wav) = user_wav {
        if !user_text.trim().is_empty() && !cora_text.trim().is_empty() {
            let line = serde_json::json!({
                "audio": wav.display().to_string(),
                "text": format!("User: {}\nCora: {}", user_text.trim(), cora_text.trim()),
                "speaker": "user",
                "transcript": user_text.trim(),
                "reply": cora_text.trim(),
            });
            let _ = writeln!(file, "{line}");
        }
    }
    if let Some(wav) = cora_wav {
        if !cora_text.trim().is_empty() {
            let line = serde_json::json!({
                "audio": wav.display().to_string(),
                "text": cora_text.trim(),
                "speaker": "cora",
                "prompt": user_text.trim(),
            });
            let _ = writeln!(file, "{line}");
        }
    }
}

#[cfg(any(target_os = "macos", test))]
pub fn parse_avfoundation_audio_devices(stderr: &str) -> Vec<AudioInputDevice> {
    let mut devices = Vec::new();
    let mut in_audio = false;
    for line in stderr.lines() {
        if line.contains("AVFoundation audio devices:") {
            in_audio = true;
            continue;
        }
        if line.contains("AVFoundation video devices:") {
            in_audio = false;
            continue;
        }
        if !in_audio {
            continue;
        }
        // Matches: [AVFoundation indev @ ...] [2] MacBook Air Microphone
        if let Some(after_tag) = line.split("] [").nth(1) {
            if let Some((idx_str, rest)) = after_tag.split_once("] ") {
                if let Ok(index) = idx_str.trim().parse::<usize>() {
                    let name = rest
                        .split("[uid:")
                        .next()
                        .unwrap_or(rest)
                        .trim()
                        .to_string();
                    if !name.is_empty() {
                        devices.push(AudioInputDevice { index, name });
                    }
                }
            }
        }
    }
    devices
}

pub fn parse_macos_voices(stdout: &str) -> Vec<String> {
    let mut preferred = Vec::new();
    let mut others = Vec::new();
    let top_picks = ["Samantha", "Zoe", "Ava", "Karen", "Moira", "Daniel", "Alex", "Tessa"];
    for line in stdout.lines() {
        if !line.contains("en_") {
            continue;
        }
        let name = line
            .split("en_")
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            continue;
        }
        if top_picks.iter().any(|p| name.starts_with(p)) {
            if !preferred.contains(&name) {
                preferred.push(name);
            }
        } else if !others.contains(&name) {
            others.push(name);
        }
    }
    preferred.extend(others);
    preferred
}

/// Reads a 16-bit PCM WAV file and returns `(bars, duration_secs)` with `bars.len() <= max_bars`.
pub fn compute_wav_waveform(path: &Path, max_bars: usize) -> (Vec<f32>, f32) {
    let Ok(bytes) = std::fs::read(path) else {
        return (Vec::new(), 0.0);
    };
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        return (Vec::new(), 0.0);
    }
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]).max(8000);
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]).max(1) as usize;
    // Locate "data" chunk.
    let mut pos = 12usize;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        pos += 8;
        if chunk_id == b"data" {
            let end = pos.saturating_add(chunk_len).min(bytes.len());
            data_slice = &bytes[pos..end];
            break;
        }
        pos = pos.saturating_add(chunk_len);
    }
    if data_slice.len() < 2 {
        return (Vec::new(), 0.0);
    }
    let total_samples = data_slice.len() / 2;
    let duration_secs = total_samples as f32 / (sample_rate as f32 * channels as f32);
    let bars = max_bars.max(1).min(total_samples);
    let stride = (total_samples / bars).max(1);
    let mut rms_bars = Vec::with_capacity(bars);
    let mut peak = 0.001f32;
    for b in 0..bars {
        let start = b * stride;
        let end = ((b + 1) * stride).min(total_samples);
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for s in start..end {
            let lo = data_slice[s * 2];
            let hi = data_slice[s * 2 + 1];
            let val = i16::from_le_bytes([lo, hi]) as f64 / 32768.0;
            sum_sq += val * val;
            count += 1;
        }
        let rms = if count > 0 {
            (sum_sq / count as f64).sqrt() as f32
        } else {
            0.0
        };
        if rms > peak {
            peak = rms;
        }
        rms_bars.push(rms);
    }
    for v in &mut rms_bars {
        *v = (*v / peak).clamp(0.05, 1.0);
    }
    (rms_bars, duration_secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_avfoundation_audio_devices_cleanly() {
        let sample = "\
[AVFoundation indev @ 0x1] AVFoundation video devices:\n\
[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n\
[AVFoundation indev @ 0x1] AVFoundation audio devices:\n\
[AVFoundation indev @ 0x1] [0] Serato Virtual Audio  [uid:VirtualAudio_UID]\n\
[AVFoundation indev @ 0x1] [1] JBL Endurance Peak 4  [uid:38-D5]\n\
[AVFoundation indev @ 0x1] [2] MacBook Air Microphone  [uid:BuiltInMicrophoneDevice]\n";
        let devs = parse_avfoundation_audio_devices(sample);
        assert_eq!(devs.len(), 3);
        assert_eq!(devs[0].index, 0);
        assert_eq!(devs[0].name, "Serato Virtual Audio");
        assert_eq!(devs[2].index, 2);
        assert_eq!(devs[2].name, "MacBook Air Microphone");
    }

    #[test]
    fn parses_macos_voices_prioritizing_natural_english() {
        let sample = "\
Albert              en_US    # Hello\n\
Samantha            en_US    # Hello\n\
Daniel              en_GB    # Hello\n\
Amelie              fr_CA    # Bonjour\n";
        let voices = parse_macos_voices(sample);
        assert_eq!(voices[0], "Samantha");
        assert_eq!(voices[1], "Daniel");
        assert_eq!(voices[2], "Albert");
        assert_eq!(voices.len(), 3);
    }
}

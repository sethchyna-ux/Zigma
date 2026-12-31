//! Audio-Language Model (Frozen Pretrained Whisper Encoder + 2-Layer GELU Audio Projector + Zigma LLM).
//!
//! Encodes speech/audio clips (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`) via a frozen pretrained
//! OpenAI Whisper `AudioEncoder` (backed by Candle), temporally downsamples encoder frames into
//! compact audio tokens (~6.25–12.5 Hz), projects them into the Zigma LLM's `d_model` space via
//! a trainable 2-layer GELU projector, and trains/generates with prefix-LM masking.

use super::autodiff::{
    adamw, checked_grad_norm_sq, compute_grad_clip_scale, scale_gradients, values,
    DifferentiableModel, Weights, IGNORE_INDEX,
};
use super::distributed::{pack_weights_bin, unpack_weights_bin};
use super::model::TransformerConfig;
use super::tokenizer::Tokenizer;
use super::trainer::TrainerConfig;
use super::write_file_atomic;
use burn::tensor::{activation, Device, Tensor, TensorData};
use candle::{DType as CandleDType, Device as CandleDevice, Tensor as CandleTensor};
use candle_nn::VarBuilder as CandleVarBuilder;
use candle_transformers::models::whisper::{
    self as candle_whisper, audio as whisper_audio, model::AudioEncoder as WhisperAudioEncoder,
    model::Whisper as CandleWhisper, Config as WhisperConfig,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

const AUDIO_FEATURE_CACHE_LIMIT: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioConfig {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub audio_dim: usize,
    pub downsample_stride: usize,
    pub max_audio_tokens: usize,
    pub llm_d_model: usize,
    pub rms_norm_eps: f32,
    /// Path to a pretrained OpenAI Whisper `model.safetensors` file (with sibling `config.json`).
    #[serde(default)]
    pub pretrained_whisper_path: Option<String>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: candle_whisper::SAMPLE_RATE,
            n_mels: 80,
            audio_dim: 512,
            downsample_stride: 8,
            max_audio_tokens: 188,
            llm_d_model: 768,
            rms_norm_eps: 1e-5,
            pretrained_whisper_path: None,
        }
    }
}

impl AudioConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.sample_rate == 0 || self.n_mels == 0 || self.audio_dim == 0 {
            return Err("sample_rate, n_mels, and audio_dim must be positive".into());
        }
        if self.downsample_stride == 0 || self.max_audio_tokens == 0 || self.llm_d_model == 0 {
            return Err(
                "downsample_stride, max_audio_tokens, and llm_d_model must be positive".into(),
            );
        }
        Ok(())
    }
}

fn select_audio_candle_device() -> CandleDevice {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = CandleDevice::new_metal(0) {
            return dev;
        }
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = CandleDevice::new_cuda(0) {
            return dev;
        }
    }
    CandleDevice::Cpu
}

/// Computes Slaney-normalized mel filterbank weights `[n_mels * (n_fft/2 + 1)]`,
/// matching OpenAI Whisper's `librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels)`.
pub fn compute_slaney_mel_filters(n_mels: usize, n_fft: usize, sample_rate: usize) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let f_min = 0.0f64;
    let f_max = (sample_rate as f64) / 2.0;

    let hz_to_mel = |freq: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if freq >= min_log_hz {
            min_log_mel + (freq / min_log_hz).ln() / logstep
        } else {
            freq / f_sp
        }
    };
    let mel_to_hz = |mel: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if mel >= min_log_mel {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        } else {
            mel * f_sp
        }
    };

    let min_mel = hz_to_mel(f_min);
    let max_mel = hz_to_mel(f_max);
    let mut mel_freqs = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = min_mel + (max_mel - min_mel) * (i as f64) / ((n_mels + 1) as f64);
        mel_freqs.push(mel_to_hz(m));
    }

    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for i in 0..n_freqs {
        fft_freqs.push((i as f64) * (sample_rate as f64) / (n_fft as f64));
    }

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_freqs[m];
        let f_center = mel_freqs[m + 1];
        let f_right = mel_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - f) / (f_right - f_center).max(1e-12);
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}

/// Decodes an uncompressed 16-bit PCM WAV file directly in Rust (fast path) and resamples to 16 kHz mono.
fn try_read_pcm16_wav_mono_16k(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            break;
        }
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..pos + chunk_size]);
        }
        pos += chunk_size + (chunk_size & 1);
    }

    if audio_format != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        return None;
    }
    let data = data_slice?;
    let frame_bytes = (channels as usize) * 2;
    let num_frames = data.len() / frame_bytes;
    if num_frames == 0 {
        return None;
    }

    let mut mono = Vec::with_capacity(num_frames);
    let ch = channels as usize;
    for f in 0..num_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * 2;
            let s = i16::from_le_bytes([data[off], data[off + 1]]);
            sum += (s as f32) / 32768.0;
        }
        mono.push(sum / (ch as f32));
    }

    if sample_rate as usize == candle_whisper::SAMPLE_RATE {
        return Some(mono);
    }

    let ratio = (sample_rate as f64) / (candle_whisper::SAMPLE_RATE as f64);
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let idx = (src.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src - (idx as f64)) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Some(resampled)
}

/// Loads any audio file (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`) as 16 kHz mono `f32` PCM in `[-1, 1]`.
pub fn load_audio_mono_16khz(path: &Path) -> Result<Vec<f32>, String> {
    if !path.is_file() {
        return Err(format!("Audio file not found: {}", path.display()));
    }
    if let Some(samples) = try_read_pcm16_wav_mono_16k(path) {
        return Ok(samples);
    }
    let ffmpeg = [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ]
    .into_iter()
    .find(|p| Path::new(p).is_file())
    .unwrap_or("ffmpeg");
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-ar", "16000", "-ac", "1", "-f", "f32le", "-"])
        .output()
        .map_err(|e| format!("Failed invoking ffmpeg to decode {}: {e}", path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "ffmpeg failed decoding {}: {}",
            path.display(),
            stderr.trim()
        ));
    }
    if out.stdout.len() < 4 {
        return Err(format!("Decoded empty audio from {}", path.display()));
    }
    let mut samples = Vec::with_capacity(out.stdout.len() / 4);
    for chunk in out.stdout.as_chunks::<4>().0 {
        samples.push(f32::from_le_bytes(*chunk));
    }
    Ok(samples)
}

fn load_whisper_config(safetensors_path: &Path) -> Result<WhisperConfig, String> {
    let cfg_path = safetensors_path
        .parent()
        .map(|d| d.join("config.json"))
        .ok_or_else(|| "Invalid Whisper safetensors path".to_string())?;
    if cfg_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Failed reading {}: {e}", cfg_path.display()))?;
        return serde_json::from_str::<WhisperConfig>(&raw)
            .map_err(|e| format!("Failed parsing Whisper config {}: {e}", cfg_path.display()));
    }
    // Default fallback matching openai/whisper-base.en.
    Ok(WhisperConfig {
        num_mel_bins: 80,
        max_source_positions: 1500,
        d_model: 512,
        encoder_attention_heads: 8,
        encoder_layers: 6,
        vocab_size: 51864,
        max_target_positions: 448,
        decoder_attention_heads: 8,
        decoder_layers: 6,
        suppress_tokens: Vec::new(),
    })
}

/// Frozen pretrained OpenAI Whisper Audio Encoder backed by Candle.
///
/// Decodes audio to 16 kHz mono, computes Slaney log-mel spectrograms, runs the frozen
/// Whisper `AudioEncoder`, temporally average-pools frames by `downsample_stride`,
/// and caches recent clips in RAM.
type AudioFeatureCache = HashMap<(PathBuf, usize, usize), (Vec<f32>, usize)>;

pub struct PretrainedWhisperAudioTower {
    encoder: Mutex<WhisperAudioEncoder>,
    device: CandleDevice,
    config: WhisperConfig,
    mel_filters: Vec<f32>,
    cache: Mutex<AudioFeatureCache>,
}

impl PretrainedWhisperAudioTower {
    pub fn load(safetensors_path: &Path) -> Result<Self, String> {
        if !safetensors_path.is_file() {
            return Err(format!(
                "Pretrained Whisper audio weights not found: {}",
                safetensors_path.display()
            ));
        }
        let device = select_audio_candle_device();
        let config = load_whisper_config(safetensors_path)?;
        // SAFETY: The safetensors file is opened read-only and stays immutable for the session.
        let vb = unsafe {
            CandleVarBuilder::from_mmaped_safetensors(
                &[safetensors_path],
                CandleDType::F32,
                &device,
            )
            .map_err(|e| {
                format!(
                    "Failed to mmap Whisper safetensors {}: {e}",
                    safetensors_path.display()
                )
            })?
        };
        let whisper = CandleWhisper::load(&vb, config.clone()).map_err(|e| {
            format!(
                "Failed to load Whisper audio tower from {}: {e}",
                safetensors_path.display()
            )
        })?;
        // Keep only the audio encoder; drop the unused text decoder to save memory.
        let encoder = whisper.encoder;
        let mel_filters = compute_slaney_mel_filters(
            config.num_mel_bins,
            candle_whisper::N_FFT,
            candle_whisper::SAMPLE_RATE,
        );
        println!(
            "[ZIGMA AUDIO] Loaded frozen Whisper encoder {} (mels={}, dim={}, layers={}, heads={}, device={:?})",
            safetensors_path.display(),
            config.num_mel_bins,
            config.d_model,
            config.encoder_layers,
            config.encoder_attention_heads,
            device,
        );
        Ok(Self {
            encoder: Mutex::new(encoder),
            device,
            config,
            mel_filters,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn n_mels(&self) -> usize {
        self.config.num_mel_bins
    }

    pub fn audio_dim(&self) -> usize {
        self.config.d_model
    }

    /// Encodes an audio file into `(flattened [num_tokens * audio_dim], num_tokens)`.
    pub fn encode_audio_path(
        &self,
        path: &Path,
        downsample_stride: usize,
        max_audio_tokens: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        let stride = downsample_stride.max(1);
        let max_tok = max_audio_tokens.max(1);
        let cache_key = (path.to_path_buf(), stride, max_tok);
        if let Ok(cache) = self.cache.lock() {
            if let Some(hit) = cache.get(&cache_key) {
                return Ok(hit.clone());
            }
        }

        let mut pcm = load_audio_mono_16khz(path)?;
        let active_samples = pcm.len().min(candle_whisper::N_SAMPLES);
        if pcm.len() > candle_whisper::N_SAMPLES {
            pcm.truncate(candle_whisper::N_SAMPLES);
        }
        // Whisper's conv1+conv2 expects at least 3000 mel frames (30s) or an even frame count;
        // pad up to at least 1 second (16000 samples) and keep active_frames bounded to real speech.
        let min_samples = candle_whisper::SAMPLE_RATE;
        if pcm.len() < min_samples {
            pcm.resize(min_samples, 0.0);
        }

        let mel = whisper_audio::pcm_to_mel(&self.config, &pcm, &self.mel_filters);
        let mel_frames = mel.len() / self.config.num_mel_bins;
        if mel_frames < 2 {
            return Err(format!(
                "Audio {} produced too few mel frames ({mel_frames})",
                path.display()
            ));
        }
        let usable_mel_frames = (mel_frames / 2) * 2;
        let mut mel_trimmed = Vec::with_capacity(self.config.num_mel_bins * usable_mel_frames);
        for m in 0..self.config.num_mel_bins {
            let row_start = m * mel_frames;
            mel_trimmed.extend_from_slice(&mel[row_start..row_start + usable_mel_frames]);
        }

        let mel_tensor = CandleTensor::from_vec(
            mel_trimmed,
            (1, self.config.num_mel_bins, usable_mel_frames),
            &self.device,
        )
        .map_err(|e| format!("Failed creating Whisper mel tensor: {e}"))?;

        let enc_out = {
            let mut guard = self
                .encoder
                .lock()
                .map_err(|_| "Pretrained Whisper audio encoder lock poisoned".to_string())?;
            guard
                .forward(&mel_tensor, true)
                .map_err(|e| format!("Whisper audio encoder forward failed: {e}"))?
        };
        let (_b, enc_frames, d) = enc_out
            .dims3()
            .map_err(|e| format!("Unexpected Whisper encoder output shape: {e}"))?;
        let raw_feats = enc_out
            .squeeze(0)
            .map_err(|e| format!("Failed squeezing Whisper encoder output: {e}"))?
            .contiguous()
            .map_err(|e| format!("Failed making Whisper features contiguous: {e}"))?
            .to_dtype(CandleDType::F32)
            .map_err(|e| format!("Failed casting Whisper features to f32: {e}"))?
            .flatten_all()
            .map_err(|e| format!("Failed flattening Whisper features: {e}"))?
            .to_vec1::<f32>()
            .map_err(|e| format!("Failed reading Whisper features from device: {e}"))?;

        // Trim trailing zero-padding frames to the clip's true duration, then average-pool by `stride`.
        let active_enc_frames =
            ((active_samples / (candle_whisper::HOP_LENGTH * 2)).max(stride)).min(enc_frames);
        let pooled_tokens = active_enc_frames.div_ceil(stride).min(max_tok).max(1);
        let mut pooled = vec![0.0f32; pooled_tokens * d];
        for t in 0..pooled_tokens {
            let f_start = t * stride;
            let f_end = ((t + 1) * stride).min(active_enc_frames);
            let count = (f_end.saturating_sub(f_start)).max(1) as f32;
            let dst_off = t * d;
            for f in f_start..f_end {
                let src_off = f * d;
                for c in 0..d {
                    pooled[dst_off + c] += raw_feats[src_off + c];
                }
            }
            for c in 0..d {
                pooled[dst_off + c] /= count;
            }
        }

        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() >= AUDIO_FEATURE_CACHE_LIMIT {
                cache.clear();
            }
            cache.insert(cache_key, (pooled.clone(), pooled_tokens));
        }
        Ok((pooled, pooled_tokens))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSample {
    pub audio_path: PathBuf,
    pub text: String,
}

/// Streams `(audio_path, text)` pairs from either a folder of `<audio> + <stem>.txt`
/// files or a JSONL manifest (`{"audio": "...", "text": "..."}` / `caption` / `reply`).
pub struct AudioCaptionDataset {
    samples: Vec<AudioSample>,
    cursor: usize,
    identity: String,
}

fn audio_sha256(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("Failed reading audio {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Failed reading audio {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn audio_dataset_identity(samples: &[AudioSample]) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for sample in samples {
        let text = sample.text.as_bytes();
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text);
        let fp = audio_sha256(&sample.audio_path)?;
        hasher.update(fp.as_bytes());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

impl AudioCaptionDataset {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let mut samples = Vec::new();
        if path.is_file() {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed reading audio manifest {}: {e}", path.display()))?;
            let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
            for (line_idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                    format!(
                        "Malformed audio manifest JSON on line {}: {e}",
                        line_idx + 1
                    )
                })?;
                let audio_str = val
                    .get("audio")
                    .or_else(|| val.get("audio_path"))
                    .or_else(|| val.get("wav"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        format!(
                            "Missing 'audio' field in audio manifest {} on line {}",
                            path.display(),
                            line_idx + 1
                        )
                    })?;
                let caption = val
                    .get("text")
                    .or_else(|| val.get("caption"))
                    .or_else(|| val.get("reply"))
                    .or_else(|| val.get("transcript"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if caption.is_empty() {
                    return Err(format!(
                        "Empty text/caption in audio manifest {} on line {}",
                        path.display(),
                        line_idx + 1
                    ));
                }
                let raw_path = PathBuf::from(audio_str);
                let resolved = if raw_path.is_absolute() {
                    raw_path
                } else {
                    base_dir.join(raw_path)
                };
                if !resolved.is_file() {
                    return Err(format!(
                        "Missing audio file {} referenced in {} on line {}",
                        resolved.display(),
                        path.display(),
                        line_idx + 1
                    ));
                }
                samples.push(AudioSample {
                    audio_path: resolved,
                    text: caption.to_string(),
                });
            }
        } else if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .map_err(|e| format!("Failed reading audio directory {}: {e}", path.display()))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .collect();
            entries.sort();
            for p in entries {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !matches!(ext.as_str(), "wav" | "mp3" | "m4a" | "flac" | "ogg") {
                    continue;
                }
                let txt_path = p.with_extension("txt");
                if !txt_path.is_file() {
                    continue;
                }
                let caption = std::fs::read_to_string(&txt_path)
                    .map_err(|e| format!("Failed reading caption {}: {e}", txt_path.display()))?;
                let caption = caption.trim().to_string();
                if caption.is_empty() {
                    continue;
                }
                samples.push(AudioSample {
                    audio_path: p,
                    text: caption,
                });
            }
        } else {
            return Err(format!("Audio dataset path not found: {}", path.display()));
        }

        if samples.is_empty() {
            return Err(format!(
                "No valid (audio, text) pairs found in {}",
                path.display()
            ));
        }
        let identity = audio_dataset_identity(&samples)?;
        Ok(Self {
            samples,
            cursor: 0,
            identity,
        })
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn audio_fingerprints(&self) -> Result<HashSet<String>, String> {
        self.samples
            .iter()
            .map(|s| audio_sha256(&s.audio_path))
            .collect()
    }

    pub fn next_sample(&mut self) -> &AudioSample {
        let idx = self.cursor % self.samples.len();
        self.cursor = self.cursor.wrapping_add(1);
        &self.samples[idx]
    }

    pub fn sample_at(&self, idx: usize) -> Option<&AudioSample> {
        self.samples.get(idx)
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: usize) {
        self.cursor = cursor;
    }
}

/// Initializes deterministic pseudo-random weights for the 2-layer GELU audio multimodal projector.
pub fn init_audio_weights(config: &AudioConfig, seed: u64) -> Result<Weights, String> {
    config.validate()?;
    let mut state = seed.wrapping_add(0xA5A5_5A5A_9E37_79B9);
    let mut next_vec = |len: usize, scale: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    };

    let d = config.audio_dim;
    let mut w = HashMap::with_capacity(3);
    w.insert("audio.norm.gamma".into(), vec![1.0; d]);
    w.insert(
        "audio.mm_proj_1".into(),
        next_vec(d * config.llm_d_model, (2.0 / d as f32).sqrt()),
    );
    w.insert(
        "audio.mm_proj_2".into(),
        next_vec(
            config.llm_d_model * config.llm_d_model,
            (2.0 / config.llm_d_model as f32).sqrt(),
        ),
    );
    Ok(w)
}

/// Trainable Burn 2-layer GELU Audio Multimodal Projector (`audio.norm.gamma`, `mm_proj_1`, `mm_proj_2`).
pub struct AudioEncoderModel {
    pub config: AudioConfig,
    pub device: Device,
    pub params: HashMap<String, Tensor<2>>,
}

impl AudioEncoderModel {
    pub fn new_with_checkpointing(
        config: &AudioConfig,
        weights: &Weights,
        device: Device,
        requires_grad: bool,
        gradient_checkpointing: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        let device = if requires_grad {
            if gradient_checkpointing {
                device.autodiff().gradient_checkpointing()
            } else {
                device.autodiff()
            }
        } else {
            device
        };
        let d = config.audio_dim;
        let mut params = HashMap::with_capacity(weights.len());
        for (name, data) in weights {
            let (rows, cols) = match name.as_str() {
                "audio.norm.gamma" => (1, d),
                "audio.mm_proj_1" => (d, config.llm_d_model),
                "audio.mm_proj_2" => (config.llm_d_model, config.llm_d_model),
                _ => return Err(format!("Unknown audio parameter {name}")),
            };
            if rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Invalid audio parameter {name}"));
            }
            let mut t = Tensor::from_data(TensorData::new(data.clone(), [rows, cols]), &device);
            if requires_grad {
                t = t.detach().require_grad();
            }
            params.insert(name.clone(), t);
        }
        Ok(Self {
            config: config.clone(),
            device,
            params,
        })
    }

    pub fn update_weights(&mut self, weights: &Weights, requires_grad: bool) -> Result<(), String> {
        for (name, data) in weights {
            let Some(existing) = self.params.get(name) else {
                return Err(format!("Unknown audio parameter {name}"));
            };
            let dims = existing.dims();
            if dims[0].checked_mul(dims[1]) != Some(data.len())
                || data.iter().any(|v| !v.is_finite())
            {
                return Err(format!("Invalid audio parameter {name}"));
            }
            let mut t = Tensor::from_data(TensorData::new(data.clone(), dims), &self.device);
            if requires_grad {
                t = t.detach().require_grad();
            }
            self.params.insert(name.clone(), t);
        }
        Ok(())
    }

    fn p(&self, name: &str) -> Result<Tensor<2>, String> {
        self.params
            .get(name)
            .cloned()
            .ok_or_else(|| format!("Missing audio parameter {name}"))
    }

    fn norm(&self, x: Tensor<2>, name: &str) -> Result<Tensor<2>, String> {
        let inv = (x.clone().powf_scalar(2.0).mean_dim(1) + self.config.rms_norm_eps)
            .sqrt()
            .recip();
        Ok(x * inv * self.p(name)?)
    }

    /// Projects frozen Whisper encoder features `[num_tokens, audio_dim]` into `[num_tokens, llm_d_model]`.
    pub fn encode_audio_features(
        &self,
        features: &[f32],
        num_tokens: usize,
    ) -> Result<Tensor<2>, String> {
        let d = self.config.audio_dim;
        if num_tokens == 0 || features.len() != num_tokens * d {
            return Err(format!(
                "Expected {} audio feature floats ({}x{}), got {}",
                num_tokens * d,
                num_tokens,
                d,
                features.len()
            ));
        }
        let x = Tensor::from_data(
            TensorData::new(features.to_vec(), [num_tokens, d]),
            &self.device,
        );
        let normed = self.norm(x, "audio.norm.gamma")?;
        let h = normed.matmul(self.p("audio.mm_proj_1")?);
        let act = activation::gelu(h);
        Ok(act.matmul(self.p("audio.mm_proj_2")?))
    }
}

pub struct AlmTrainState<'a> {
    pub audio_model: &'a mut AudioEncoderModel,
    pub llm_graph: &'a mut DifferentiableModel,
    pub audio_weights: &'a mut Weights,
    pub audio_m: &'a mut Weights,
    pub audio_v: &'a mut Weights,
    pub llm_weights: &'a mut Weights,
    pub llm_m: &'a mut Weights,
    pub llm_v: &'a mut Weights,
}

pub struct AlmMicroBatch<'a> {
    pub audio_features: &'a [f32],
    pub num_audio_tokens: usize,
    pub text_tokens: &'a [u32],
    pub prompt_mask_len: usize,
}

pub struct AlmAccumulatedStepConfig<'a> {
    pub trainer_cfg: &'a TrainerConfig,
    pub audio_lr: Option<f64>,
    pub llm_lr: Option<f64>,
    pub step: usize,
    pub freeze_llm: bool,
}

fn build_lr_cfg(base: &TrainerConfig, lr_override: Option<f64>) -> Result<TrainerConfig, String> {
    let mut cfg = base.clone();
    if let Some(lr) = lr_override {
        if !lr.is_finite() || lr <= 0.0 {
            return Err("Learning rate override must be finite and positive".into());
        }
        cfg.learning_rate = lr;
    }
    Ok(cfg)
}

pub fn build_alm_masked_targets(
    num_audio_tokens: usize,
    target_tokens: &[u32],
    prompt_mask_len: usize,
) -> Vec<i64> {
    let masked_text = prompt_mask_len.min(target_tokens.len());
    let mut out = Vec::with_capacity(num_audio_tokens + target_tokens.len());
    out.resize(num_audio_tokens + masked_text, IGNORE_INDEX);
    for &tok in target_tokens.iter().skip(masked_text) {
        out.push(i64::from(tok));
    }
    out
}

fn prepare_alm_batch(
    audio_model: &AudioEncoderModel,
    llm_graph: &DifferentiableModel,
    audio_features: &[f32],
    num_audio_tokens: usize,
    text_tokens: &[u32],
    prompt_mask_len: usize,
) -> Result<Tensor<1>, String> {
    if text_tokens.len() < 2 {
        return Err("Audio target text must tokenize to at least 2 tokens".into());
    }
    let max_text = llm_graph
        .config
        .max_seq_len
        .saturating_sub(num_audio_tokens);
    if max_text < 2 {
        return Err(format!(
            "max_seq_len ({}) is too small for {} audio tokens",
            llm_graph.config.max_seq_len, num_audio_tokens
        ));
    }
    let usable = text_tokens.len().min(max_text + 1);
    let input_tokens = &text_tokens[..usable - 1];
    let target_tokens = &text_tokens[1..usable];

    let audio_embeds = audio_model.encode_audio_features(audio_features, num_audio_tokens)?;
    let text_embeds = llm_graph.embeddings(input_tokens);
    let combined = Tensor::cat(vec![audio_embeds, text_embeds], 0);
    // Bidirectional prefix-LM attention over audio prefix tokens, causal over text tokens.
    let hidden = llm_graph.layers_prefix_vlm(
        combined,
        0,
        llm_graph.config.num_layers,
        num_audio_tokens,
        None,
    );
    let logits = llm_graph.head(hidden);
    let masked_targets = build_alm_masked_targets(num_audio_tokens, target_tokens, prompt_mask_len);
    llm_graph.loss_masked(logits, &masked_targets)
}

pub fn audio_eval_loss(
    audio_model: &AudioEncoderModel,
    llm_graph: &DifferentiableModel,
    audio_features: &[f32],
    num_audio_tokens: usize,
    text_tokens: &[u32],
) -> Result<f32, String> {
    let loss = prepare_alm_batch(
        audio_model,
        llm_graph,
        audio_features,
        num_audio_tokens,
        text_tokens,
        0,
    )?;
    let loss_val = values(loss)?
        .first()
        .copied()
        .ok_or_else(|| "Missing scalar ALM eval loss".to_string())?;
    if !loss_val.is_finite() {
        return Err("Non-finite ALM eval loss".into());
    }
    Ok(loss_val)
}

fn accumulate_grad_map(dst: &mut Weights, src: &Weights, label: &str) -> Result<(), String> {
    for (name, grad) in src {
        if !crate::compute::zig_kernels::check_grad_sq_finite_f32(grad) {
            return Err(format!(
                "Non-finite gradient detected in {label} parameter {name}; step aborted"
            ));
        }
        match dst.get_mut(name) {
            Some(acc) => {
                if acc.len() != grad.len() {
                    return Err(format!(
                        "Gradient length mismatch for {label} parameter {name}"
                    ));
                }
                for (a, &g) in acc.iter_mut().zip(grad.iter()) {
                    *a += g;
                }
            }
            None => {
                dst.insert(name.clone(), grad.clone());
            }
        }
    }
    Ok(())
}

/// Runs one gradient-accumulated Audio-Language optimizer step across `batches`.
pub fn audio_train_step_accumulated(
    state: &mut AlmTrainState<'_>,
    batches: &[AlmMicroBatch<'_>],
    cfg: &AlmAccumulatedStepConfig<'_>,
) -> Result<(f32, f64), String> {
    if batches.is_empty() {
        return Err("ALM step requires at least one micro-batch".into());
    }
    let audio_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.audio_lr)?;
    let llm_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.llm_lr)?;

    let mut acc_a_grads = Weights::with_capacity(state.audio_model.params.len());
    let mut acc_l_grads = Weights::new();
    let mut loss_sum = 0.0f64;

    for batch in batches {
        let loss = prepare_alm_batch(
            state.audio_model,
            state.llm_graph,
            batch.audio_features,
            batch.num_audio_tokens,
            batch.text_tokens,
            batch.prompt_mask_len,
        )?;
        let loss_val = values(loss.clone())?
            .first()
            .copied()
            .ok_or_else(|| "Missing scalar ALM loss".to_string())?;
        if !loss_val.is_finite() {
            return Err(
                "Non-finite ALM loss detected; step aborted without mutating weights".into(),
            );
        }
        loss_sum += f64::from(loss_val);

        let mut grads = loss.backward();
        let mut a_grads = Weights::with_capacity(state.audio_model.params.len());
        for (name, tensor) in &state.audio_model.params {
            if let Some(g) = tensor.grad_remove(&mut grads) {
                a_grads.insert(name.clone(), values(g)?);
            }
        }
        let mut l_grads = Weights::new();
        if !cfg.freeze_llm {
            for (name, tensor) in &state.llm_graph.params {
                if let Some(g) = tensor.grad_remove(&mut grads) {
                    l_grads.insert(name.clone(), values(g)?);
                }
            }
        }
        drop(grads);

        accumulate_grad_map(&mut acc_a_grads, &a_grads, "audio")?;
        if !cfg.freeze_llm && !l_grads.is_empty() {
            accumulate_grad_map(&mut acc_l_grads, &l_grads, "llm")?;
        }
    }

    let inv_micro = 1.0f32 / batches.len() as f32;
    scale_gradients(&mut acc_a_grads, inv_micro);
    scale_gradients(&mut acc_l_grads, inv_micro);

    let a_norm_sq = checked_grad_norm_sq(&acc_a_grads).ok_or_else(|| {
        "Non-finite ALM audio gradient detected; step aborted without mutating weights".to_string()
    })?;
    let l_norm_sq = if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        checked_grad_norm_sq(&acc_l_grads).ok_or_else(|| {
            "Non-finite ALM LLM gradient detected; step aborted without mutating weights"
                .to_string()
        })?
    } else {
        0.0
    };
    let global_norm = (a_norm_sq + l_norm_sq).sqrt();
    if !global_norm.is_finite() {
        return Err("Non-finite global ALM gradient norm; step aborted".into());
    }

    let clip_scale = compute_grad_clip_scale(global_norm, cfg.trainer_cfg.grad_clip_norm);
    scale_gradients(&mut acc_a_grads, clip_scale);
    scale_gradients(&mut acc_l_grads, clip_scale);

    adamw(
        state.audio_weights,
        &acc_a_grads,
        state.audio_m,
        state.audio_v,
        &audio_cfg,
        cfg.step,
    )?;
    state
        .audio_model
        .update_weights(state.audio_weights, true)?;

    if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        adamw(
            state.llm_weights,
            &acc_l_grads,
            state.llm_m,
            state.llm_v,
            &llm_cfg,
            cfg.step,
        )?;
        state.llm_graph.update_weights(state.llm_weights)?;
    }

    Ok(((loss_sum / batches.len() as f64) as f32, global_norm))
}

/// Request parameters for native Audio-Language generation (`--generate --audio <WAV>`).
pub struct AudioGenerateRequest<'a> {
    pub audio_config: &'a AudioConfig,
    pub audio_weights: &'a Weights,
    pub llm_config: &'a TransformerConfig,
    pub llm_weights: &'a Weights,
    pub tokenizer: &'a dyn Tokenizer,
    pub audio_path: &'a Path,
    pub prompt: &'a str,
    pub max_new_tokens: usize,
    pub device: Device,
}

/// Generates an autoregressive text response conditioned on an input audio clip + optional text prompt.
pub fn generate_audio_response(req: &AudioGenerateRequest<'_>) -> Result<String, String> {
    let whisper_path = req
        .audio_config
        .pretrained_whisper_path
        .as_deref()
        .ok_or_else(|| "AudioConfig is missing pretrained_whisper_path".to_string())?;
    let tower = PretrainedWhisperAudioTower::load(Path::new(whisper_path))?;
    let (feats, n_audio_tokens) = tower.encode_audio_path(
        req.audio_path,
        req.audio_config.downsample_stride,
        req.audio_config.max_audio_tokens,
    )?;

    let audio_model = AudioEncoderModel::new_with_checkpointing(
        req.audio_config,
        req.audio_weights,
        req.device.clone(),
        false,
        false,
    )?;
    let llm_graph = DifferentiableModel::new(req.llm_config, req.llm_weights, req.device.clone())?;
    let audio_embeds = audio_model.encode_audio_features(&feats, n_audio_tokens)?;
    let mut prompt_ids = req.tokenizer.encode(req.prompt);
    if prompt_ids.is_empty() {
        prompt_ids.push(0);
    }

    let rep_penalty = 1.18f32;
    let mut generated: Vec<u32> = Vec::new();
    for _ in 0..req.max_new_tokens {
        let max_text = req.llm_config.max_seq_len.saturating_sub(n_audio_tokens);
        if prompt_ids.len() > max_text {
            let start = prompt_ids.len() - max_text;
            prompt_ids = prompt_ids[start..].to_vec();
        }
        let text_embeds = llm_graph.embeddings(&prompt_ids);
        let combined = Tensor::cat(vec![audio_embeds.clone(), text_embeds], 0);
        let hidden = llm_graph.layers_prefix_vlm(
            combined,
            0,
            req.llm_config.num_layers,
            n_audio_tokens,
            None,
        );
        let logits = llm_graph.head(hidden);
        let total = n_audio_tokens + prompt_ids.len();
        let mut last_logits =
            values(logits.slice([total - 1..total, 0..req.llm_config.vocab_size]))?;
        for &prev in &generated {
            let idx = prev as usize;
            if let Some(score) = last_logits.get_mut(idx) {
                if *score > 0.0 {
                    *score /= rep_penalty;
                } else {
                    *score *= rep_penalty;
                }
            }
        }
        let next_token = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
        generated.push(next_token);
        prompt_ids.push(next_token);

        let decoded_so_far = req.tokenizer.decode(&generated);
        if let Some(pos) = decoded_so_far
            .find("<|endoftext|>")
            .or_else(|| decoded_so_far.find("<|im_end|>"))
            .or_else(|| decoded_so_far.find("\n\n"))
        {
            return Ok(decoded_so_far[..pos].trim().to_string());
        }
    }
    Ok(req.tokenizer.decode(&generated).trim().to_string())
}

pub struct AudioCheckpointState {
    pub config: AudioConfig,
    pub weights: Weights,
    pub optimizer_m: Weights,
    pub optimizer_v: Weights,
    pub step: usize,
    pub dataset_cursor: usize,
    pub dataset_identity: Option<String>,
    pub loss: f32,
}

#[derive(Serialize, Deserialize)]
struct AudioCheckpointHeader {
    #[serde(default)]
    version: u32,
    config: AudioConfig,
    step: usize,
    loss: f32,
    #[serde(default)]
    dataset_cursor: usize,
    #[serde(default)]
    dataset_identity: Option<String>,
    #[serde(default)]
    weights_file: String,
    #[serde(default)]
    weights_sha256: Option<String>,
    #[serde(default)]
    optimizer_m_file: Option<String>,
    #[serde(default)]
    optimizer_m_sha256: Option<String>,
    #[serde(default)]
    optimizer_v_file: Option<String>,
    #[serde(default)]
    optimizer_v_sha256: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_verified_bin(
    dir: &Path,
    file_name: &str,
    expected_sha: Option<&str>,
) -> Result<Weights, String> {
    let path = dir.join(file_name);
    let bin =
        std::fs::read(&path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    if let Some(expected) = expected_sha {
        let actual = sha256_hex(&bin);
        if actual != expected {
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected}, got {actual}",
                path.display()
            ));
        }
    }
    Ok(unpack_weights_bin(&bin))
}

/// Atomically persists ALM audio projector weights, AdamW moments, cursor, and SHA-256 digests.
pub fn save_audio_checkpoint_state(
    dir: &Path,
    state: &AudioCheckpointState,
) -> Result<PathBuf, String> {
    state.config.validate()?;
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed creating audio ckpt dir {}: {e}", dir.display()))?;

    let weights_file = "audio_weights.zbin";
    let opt_m_file = "audio_opt_m.zbin";
    let opt_v_file = "audio_opt_v.zbin";

    let w_bytes = pack_weights_bin(&state.weights);
    let m_bytes = pack_weights_bin(&state.optimizer_m);
    let v_bytes = pack_weights_bin(&state.optimizer_v);

    write_file_atomic(&dir.join(weights_file), &w_bytes)?;
    write_file_atomic(&dir.join(opt_m_file), &m_bytes)?;
    write_file_atomic(&dir.join(opt_v_file), &v_bytes)?;

    let header = AudioCheckpointHeader {
        version: 1,
        config: state.config.clone(),
        step: state.step,
        loss: state.loss,
        dataset_cursor: state.dataset_cursor,
        dataset_identity: state.dataset_identity.clone(),
        weights_file: weights_file.to_string(),
        weights_sha256: Some(sha256_hex(&w_bytes)),
        optimizer_m_file: Some(opt_m_file.to_string()),
        optimizer_m_sha256: Some(sha256_hex(&m_bytes)),
        optimizer_v_file: Some(opt_v_file.to_string()),
        optimizer_v_sha256: Some(sha256_hex(&v_bytes)),
    };
    let meta_json = serde_json::to_string_pretty(&header).map_err(|e| e.to_string())?;
    write_file_atomic(&dir.join("audio_meta.json"), meta_json.as_bytes())?;
    Ok(dir.to_path_buf())
}

pub fn load_audio_checkpoint_state(dir: &Path) -> Result<AudioCheckpointState, String> {
    let meta_path = dir.join("audio_meta.json");
    let meta_str = std::fs::read_to_string(&meta_path)
        .map_err(|e| format!("Failed reading {}: {e}", meta_path.display()))?;
    let header: AudioCheckpointHeader =
        serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;
    header.config.validate()?;

    let weights_file = if header.weights_file.is_empty() {
        "audio_weights.zbin"
    } else {
        header.weights_file.as_str()
    };
    let weights = read_verified_bin(dir, weights_file, header.weights_sha256.as_deref())?;
    let optimizer_m = match header.optimizer_m_file.as_deref() {
        Some(file) => read_verified_bin(dir, file, header.optimizer_m_sha256.as_deref())?,
        None => Weights::new(),
    };
    let optimizer_v = match header.optimizer_v_file.as_deref() {
        Some(file) => read_verified_bin(dir, file, header.optimizer_v_sha256.as_deref())?,
        None => Weights::new(),
    };
    Ok(AudioCheckpointState {
        config: header.config,
        weights,
        optimizer_m,
        optimizer_v,
        step: header.step,
        dataset_cursor: header.dataset_cursor,
        dataset_identity: header.dataset_identity,
        loss: header.loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::TransformerLm;
    use crate::training::tokenizer::{ByteTokenizer, Tokenizer};

    #[test]
    fn slaney_mel_filters_have_expected_shape_and_finite_nonnegative_weights() {
        let filters = compute_slaney_mel_filters(80, 400, 16000);
        assert_eq!(filters.len(), 80 * 201);
        assert!(filters.iter().all(|&v| v.is_finite() && v >= 0.0));
        assert!(filters.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn audio_projector_trains_and_checkpoint_roundtrips() {
        let llm_cfg = TransformerConfig {
            vocab_size: 256,
            d_model: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let a_cfg = AudioConfig {
            sample_rate: 16000,
            n_mels: 80,
            audio_dim: 24,
            downsample_stride: 8,
            max_audio_tokens: 16,
            llm_d_model: 32,
            rms_norm_eps: 1e-5,
            pretrained_whisper_path: Some("/virtual/whisper-base.en/model.safetensors".into()),
        };
        let mut a_weights = init_audio_weights(&a_cfg, 7).expect("init audio weights");
        assert_eq!(a_weights.len(), 3);

        let llm = TransformerLm::new_seeded(llm_cfg.clone(), 9);
        let mut l_weights = llm.export_weights();
        let dev = Device::flex();
        let mut a_model =
            AudioEncoderModel::new_with_checkpointing(&a_cfg, &a_weights, dev.clone(), true, false)
                .unwrap();
        let mut l_graph = DifferentiableModel::new_for_stage_with_checkpointing(
            &llm_cfg,
            &l_weights,
            dev,
            0..llm_cfg.num_layers,
            true,
            true,
            false,
        )
        .unwrap();

        let n_audio = 6;
        let feats = vec![0.15f32; n_audio * a_cfg.audio_dim];
        let tok = ByteTokenizer;
        let tokens = tok.encode("hello cora audio test");
        let trainer_cfg = TrainerConfig {
            learning_rate: 1e-3,
            grad_clip_norm: 1.0,
            ..Default::default()
        };
        let (mut am, mut av, mut lm, mut lv) = (
            Weights::new(),
            Weights::new(),
            Weights::new(),
            Weights::new(),
        );
        let mut state = AlmTrainState {
            audio_model: &mut a_model,
            llm_graph: &mut l_graph,
            audio_weights: &mut a_weights,
            audio_m: &mut am,
            audio_v: &mut av,
            llm_weights: &mut l_weights,
            llm_m: &mut lm,
            llm_v: &mut lv,
        };
        let (loss, gnorm) = audio_train_step_accumulated(
            &mut state,
            &[AlmMicroBatch {
                audio_features: &feats,
                num_audio_tokens: n_audio,
                text_tokens: &tokens,
                prompt_mask_len: 0,
            }],
            &AlmAccumulatedStepConfig {
                trainer_cfg: &trainer_cfg,
                audio_lr: Some(1e-3),
                llm_lr: None,
                step: 0,
                freeze_llm: true,
            },
        )
        .expect("alm train step");
        assert!(loss.is_finite() && gnorm.is_finite() && gnorm > 0.0);

        let eval = audio_eval_loss(state.audio_model, state.llm_graph, &feats, n_audio, &tokens)
            .expect("alm eval");
        assert!(eval.is_finite());

        let tmp = std::env::temp_dir().join(format!("zigma_alm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        save_audio_checkpoint_state(
            &tmp,
            &AudioCheckpointState {
                config: a_cfg.clone(),
                weights: a_weights.clone(),
                optimizer_m: am,
                optimizer_v: av,
                step: 1,
                dataset_cursor: 3,
                dataset_identity: Some("sha256:alm-test".into()),
                loss,
            },
        )
        .expect("save audio ckpt");
        let restored = load_audio_checkpoint_state(&tmp).expect("load audio ckpt");
        assert_eq!(restored.config, a_cfg);
        assert_eq!(restored.step, 1);
        assert_eq!(restored.dataset_cursor, 3);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

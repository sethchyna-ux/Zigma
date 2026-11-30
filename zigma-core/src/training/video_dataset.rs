//! Spatiotemporal Video Dataset Loader (`MP4`/`MOV`/`WebM`/`MKV`, Animated `GIF`, and Frame Directories).
//!
//! Pairs video clips with sibling `.txt` captions, extracts strided/uniformly-sampled RGB frame sequences
//! via zero-temp-file `ffmpeg` raw RGB24 pipes or native Rust GIF/image decoding, applies synchronized
//! aspect-ratio bucketing and horizontal flips across all frames in a clip, and computes deterministic
//! SHA-256 dataset provenance digests for resumable training.

use crate::training::image_lora::compute_aspect_bucket;
use image::codecs::gif::GifDecoder;
use image::{imageops::FilterType, AnimationDecoder, DynamicImage, RgbImage};
use sha2::{Digest, Sha256};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoClipSource {
    /// Container video file (`.mp4`, `.mov`, `.webm`, `.mkv`) decoded via `ffmpeg` stdout pipe.
    ContainerFile(PathBuf),
    /// Animated `.gif` file decoded natively via `image::codecs::gif::GifDecoder`.
    GifFile(PathBuf),
    /// Directory of ordered frame images (`.png`, `.jpg`, `.jpeg`, `.webp`).
    FrameDirectory {
        dir: PathBuf,
        frame_paths: Vec<PathBuf>,
    },
}

impl VideoClipSource {
    pub fn display_path(&self) -> &Path {
        match self {
            Self::ContainerFile(p) | Self::GifFile(p) => p.as_path(),
            Self::FrameDirectory { dir, .. } => dir.as_path(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoTrainingSample {
    pub source: VideoClipSource,
    pub caption: String,
    pub stem: String,
}

#[derive(Debug, Clone)]
pub struct PreprocessedVideoClip {
    /// `num_frames` RGB images resized/cropped to `(bucket_w, bucket_h)`.
    pub frames: Vec<DynamicImage>,
    /// Optional horizontally-flipped sequence (synchronized across all frames).
    pub flipped_frames: Option<Vec<DynamicImage>>,
    pub bucket: (usize, usize),
    pub sdxl_time_ids: [f32; 6],
    pub caption: String,
}

fn is_container_video_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "mov" | "webm" | "mkv"
    )
}

fn is_frame_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        })
}

/// Scans `video_dir` for video container files, animated `.gif`s, and frame-sequence subdirectories,
/// pairing each clip with `<stem>.txt` (or `<dir>/caption.txt`) and falling back to `default_caption`.
pub fn collect_video_samples(
    video_dir: &Path,
    default_caption: &str,
) -> Result<Vec<VideoTrainingSample>, String> {
    if !video_dir.is_dir() {
        return Err(format!(
            "Video dataset directory does not exist: {}",
            video_dir.display()
        ));
    }
    let fallback = if default_caption.trim().is_empty() {
        "cinematic motion video".to_string()
    } else {
        default_caption.trim().to_string()
    };

    let entries = std::fs::read_dir(video_dir)
        .map_err(|e| format!("Failed reading {}: {e}", video_dir.display()))?;
    let mut samples = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        let Some(stem_os) = path.file_stem() else {
            continue;
        };
        let stem = stem_os.to_string_lossy().to_string();
        if stem.starts_with('.') {
            continue;
        }

        if path.is_file() {
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let source = if ext.eq_ignore_ascii_case("gif") {
                VideoClipSource::GifFile(path.clone())
            } else if is_container_video_ext(ext) {
                VideoClipSource::ContainerFile(path.clone())
            } else {
                continue;
            };
            let txt_path = path.with_extension("txt");
            let caption = std::fs::read_to_string(&txt_path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| fallback.clone());
            samples.push(VideoTrainingSample {
                source,
                caption,
                stem,
            });
        } else if path.is_dir() {
            let mut frame_paths: Vec<PathBuf> = std::fs::read_dir(&path)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && is_frame_image_ext(p))
                .collect();
            frame_paths.sort();
            if frame_paths.len() >= 2 {
                let sibling_txt = video_dir.join(format!("{stem}.txt"));
                let inner_txt = path.join("caption.txt");
                let caption = std::fs::read_to_string(&sibling_txt)
                    .or_else(|_| std::fs::read_to_string(&inner_txt))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| fallback.clone());
                samples.push(VideoTrainingSample {
                    source: VideoClipSource::FrameDirectory {
                        dir: path,
                        frame_paths,
                    },
                    caption,
                    stem,
                });
            }
        }
    }

    samples.sort_by(|a, b| a.stem.cmp(&b.stem));
    if samples.is_empty() {
        return Err(format!(
            "No video clips (.mp4/.mov/.webm/.mkv/.gif or >=2-frame folders) found in {}",
            video_dir.display()
        ));
    }
    Ok(samples)
}

/// Computes a deterministic SHA-256 hex digest over sorted clip contents and captions.
pub fn compute_video_dataset_sha256(samples: &[VideoTrainingSample]) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for sample in samples {
        hasher.update(sample.stem.as_bytes());
        hasher.update(b"\0");
        hasher.update(sample.caption.as_bytes());
        hasher.update(b"\0");
        match &sample.source {
            VideoClipSource::ContainerFile(p) | VideoClipSource::GifFile(p) => {
                hash_file_into(p, &mut hasher)?;
            }
            VideoClipSource::FrameDirectory { frame_paths, .. } => {
                for fp in frame_paths {
                    hash_file_into(fp, &mut hasher)?;
                }
            }
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_file_into(path: &Path, hasher: &mut Sha256) -> Result<(), String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Failed opening {} for hashing: {e}", path.display()))?;
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(())
}

/// Computes `num_frames` monotonically non-decreasing frame indices from `total_available` frames
/// honoring `frame_stride` when sufficient frames exist and uniformly resampling when shorter.
pub fn select_temporal_frame_indices(
    total_available: usize,
    num_frames: usize,
    frame_stride: usize,
) -> Result<Vec<usize>, String> {
    if total_available < 2 {
        return Err(format!(
            "Video clip must contain at least 2 frames, got {total_available}"
        ));
    }
    if num_frames < 2 {
        return Err(format!("num_frames must be >= 2, got {num_frames}"));
    }
    let stride = frame_stride.max(1);
    let span_needed = (num_frames - 1) * stride + 1;
    if total_available >= span_needed {
        let start = (total_available - span_needed) / 2;
        Ok((0..num_frames).map(|i| start + i * stride).collect())
    } else {
        let last = total_available - 1;
        Ok((0..num_frames)
            .map(|i| ((i * last) + (num_frames - 1) / 2) / (num_frames - 1))
            .collect())
    }
}

fn decode_gif_frames(path: &Path) -> Result<Vec<DynamicImage>, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("Failed opening GIF {}: {e}", path.display()))?;
    let decoder = GifDecoder::new(BufReader::new(file))
        .map_err(|e| format!("Invalid GIF {}: {e}", path.display()))?;
    let raw_frames = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("Failed decoding GIF frames {}: {e}", path.display()))?;
    if raw_frames.len() < 2 {
        return Err(format!(
            "GIF {} has only {} frame(s); video training requires >= 2 frames",
            path.display(),
            raw_frames.len()
        ));
    }
    Ok(raw_frames
        .into_iter()
        .map(|f| DynamicImage::ImageRgba8(f.into_buffer()))
        .collect())
}

fn probe_video_dimensions_ffprobe(path: &Path) -> Result<(u32, u32), String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
            &path.to_string_lossy(),
        ])
        .output()
        .map_err(|e| {
            format!(
                "Failed invoking ffprobe for {} (install ffmpeg/ffprobe for MP4/MOV/WebM decoding): {e}",
                path.display()
            )
        })?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_line = text.lines().next().unwrap_or("").trim();
    let (w_str, h_str) = first_line.split_once('x').ok_or_else(|| {
        format!(
            "Unexpected ffprobe geometry '{first_line}' for {}",
            path.display()
        )
    })?;
    let w: u32 = w_str
        .trim()
        .parse()
        .map_err(|_| format!("Invalid video width '{w_str}'"))?;
    let h: u32 = h_str
        .trim()
        .parse()
        .map_err(|_| format!("Invalid video height '{h_str}'"))?;
    if w == 0 || h == 0 {
        return Err(format!(
            "Zero video dimensions {w}x{h} in {}",
            path.display()
        ));
    }
    Ok((w, h))
}

fn decode_container_frames_ffmpeg(
    path: &Path,
    max_raw_frames: usize,
) -> Result<Vec<DynamicImage>, String> {
    let (w, h) = probe_video_dimensions_ffprobe(path)?;
    let frame_bytes = (w as usize) * (h as usize) * 3;
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-frames:v",
            &max_raw_frames.max(2).to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed spawning ffmpeg for {}: {e}", path.display()))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Missing ffmpeg stdout pipe".to_string())?;
    let mut frames = Vec::new();
    loop {
        let mut buf = vec![0u8; frame_bytes];
        match read_exact_or_eof(&mut stdout, &mut buf)? {
            true => {
                let rgb = RgbImage::from_raw(w, h, buf)
                    .ok_or_else(|| "Invalid RGB24 frame buffer from ffmpeg".to_string())?;
                frames.push(DynamicImage::ImageRgb8(rgb));
                if frames.len() >= max_raw_frames {
                    break;
                }
            }
            false => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    if frames.len() < 2 {
        return Err(format!(
            "Decoded fewer than 2 video frames ({}) from {}",
            frames.len(),
            path.display()
        ));
    }
    Ok(frames)
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        let n = r
            .read(&mut buf[read_total..])
            .map_err(|e| format!("Video stream read error: {e}"))?;
        if n == 0 {
            return Ok(false);
        }
        read_total += n;
    }
    Ok(true)
}

/// Loads, temporally samples, crops, resizes, and optionally horizontally flips all `num_frames`
/// of a `VideoTrainingSample` using a consistent spatial geometry across the entire clip.
pub fn load_and_preprocess_video_clip(
    sample: &VideoTrainingSample,
    resolution: usize,
    num_frames: usize,
    frame_stride: usize,
    aspect_bucketing: bool,
    include_flipped: bool,
) -> Result<PreprocessedVideoClip, String> {
    let max_decode = ((num_frames.max(2) - 1) * frame_stride.max(1) + 1)
        .saturating_mul(2)
        .clamp(16, 256);

    let selected_raw: Vec<DynamicImage> = match &sample.source {
        VideoClipSource::GifFile(p) => {
            let all = decode_gif_frames(p)?;
            let indices = select_temporal_frame_indices(all.len(), num_frames, frame_stride)?;
            indices.into_iter().map(|i| all[i].clone()).collect()
        }
        VideoClipSource::ContainerFile(p) => {
            let all = decode_container_frames_ffmpeg(p, max_decode)?;
            let indices = select_temporal_frame_indices(all.len(), num_frames, frame_stride)?;
            indices.into_iter().map(|i| all[i].clone()).collect()
        }
        VideoClipSource::FrameDirectory { frame_paths, .. } => {
            let indices =
                select_temporal_frame_indices(frame_paths.len(), num_frames, frame_stride)?;
            let mut decoded = Vec::with_capacity(indices.len());
            for idx in indices {
                let fp = &frame_paths[idx];
                let img = image::open(fp)
                    .map_err(|e| format!("Failed opening frame {}: {e}", fp.display()))?;
                decoded.push(img);
            }
            decoded
        }
    };

    let first = selected_raw
        .first()
        .ok_or_else(|| "Empty frame sequence".to_string())?;
    let (orig_w, orig_h) = (first.width(), first.height());
    let (target_w, target_h, center_square) = if aspect_bucketing {
        let (bw, bh) = compute_aspect_bucket(orig_w, orig_h, resolution);
        (bw, bh, false)
    } else {
        let sq = (resolution / 8).max(8) * 8;
        (sq, sq, true)
    };

    let mut out_frames = Vec::with_capacity(num_frames);
    let mut out_flipped = include_flipped.then(|| Vec::with_capacity(num_frames));
    let mut sdxl_time_ids = [
        orig_h as f32,
        orig_w as f32,
        0.0,
        0.0,
        target_h as f32,
        target_w as f32,
    ];

    for (f_idx, raw) in selected_raw.into_iter().enumerate() {
        let (fw, fh) = (raw.width(), raw.height());
        let (cropped, c_top, c_left) = if center_square {
            let side = fw.min(fh);
            let left = (fw - side) / 2;
            let top = (fh - side) / 2;
            (raw.crop_imm(left, top, side, side), top, left)
        } else {
            let target_ar = target_w as f64 / target_h.max(1) as f64;
            let orig_ar = fw as f64 / fh.max(1) as f64;
            if orig_ar > target_ar {
                let crop_w = ((fh as f64 * target_ar).round() as u32).clamp(1, fw);
                let left = (fw - crop_w) / 2;
                (raw.crop_imm(left, 0, crop_w, fh), 0, left)
            } else {
                let crop_h = ((fw as f64 / target_ar).round() as u32).clamp(1, fh);
                let top = (fh - crop_h) / 2;
                (raw.crop_imm(0, top, fw, crop_h), top, 0)
            }
        };
        if f_idx == 0 {
            sdxl_time_ids[2] = c_top as f32;
            sdxl_time_ids[3] = c_left as f32;
        }
        let resized = cropped.resize_exact(target_w as u32, target_h as u32, FilterType::Triangle);
        if let Some(ref mut fl_vec) = out_flipped {
            fl_vec.push(resized.fliph());
        }
        out_frames.push(resized);
    }

    Ok(PreprocessedVideoClip {
        frames: out_frames,
        flipped_frames: out_flipped,
        bucket: (target_w, target_h),
        sdxl_time_ids,
        caption: sample.caption.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::{Delay, Frame, Rgba, RgbaImage};

    #[test]
    fn temporal_frame_index_selection_handles_strided_and_short_clips() {
        // 20 frames available, want 4 frames at stride 3 -> span = 10, centered at (20-10)/2 = 5
        assert_eq!(
            select_temporal_frame_indices(20, 4, 3).unwrap(),
            vec![5, 8, 11, 14]
        );
        // Short clip (3 frames available, want 5 frames) -> monotonically spans 0..=2
        let resampled = select_temporal_frame_indices(3, 5, 2).unwrap();
        assert_eq!(resampled.len(), 5);
        assert_eq!(*resampled.first().unwrap(), 0);
        assert_eq!(*resampled.last().unwrap(), 2);
        // 1-frame clip rejected
        assert!(select_temporal_frame_indices(1, 4, 1).is_err());
    }

    #[test]
    fn gif_and_frame_folder_collection_and_preprocessing_work_end_to_end() {
        let dir = std::env::temp_dir().join(format!("zigma_vid_ds_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Write a synthetic 4-frame animated GIF + caption
        let gif_path = dir.join("clip_a.gif");
        {
            let file = std::fs::File::create(&gif_path).unwrap();
            let mut enc = GifEncoder::new(file);
            enc.set_repeat(Repeat::Infinite).unwrap();
            for f in 0..4u8 {
                let mut img = RgbaImage::new(96, 64);
                for (x, y, px) in img.enumerate_pixels_mut() {
                    *px = Rgba([
                        (x as u8).wrapping_add(f * 30),
                        (y as u8).wrapping_add(f * 15),
                        140,
                        255,
                    ]);
                }
                enc.encode_frame(Frame::from_parts(
                    img,
                    0,
                    0,
                    Delay::from_numer_denom_ms(80, 1),
                ))
                .unwrap();
            }
        }
        std::fs::write(dir.join("clip_a.txt"), "neon synthwave pan").unwrap();

        // 2. Write a 3-frame PNG directory clip
        let seq_dir = dir.join("clip_b");
        std::fs::create_dir_all(&seq_dir).unwrap();
        for f in 0..3u8 {
            let img = RgbaImage::from_pixel(64, 64, Rgba([f * 60, 100, 200, 255]));
            img.save(seq_dir.join(format!("frame_{f:03}.png"))).unwrap();
        }

        let samples = collect_video_samples(&dir, "fallback motion").unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].caption, "neon synthwave pan");
        assert_eq!(samples[1].caption, "fallback motion");

        let sha_a = compute_video_dataset_sha256(&samples).unwrap();
        let sha_b = compute_video_dataset_sha256(&samples).unwrap();
        assert_eq!(sha_a, sha_b);

        let clip = load_and_preprocess_video_clip(&samples[0], 64, 4, 1, false, true).unwrap();
        assert_eq!(clip.frames.len(), 4);
        assert_eq!(clip.flipped_frames.as_ref().unwrap().len(), 4);
        assert_eq!(clip.bucket, (64, 64));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

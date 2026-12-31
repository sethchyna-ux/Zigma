//! Restricted Zigma IR -> WGSL compiler. Naga is the final type/control-flow
//! validator. The legacy handwritten PTX/SPIR-V emitters are not executable.
use super::ir::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslDiagnostic {
    pub line: Option<usize>,
    pub column: Option<usize>,
    pub message: String,
}

impl std::fmt::Display for WgslDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.line, self.column) {
            (Some(l), Some(c)) => write!(f, "line {l}, col {c}: {}", self.message),
            (Some(l), None) => write!(f, "line {l}: {}", self.message),
            _ => write!(f, "{}", self.message),
        }
    }
}

/// Uniform payload bound at `@group(0) @binding(2)` for Image Studio custom WGSL compute nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudioUniforms {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub seed: u32,
    pub u: [f32; 8],
}

impl Default for StudioUniforms {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            channels: 4,
            seed: 42,
            u: [0.0; 8],
        }
    }
}

impl StudioUniforms {
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.width.to_le_bytes());
        out[4..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..12].copy_from_slice(&self.channels.to_le_bytes());
        out[12..16].copy_from_slice(&self.seed.to_le_bytes());
        for (i, v) in self.u.iter().enumerate() {
            let start = 16 + i * 4;
            out[start..start + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Built-in Image Studio WGSL shader template metadata.
#[derive(Debug, Clone)]
pub struct StudioWgslPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub default_uniforms: [f32; 8],
    pub uniform_labels: [&'static str; 4],
    pub source: &'static str,
}

/// Validates arbitrary user-authored WGSL source using Naga and returns a `CompiledWgsl`
/// ready for cached execution on `WgpuEngine`, or a structured diagnostic with line/column info.
pub fn validate_raw_wgsl(source: &str) -> std::result::Result<CompiledWgsl, WgslDiagnostic> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(WgslDiagnostic {
            line: Some(1),
            column: Some(1),
            message: "WGSL source is empty".into(),
        });
    }
    let module = naga::front::wgsl::parse_str(source).map_err(|err| {
        let loc = err.location(source);
        WgslDiagnostic {
            line: loc.map(|l| l.line_number as usize),
            column: loc.map(|l| l.line_position as usize),
            message: err.emit_to_string(source),
        }
    })?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|err| WgslDiagnostic {
        line: None,
        column: None,
        message: err.emit_to_string(source),
    })?;

    let main_ep = module
        .entry_points
        .iter()
        .find(|ep| ep.stage == naga::ShaderStage::Compute && ep.name == "main")
        .ok_or_else(|| WgslDiagnostic {
            line: Some(1),
            column: Some(1),
            message: "WGSL shader must define `@compute @workgroup_size(...) fn main(...)`".into(),
        })?;

    let mut read_bindings = 0usize;
    let mut write_bindings = 0usize;
    for (_, gv) in module.global_variables.iter() {
        if gv.binding.is_some() {
            match gv.space {
                naga::AddressSpace::Storage { access } => {
                    if access.contains(naga::StorageAccess::STORE) {
                        write_bindings += 1;
                    } else {
                        read_bindings += 1;
                    }
                }
                naga::AddressSpace::Uniform => {
                    read_bindings += 1;
                }
                _ => {}
            }
        }
    }
    if write_bindings == 0 {
        return Err(WgslDiagnostic {
            line: None,
            column: None,
            message:
                "Compute shader must declare at least one `var<storage, read_write>` output buffer"
                    .into(),
        });
    }

    let hash = format!(
        "{:x}",
        Sha256::digest(format!("zigma-raw-wgsl-v1:{source}"))
    );
    Ok(CompiledWgsl {
        source: source.to_string(),
        hash,
        workgroup_size: main_ep.workgroup_size,
        inputs: read_bindings,
        outputs: write_bindings,
        input_alignments: vec![4; read_bindings],
        output_alignments: vec![4; write_bindings],
        shared_bytes: 0,
    })
}

/// Returns the 5 built-in Image Studio WGSL post-processing & latent kernel templates.
pub fn studio_wgsl_presets() -> Vec<StudioWgslPreset> {
    vec![
        StudioWgslPreset {
            id: "film_grain_halation",
            label: "Film Grain & Halation",
            description: "Organic luminance-weighted film grain plus warm highlight halation bloom",
            default_uniforms: [0.06, 0.25, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0],
            uniform_labels: [
                "Grain Amount",
                "Halation Strength",
                "Highlight Thresh",
                "Unused",
            ],
            source: STUDIO_WGSL_FILM_GRAIN_HALATION,
        },
        StudioWgslPreset {
            id: "levels_rgb_curves",
            label: "Levels / RGB Curves",
            description: "Black/white level remapping, midtone gamma, and RGB channel balance",
            default_uniforms: [0.02, 0.98, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            uniform_labels: ["Black Point", "White Point", "Gamma", "Red Gain"],
            source: STUDIO_WGSL_LEVELS_RGB,
        },
        StudioWgslPreset {
            id: "frequency_sharpen",
            label: "Frequency-Separated Sharpen",
            description: "3x3 Gaussian low-pass subtraction high-frequency detail sharpen",
            default_uniforms: [0.65, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            uniform_labels: ["Sharpen Amount", "Threshold", "Unused", "Unused"],
            source: STUDIO_WGSL_FREQUENCY_SHARPEN,
        },
        StudioWgslPreset {
            id: "chromatic_aberration_vignette",
            label: "Chromatic Aberration & Vignette",
            description: "Radial red/blue channel dispersion with smooth optical lens vignette",
            default_uniforms: [3.0, 0.35, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0],
            uniform_labels: ["CA Pixels", "Vignette Depth", "Vignette Radius", "Unused"],
            source: STUDIO_WGSL_CA_VIGNETTE,
        },
        StudioWgslPreset {
            id: "latent_noise_inject",
            label: "Latent Perlin / Gaussian Noise",
            description: "Structured spatial + Gaussian noise injection on flat f32 latent tensors",
            default_uniforms: [0.08, 0.35, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            uniform_labels: ["Noise Sigma", "Perlin Mix", "Spatial Freq", "Unused"],
            source: STUDIO_WGSL_LATENT_NOISE,
        },
    ]
}

const STUDIO_WGSL_HEADER: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;
"#;

const STUDIO_WGSL_FILM_GRAIN_HALATION: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

fn hash_u32(v: u32) -> f32 {
    var x = v ^ (v >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x & 0x00ffffffu) / 16777216.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.width * params.height;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let base = idx * 4u;
    let r = input_buf[base];
    let g = input_buf[base + 1u];
    let b = input_buf[base + 2u];
    let a = input_buf[base + 3u];
    let m = clamp(mask_buf[idx], 0.0, 1.0);

    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let n = (hash_u32(idx * 747796405u + params.seed * 2891336453u) - 0.5) * 2.0;
    let grain = n * params.u0 * (1.0 - abs(luma - 0.5) * 0.65);

    let hal = max(luma - params.u2, 0.0) * params.u1;
    let nr = clamp(r + grain + hal * 1.15, 0.0, 1.0);
    let ng = clamp(g + grain + hal * 0.35, 0.0, 1.0);
    let nb = clamp(b + grain + hal * 0.10, 0.0, 1.0);

    output_buf[base] = mix(r, nr, m);
    output_buf[base + 1u] = mix(g, ng, m);
    output_buf[base + 2u] = mix(b, nb, m);
    output_buf[base + 3u] = a;
}
"#;

const STUDIO_WGSL_LEVELS_RGB: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

fn remap_level(v: f32, lo: f32, hi: f32, inv_gamma: f32, gain: f32) -> f32 {
    let span = max(hi - lo, 0.001);
    let norm = clamp((v - lo) / span, 0.0, 1.0);
    return clamp(pow(norm, inv_gamma) * gain, 0.0, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.width * params.height;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let base = idx * 4u;
    let m = clamp(mask_buf[idx], 0.0, 1.0);
    let inv_gamma = 1.0 / max(params.u2, 0.05);
    let rg = select(params.u3, 1.0, params.u3 <= 0.0);
    let gg = select(params.u4, 1.0, params.u4 <= 0.0);
    let bg = select(params.u5, 1.0, params.u5 <= 0.0);

    let r = input_buf[base];
    let g = input_buf[base + 1u];
    let b = input_buf[base + 2u];
    output_buf[base] = mix(r, remap_level(r, params.u0, params.u1, inv_gamma, rg), m);
    output_buf[base + 1u] = mix(g, remap_level(g, params.u0, params.u1, inv_gamma, gg), m);
    output_buf[base + 2u] = mix(b, remap_level(b, params.u0, params.u1, inv_gamma, bg), m);
    output_buf[base + 3u] = input_buf[base + 3u];
}
"#;

const STUDIO_WGSL_FREQUENCY_SHARPEN: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

fn sample_ch(x: i32, y: i32, ch: u32) -> f32 {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(y, 0, i32(params.height) - 1));
    return input_buf[(cy * params.width + cx) * 4u + ch];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.width * params.height;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let x = i32(idx % params.width);
    let y = i32(idx / params.width);
    let base = idx * 4u;
    let m = clamp(mask_buf[idx], 0.0, 1.0);

    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let c = sample_ch(x, y, ch);
        let blur = (
            sample_ch(x - 1, y - 1, ch) + 2.0 * sample_ch(x, y - 1, ch) + sample_ch(x + 1, y - 1, ch) +
            2.0 * sample_ch(x - 1, y, ch) + 4.0 * c + 2.0 * sample_ch(x + 1, y, ch) +
            sample_ch(x - 1, y + 1, ch) + 2.0 * sample_ch(x, y + 1, ch) + sample_ch(x + 1, y + 1, ch)
        ) / 16.0;
        let hp = c - blur;
        let sharpened = select(c, clamp(c + hp * params.u0, 0.0, 1.0), abs(hp) >= params.u1);
        output_buf[base + ch] = mix(c, sharpened, m);
    }
    output_buf[base + 3u] = input_buf[base + 3u];
}
"#;

const STUDIO_WGSL_CA_VIGNETTE: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

fn sample_ch(x: i32, y: i32, ch: u32) -> f32 {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(y, 0, i32(params.height) - 1));
    return input_buf[(cy * params.width + cx) * 4u + ch];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.width * params.height;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let px = f32(idx % params.width);
    let py = f32(idx / params.width);
    let nx = (px / max(f32(params.width), 1.0)) * 2.0 - 1.0;
    let ny = (py / max(f32(params.height), 1.0)) * 2.0 - 1.0;
    let dist = sqrt(nx * nx + ny * ny);
    let shift_x = i32(round(nx * params.u0));
    let shift_y = i32(round(ny * params.u0));

    let x = i32(idx % params.width);
    let y = i32(idx / params.width);
    let base = idx * 4u;
    let m = clamp(mask_buf[idx], 0.0, 1.0);

    let vig_start = clamp(params.u2, 0.1, 1.4);
    let vig_t = clamp((dist - vig_start) / max(1.42 - vig_start, 0.05), 0.0, 1.0);
    let vig = 1.0 - vig_t * vig_t * clamp(params.u1, 0.0, 1.0);

    let r = sample_ch(x + shift_x, y + shift_y, 0u) * vig;
    let g = sample_ch(x, y, 1u) * vig;
    let b = sample_ch(x - shift_x, y - shift_y, 2u) * vig;

    output_buf[base] = mix(input_buf[base], clamp(r, 0.0, 1.0), m);
    output_buf[base + 1u] = mix(input_buf[base + 1u], clamp(g, 0.0, 1.0), m);
    output_buf[base + 2u] = mix(input_buf[base + 2u], clamp(b, 0.0, 1.0), m);
    output_buf[base + 3u] = input_buf[base + 3u];
}
"#;

const STUDIO_WGSL_LATENT_NOISE: &str = r#"struct StudioUniforms {
    width: u32,
    height: u32,
    channels: u32,
    seed: u32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    u4: f32,
    u5: f32,
    u6: f32,
    u7: f32,
};
@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(2) var<storage, read> params: StudioUniforms;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;

fn hash_f(v: u32) -> f32 {
    var x = v ^ (v >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x & 0x00ffffffu) / 16777216.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.width * params.height * max(params.channels, 1u);
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let u_a = max(hash_f(idx * 747796405u + params.seed * 2891336453u + 1u), 0.0001);
    let u_b = hash_f(idx * 277803737u + params.seed * 1597334677u + 7u);
    let gauss = sqrt(-2.0 * log(u_a)) * cos(6.2831853 * u_b);

    let px = f32(idx % max(params.width, 1u)) / max(params.u2, 1.0);
    let py = f32((idx / max(params.width, 1u)) % max(params.height, 1u)) / max(params.u2, 1.0);
    let smooth_n = sin(px * 6.2831853) * cos(py * 6.2831853);

    let combined = mix(gauss, smooth_n, clamp(params.u1, 0.0, 1.0)) * params.u0;
    let m = clamp(mask_buf[idx % max(params.width * params.height, 1u)], 0.0, 1.0);
    output_buf[idx] = input_buf[idx] + combined * m;
}
"#;

/// Executes a validated Image Studio WGSL compute shader over a flat `f32` buffer (image or latent)
/// using `WgpuEngine`'s shader-hash-keyed pipeline cache.
pub async fn execute_studio_wgsl_f32(
    engine: &crate::compute::WgpuEngine,
    compiled: &CompiledWgsl,
    input_f32: &[f32],
    mask_f32: &[f32],
    uniforms: StudioUniforms,
) -> Result<Vec<f32>> {
    if input_f32.is_empty() {
        return Err(CompileError::Execution("empty input tensor".into()));
    }
    let _header_ref = STUDIO_WGSL_HEADER;
    let mut in_bytes = Vec::with_capacity(input_f32.len() * 4);
    for &v in input_f32 {
        in_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut mask_bytes = Vec::with_capacity(mask_f32.len().max(1) * 4);
    if mask_f32.is_empty() {
        mask_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    } else {
        for &m in mask_f32 {
            mask_bytes.extend_from_slice(&m.to_le_bytes());
        }
    }
    let uniform_bytes = uniforms.to_le_bytes();
    let work_items = if uniforms.channels == 4
        && input_f32.len() == (uniforms.width as usize) * (uniforms.height as usize) * 4
    {
        (uniforms.width as usize) * (uniforms.height as usize)
    } else {
        input_f32.len()
    };
    let wg_x = compiled.workgroup_size[0].max(1);
    let groups_x = ((work_items as u32).saturating_add(wg_x - 1) / wg_x).max(1);
    let exec = compiled
        .execute_slices(
            engine,
            &[&in_bytes, &mask_bytes, &uniform_bytes],
            &[input_f32.len()],
            [groups_x, 1, 1],
        )
        .await?;
    let raw = exec
        .outputs
        .first()
        .ok_or_else(|| CompileError::Execution("WGSL shader produced no output buffer".into()))?;
    let mut out = Vec::with_capacity(raw.len() / 4);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Executes a validated Image Studio WGSL compute shader over an RGBA8 image buffer.
pub async fn execute_studio_wgsl_rgba(
    engine: &crate::compute::WgpuEngine,
    compiled: &CompiledWgsl,
    rgba_u8: &[u8],
    mask_u8: Option<&[u8]>,
    width: u32,
    height: u32,
    mut uniforms: StudioUniforms,
) -> Result<Vec<u8>> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba_u8.len() != expected {
        return Err(CompileError::Execution(format!(
            "RGBA length {} does not match {}x{}x4 ({expected})",
            rgba_u8.len(),
            width,
            height
        )));
    }
    uniforms.width = width;
    uniforms.height = height;
    uniforms.channels = 4;

    let input_f32: Vec<f32> = rgba_u8.iter().map(|&b| f32::from(b) / 255.0).collect();
    let pixels = (width as usize) * (height as usize);
    let mask_f32: Vec<f32> = match mask_u8 {
        Some(m) if m.len() == pixels => m.iter().map(|&b| f32::from(b) / 255.0).collect(),
        _ => vec![1.0f32; pixels],
    };

    let out_f32 =
        execute_studio_wgsl_f32(engine, compiled, &input_f32, &mask_f32, uniforms).await?;
    Ok(out_f32
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect())
}

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("kernel {kernel}: {message}")]
    Invalid { kernel: String, message: String },
    #[error("custom WGPU execution: {0}")]
    Execution(String),
}
pub type Result<T> = std::result::Result<T, CompileError>;
#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    source: String,
    hash: String,
    workgroup_size: [u32; 3],
    inputs: usize,
    outputs: usize,
    input_alignments: Vec<usize>,
    output_alignments: Vec<usize>,
    shared_bytes: usize,
}

struct Emitter<'a> {
    ir: &'a KernelIR,
    source: String,
    locals: BTreeMap<usize, (ElemType, VectorWidth)>,
    defined: HashSet<usize>,
    bindings: BTreeMap<usize, &'a KernelArg>,
    in_branch: usize,
    has_divergent_return: bool,
}
impl Emitter<'_> {
    fn error(&self, message: impl Into<String>) -> CompileError {
        CompileError::Invalid {
            kernel: self.ir.name.clone(),
            message: message.into(),
        }
    }
    fn scalar_ty(&self, t: ElemType) -> Result<&'static str> {
        match t {
            ElemType::F32 => Ok("f32"),
            ElemType::U32 => Ok("u32"),
            ElemType::Bool => Ok("bool"),
            _ => Err(self.error(format!("unsupported scalar type {t}"))),
        }
    }
    fn wgsl_ty(&self, t: ElemType, w: VectorWidth) -> Result<String> {
        match w {
            VectorWidth::Scalar => Ok(self.scalar_ty(t)?.to_string()),
            VectorWidth::Vec4 => match t {
                ElemType::F32 => Ok("vec4<f32>".to_string()),
                ElemType::U32 => Ok("vec4<u32>".to_string()),
                _ => Err(self.error(format!("unsupported vec4 element type {t}"))),
            },
            _ => Err(self.error(format!("unsupported vector width {w}"))),
        }
    }
    fn dest(&mut self, v: &Variable) -> Result<String> {
        if !matches!(v.vector_width, VectorWidth::Scalar | VectorWidth::Vec4)
            || !matches!(v.kind, VariableKind::LocalRegister { .. })
        {
            return Err(self.error("destination must be a scalar or vec4 local"));
        }
        self.wgsl_ty(v.elem_type, v.vector_width)?;
        if let Some(old) = self.locals.insert(v.id.0, (v.elem_type, v.vector_width)) {
            if old != (v.elem_type, v.vector_width) {
                return Err(self.error("variable changes type or vector width"));
            }
        }
        self.defined.insert(v.id.0);
        Ok(format!("v{}", v.id.0))
    }
    fn value(&self, v: &Variable) -> Result<String> {
        if !matches!(v.vector_width, VectorWidth::Scalar | VectorWidth::Vec4) {
            return Err(self.error("unsupported vector width"));
        }
        let ty_str = self.wgsl_ty(v.elem_type, v.vector_width)?;
        match &v.kind {
            VariableKind::Constant(LiteralValue::F32(x))
                if x.is_finite() && v.elem_type == ElemType::F32 =>
            {
                if v.vector_width == VectorWidth::Vec4 {
                    Ok(format!("{ty_str}({x:?}f)"))
                } else {
                    Ok(format!("{x:?}f"))
                }
            }
            VariableKind::Constant(LiteralValue::U32(x)) if v.elem_type == ElemType::U32 => {
                if v.vector_width == VectorWidth::Vec4 {
                    Ok(format!("{ty_str}({x}u)"))
                } else {
                    Ok(format!("{x}u"))
                }
            }
            VariableKind::Constant(LiteralValue::Bool(x))
                if v.elem_type == ElemType::Bool && v.vector_width == VectorWidth::Scalar =>
            {
                Ok(x.to_string())
            }
            VariableKind::LocalRegister { .. }
                if self.defined.contains(&v.id.0)
                    && self.locals.get(&v.id.0) == Some(&(v.elem_type, v.vector_width)) =>
            {
                Ok(format!("v{}", v.id.0))
            }
            VariableKind::Builtin(b)
                if v.elem_type == ElemType::U32 && v.vector_width == VectorWidth::Scalar =>
            {
                match b {
                    BuiltinVariable::GlobalInvocationId(a) => Ok(format!("gid.{a}")),
                    BuiltinVariable::LocalInvocationId(a) => Ok(format!("lid.{a}")),
                    BuiltinVariable::WorkgroupId(a) => Ok(format!("wid.{a}")),
                    BuiltinVariable::NumWorkgroups(a) => Ok(format!("nwg.{a}")),
                    _ => Err(self.error("subgroup operations are not supported")),
                }
            }
            _ => Err(self.error(format!("undefined or invalid value {}", v.id.0))),
        }
    }
    fn buffer(&self, id: VariableId, write: bool) -> Result<&KernelArg> {
        let b = self
            .bindings
            .get(&id.0)
            .ok_or_else(|| self.error("unknown buffer"))?;
        if write && !b.is_output {
            return Err(self.error("write to read-only input"));
        }
        Ok(b)
    }
    fn shared(&self, id: VariableId) -> Result<ElemType> {
        self.ir
            .shared_allocations
            .iter()
            .find(|(i, _, _)| *i == id)
            .map(|(_, _, t)| *t)
            .ok_or_else(|| self.error("unknown shared allocation"))
    }
    fn scope(&mut self, scope: &Scope, depth: usize) -> Result<()> {
        if depth > 64 {
            return Err(self.error("scope nesting exceeds 64"));
        }
        for (index, inst) in scope.instructions.iter().enumerate() {
            self.instruction(inst, depth)
                .map_err(|e| self.error(format!("operation {index} at depth {depth}: {e}")))?;
        }
        Ok(())
    }
    fn instruction(&mut self, inst: &Instruction, depth: usize) -> Result<()> {
        match inst {
            Instruction::Assign { dest, src } => {
                if dest.elem_type != src.elem_type || dest.vector_width != src.vector_width {
                    return Err(self.error("mismatched assign types"));
                }
                let x = self.value(src)?;
                let d = self.dest(dest)?;
                let _ = writeln!(self.source, "{d} = {x};");
            }
            Instruction::LoadGlobal {
                dest,
                tensor_id,
                offset,
            } => {
                let b = self.buffer(*tensor_id, false)?;
                if dest.elem_type != b.elem_type
                    || dest.vector_width != b.vector_width
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid load types"));
                }
                let x = self.value(offset)?;
                let d = self.dest(dest)?;
                let _ = writeln!(self.source, "{d} = b{}[{x}];", tensor_id.0);
            }
            Instruction::StoreGlobal {
                tensor_id,
                offset,
                value,
            } => {
                let b = self.buffer(*tensor_id, true)?;
                if value.elem_type != b.elem_type
                    || value.vector_width != b.vector_width
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid store types"));
                }
                let x = self.value(offset)?;
                let v = self.value(value)?;
                let _ = writeln!(self.source, "b{}[{x}] = {v};", tensor_id.0);
            }
            Instruction::LoadShared {
                dest,
                shared_id,
                offset,
            } => {
                if dest.elem_type != self.shared(*shared_id)?
                    || dest.vector_width != VectorWidth::Scalar
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid shared load"));
                }
                let x = self.value(offset)?;
                let d = self.dest(dest)?;
                let _ = writeln!(self.source, "{d} = s{}[{x}];", shared_id.0);
            }
            Instruction::StoreShared {
                shared_id,
                offset,
                value,
            } => {
                if value.elem_type != self.shared(*shared_id)?
                    || value.vector_width != VectorWidth::Scalar
                    || offset.elem_type != ElemType::U32
                    || offset.vector_width != VectorWidth::Scalar
                {
                    return Err(self.error("invalid shared store"));
                }
                let x = self.value(offset)?;
                let v = self.value(value)?;
                let _ = writeln!(self.source, "s{}[{x}] = {v};", shared_id.0);
            }
            Instruction::BinaryOp { op, dest, lhs, rhs } => {
                if lhs.elem_type != rhs.elem_type || lhs.vector_width != rhs.vector_width {
                    return Err(self.error("mixed operand types"));
                }
                let is_cmp = matches!(
                    op,
                    BinaryOperator::Equal
                        | BinaryOperator::NotEqual
                        | BinaryOperator::LessThan
                        | BinaryOperator::LessEqual
                        | BinaryOperator::GreaterThan
                        | BinaryOperator::GreaterEqual
                );
                if is_cmp {
                    if lhs.vector_width != VectorWidth::Scalar
                        || dest.elem_type != ElemType::Bool
                        || dest.vector_width != VectorWidth::Scalar
                    {
                        return Err(self.error("invalid comparison operand or destination type"));
                    }
                } else if dest.elem_type != lhs.elem_type || dest.vector_width != lhs.vector_width {
                    return Err(self.error("binary op destination type mismatch"));
                }
                let a = self.value(lhs)?;
                let b = self.value(rhs)?;
                let d = self.dest(dest)?;
                let _ = writeln!(self.source, "{d} = ({a} {op} {b});");
            }
            Instruction::UnaryOp { op, dest, src } => {
                if dest.elem_type != src.elem_type || dest.vector_width != src.vector_width {
                    return Err(self.error("unary op type mismatch"));
                }
                let x = self.value(src)?;
                let d = self.dest(dest)?;
                let expression = match op {
                    UnaryOperator::Neg => format!("(-{x})"),
                    UnaryOperator::Rsqrt => format!("inverseSqrt({x})"),
                    _ => format!("{op}({x})"),
                };
                let _ = writeln!(self.source, "{d} = {expression};");
            }
            Instruction::Fma { dest, a, b, c } => {
                if a.elem_type != b.elem_type
                    || b.elem_type != c.elem_type
                    || dest.elem_type != a.elem_type
                    || a.vector_width != b.vector_width
                    || b.vector_width != c.vector_width
                    || dest.vector_width != a.vector_width
                {
                    return Err(self.error("fma operand type or vector width mismatch"));
                }
                let a = self.value(a)?;
                let b = self.value(b)?;
                let c = self.value(c)?;
                let d = self.dest(dest)?;
                let _ = writeln!(self.source, "{d} = fma({a},{b},{c});");
            }
            Instruction::Branch {
                condition,
                then_scope,
                else_scope,
            } => {
                let c = self.value(condition)?;
                let before = self.defined.clone();
                let _ = writeln!(self.source, "if ({c}) {{");
                self.in_branch += 1;
                self.scope(then_scope, depth + 1)?;
                self.defined = before.clone();
                if let Some(s) = else_scope {
                    self.source.push_str("} else {\n");
                    self.scope(s, depth + 1)?;
                }
                self.in_branch -= 1;
                self.source.push_str("}\n");
                self.defined = before;
            }
            Instruction::Loop {
                iter_var,
                start,
                end,
                step,
                body,
            } => {
                if *step != 1 || iter_var.elem_type != ElemType::U32 {
                    return Err(self.error("only unit-stride U32 loops are supported"));
                }
                let a = self.value(start)?;
                let b = self.value(end)?;
                let before = self.defined.clone();
                let i = self.dest(iter_var)?;
                let _ = writeln!(self.source, "for ({i} = {a}; {i} < {b}; {i} += {step}u) {{");
                self.scope(body, depth + 1)?;
                self.source.push_str("}\n");
                self.defined = before;
            }
            Instruction::Barrier(BarrierKind::WorkgroupSync)
                if self.in_branch == 0 && !self.has_divergent_return =>
            {
                self.source.push_str("workgroupBarrier();\n")
            }
            Instruction::Return if depth == 0 => self.source.push_str("return;\n"),
            Instruction::Return if self.in_branch > 0 => {
                self.has_divergent_return = true;
                self.source.push_str("return;\n")
            }
            _ => return Err(self.error("unsupported operation")),
        }
        Ok(())
    }
}

pub fn compile(ir: &KernelIR) -> Result<CompiledWgsl> {
    let mut e = Emitter {
        ir,
        source: String::new(),
        locals: BTreeMap::new(),
        defined: HashSet::new(),
        bindings: BTreeMap::new(),
        in_branch: 0,
        has_divergent_return: false,
    };
    if ir.local_workgroup_size.contains(&0) {
        return Err(e.error("zero workgroup dimension"));
    }
    let mut header = String::new();
    let mut seen = HashSet::new();
    let mut input_alignments = Vec::with_capacity(ir.inputs.len());
    let mut output_alignments = Vec::with_capacity(ir.outputs.len());
    for (i, b) in ir.inputs.iter().chain(&ir.outputs).enumerate() {
        if b.binding != i as u32
            || !seen.insert(b.id.0)
            || !matches!(b.vector_width, VectorWidth::Scalar | VectorWidth::Vec4)
            || b.elem_type == ElemType::Bool
            || b.is_output != (i >= ir.inputs.len())
        {
            return Err(e.error("invalid binding layout"));
        }
        let align = if b.vector_width == VectorWidth::Vec4 {
            16
        } else {
            4
        };
        if b.is_output {
            output_alignments.push(align);
        } else {
            input_alignments.push(align);
        }
        let ty = e.wgsl_ty(b.elem_type, b.vector_width)?;
        let _ = writeln!(
            header,
            "@group(0) @binding({i}) var<storage, {}> b{}: array<{ty}>;",
            if b.is_output { "read_write" } else { "read" },
            b.id.0
        );
        e.bindings.insert(b.id.0, b);
    }
    let mut shared_bytes = 0;
    for (id, n, t) in &ir.shared_allocations {
        if *n == 0 || !seen.insert(id.0) {
            return Err(e.error("invalid shared allocation"));
        }
        let ty = e.scalar_ty(*t)?;
        shared_bytes = usize::checked_add(
            shared_bytes,
            n.checked_mul(t.size_bytes())
                .ok_or_else(|| e.error("shared size overflow"))?,
        )
        .ok_or_else(|| e.error("shared size overflow"))?;
        let _ = writeln!(header, "var<workgroup> s{}: array<{ty},{n}>;", id.0);
    }
    e.scope(&ir.body, 0)?;
    let [x, y, z] = ir.local_workgroup_size;
    let _ = writeln!(header,"@compute @workgroup_size({x},{y},{z}) fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(local_invocation_id) lid:vec3<u32>, @builtin(workgroup_id) wid:vec3<u32>, @builtin(num_workgroups) nwg:vec3<u32>) {{");
    for (id, &(t, w)) in &e.locals {
        if seen.contains(id) {
            return Err(e.error("local aliases a buffer"));
        }
        let _ = writeln!(header, "var v{id}: {};", e.wgsl_ty(t, w)?);
    }
    header.push_str(&e.source);
    header.push_str("}\n");
    let module = naga::front::wgsl::parse_str(&header)
        .map_err(|err| e.error(err.emit_to_string(&header)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|err| e.error(err.to_string()))?;
    let hash = format!("{:x}", Sha256::digest(format!("zigma-wgsl-v1:{header}")));
    Ok(CompiledWgsl {
        source: header,
        hash,
        workgroup_size: ir.local_workgroup_size,
        inputs: ir.inputs.len(),
        outputs: ir.outputs.len(),
        input_alignments,
        output_alignments,
        shared_bytes,
    })
}

/// Returned only after synchronization and successful output readback.
#[derive(Debug)]
pub struct Execution {
    pub outputs: Vec<Vec<u8>>,
    pub kernel_hash: String,
    pub elapsed: std::time::Duration,
}
impl CompiledWgsl {
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn hash(&self) -> &str {
        &self.hash
    }
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
    pub fn input_count(&self) -> usize {
        self.inputs
    }
    pub fn output_count(&self) -> usize {
        self.outputs
    }
    pub fn shared_bytes(&self) -> usize {
        self.shared_bytes
    }

    /// Validates that workgroup geometry, shared memory, and storage binding counts
    /// fit within the target `wgpu::Device` limits before shader/pipeline creation.
    pub fn validate_limits(&self, limits: &wgpu::Limits) -> Result<()> {
        if self.workgroup_size.contains(&0) {
            return Err(CompileError::Execution(
                "workgroup size contains zero".into(),
            ));
        }
        if self.workgroup_size[0] > limits.max_compute_workgroup_size_x
            || self.workgroup_size[1] > limits.max_compute_workgroup_size_y
            || self.workgroup_size[2] > limits.max_compute_workgroup_size_z
        {
            return Err(CompileError::Execution(format!(
                "workgroup size {:?} exceeds adapter per-axis limits ({}, {}, {})",
                self.workgroup_size,
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z
            )));
        }
        let invocations = u64::from(self.workgroup_size[0])
            * u64::from(self.workgroup_size[1])
            * u64::from(self.workgroup_size[2]);
        if invocations > u64::from(limits.max_compute_invocations_per_workgroup) {
            return Err(CompileError::Execution(format!(
                "workgroup size {:?} ({invocations} invocations) exceeds adapter max_compute_invocations_per_workgroup ({})",
                self.workgroup_size,
                limits.max_compute_invocations_per_workgroup
            )));
        }
        if self.shared_bytes > limits.max_compute_workgroup_storage_size as usize {
            return Err(CompileError::Execution(format!(
                "kernel shared memory {} bytes exceeds adapter max_compute_workgroup_storage_size ({})",
                self.shared_bytes,
                limits.max_compute_workgroup_storage_size
            )));
        }
        if self.inputs + self.outputs > limits.max_storage_buffers_per_shader_stage as usize {
            return Err(CompileError::Execution(format!(
                "kernel storage bindings {} exceed adapter max_storage_buffers_per_shader_stage ({})",
                self.inputs + self.outputs,
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        Ok(())
    }
    pub async fn execute(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[Vec<u8>],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let slices: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        self.execute_slices(engine, &slices, output_elements, grid)
            .await
    }

    pub async fn execute_slices(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[&[u8]],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        self.execute_slices_cached(engine, inputs, &[], output_elements, grid)
            .await
    }

    pub async fn execute_slices_cached(
        &self,
        engine: &crate::compute::WgpuEngine,
        inputs: &[&[u8]],
        cacheable_inputs: &[bool],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let fail = |s: &str| CompileError::Execution(s.into());
        let cache_key = format!(
            "{}:{}:{}",
            self.hash, engine.adapter_info.name, engine.adapter_info.backend
        );
        let cached = engine
            .custom_pipelines
            .lock()
            .map_err(|_| fail("pipeline cache poisoned"))?
            .get(&cache_key)
            .cloned();
        let pipeline = if let Some(p) = cached {
            p
        } else {
            self.validate_limits(&engine.device.limits())?;
            let errors = engine
                .device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = engine
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Zigma generated WGSL"),
                    source: wgpu::ShaderSource::Wgsl(self.source.clone().into()),
                });
            let pipeline = std::sync::Arc::new(engine.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("Zigma custom kernel"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            if let Some(err) = errors.pop().await {
                return Err(CompileError::Execution(err.to_string()));
            }
            engine
                .custom_pipelines
                .lock()
                .map_err(|_| fail("pipeline cache poisoned"))?
                .insert(cache_key, pipeline.clone());
            pipeline
        };
        self.execute_slices_with_pipeline(
            engine,
            &pipeline,
            inputs,
            cacheable_inputs,
            output_elements,
            grid,
        )
        .await
    }

    pub async fn execute_slices_with_pipeline(
        &self,
        engine: &crate::compute::WgpuEngine,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&[u8]],
        cacheable_inputs: &[bool],
        output_elements: &[usize],
        grid: [u32; 3],
    ) -> Result<Execution> {
        let fail = |s: &str| CompileError::Execution(s.into());
        let limits = engine.device.limits();
        self.validate_limits(&limits)?;
        if inputs.len() != self.inputs
            || output_elements.len() != self.outputs
            || grid.contains(&0)
            || grid
                .iter()
                .any(|&n| n > limits.max_compute_workgroups_per_dimension)
        {
            return Err(fail("invalid binding count or workgroup grid dimensions"));
        }
        let output_sizes: Vec<_> = output_elements
            .iter()
            .map(|&n| n.checked_mul(4).ok_or_else(|| fail("buffer size overflow")))
            .collect::<Result<_>>()?;
        if inputs
            .iter()
            .zip(&self.input_alignments)
            .map(|(s, &align)| (s.len(), align))
            .chain(
                output_sizes
                    .iter()
                    .copied()
                    .zip(self.output_alignments.iter().copied()),
            )
            .any(|(n, align)| {
                n == 0 || n % align != 0 || n as u64 > limits.max_storage_buffer_binding_size
            })
        {
            return Err(fail("invalid buffer size or vector alignment"));
        }
        let started = std::time::Instant::now();
        let mut buffers: Vec<std::sync::Arc<wgpu::Buffer>> = inputs
            .iter()
            .enumerate()
            .map(|(idx, data)| {
                let cacheable = cacheable_inputs.get(idx).copied().unwrap_or(false);
                engine.get_or_upload_storage_bytes(data, cacheable)
            })
            .collect();
        for &n in &output_sizes {
            buffers.push(std::sync::Arc::new(engine.device.create_buffer(
                &wgpu::BufferDescriptor {
                    label: Some("custom output"),
                    size: n as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )));
        }
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = engine.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = engine.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("custom dispatch"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
        }
        let stages: Vec<_> = output_sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let staging = engine.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("custom readback"),
                    size: n as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&buffers[self.inputs + i], 0, &staging, 0, n as u64);
                staging
            })
            .collect();
        engine.queue.submit(Some(encoder.finish()));
        let mut outputs = Vec::new();
        for staging in stages {
            let (tx, rx) = tokio::sync::oneshot::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            engine
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| CompileError::Execution(e.to_string()))?;
            rx.await
                .map_err(|e| CompileError::Execution(e.to_string()))?
                .map_err(|e| CompileError::Execution(e.to_string()))?;
            {
                let data = staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| CompileError::Execution(format!("{e:?}")))?;
                outputs.push(data.to_vec());
            }
            staging.unmap();
        }
        Ok(Execution {
            outputs,
            kernel_hash: self.hash.clone(),
            elapsed: started.elapsed(),
        })
    }
}

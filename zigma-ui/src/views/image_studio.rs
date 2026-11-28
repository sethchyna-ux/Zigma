use super::drag_num;
use crate::bridge::{Bridge, BridgeCommand, ImageWorkflowLaunch};
use crate::state::{
    default_comfy_graph_edges, default_comfy_graph_nodes, default_comfy_video_graph_edges,
    default_comfy_video_graph_nodes, GraphEdge, GraphPort, PortType, StudioNode, StudioNodeKind,
    UiState, View,
};
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, TextEdit, Vec2};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Mutex;

fn default_workflow_mode() -> String {
    "t2i".into()
}
fn default_motion_module_path() -> String {
    String::new()
}
fn default_num_frames() -> String {
    "16".into()
}
fn default_fps() -> String {
    "12".into()
}
fn default_motion_scale() -> String {
    "1.05".into()
}
fn default_camera_motion() -> String {
    "zoom_in".into()
}
fn default_i2v_noise_aug() -> String {
    "0.18".into()
}
fn default_canvas_zoom() -> f32 {
    0.88
}
fn default_diffusion_engine_mode() -> String {
    "safetensors-candle".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageStudioProfile {
    pub name: String,
    pub is_favorite: bool,
    pub pipeline_preset: String,
    pub model_path: String,
    pub lora_path: String,
    pub lora_scale: String,
    pub lora_mode: String,
    pub width: String,
    pub height: String,
    pub steps: String,
    pub cfg_scale: String,
    pub denoise: String,
    pub sampler: String,
    pub scheduler: String,
    pub seed: String,
    pub execution_target: String,
    pub auto_fit_enabled: bool,
    pub use_llm_expander: bool,
    pub llm_checkpoint: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub nodes: Vec<StudioNode>,
    pub edges: Vec<GraphEdge>,
    pub canvas_pan: [f32; 2],
    #[serde(default = "default_workflow_mode")]
    pub workflow_mode: String,
    #[serde(default = "default_motion_module_path")]
    pub motion_module_path: String,
    #[serde(default)]
    pub i2v_source_image_path: String,
    #[serde(default = "default_num_frames")]
    pub num_frames: String,
    #[serde(default = "default_fps")]
    pub fps: String,
    #[serde(default = "default_motion_scale")]
    pub motion_scale: String,
    #[serde(default = "default_camera_motion")]
    pub camera_motion: String,
    #[serde(default = "default_i2v_noise_aug")]
    pub i2v_noise_aug: String,
    #[serde(default = "default_canvas_zoom")]
    pub canvas_zoom: f32,
    #[serde(default = "default_diffusion_engine_mode")]
    pub diffusion_engine_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    pub active_profile_name: String,
    pub new_profile_name_draft: String,
    pub seed_mode: String, // "fixed", "random", "increment"
    pub batch_count: usize,
    pub bypassed_nodes: Vec<usize>,
    pub last_used: Option<ImageStudioProfile>,
    pub profiles: Vec<ImageStudioProfile>,
    #[serde(skip)]
    pub discovered_models: Vec<String>,
    #[serde(skip)]
    pub auto_restored_once: bool,
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            active_profile_name: "⚡ Last Used (Auto-Saved)".into(),
            new_profile_name_draft: "CyberRealistic Poolside 512".into(),
            seed_mode: "fixed".into(),
            batch_count: 1,
            bypassed_nodes: Vec::new(),
            last_used: None,
            profiles: vec![
                ImageStudioProfile {
                    name: "⭐ SD 1.5 Fast Photoreal (512x512)".into(),
                    is_favorite: true,
                    pipeline_preset: "Fast 512x512".into(),
                    model_path: "models/sdxl_base_1.0.safetensors".into(),
                    lora_path: String::new(),
                    lora_scale: "0.85".into(),
                    lora_mode: "runtime".into(),
                    width: "512".into(),
                    height: "512".into(),
                    steps: "20".into(),
                    cfg_scale: "7.0".into(),
                    denoise: "1.00".into(),
                    sampler: "euler_ancestral".into(),
                    scheduler: "normal".into(),
                    seed: "42".into(),
                    execution_target: "split-auto-fit".into(),
                    auto_fit_enabled: true,
                    use_llm_expander: false,
                    llm_checkpoint: String::new(),
                    prompt:
                        "cinematic portrait, natural skin texture, 35mm film photography, 8k uhd"
                            .into(),
                    negative_prompt:
                        "blurry, low quality, deformed, watermark, oversaturated, artifacts".into(),
                    nodes: default_comfy_graph_nodes(),
                    edges: default_comfy_graph_edges(),
                    canvas_pan: [0.0, 0.0],
                    workflow_mode: "t2i".into(),
                    motion_module_path: default_motion_module_path(),
                    i2v_source_image_path: String::new(),
                    num_frames: default_num_frames(),
                    fps: default_fps(),
                    motion_scale: default_motion_scale(),
                    camera_motion: default_camera_motion(),
                    i2v_noise_aug: default_i2v_noise_aug(),
                    canvas_zoom: default_canvas_zoom(),
                    diffusion_engine_mode: default_diffusion_engine_mode(),
                },
                ImageStudioProfile {
                    name: "⭐ SDXL Cinema Widescreen (1024x576)".into(),
                    is_favorite: true,
                    pipeline_preset: "Cinema 1024x576".into(),
                    model_path: "models/sdxl_base_1.0.safetensors".into(),
                    lora_path: String::new(),
                    lora_scale: "0.85".into(),
                    lora_mode: "runtime".into(),
                    width: "1024".into(),
                    height: "576".into(),
                    steps: "24".into(),
                    cfg_scale: "6.5".into(),
                    denoise: "1.00".into(),
                    sampler: "unipc".into(),
                    scheduler: "karras".into(),
                    seed: "42".into(),
                    execution_target: "split-auto-fit".into(),
                    auto_fit_enabled: true,
                    use_llm_expander: false,
                    llm_checkpoint: String::new(),
                    prompt: "anamorphic cinema shot, volumetric lighting, ultra-detailed, 8k"
                        .into(),
                    negative_prompt:
                        "blurry, low quality, deformed, watermark, oversaturated, artifacts".into(),
                    nodes: default_comfy_graph_nodes(),
                    edges: default_comfy_graph_edges(),
                    canvas_pan: [0.0, 0.0],
                    workflow_mode: "t2i".into(),
                    motion_module_path: default_motion_module_path(),
                    i2v_source_image_path: String::new(),
                    num_frames: default_num_frames(),
                    fps: default_fps(),
                    motion_scale: default_motion_scale(),
                    camera_motion: default_camera_motion(),
                    i2v_noise_aug: default_i2v_noise_aug(),
                    canvas_zoom: default_canvas_zoom(),
                    diffusion_engine_mode: default_diffusion_engine_mode(),
                },
            ],
            discovered_models: Vec::new(),
            auto_restored_once: false,
        }
    }
}

static STUDIO_PROFILES: Mutex<Option<ProfileStore>> = Mutex::new(None);

fn profiles_file_path() -> PathBuf {
    PathBuf::from(".zigma/image_studio_profiles.json")
}

fn with_profile_store<R>(f: impl FnOnce(&mut ProfileStore) -> R) -> R {
    let mut guard = STUDIO_PROFILES.lock().unwrap_or_else(|e| e.into_inner());
    let store = guard.get_or_insert_with(|| {
        let mut loaded: ProfileStore = std::fs::read_to_string(profiles_file_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        loaded.discovered_models = scan_local_safetensors();
        loaded
    });
    f(store)
}

fn save_profile_store_to_disk(store: &ProfileStore) {
    let _ = std::fs::create_dir_all(".zigma");
    if let Ok(json) = serde_json::to_string_pretty(store) {
        let _ = std::fs::write(profiles_file_path(), json);
    }
}

pub fn capture_profile_from_state(
    state: &UiState,
    name: impl Into<String>,
    is_favorite: bool,
) -> ImageStudioProfile {
    let s = &state.image_studio;
    ImageStudioProfile {
        name: name.into(),
        is_favorite,
        pipeline_preset: s.pipeline_preset.clone(),
        model_path: s.model_path.clone(),
        lora_path: s.lora_path.clone(),
        lora_scale: s.lora_scale.clone(),
        lora_mode: s.lora_mode.clone(),
        width: s.width.clone(),
        height: s.height.clone(),
        steps: s.steps.clone(),
        cfg_scale: s.cfg_scale.clone(),
        denoise: s.denoise.clone(),
        sampler: s.sampler.clone(),
        scheduler: s.scheduler.clone(),
        seed: s.seed.clone(),
        execution_target: s.execution_target.clone(),
        auto_fit_enabled: s.auto_fit_enabled,
        use_llm_expander: s.use_llm_expander,
        llm_checkpoint: s.llm_checkpoint.clone(),
        prompt: s.prompt.clone(),
        negative_prompt: s.negative_prompt.clone(),
        nodes: s.nodes.clone(),
        edges: s.edges.clone(),
        canvas_pan: s.canvas_pan,
        workflow_mode: s.workflow_mode.clone(),
        motion_module_path: s.motion_module_path.clone(),
        i2v_source_image_path: s.i2v_source_image_path.clone(),
        num_frames: s.num_frames.clone(),
        fps: s.fps.clone(),
        motion_scale: s.motion_scale.clone(),
        camera_motion: s.camera_motion.clone(),
        i2v_noise_aug: s.i2v_noise_aug.clone(),
        canvas_zoom: s.canvas_zoom,
        diffusion_engine_mode: s.diffusion_engine_mode.clone(),
    }
}

pub fn apply_profile_to_state(state: &mut UiState, p: &ImageStudioProfile) {
    let s = &mut state.image_studio;
    s.pipeline_preset = p.pipeline_preset.clone();
    s.model_path = p.model_path.clone();
    s.lora_path = p.lora_path.clone();
    s.lora_scale = p.lora_scale.clone();
    s.lora_mode = p.lora_mode.clone();
    s.width = p.width.clone();
    s.height = p.height.clone();
    s.steps = p.steps.clone();
    s.cfg_scale = p.cfg_scale.clone();
    s.denoise = p.denoise.clone();
    s.sampler = p.sampler.clone();
    s.scheduler = p.scheduler.clone();
    s.seed = p.seed.clone();
    s.execution_target = p.execution_target.clone();
    s.auto_fit_enabled = p.auto_fit_enabled;
    s.use_llm_expander = p.use_llm_expander;
    s.llm_checkpoint = p.llm_checkpoint.clone();
    s.prompt = p.prompt.clone();
    s.negative_prompt = p.negative_prompt.clone();
    s.workflow_mode = p.workflow_mode.clone();
    s.motion_module_path = p.motion_module_path.clone();
    s.i2v_source_image_path = p.i2v_source_image_path.clone();
    s.num_frames = p.num_frames.clone();
    s.fps = p.fps.clone();
    s.motion_scale = p.motion_scale.clone();
    s.camera_motion = p.camera_motion.clone();
    s.i2v_noise_aug = p.i2v_noise_aug.clone();
    s.canvas_zoom = p.canvas_zoom;
    s.diffusion_engine_mode = p.diffusion_engine_mode.clone();
    if !p.nodes.is_empty() {
        s.nodes = p.nodes.clone();
        s.edges = p.edges.clone();
        s.canvas_pan = p.canvas_pan;
    }
    s.needs_auto_fit = true;
    s.status_line = format!("Loaded studio profile '{}'", p.name);
}

fn scan_local_safetensors() -> Vec<String> {
    let mut found = Vec::new();
    let mut dirs: Vec<PathBuf> = vec![
        PathBuf::from("models"),
        PathBuf::from("checkpoints"),
        PathBuf::from("data"),
    ];
    if let Some(extra) = std::env::var_os("ZIGMA_MODELS_DIR") {
        dirs.insert(0, PathBuf::from(extra));
    }
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                {
                    found.push(path.display().to_string());
                }
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LearnedGenerationFeedback {
    pub liked_count: usize,
    pub rejected_count: usize,
    pub preferred_modifiers: Vec<String>,
    pub avoided_modifiers: Vec<String>,
    pub last_chosen_expansion: Option<String>,
}

fn feedback_store_path() -> PathBuf {
    PathBuf::from(".zigma/image_studio_learned_feedback.json")
}

pub fn load_learned_feedback() -> LearnedGenerationFeedback {
    std::fs::read_to_string(feedback_store_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_learned_feedback(fb: &LearnedGenerationFeedback) {
    let _ = std::fs::create_dir_all(".zigma");
    if let Ok(json) = serde_json::to_string_pretty(fb) {
        let _ = std::fs::write(feedback_store_path(), json);
    }
}

pub fn record_generation_feedback(state: &mut UiState, liked: bool) {
    use std::io::Write;
    let _ = std::fs::create_dir_all(".zigma");
    let _ = std::fs::create_dir_all("data");

    let mut fb = load_learned_feedback();
    let base_prompt = state.image_studio.prompt.trim().to_string();
    let expanded = if state.image_studio.expanded_prompt.trim().is_empty() {
        base_prompt.clone()
    } else {
        state.image_studio.expanded_prompt.trim().to_string()
    };

    let modifiers: Vec<String> = expanded
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 4 && !base_prompt.to_lowercase().contains(&s.to_lowercase()))
        .collect();

    if liked {
        fb.liked_count += 1;
        for m in &modifiers {
            if !fb.preferred_modifiers.contains(m) {
                fb.preferred_modifiers.push(m.clone());
            }
            fb.avoided_modifiers.retain(|x| x != m);
        }
        if fb.preferred_modifiers.len() > 24 {
            let drain_count = fb.preferred_modifiers.len() - 24;
            fb.preferred_modifiers.drain(0..drain_count);
        }
        fb.last_chosen_expansion = Some(expanded.clone());

        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("data/image_studio_liked_prompts.txt")
        {
            let _ = writeln!(f, "{expanded}\n");
        }
        state.image_studio.status_line = format!(
            "🧠 Learned from liked generation (+{} style tags saved to data/image_studio_liked_prompts.txt)",
            modifiers.len()
        );
    } else {
        fb.rejected_count += 1;
        for m in &modifiers {
            if !fb.avoided_modifiers.contains(m) && !fb.preferred_modifiers.contains(m) {
                fb.avoided_modifiers.push(m.clone());
            }
        }
        let chosen = fb
            .last_chosen_expansion
            .clone()
            .unwrap_or_else(|| format!("{base_prompt}, cinematic lighting, 8k uhd, sharp focus"));
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("data/image_studio_dpo.jsonl")
        {
            let record = serde_json::json!({
                "prompt": base_prompt,
                "chosen": chosen,
                "rejected": expanded,
                "seed": state.image_studio.seed,
                "cfg_scale": state.image_studio.cfg_scale,
            });
            let _ = writeln!(f, "{record}");
        }
        state.image_studio.status_line = format!(
            "👎 Logged rejected sample to data/image_studio_dpo.jsonl ({} rejected)",
            fb.rejected_count
        );
    }

    save_learned_feedback(&fb);
}

pub fn spawn_studio_node(state: &mut UiState, kind: StudioNodeKind, world_pos: [f32; 2]) -> usize {
    let next_id = state
        .image_studio
        .nodes
        .iter()
        .map(|n| n.id)
        .max()
        .unwrap_or(0)
        + 1;

    let (title, size, inputs, outputs, badge) = match kind {
        StudioNodeKind::CheckpointLoader => (
            "Load Safetensors Checkpoint",
            [205.0, 118.0],
            vec![],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "CLIP".into(),
                    port_type: PortType::Clip,
                },
                GraphPort {
                    name: "VAE".into(),
                    port_type: PortType::Vae,
                },
            ],
            "VRAM Tier 1 (Auto-Fit)",
        ),
        StudioNodeKind::LoraPatcher => (
            "LoRA Adapter Patcher",
            [190.0, 100.0],
            vec![
                GraphPort {
                    name: "model".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "clip".into(),
                    port_type: PortType::Clip,
                },
            ],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "CLIP".into(),
                    port_type: PortType::Clip,
                },
            ],
            "Dynamic / Static",
        ),
        StudioNodeKind::ZigmaLlmExpander => (
            "Zigma LLM Prompt Expander",
            [205.0, 92.0],
            vec![],
            vec![GraphPort {
                name: "STRING".into(),
                port_type: PortType::PromptText,
            }],
            "Apple M4 (16x16 WGSL)",
        ),
        StudioNodeKind::ClipTextEncodePos => (
            "CLIP Text Encode (+)",
            [185.0, 96.0],
            vec![
                GraphPort {
                    name: "clip".into(),
                    port_type: PortType::Clip,
                },
                GraphPort {
                    name: "text".into(),
                    port_type: PortType::PromptText,
                },
            ],
            vec![GraphPort {
                name: "CONDITIONING".into(),
                port_type: PortType::Conditioning,
            }],
            "Apple M4 Metal",
        ),
        StudioNodeKind::ClipTextEncodeNeg => (
            "CLIP Text Encode (-)",
            [185.0, 90.0],
            vec![GraphPort {
                name: "clip".into(),
                port_type: PortType::Clip,
            }],
            vec![GraphPort {
                name: "CONDITIONING".into(),
                port_type: PortType::Conditioning,
            }],
            "Apple M4 Metal",
        ),
        StudioNodeKind::EmptyLatentImage => (
            "Empty Latent Image",
            [175.0, 84.0],
            vec![],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Latent Allocator",
        ),
        StudioNodeKind::LoadI2vImage => (
            "I2V Source Image -> Video Latent",
            [215.0, 92.0],
            vec![],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Frame 0 Anchor + 16f Latent",
        ),
        StudioNodeKind::MotionModuleLoader => (
            "Motion Module (AnimateDiff / SVD)",
            [215.0, 102.0],
            vec![GraphPort {
                name: "model".into(),
                port_type: PortType::Model,
            }],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "MOTION".into(),
                    port_type: PortType::MotionCtrl,
                },
            ],
            "1D Temporal Attn (M4+1070)",
        ),
        StudioNodeKind::KSampler => (
            "KSampler (CubeCL/WGPU)",
            [210.0, 140.0],
            vec![
                GraphPort {
                    name: "model".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "positive".into(),
                    port_type: PortType::Conditioning,
                },
                GraphPort {
                    name: "negative".into(),
                    port_type: PortType::Conditioning,
                },
                GraphPort {
                    name: "latent_image".into(),
                    port_type: PortType::Latent,
                },
            ],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Auto-Fit Split (M4 + GTX 1070)",
        ),
        StudioNodeKind::VaeDecode => (
            "VAE Decode (Tiled FP32)",
            [185.0, 96.0],
            vec![
                GraphPort {
                    name: "samples".into(),
                    port_type: PortType::Latent,
                },
                GraphPort {
                    name: "vae".into(),
                    port_type: PortType::Vae,
                },
            ],
            vec![GraphPort {
                name: "IMAGE".into(),
                port_type: PortType::Image,
            }],
            "Apple M4 Unified RAM",
        ),
        StudioNodeKind::SavePreviewImage => (
            "Preview & SQLite Save",
            [185.0, 88.0],
            vec![GraphPort {
                name: "images".into(),
                port_type: PortType::Image,
            }],
            vec![],
            ".zigma/outputs/*.png",
        ),
        StudioNodeKind::VideoCombineSave => (
            "Video Combine (GIF / MP4)",
            [205.0, 92.0],
            vec![GraphPort {
                name: "images".into(),
                port_type: PortType::Image,
            }],
            vec![],
            ".zigma/outputs/*.gif + .mp4",
        ),
    };

    state.image_studio.nodes.push(StudioNode {
        id: next_id,
        kind,
        title: title.into(),
        pos: world_pos,
        size,
        inputs,
        outputs,
        placement_badge: badge.into(),
        last_ms: None,
    });
    state.image_studio.selected_node = Some(next_id);
    next_id
}

pub fn remove_studio_node(state: &mut UiState, node_id: usize) {
    state.image_studio.nodes.retain(|n| n.id != node_id);
    state
        .image_studio
        .edges
        .retain(|e| e.from_node != node_id && e.to_node != node_id);
    with_profile_store(|store| {
        store.bypassed_nodes.retain(|&id| id != node_id);
    });
    if state.image_studio.selected_node == Some(node_id) {
        state.image_studio.selected_node = state.image_studio.nodes.last().map(|n| n.id);
    }
    if state
        .image_studio
        .dragging_link_from
        .is_some_and(|(from_id, _, _)| from_id == node_id)
    {
        state.image_studio.dragging_link_from = None;
    }
}

fn add_node_palette_items() -> [(&'static str, StudioNodeKind); 11] {
    [
        (
            "📦 Load Safetensors Checkpoint",
            StudioNodeKind::CheckpointLoader,
        ),
        ("🧩 LoRA Adapter Patcher", StudioNodeKind::LoraPatcher),
        (
            "✨ Zigma LLM Prompt Expander",
            StudioNodeKind::ZigmaLlmExpander,
        ),
        ("🟢 CLIP Text Encode (+)", StudioNodeKind::ClipTextEncodePos),
        ("🔴 CLIP Text Encode (-)", StudioNodeKind::ClipTextEncodeNeg),
        ("🖼 Empty Latent Image", StudioNodeKind::EmptyLatentImage),
        (
            "🎬 Load Source Image (2D Motion Anchor)",
            StudioNodeKind::LoadI2vImage,
        ),
        ("⚡ KSampler (CubeCL/WGPU)", StudioNodeKind::KSampler),
        ("🎨 VAE Decode (Tiled FP32)", StudioNodeKind::VaeDecode),
        ("💾 Preview & SQLite Save", StudioNodeKind::SavePreviewImage),
        (
            "🎥 2D Camera Motion Export (GIF / MP4)",
            StudioNodeKind::VideoCombineSave,
        ),
    ]
}

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
) {
    let auto_restore_profile = with_profile_store(|store| {
        if !store.auto_restored_once {
            store.auto_restored_once = true;
            return store.last_used.clone();
        }
        None
    });
    if let Some(ref last_p) = auto_restore_profile {
        apply_profile_to_state(state, last_p);
    }

    // --- ROW 1: EXECUTION, NODE GRAPH TOOLS, MODE, ZOOM & HARDWARE TARGET ---
    ui.horizontal_wrapped(|ui| {
        ui.heading("Zigma Node-Graph Image Studio");
        ui.separator();

        let can_queue = !state.image_studio.is_generating;
        let batch_count = with_profile_store(|s| s.batch_count.max(1));
        let queue_btn = egui::Button::new(
            RichText::new(if state.image_studio.is_generating {
                "⏳ Executing Graph...".to_string()
            } else if batch_count > 1 {
                format!("▶ Queue Prompt ({batch_count}x Batch)")
            } else {
                "▶ Queue Prompt (Execute Graph)".to_string()
            })
            .strong()
            .color(Color32::BLACK),
        )
        .fill(if can_queue {
            Color32::from_rgb(90, 220, 140)
        } else {
            Color32::from_rgb(130, 140, 150)
        });

        if ui
            .add_enabled(can_queue, queue_btn)
            .on_hover_text("Execute the active node graph (runs batch items sequentially on Metal / GTX 1070)")
            .clicked()
        {
            queue_active_graph(state, bridge);
        }

        with_profile_store(|store| {
            egui::ComboBox::from_id_salt("img-studio-batch-count")
                .width(56.0)
                .selected_text(format!("{}x", store.batch_count))
                .show_ui(ui, |ui| {
                    for b in [1, 2, 4] {
                        ui.selectable_value(&mut store.batch_count, b, format!("{b}x Batch"));
                    }
                })
                .response
                .on_hover_text("Number of sequential images/videos to render per Queue Prompt click");
        });

        let cancel_btn = egui::Button::new(
            RichText::new("⏹ Cancel")
                .strong()
                .color(Color32::WHITE),
        )
        .fill(if state.image_studio.is_generating {
            Color32::from_rgb(195, 65, 65)
        } else {
            Color32::from_rgb(75, 55, 55)
        });
        if ui
            .add_enabled(state.image_studio.is_generating, cancel_btn)
            .on_hover_text("Signal the diffusion worker to cancel after the current denoising step")
            .clicked()
        {
            bridge.send(BridgeCommand::CancelImageWorkflow);
            state.image_studio.status_line = "Cancelling generation after current step...".into();
        }

        if ui
            .button("🎲 Random Seed")
            .on_hover_text("Generate a fresh random 64-bit seed")
            .clicked()
        {
            let next_seed = (zigma_core::db::now_ms() as u64) ^ 0x5DEECE66D;
            state.image_studio.seed = (next_seed % 9_999_999_999).to_string();
        }

        egui::ComboBox::from_id_salt("comfy-add-node-palette")
            .selected_text("➕ Add Node")
            .width(122.0)
            .show_ui(ui, |ui| {
                let zoom = state.image_studio.canvas_zoom.clamp(0.50, 1.60);
                let spawn_x = ((120.0 - state.image_studio.canvas_pan[0]) / zoom)
                    + (state.image_studio.nodes.len() as f32 * 22.0) % 180.0;
                let spawn_y = ((70.0 - state.image_studio.canvas_pan[1]) / zoom)
                    + (state.image_studio.nodes.len() as f32 * 22.0) % 140.0;
                for (label, kind) in add_node_palette_items() {
                    if ui.selectable_label(false, label).clicked() {
                        spawn_studio_node(state, kind, [spawn_x.max(10.0), spawn_y.max(10.0)]);
                    }
                }
            });

        if let Some(sel_id) = state.image_studio.selected_node {
            if ui
                .button("⧉ Clone")
                .on_hover_text("Duplicate selected node")
                .clicked()
            {
                if let Some(orig) = state
                    .image_studio
                    .nodes
                    .iter()
                    .find(|n| n.id == sel_id)
                    .cloned()
                {
                    spawn_studio_node(state, orig.kind, [orig.pos[0] + 28.0, orig.pos[1] + 28.0]);
                }
            }
            if ui
                .button(RichText::new("🗑 Delete").color(Color32::from_rgb(245, 110, 110)))
                .on_hover_text("Delete selected node and its connected wires")
                .clicked()
            {
                remove_studio_node(state, sel_id);
            }
        }

        if ui
            .button("🔍 Fit Graph")
            .on_hover_text("Auto-scale and center all nodes to fit the canvas")
            .clicked()
        {
            state.image_studio.needs_auto_fit = true;
        }

        if ui
            .button("↺ Reset Graph")
            .on_hover_text("Restore the default Comfy-style node layout for the active T2I/T2V/I2V mode")
            .clicked()
        {
            if state.image_studio.workflow_mode == "t2i" {
                state.image_studio.nodes = default_comfy_graph_nodes();
                state.image_studio.edges = default_comfy_graph_edges();
            } else {
                state.image_studio.nodes =
                    default_comfy_video_graph_nodes(state.image_studio.workflow_mode == "i2v");
                state.image_studio.edges = default_comfy_video_graph_edges();
            }
            with_profile_store(|s| s.bypassed_nodes.clear());
            state.image_studio.needs_auto_fit = true;
        }

        ui.separator();
        ui.label("Mode:");
        for (mode_id, mode_label, hover) in [
            ("t2i", "🖼 T2I (Image)", "Stable Diffusion single-image graph"),
            (
                "t2v",
                "🎬 T2I + 2D Motion (GIF/MP4)",
                "Stable Diffusion keyframe followed by 2D bilinear camera pan/zoom export (no neural motion module)",
            ),
            (
                "i2v",
                "🎞 Image -> 2D Motion (GIF/MP4)",
                "Apply 2D bilinear camera pan/zoom to an existing image file",
            ),
        ] {
            let selected = state.image_studio.workflow_mode == mode_id;
            if ui
                .selectable_label(selected, mode_label)
                .on_hover_text(hover)
                .clicked()
                && !selected
            {
                state.image_studio.workflow_mode = mode_id.into();
                if mode_id == "t2i" {
                    state.image_studio.nodes = default_comfy_graph_nodes();
                    state.image_studio.edges = default_comfy_graph_edges();
                } else {
                    state.image_studio.nodes = default_comfy_video_graph_nodes(mode_id == "i2v");
                    state.image_studio.edges = default_comfy_video_graph_edges();
                    if mode_id == "i2v"
                        && state.image_studio.i2v_source_image_path.trim().is_empty()
                    {
                        if let Some(ref latest) = state.image_studio.latest_output_path {
                            if latest.ends_with(".png") {
                                state.image_studio.i2v_source_image_path = latest.clone();
                            }
                        }
                    }
                }
                state.image_studio.needs_auto_fit = true;
            }
        }

        ui.separator();
        ui.label("Zoom:");
        if ui.small_button("-").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom - 0.08).clamp(0.50, 1.60);
        }
        ui.monospace(format!("{:.0}%", state.image_studio.canvas_zoom * 100.0));
        if ui.small_button("+").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom + 0.08).clamp(0.50, 1.60);
        }

        ui.separator();
        state.image_studio.diffusion_engine_mode = "safetensors-candle".into();
        ui.label(
            RichText::new("Engine: Safetensors (Candle)")
                .small()
                .color(Color32::from_rgb(130, 200, 255)),
        );

        ui.separator();
        ui.label("Target:");
        egui::ComboBox::from_id_salt("img-studio-target")
            .selected_text(match state.image_studio.execution_target.as_str() {
                "local-m4" => "Apple M4 (Unified Metal)",
                "worker-gtx1070" => "Remote Worker (GTX 1070)",
                _ => "Auto-Fit Split (M4 + GTX 1070)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "split-auto-fit".into(),
                    "Auto-Fit Split (M4 + GTX 1070)",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "local-m4".into(),
                    "Apple M4 (Unified Metal)",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "worker-gtx1070".into(),
                    "Remote Worker (GTX 1070)",
                );
            });

        ui.checkbox(&mut state.image_studio.auto_fit_enabled, "Auto-Fit")
            .on_hover_text("Automatically tier weights across Apple M4 Unified RAM and GTX 1070 VRAM");
        if ui
            .checkbox(
                &mut state.image_studio.use_llm_expander,
                "Zigma LLM Expander",
            )
            .on_hover_text("Expand short prompts using a Zigma LLM checkpoint and learned style modifiers before CLIP encoding")
            .changed()
        {
            let enabled = state.image_studio.use_llm_expander;
            let expander_ids: Vec<usize> = state
                .image_studio
                .nodes
                .iter()
                .filter(|n| n.kind == StudioNodeKind::ZigmaLlmExpander)
                .map(|n| n.id)
                .collect();
            let snap = capture_profile_from_state(state, "⚡ Last Used (Auto-Saved)", false);
            with_profile_store(|store| {
                store.bypassed_nodes.retain(|id| !expander_ids.contains(id));
                if !enabled {
                    store.bypassed_nodes.extend(expander_ids);
                }
                store.last_used = Some(snap);
                save_profile_store_to_disk(store);
            });
            if !enabled {
                state.image_studio.expanded_prompt.clear();
            }
        }
    });

    // --- ROW 2: PROFILE & FAVORITES BAR + WORKFLOW JSON IMPORT/EXPORT ---
    draw_profile_toolbar(ui, state);

    // Live Progress & Status Bar
    let progress = if state.image_studio.total_steps > 0 {
        (state.image_studio.current_step as f32 / state.image_studio.total_steps as f32)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    ui.add(
        egui::ProgressBar::new(progress)
            .text(&state.image_studio.status_line)
            .animate(state.image_studio.is_generating),
    );
    if let Some(err) = state.last_error.clone() {
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(75, 25, 25))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("⚠ {err}"))
                            .color(Color32::from_rgb(255, 175, 175))
                            .strong(),
                    );
                    if ui.small_button("Dismiss").clicked() {
                        state.last_error = None;
                    }
                });
            });
    }
    ui.add_space(4.0);

    let avail = ui.available_size();
    let left_w = (avail.x * 0.61).max(480.0);
    let canvas_height = (avail.y * 0.52).clamp(260.0, 480.0);

    ui.horizontal(|ui| {
        // LEFT PANE: Interactive Zoomable Node Graph Canvas + Inspector
        ui.vertical(|ui| {
            ui.set_width(left_w);
            draw_comfy_node_canvas(ui, state, canvas_height);

            ui.add_space(6.0);
            draw_node_inspector_and_prompt_dock(ui, state);
        });

        ui.separator();

        // RIGHT PANE: Live Viewport & SQLite History Strip
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            draw_live_viewport_and_gallery(ui, state, bridge, preview_texture, avail.y);
        });
    });
}

fn draw_profile_toolbar(ui: &mut egui::Ui, state: &mut UiState) {
    let mut profile_to_apply: Option<ImageStudioProfile> = None;
    let mut save_new_favorite: Option<String> = None;
    let mut overwrite_active: Option<String> = None;
    let mut delete_profile_name: Option<String> = None;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("⭐ Profile:")
                .strong()
                .color(Color32::from_rgb(255, 215, 90)),
        );

        with_profile_store(|store| {
            egui::ComboBox::from_id_salt("img-studio-profile-selector")
                .width(220.0)
                .selected_text(&store.active_profile_name)
                .show_ui(ui, |ui| {
                    if let Some(ref last) = store.last_used {
                        if ui
                            .selectable_label(
                                store.active_profile_name == "⚡ Last Used (Auto-Saved)",
                                "⚡ Last Used (Auto-Saved)",
                            )
                            .clicked()
                        {
                            store.active_profile_name = "⚡ Last Used (Auto-Saved)".into();
                            profile_to_apply = Some(last.clone());
                        }
                        ui.separator();
                    }
                    for p in &store.profiles {
                        let label = if p.is_favorite && !p.name.starts_with('⭐') {
                            format!("⭐ {}", p.name)
                        } else {
                            p.name.clone()
                        };
                        if ui
                            .selectable_label(store.active_profile_name == p.name, label)
                            .clicked()
                        {
                            store.active_profile_name = p.name.clone();
                            store.new_profile_name_draft = p.name.clone();
                            profile_to_apply = Some(p.clone());
                        }
                    }
                });

            if let Some(ref last) = store.last_used {
                if ui
                    .small_button("⚡ Restore Last Used")
                    .on_hover_text("Restore settings and node graph from your most recent generation")
                    .clicked()
                {
                    store.active_profile_name = "⚡ Last Used (Auto-Saved)".into();
                    profile_to_apply = Some(last.clone());
                }
            }

            ui.separator();
            ui.add(
                TextEdit::singleline(&mut store.new_profile_name_draft)
                    .desired_width(155.0)
                    .hint_text("Favorite profile name…"),
            );

            if ui
                .button("💾 Save Favorite")
                .on_hover_text(
                    "Saves current model, LoRA, dimensions, sampler, prompts, and node graph as a favorite profile",
                )
                .clicked()
            {
                let name = store.new_profile_name_draft.trim().to_string();
                if !name.is_empty() {
                    save_new_favorite = Some(name);
                }
            }

            let can_update = store
                .profiles
                .iter()
                .any(|p| p.name == store.active_profile_name);
            if can_update {
                if ui
                    .small_button("🔄 Update")
                    .on_hover_text("Overwrite selected profile with current settings")
                    .clicked()
                {
                    overwrite_active = Some(store.active_profile_name.clone());
                }
                if ui
                    .small_button("🗑")
                    .on_hover_text("Delete selected profile")
                    .clicked()
                {
                    delete_profile_name = Some(store.active_profile_name.clone());
                }
            }
        });

        ui.separator();
        if ui
            .small_button("📤 Export Workflow JSON")
            .on_hover_text("Export full ComfyUI node graph + settings to a standalone JSON file")
            .clicked()
        {
            crate::file_dialog::save_file(
                ui.ctx(),
                "image_studio.export_workflow",
                Some("Export Zigma Node-Graph Workflow"),
                &[("JSON Workflow", &["json"])],
            );
        }
        if let Some(path) = crate::file_dialog::take("image_studio.export_workflow") {
            let snap = capture_profile_from_state(state, "Exported Workflow", true);
            if let Ok(json) = serde_json::to_string_pretty(&snap) {
                let _ = std::fs::write(&path, json);
                state.image_studio.status_line =
                    format!("Exported workflow graph to {}", path.display());
            }
        }
        if ui
            .small_button("📥 Import JSON")
            .on_hover_text("Load a saved Zigma workflow JSON file")
            .clicked()
        {
            crate::file_dialog::pick_file(
                ui.ctx(),
                "image_studio.import_workflow",
                Some("Import Zigma Node-Graph Workflow"),
                &[("JSON Workflow", &["json"])],
            );
        }
        if let Some(path) = crate::file_dialog::take("image_studio.import_workflow") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(p) = serde_json::from_str::<ImageStudioProfile>(&raw) {
                    profile_to_apply = Some(p);
                }
            }
        }
    });

    if let Some(p) = profile_to_apply {
        apply_profile_to_state(state, &p);
    }
    if let Some(name) = save_new_favorite {
        let snap = capture_profile_from_state(state, name.clone(), true);
        with_profile_store(|store| {
            if let Some(existing) = store.profiles.iter_mut().find(|p| p.name == name) {
                *existing = snap;
            } else {
                store.profiles.push(snap);
            }
            store.active_profile_name = name.clone();
            save_profile_store_to_disk(store);
        });
        state.image_studio.status_line =
            format!("⭐ Saved favorite profile '{name}' to .zigma/image_studio_profiles.json");
    }
    if let Some(name) = overwrite_active {
        let snap = capture_profile_from_state(state, name.clone(), true);
        with_profile_store(|store| {
            if let Some(existing) = store.profiles.iter_mut().find(|p| p.name == name) {
                *existing = snap;
            }
            save_profile_store_to_disk(store);
        });
        state.image_studio.status_line = format!("Updated profile '{name}'");
    }
    if let Some(name) = delete_profile_name {
        with_profile_store(|store| {
            store.profiles.retain(|p| p.name != name);
            store.active_profile_name = "⚡ Last Used (Auto-Saved)".into();
            save_profile_store_to_disk(store);
        });
        state.image_studio.status_line = format!("Deleted profile '{name}'");
    }
}

fn fit_graph_to_canvas(state: &mut UiState, canvas_w: f32, canvas_h: f32) {
    if state.image_studio.nodes.is_empty() {
        return;
    }
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for n in &state.image_studio.nodes {
        min_x = min_x.min(n.pos[0]);
        min_y = min_y.min(n.pos[1]);
        max_x = max_x.max(n.pos[0] + n.size[0]);
        max_y = max_y.max(n.pos[1] + n.size[1]);
    }
    let graph_w = (max_x - min_x).max(100.0);
    let graph_h = (max_y - min_y).max(100.0);
    let pad = 28.0;
    let zoom_x = (canvas_w - pad * 2.0) / graph_w;
    let zoom_y = (canvas_h - pad * 2.0) / graph_h;
    let zoom = zoom_x.min(zoom_y).clamp(0.50, 1.50);
    state.image_studio.canvas_zoom = zoom;
    let rendered_w = graph_w * zoom;
    let rendered_h = graph_h * zoom;
    state.image_studio.canvas_pan = [
        ((canvas_w - rendered_w) * 0.5) - min_x * zoom,
        ((canvas_h - rendered_h) * 0.5) - min_y * zoom,
    ];
}

fn port_color(pt: PortType) -> Color32 {
    match pt {
        PortType::Model => Color32::from_rgb(180, 140, 255),
        PortType::Clip => Color32::from_rgb(255, 215, 90),
        PortType::Vae => Color32::from_rgb(255, 110, 110),
        PortType::Conditioning => Color32::from_rgb(255, 165, 70),
        PortType::Latent => Color32::from_rgb(255, 120, 210),
        PortType::Image => Color32::from_rgb(90, 195, 255),
        PortType::PromptText => Color32::from_rgb(120, 235, 155),
        PortType::MotionCtrl => Color32::from_rgb(255, 190, 110),
        PortType::VideoFrames => Color32::from_rgb(110, 225, 255),
    }
}

fn node_header_color(kind: StudioNodeKind) -> Color32 {
    match kind {
        StudioNodeKind::CheckpointLoader
        | StudioNodeKind::LoraPatcher
        | StudioNodeKind::MotionModuleLoader => Color32::from_rgb(65, 45, 95),
        StudioNodeKind::ZigmaLlmExpander => Color32::from_rgb(35, 85, 75),
        StudioNodeKind::ClipTextEncodePos => Color32::from_rgb(45, 75, 45),
        StudioNodeKind::ClipTextEncodeNeg => Color32::from_rgb(85, 42, 42),
        StudioNodeKind::EmptyLatentImage | StudioNodeKind::LoadI2vImage => {
            Color32::from_rgb(75, 45, 75)
        }
        StudioNodeKind::KSampler => Color32::from_rgb(40, 65, 105),
        StudioNodeKind::VaeDecode
        | StudioNodeKind::SavePreviewImage
        | StudioNodeKind::VideoCombineSave => Color32::from_rgb(45, 75, 90),
    }
}

fn draw_comfy_node_canvas(ui: &mut egui::Ui, state: &mut UiState, height: f32) {
    let (rect, canvas_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        Sense::click_and_drag(),
    );
    if state.image_studio.needs_auto_fit && rect.width() > 500.0 && rect.height() > 240.0 {
        fit_graph_to_canvas(state, rect.width(), rect.height());
        state.image_studio.needs_auto_fit = false;
    }
    let painter = ui.painter_at(rect);

    if canvas_resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        let zoom_delta = ui.input(|i| i.zoom_delta());
        if (zoom_delta - 1.0).abs() > 0.001 {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * zoom_delta).clamp(0.50, 1.60);
        } else if scroll_y.abs() > 0.5 && ui.input(|i| i.modifiers.command || i.modifiers.ctrl) {
            let factor = 1.0 + (scroll_y * 0.0025);
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * factor).clamp(0.50, 1.60);
        } else if scroll_y.abs() > 0.5 {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            state.image_studio.canvas_pan[0] += scroll.x;
            state.image_studio.canvas_pan[1] += scroll.y;
        }
    }

    let zoom = if state.image_studio.canvas_zoom <= 0.1 {
        0.88
    } else {
        state.image_studio.canvas_zoom.clamp(0.50, 1.60)
    };
    state.image_studio.canvas_zoom = zoom;

    // 1. Dark Blueprint Background + Scaled Dot Grid
    painter.rect_filled(rect, 6.0, Color32::from_rgb(18, 20, 25));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 66)),
    );

    if canvas_resp.dragged_by(egui::PointerButton::Middle)
        || (canvas_resp.dragged_by(egui::PointerButton::Primary)
            && state.image_studio.dragging_link_from.is_none()
            && ui.input(|i| i.modifiers.command || i.modifiers.shift))
    {
        let delta = canvas_resp.drag_delta();
        state.image_studio.canvas_pan[0] += delta.x;
        state.image_studio.canvas_pan[1] += delta.y;
    }

    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let pan = Vec2::new(
        state.image_studio.canvas_pan[0],
        state.image_studio.canvas_pan[1],
    );

    canvas_resp.context_menu(|ui| {
        ui.strong("➕ Spawn Node Here");
        ui.separator();
        let world_pos = if let Some(ptr) = pointer_pos {
            [
                ((ptr.x - rect.left() - pan.x) / zoom).max(10.0),
                ((ptr.y - rect.top() - pan.y) / zoom).max(10.0),
            ]
        } else {
            [140.0, 90.0]
        };
        for (label, kind) in add_node_palette_items() {
            if ui.button(label).clicked() {
                spawn_studio_node(state, kind, world_pos);
                ui.close_menu();
            }
        }
        ui.separator();
        if ui.button("🔍 Fit Graph to Canvas").clicked() {
            state.image_studio.needs_auto_fit = true;
            ui.close_menu();
        }
        if ui.button("🎯 Center Canvas Pan").clicked() {
            state.image_studio.canvas_pan = [0.0, 0.0];
            ui.close_menu();
        }
    });

    let grid_step = (24.0 * zoom).max(12.0);
    let start_x = rect.left() + pan.x.rem_euclid(grid_step);
    let start_y = rect.top() + pan.y.rem_euclid(grid_step);

    let mut gx = start_x;
    while gx < rect.right() {
        let mut gy = start_y;
        while gy < rect.bottom() {
            painter.circle_filled(
                Pos2::new(gx, gy),
                (1.1 * zoom).max(0.8),
                Color32::from_rgb(42, 46, 56),
            );
            gy += grid_step;
        }
        gx += grid_step;
    }

    let output_port_pos = |nodes: &[StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
        let n = nodes.iter().find(|n| n.id == node_id)?;
        let x = rect.left() + pan.x + (n.pos[0] + n.size[0]) * zoom;
        let y = rect.top() + pan.y + (n.pos[1] + 44.0 + (port_idx as f32 * 20.0)) * zoom;
        Some(Pos2::new(x, y))
    };

    let input_port_pos = |nodes: &[StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
        let n = nodes.iter().find(|n| n.id == node_id)?;
        let x = rect.left() + pan.x + n.pos[0] * zoom;
        let y = rect.top() + pan.y + (n.pos[1] + 44.0 + (port_idx as f32 * 20.0)) * zoom;
        Some(Pos2::new(x, y))
    };

    // 2. Draw Scaled Cubic Bezier Wires
    for edge in &state.image_studio.edges {
        if let (Some(p1), Some(p2)) = (
            output_port_pos(&state.image_studio.nodes, edge.from_node, edge.from_output),
            input_port_pos(&state.image_studio.nodes, edge.to_node, edge.to_input),
        ) {
            let color = port_color(edge.port_type);
            draw_cubic_wire(&painter, p1, p2, color, (2.4 * zoom).max(1.5));
        }
    }

    // 3. Draw Interactive Scaled Nodes
    let bypassed_snapshot = with_profile_store(|s| s.bypassed_nodes.clone());
    let mut clicked_node = None;
    let mut node_to_delete = None;
    let mut node_to_clone = None;

    for idx in 0..state.image_studio.nodes.len() {
        let node = state.image_studio.nodes[idx].clone();
        let is_bypassed = bypassed_snapshot.contains(&node.id);
        let min = Pos2::new(
            rect.left() + pan.x + node.pos[0] * zoom,
            rect.top() + pan.y + node.pos[1] * zoom,
        );
        let scaled_size = Vec2::new(node.size[0] * zoom, node.size[1] * zoom);
        let node_rect = Rect::from_min_size(min, scaled_size);

        let node_resp = ui.interact(
            node_rect,
            egui::Id::new(("comfy_node", node.id)),
            Sense::click_and_drag(),
        );

        if node_resp.clicked() || node_resp.drag_started() {
            clicked_node = Some(node.id);
        }
        if node_resp.dragged_by(egui::PointerButton::Primary)
            && state.image_studio.dragging_link_from.is_none()
        {
            let d = node_resp.drag_delta() / zoom;
            state.image_studio.nodes[idx].pos[0] += d.x;
            state.image_studio.nodes[idx].pos[1] += d.y;
        }

        let hover_timing = node
            .last_ms
            .map(|ms| format!("\nLast run: {ms:.1} ms"))
            .unwrap_or_default();
        let hover_state = if is_bypassed { " (MUTED)" } else { "" };
        node_resp.clone().on_hover_text(format!(
            "{}{}\nPlacement: {}{}\nRight-click to Mute, Disconnect, Duplicate, or Delete",
            node.title, hover_state, node.placement_badge, hover_timing
        ));

        node_resp.context_menu(|ui| {
            ui.strong(&node.title);
            ui.separator();
            let mute_label = if is_bypassed {
                "🔊 Unmute / Enable Node"
            } else {
                "🔇 Mute / Bypass Node"
            };
            if ui.button(mute_label).clicked() {
                with_profile_store(|store| {
                    if let Some(pos) = store.bypassed_nodes.iter().position(|&id| id == node.id) {
                        store.bypassed_nodes.remove(pos);
                    } else {
                        store.bypassed_nodes.push(node.id);
                    }
                    save_profile_store_to_disk(store);
                });
                if node.kind == StudioNodeKind::ZigmaLlmExpander {
                    state.image_studio.use_llm_expander = is_bypassed;
                    if !is_bypassed {
                        state.image_studio.expanded_prompt.clear();
                    }
                }
                ui.close_menu();
            }
            if ui.button("🔌 Disconnect All Wires").clicked() {
                state
                    .image_studio
                    .edges
                    .retain(|e| e.from_node != node.id && e.to_node != node.id);
                ui.close_menu();
            }
            if ui.button("⧉ Duplicate Node").clicked() {
                node_to_clone = Some((node.kind, [node.pos[0] + 28.0, node.pos[1] + 28.0]));
                ui.close_menu();
            }
            if ui
                .button(RichText::new("🗑 Delete Node").color(Color32::from_rgb(245, 110, 110)))
                .clicked()
            {
                node_to_delete = Some(node.id);
                ui.close_menu();
            }
        });

        let is_selected = state.image_studio.selected_node == Some(node.id);
        let is_executing = state.image_studio.active_execution_node == Some(node.id);

        let corner = (6.0 * zoom).max(3.0);
        let body_color = if is_bypassed {
            Color32::from_rgba_unmultiplied(24, 26, 32, 160)
        } else {
            Color32::from_rgb(30, 33, 41)
        };
        painter.rect_filled(node_rect, corner, body_color);
        let header_h = 24.0 * zoom;
        let header_rect = Rect::from_min_size(node_rect.min, Vec2::new(scaled_size.x, header_h));
        let hdr_color = if is_bypassed {
            Color32::from_rgb(55, 58, 66)
        } else {
            node_header_color(node.kind)
        };
        painter.rect_filled(header_rect, corner, hdr_color);

        let border_stroke = if is_executing {
            Stroke::new(2.5_f32, Color32::from_rgb(90, 240, 150))
        } else if is_selected {
            Stroke::new(1.8_f32, Color32::from_rgb(110, 185, 255))
        } else {
            Stroke::new(1.0_f32, Color32::from_rgb(62, 68, 82))
        };
        painter.rect_stroke(node_rect, corner, border_stroke);

        let raw_title = if is_bypassed {
            format!("🔇 {}", node.title)
        } else {
            node.title.clone()
        };
        let max_title_chars = if node.last_ms.is_some() { 23 } else { 28 };
        let display_title = if raw_title.chars().count() > max_title_chars {
            let truncated: String = raw_title.chars().take(max_title_chars - 1).collect();
            format!("{truncated}…")
        } else {
            raw_title
        };

        painter.text(
            Pos2::new(header_rect.left() + 8.0 * zoom, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            display_title,
            egui::FontId::proportional((11.5 * zoom).clamp(9.0, 14.0)),
            if is_bypassed {
                Color32::GRAY
            } else {
                Color32::WHITE
            },
        );

        if let Some(ms) = node.last_ms {
            let pill_text = format!("{ms:.0}ms");
            painter.text(
                Pos2::new(header_rect.right() - 6.0 * zoom, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                pill_text,
                egui::FontId::monospace((9.8 * zoom).clamp(8.0, 12.0)),
                Color32::from_rgb(140, 235, 165),
            );
        }

        let port_r = (5.0 * zoom).clamp(3.2, 6.5);
        let port_font = egui::FontId::monospace((10.0 * zoom).clamp(8.0, 12.0));

        // Input ports (left edge)
        for (in_idx, port) in node.inputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.left(),
                node_rect.top() + (44.0 + in_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            painter.text(
                Pos2::new(p_pos.x + 8.5 * zoom, p_pos.y),
                egui::Align2::LEFT_CENTER,
                &port.name,
                port_font.clone(),
                Color32::from_rgb(200, 205, 215),
            );

            let in_rect = Rect::from_center_size(p_pos, Vec2::splat(14.0 * zoom));
            let in_resp = ui.interact(
                in_rect,
                egui::Id::new(("comfy_in_port", node.id, in_idx)),
                Sense::click(),
            );
            if in_resp.secondary_clicked() {
                state
                    .image_studio
                    .edges
                    .retain(|e| !(e.to_node == node.id && e.to_input == in_idx));
            }

            if let Some(ptr) = pointer_pos {
                if ptr.distance(p_pos) < 12.0 * zoom && ui.input(|i| i.pointer.any_released()) {
                    if let Some((from_node, from_out, out_type)) =
                        state.image_studio.dragging_link_from
                    {
                        if out_type == port.port_type && from_node != node.id {
                            state
                                .image_studio
                                .edges
                                .retain(|e| !(e.to_node == node.id && e.to_input == in_idx));
                            state.image_studio.edges.push(GraphEdge {
                                from_node,
                                from_output: from_out,
                                to_node: node.id,
                                to_input: in_idx,
                                port_type: out_type,
                            });
                        }
                    }
                }
            }
        }

        // Output ports (right edge)
        for (out_idx, port) in node.outputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.right(),
                node_rect.top() + (44.0 + out_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            painter.text(
                Pos2::new(p_pos.x - 8.5 * zoom, p_pos.y),
                egui::Align2::RIGHT_CENTER,
                &port.name,
                port_font.clone(),
                p_color,
            );

            let port_rect = Rect::from_center_size(p_pos, Vec2::splat(15.0 * zoom));
            let port_resp = ui.interact(
                port_rect,
                egui::Id::new(("comfy_out_port", node.id, out_idx)),
                Sense::drag(),
            );
            if port_resp.drag_started() {
                state.image_studio.dragging_link_from = Some((node.id, out_idx, port.port_type));
            }
        }

        let footer_text = match node.kind {
            StudioNodeKind::KSampler => format!(
                "{} steps | CFG {} | {} / {}",
                state.image_studio.steps,
                state.image_studio.cfg_scale,
                state.image_studio.sampler,
                state.image_studio.scheduler
            ),
            StudioNodeKind::EmptyLatentImage => format!(
                "{}x{} latent",
                state.image_studio.width, state.image_studio.height
            ),
            StudioNodeKind::CheckpointLoader => {
                if state.image_studio.diffusion_engine_mode == "zigma-micro-dit" {
                    "Zigma Micro-DiT (Patch-16)".into()
                } else {
                    node.placement_badge.clone()
                }
            }
            _ => node.placement_badge.clone(),
        };
        painter.text(
            Pos2::new(
                node_rect.left() + 8.0 * zoom,
                node_rect.bottom() - 10.0 * zoom,
            ),
            egui::Align2::LEFT_CENTER,
            footer_text,
            egui::FontId::monospace((9.5 * zoom).clamp(7.5, 11.5)),
            Color32::from_rgb(135, 165, 200),
        );
    }

    if let Some(cid) = clicked_node {
        state.image_studio.selected_node = Some(cid);
    }
    if let Some((kind, pos)) = node_to_clone {
        spawn_studio_node(state, kind, pos);
    }
    if let Some(del_id) = node_to_delete {
        remove_studio_node(state, del_id);
    }

    if !ui.ctx().wants_keyboard_input() && ui.input(|i| i.key_pressed(Key::Delete)) {
        if let Some(sel_id) = state.image_studio.selected_node {
            remove_studio_node(state, sel_id);
        }
    }

    // 4. Draw In-Flight Dragged Wire
    if let Some((from_node, from_out, pt)) = state.image_studio.dragging_link_from {
        if let (Some(p1), Some(p2)) = (
            output_port_pos(&state.image_studio.nodes, from_node, from_out),
            pointer_pos,
        ) {
            draw_cubic_wire(&painter, p1, p2, port_color(pt), (2.5 * zoom).max(1.5));
        }
        if ui.input(|i| i.pointer.any_released()) {
            state.image_studio.dragging_link_from = None;
        }
    }

    painter.text(
        Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0),
        egui::Align2::LEFT_BOTTOM,
        "Drag nodes • Drag output ports to wire • Right-click node/canvas to Add/Mute/Delete • Right-click input port to unplug",
        egui::FontId::proportional(11.0),
        Color32::from_rgb(130, 140, 155),
    );
}

fn draw_cubic_wire(painter: &egui::Painter, p1: Pos2, p2: Pos2, color: Color32, width: f32) {
    let dx = (p2.x - p1.x).abs().max(45.0) * 0.5;
    let c1 = Pos2::new(p1.x + dx, p1.y);
    let c2 = Pos2::new(p2.x - dx, p2.y);

    let segments = 24;
    let mut pts = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let inv = 1.0 - t;
        let x = inv.powi(3) * p1.x
            + 3.0 * inv.powi(2) * t * c1.x
            + 3.0 * inv * t.powi(2) * c2.x
            + t.powi(3) * p2.x;
        let y = inv.powi(3) * p1.y
            + 3.0 * inv.powi(2) * t * c1.y
            + 3.0 * inv * t.powi(2) * c2.y
            + t.powi(3) * p2.y;
        pts.push(Pos2::new(x, y));
    }
    painter.add(egui::Shape::line(pts, Stroke::new(width, color)));
}

fn draw_node_inspector_and_prompt_dock(ui: &mut egui::Ui, state: &mut UiState) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let selected_title = state
                .image_studio
                .selected_node
                .and_then(|id| state.image_studio.nodes.iter().find(|n| n.id == id))
                .map(|n| n.title.as_str())
                .unwrap_or("Workflow Inspector");
            ui.label(RichText::new(format!("⚙ Node Inspector: {selected_title}")).strong());
            ui.separator();
            ui.label("Preset:");
            for (preset, w, h, steps) in [
                ("Fast 512x512", "512", "512", "20"),
                ("Portrait 512x768", "512", "768", "22"),
                ("SDXL 1024x1024", "1024", "1024", "24"),
                ("Portrait 768x1024", "768", "1024", "24"),
                ("Cinema 1024x576", "1024", "576", "24"),
            ] {
                let selected = state.image_studio.pipeline_preset == preset;
                if ui.selectable_label(selected, preset).clicked() {
                    state.image_studio.pipeline_preset = preset.into();
                    state.image_studio.width = w.into();
                    state.image_studio.height = h.into();
                    state.image_studio.steps = steps.into();
                }
            }
            if !state.inference_prompt.trim().is_empty()
                && ui.small_button("📋 Pull Prompt from WGSL Lab").clicked()
            {
                state.image_studio.prompt = state.inference_prompt.clone();
            }
        });

        ui.add_space(4.0);
        egui::Grid::new("comfy_inspector_grid")
            .num_columns(6)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Model (.safetensors)");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.model_path).desired_width(185.0),
                );
                ui.horizontal(|ui| {
                    if ui.button("Browse…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.model_path",
                            Some("Choose Diffusion Model (.safetensors)"),
                            &[("Safetensors", &["safetensors"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.model_path") {
                        state.image_studio.model_path = p.display().to_string();
                    }
                    with_profile_store(|store| {
                        if !store.discovered_models.is_empty() {
                            egui::ComboBox::from_id_salt("quick-discovered-models")
                                .width(24.0)
                                .selected_text("📂")
                                .show_ui(ui, |ui| {
                                    if ui.small_button("🔄 Rescan folders").clicked() {
                                        store.discovered_models = scan_local_safetensors();
                                    }
                                    ui.separator();
                                    for m in store.discovered_models.clone() {
                                        if ui
                                            .selectable_label(
                                                state.image_studio.model_path == m,
                                                &m,
                                            )
                                            .clicked()
                                        {
                                            state.image_studio.model_path = m;
                                        }
                                    }
                                });
                        }
                    });
                });
                ui.label("LoRA Adapter");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.lora_path)
                        .desired_width(155.0)
                        .hint_text("optional style_lora.safetensors"),
                );
                ui.horizontal(|ui| {
                    if ui.small_button("…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.lora_path",
                            Some("Choose LoRA Adapter (.safetensors)"),
                            &[("Safetensors", &["safetensors"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.lora_path") {
                        state.image_studio.lora_path = p.display().to_string();
                    }
                    drag_num(
                        ui,
                        &mut state.image_studio.lora_scale,
                        0.0..=2.0,
                        0.05,
                        Some(2),
                        Some("w:"),
                    );
                    egui::ComboBox::from_id_salt("comfy-lora-mode")
                        .width(68.0)
                        .selected_text(&state.image_studio.lora_mode)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.image_studio.lora_mode,
                                "runtime".into(),
                                "runtime",
                            );
                            ui.selectable_value(
                                &mut state.image_studio.lora_mode,
                                "static".into(),
                                "static",
                            );
                        });
                });
                ui.end_row();

                ui.label("Dimensions");
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.width,
                        256..=2048,
                        64.0,
                        None,
                        Some("W:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.height,
                        256..=2048,
                        64.0,
                        None,
                        Some("H:"),
                    );
                    if ui
                        .small_button("⇄")
                        .on_hover_text("Swap Width and Height (Portrait <-> Landscape)")
                        .clicked()
                    {
                        std::mem::swap(
                            &mut state.image_studio.width,
                            &mut state.image_studio.height,
                        );
                    }
                });
                ui.label("Steps / CFG / Denoise");
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.steps,
                        1..=100,
                        1.0,
                        None,
                        Some("S:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.cfg_scale,
                        1.0..=20.0,
                        0.5,
                        Some(1),
                        Some("CFG:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.denoise,
                        0.0..=1.0,
                        0.05,
                        Some(2),
                        Some("D:"),
                    );
                });
                ui.label("Sampler / Sched / Seed");
                ui.horizontal(|ui| {
                    let prev_sampler = state.image_studio.sampler.clone();
                    egui::ComboBox::from_id_salt("comfy-sampler")
                        .width(110.0)
                        .selected_text(&state.image_studio.sampler)
                        .show_ui(ui, |ui| {
                            for s in ["euler_ancestral", "ddim", "unipc"] {
                                ui.selectable_value(&mut state.image_studio.sampler, s.into(), s);
                            }
                        });
                    if state.image_studio.sampler != prev_sampler {
                        let valid_for_sampler: &[&str] = if state.image_studio.sampler == "unipc" {
                            &["karras", "exponential", "normal", "linspace"]
                        } else {
                            &["normal", "trailing", "linspace", "cosine", "linear"]
                        };
                        if !valid_for_sampler.contains(&state.image_studio.scheduler.as_str()) {
                            state.image_studio.scheduler = valid_for_sampler[0].into();
                        }
                    }
                    let schedulers: &[&str] = if state.image_studio.sampler == "unipc" {
                        &["karras", "exponential", "normal", "linspace"]
                    } else {
                        &["normal", "trailing", "linspace", "cosine", "linear"]
                    };
                    egui::ComboBox::from_id_salt("comfy-scheduler")
                        .width(88.0)
                        .selected_text(&state.image_studio.scheduler)
                        .show_ui(ui, |ui| {
                            for sched in schedulers {
                                ui.selectable_value(
                                    &mut state.image_studio.scheduler,
                                    (*sched).into(),
                                    *sched,
                                );
                            }
                        });
                    drag_num(
                        ui,
                        &mut state.image_studio.seed,
                        0..=u64::MAX,
                        1.0,
                        None,
                        None,
                    );
                    with_profile_store(|store| {
                        egui::ComboBox::from_id_salt("comfy-seed-mode")
                            .width(74.0)
                            .selected_text(match store.seed_mode.as_str() {
                                "random" => "🎲 Rand",
                                "increment" => "➕ Incr",
                                _ => "🔒 Fixed",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "fixed".into(),
                                    "🔒 Fixed Seed",
                                );
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "random".into(),
                                    "🎲 Randomize Every Run",
                                );
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "increment".into(),
                                    "➕ Increment (+1)",
                                );
                            });
                    });
                });
                ui.end_row();
            });

        ui.add_space(4.0);
        if state.image_studio.workflow_mode != "t2i" {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🎬 Temporal Video & Motion Controls:")
                        .strong()
                        .color(Color32::from_rgb(110, 225, 255)),
                );
                ui.label("Frames");
                drag_num(
                    ui,
                    &mut state.image_studio.num_frames,
                    4..=64,
                    4.0,
                    None,
                    Some("F:"),
                );
                ui.label("FPS");
                drag_num(ui, &mut state.image_studio.fps, 4..=60, 1.0, None, None);
                ui.label("Motion scale");
                drag_num(
                    ui,
                    &mut state.image_studio.motion_scale,
                    0.1..=2.5,
                    0.05,
                    Some(2),
                    None,
                );

                ui.label("Camera");
                egui::ComboBox::from_id_salt("video-camera-motion")
                    .selected_text(&state.image_studio.camera_motion)
                    .show_ui(ui, |ui| {
                        for cam in [
                            "zoom_in",
                            "pan_left",
                            "pan_right",
                            "orbit",
                            "subtle_breathe",
                        ] {
                            ui.selectable_value(
                                &mut state.image_studio.camera_motion,
                                cam.into(),
                                cam,
                            );
                        }
                    });

                if state.image_studio.workflow_mode == "i2v" {
                    ui.separator();
                    ui.label("I2V Source PNG:");
                    ui.add(
                        TextEdit::singleline(&mut state.image_studio.i2v_source_image_path)
                            .desired_width(180.0)
                            .hint_text(".zigma/outputs/img_...png"),
                    );
                    if ui.small_button("Browse…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.i2v_source_image_path",
                            Some("Choose I2V Source Image"),
                            &[("Image", &["png", "jpg", "webp"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.i2v_source_image_path")
                    {
                        state.image_studio.i2v_source_image_path = p.display().to_string();
                    }
                    if let Some(latest) = state.image_studio.latest_output_path.clone() {
                        if latest.ends_with(".png")
                            && ui.small_button("📌 Use Latest Render").clicked()
                        {
                            state.image_studio.i2v_source_image_path = latest;
                        }
                    }
                }
            });
            ui.add_space(4.0);
        }

        ui.columns(2, |cols| {
            cols[0].label(
                RichText::new("Positive Conditioning Prompt")
                    .strong()
                    .color(Color32::from_rgb(130, 230, 155)),
            );
            cols[0].add(
                TextEdit::multiline(&mut state.image_studio.prompt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
            cols[1].label(
                RichText::new("Negative Conditioning Prompt")
                    .strong()
                    .color(Color32::from_rgb(245, 130, 120)),
            );
            cols[1].add(
                TextEdit::multiline(&mut state.image_studio.negative_prompt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
        });

        if !state.image_studio.expanded_prompt.is_empty() {
            ui.small(
                RichText::new(format!(
                    "✨ Zigma LLM Expanded Conditioning: {}",
                    state.image_studio.expanded_prompt
                ))
                .color(Color32::from_rgb(120, 220, 180)),
            );
        }
    });
}

fn draw_live_viewport_and_gallery(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
    total_avail_h: f32,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("🖼 Live Latent & Video Viewport").strong());
            if !state.image_studio.video_frames_png.is_empty() {
                ui.separator();
                if ui
                    .small_button(if state.image_studio.video_playing {
                        "⏸ Pause"
                    } else {
                        "▶ Play"
                    })
                    .clicked()
                {
                    state.image_studio.video_playing = !state.image_studio.video_playing;
                }
                ui.label(
                    RichText::new(format!(
                        "Frame {}/{} ({} FPS)",
                        state.image_studio.active_video_frame_idx + 1,
                        state.image_studio.video_frames_png.len(),
                        state.image_studio.fps
                    ))
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(120, 230, 175)),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(out_path) = state.image_studio.latest_output_path.clone() {
                    if ui
                        .small_button("📂 Reveal")
                        .on_hover_text("Reveal output file in macOS Finder")
                        .clicked()
                    {
                        let _ = std::process::Command::new("open")
                            .arg("-R")
                            .arg(&out_path)
                            .spawn();
                    }
                    if ui.small_button("📋 Copy Path").clicked() {
                        ui.ctx().copy_text(out_path.clone());
                    }
                    if out_path.ends_with(".png")
                        && !state.image_studio.is_generating
                        && ui.small_button("🎬 Animate to Video (I2V)").clicked()
                    {
                        state.image_studio.workflow_mode = "i2v".into();
                        state.image_studio.i2v_source_image_path = out_path;
                        state.image_studio.nodes = default_comfy_video_graph_nodes(true);
                        state.image_studio.edges = default_comfy_video_graph_edges();
                        state.image_studio.needs_auto_fit = true;
                        queue_active_graph(state, bridge);
                    }
                }
            });
        });
        ui.separator();

        let vp_height = (total_avail_h - 275.0).max(220.0);
        egui::Frame::canvas(ui.style())
            .fill(Color32::from_rgb(14, 16, 20))
            .show(ui, |ui| {
                ui.set_min_size(Vec2::new(ui.available_width(), vp_height));
                ui.centered_and_justified(|ui| {
                    if let Some(tex) = preview_texture {
                        let max_sz = Vec2::new(ui.available_width() - 12.0, vp_height - 12.0);
                        ui.add(egui::Image::new(tex).max_size(max_sz).rounding(6.0));
                    } else {
                        ui.label(
                            RichText::new(
                                "Click '▶ Queue Prompt (Execute Graph)' to stream progressive latent previews\n\
                                 and render high-resolution outputs through the node pipeline.",
                            )
                            .weak(),
                        );
                    }
                });
            });

        // --- CONTINUOUS PREFERENCE & PROMPT LEARNING BAR ---
        ui.add_space(4.0);
        let fb = load_learned_feedback();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "🧠 Learn ({} 👍 / {} 👎):",
                    fb.liked_count, fb.rejected_count
                ))
                .strong()
                .small()
                .color(Color32::from_rgb(135, 215, 255)),
            );

            let has_render = state.image_studio.latest_output_path.is_some()
                || !state.image_studio.prompt.trim().is_empty();

            if ui
                .add_enabled(
                    has_render,
                    egui::Button::new(
                        RichText::new("👍 Like & Learn")
                            .small()
                            .color(Color32::from_rgb(110, 235, 145)),
                    ),
                )
                .on_hover_text(
                    "Saves prompt + expanded tags to data/image_studio_liked_prompts.txt and biases future LLM prompt expansions toward this style",
                )
                .clicked()
            {
                record_generation_feedback(state, true);
            }

            if ui
                .add_enabled(
                    has_render,
                    egui::Button::new(
                        RichText::new("👎 Reject")
                            .small()
                            .color(Color32::from_rgb(245, 125, 115)),
                    ),
                )
                .on_hover_text(
                    "Logs a DPO chosen/rejected pair to data/image_studio_dpo.jsonl and blocks unwanted tags",
                )
                .clicked()
            {
                record_generation_feedback(state, false);
            }

            if !fb.preferred_modifiers.is_empty()
                && ui
                    .small_button("✨ Inject Learned Tags")
                    .on_hover_text(format!(
                        "Append top learned modifiers: {}",
                        fb.preferred_modifiers.join(", ")
                    ))
                    .clicked()
            {
                let top_tags: Vec<String> = fb
                    .preferred_modifiers
                    .iter()
                    .rev()
                    .take(4)
                    .cloned()
                    .collect();
                for tag in top_tags {
                    if !state
                        .image_studio
                        .prompt
                        .to_lowercase()
                        .contains(&tag.to_lowercase())
                    {
                        state.image_studio.prompt =
                            format!("{}, {}", state.image_studio.prompt.trim_end_matches(','), tag);
                    }
                }
            }

            if fb.liked_count > 0
                && ui
                    .small_button("🚀 Fine-Tune LLM")
                    .on_hover_text(
                        "Loads data/image_studio_liked_prompts.txt into Training Studio for continual adaptation",
                    )
                    .clicked()
            {
                state.training.data = "data/image_studio_liked_prompts.txt".into();
                state.view = View::Training;
            }
        });

        if !fb.preferred_modifiers.is_empty() {
            let mut remove_tag: Option<String> = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Learned tags:").small().weak());
                for tag in fb.preferred_modifiers.iter().rev().take(6) {
                    let chip = ui
                        .small_button(format!("+ {tag}"))
                        .on_hover_text("Left-click to add to prompt • Right-click to forget tag");
                    if chip.clicked()
                        && !state
                            .image_studio
                            .prompt
                            .to_lowercase()
                            .contains(&tag.to_lowercase())
                    {
                        state.image_studio.prompt =
                            format!("{}, {}", state.image_studio.prompt.trim_end_matches(','), tag);
                    }
                    if chip.secondary_clicked() {
                        remove_tag = Some(tag.clone());
                    }
                }
            });
            if let Some(rem) = remove_tag {
                let mut updated = fb.clone();
                updated.preferred_modifiers.retain(|t| t != &rem);
                save_learned_feedback(&updated);
            }
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("SQLite WAL Generation History (.zigma/zircon.db)")
                    .strong()
                    .small(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("⟳ Refresh").clicked() {
                    bridge.send(BridgeCommand::LoadImageHistory);
                }
            });
        });

        egui::ScrollArea::vertical()
            .id_salt("img-studio-history-scroll")
            .max_height(105.0)
            .show(ui, |ui| {
                if state.image_studio.history.is_empty() {
                    ui.small("No saved runs yet — execute the graph to populate the gallery.");
                } else {
                    for row in state.image_studio.history.clone() {
                        ui.horizontal(|ui| {
                            if ui.small_button("↺ Restore").clicked() {
                                state.image_studio.prompt = row.prompt.clone();
                                state.image_studio.expanded_prompt = row.expanded_prompt.clone();
                                state.image_studio.negative_prompt = row.negative_prompt.clone();
                                state.image_studio.width = row.width.to_string();
                                state.image_studio.height = row.height.to_string();
                                state.image_studio.steps = row.steps.to_string();
                                state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                                state.image_studio.seed = row.seed.to_string();
                                if let Ok(bytes) = std::fs::read(&row.output_png_path) {
                                    state.image_studio.latest_png_bytes = Some(bytes);
                                    state.image_studio.latest_output_path =
                                        Some(row.output_png_path.clone());
                                }
                            }
                            if ui
                                .small_button("⭐")
                                .on_hover_text("Save this historical run as a Favorite Profile")
                                .clicked()
                            {
                                state.image_studio.prompt = row.prompt.clone();
                                state.image_studio.width = row.width.to_string();
                                state.image_studio.height = row.height.to_string();
                                state.image_studio.steps = row.steps.to_string();
                                state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                                state.image_studio.seed = row.seed.to_string();
                                let fav_name = format!(
                                    "⭐ Seed {} ({}x{})",
                                    row.seed, row.width, row.height
                                );
                                let snap = capture_profile_from_state(state, fav_name.clone(), true);
                                with_profile_store(|store| {
                                    store.profiles.push(snap);
                                    store.active_profile_name = fav_name;
                                    save_profile_store_to_disk(store);
                                });
                            }
                            ui.label(
                                RichText::new(format!(
                                    "[{}x{} | {} steps | {:.1} ms/step | seed {}]",
                                    row.width, row.height, row.steps, row.ms_per_step, row.seed
                                ))
                                .monospace()
                                .small()
                                .color(Color32::from_rgb(135, 195, 250)),
                            );
                            let short_p = if row.prompt.chars().count() > 38 {
                                format!("{}…", row.prompt.chars().take(38).collect::<String>())
                            } else {
                                row.prompt.clone()
                            };
                            ui.small(short_p).on_hover_text(&row.output_png_path);
                        });
                    }
                }
            });
    });
}

fn queue_active_graph(state: &mut UiState, bridge: &Bridge) {
    let (seed_mode, batch_count, bypassed) = with_profile_store(|store| {
        (
            store.seed_mode.clone(),
            store.batch_count.clamp(1, 4),
            store.bypassed_nodes.clone(),
        )
    });

    let compiled = match crate::image_graph::compile_image_graph(
        &state.image_studio.nodes,
        &state.image_studio.edges,
        &bypassed,
    ) {
        Ok(graph) => graph,
        Err(err) => {
            state.last_error = Some(format!("Image graph error: {err}"));
            state.image_studio.status_line = format!("Graph invalid: {err}");
            return;
        }
    };

    if compiled.i2v_anchor_mode && state.image_studio.i2v_source_image_path.trim().is_empty() {
        let msg = "LoadI2vImage node requires an I2V Source PNG path".to_string();
        state.last_error = Some(msg.clone());
        state.image_studio.status_line = msg;
        return;
    }

    let mut base_seed = state.image_studio.seed.parse::<u64>().unwrap_or(42);
    match seed_mode.as_str() {
        "random" => {
            let next_seed = (zigma_core::db::now_ms() as u64) ^ 0x5DEECE66D;
            base_seed = next_seed % 9_999_999_999;
            state.image_studio.seed = base_seed.to_string();
        }
        "increment" => {
            base_seed = base_seed.wrapping_add(1);
            state.image_studio.seed = base_seed.to_string();
        }
        _ => {}
    }

    let last_used_snap = capture_profile_from_state(state, "⚡ Last Used (Auto-Saved)", false);
    with_profile_store(|store| {
        store.last_used = Some(last_used_snap);
        save_profile_store_to_disk(store);
    });

    let steps = state
        .image_studio
        .steps
        .parse::<usize>()
        .unwrap_or(24)
        .clamp(1, 150);
    let width = state
        .image_studio
        .width
        .parse::<u32>()
        .unwrap_or(1024)
        .clamp(256, 2048);
    let height = state
        .image_studio
        .height
        .parse::<u32>()
        .unwrap_or(1024)
        .clamp(256, 2048);
    let cfg_scale = state.image_studio.cfg_scale.parse::<f32>().unwrap_or(6.5);
    let lora_scale = state.image_studio.lora_scale.parse::<f32>().unwrap_or(0.85);

    let lora_node_active = compiled.lora_node_id.is_some();
    let llm_node_active =
        compiled.llm_expander_node_id.is_some() && state.image_studio.use_llm_expander;
    let negative_prompt = if compiled.clip_neg_node_id.is_some() {
        state.image_studio.negative_prompt.clone()
    } else {
        String::new()
    };

    let fb = load_learned_feedback();
    let mut effective_prompt = state.image_studio.prompt.clone();
    if llm_node_active && !fb.preferred_modifiers.is_empty() {
        for tag in fb.preferred_modifiers.iter().rev().take(2) {
            if !effective_prompt
                .to_lowercase()
                .contains(&tag.to_lowercase())
            {
                effective_prompt = format!("{}, {}", effective_prompt.trim_end_matches(','), tag);
            }
        }
    }

    for n in &mut state.image_studio.nodes {
        n.last_ms = None;
    }

    state.image_studio.is_generating = true;
    state.image_studio.expanded_prompt.clear();
    state.image_studio.current_step = 0;
    state.image_studio.total_steps = steps;
    state.image_studio.video_frames_png.clear();
    state.image_studio.active_video_frame_idx = 0;
    state.image_studio.status_line = if !compiled.export_2d_camera_motion {
        if batch_count > 1 {
            format!("Dispatching {batch_count}x compiled node graph to background worker...")
        } else {
            "Dispatching compiled node graph to background worker...".into()
        }
    } else if compiled.i2v_anchor_mode {
        format!(
            "Dispatching {}x Image -> 2D Camera Motion workflow ({} frames @ {} FPS)...",
            batch_count, state.image_studio.num_frames, state.image_studio.fps
        )
    } else {
        format!(
            "Dispatching {}x T2I + 2D Motion workflow ({} frames @ {} FPS)...",
            batch_count, state.image_studio.num_frames, state.image_studio.fps
        )
    };

    let workflow_json = serde_json::json!({
        "workflow_mode": state.image_studio.workflow_mode,
        "nodes": &state.image_studio.nodes,
        "edges": &state.image_studio.edges,
        "bypassed": &bypassed,
        "compiled": &compiled,
        "sampler": &state.image_studio.sampler,
        "scheduler": &state.image_studio.scheduler,
        "batch_count": batch_count,
        "target": state.image_studio.execution_target,
    })
    .to_string();

    let llm_ckpt = if !state.inference_checkpoint.trim().is_empty() {
        Some(PathBuf::from(state.inference_checkpoint.trim()))
    } else if !state.image_studio.llm_checkpoint.trim().is_empty() {
        Some(PathBuf::from(state.image_studio.llm_checkpoint.trim()))
    } else {
        None
    };

    let worker_endpoint = if state.image_studio.execution_target == "local-m4"
        || state.worker_endpoint.trim().is_empty()
    {
        None
    } else {
        Some(state.worker_endpoint.trim().to_string())
    };

    let num_frames = state
        .image_studio
        .num_frames
        .parse::<u32>()
        .unwrap_or(16)
        .clamp(4, 64);
    let fps = state
        .image_studio
        .fps
        .parse::<u32>()
        .unwrap_or(12)
        .clamp(4, 60);
    let motion_scale = state
        .image_studio
        .motion_scale
        .parse::<f32>()
        .unwrap_or(1.05);
    let i2v_noise_aug = state
        .image_studio
        .i2v_noise_aug
        .parse::<f32>()
        .unwrap_or(0.18);

    bridge.send(BridgeCommand::QueueImageWorkflow(Box::new(
        ImageWorkflowLaunch {
            prompt: effective_prompt,
            negative_prompt,
            model_path: state.image_studio.model_path.clone(),
            i2v_source_image_path: (!state.image_studio.i2v_source_image_path.trim().is_empty())
                .then(|| PathBuf::from(state.image_studio.i2v_source_image_path.trim())),
            lora_path: (lora_node_active && !state.image_studio.lora_path.trim().is_empty())
                .then(|| state.image_studio.lora_path.trim().to_string()),
            lora_scale,
            use_llm_expander: llm_node_active,
            llm_checkpoint: llm_ckpt,
            width,
            height,
            steps,
            cfg_scale,
            sampler: state.image_studio.sampler.clone(),
            scheduler: state.image_studio.scheduler.clone(),
            seed: base_seed,
            num_frames,
            fps,
            motion_scale,
            camera_motion: state.image_studio.camera_motion.clone(),
            i2v_noise_aug,
            backend: state.image_studio.execution_target.clone(),
            worker_endpoint,
            workflow_json,
            batch_count,
            compiled,
        },
    )));
}

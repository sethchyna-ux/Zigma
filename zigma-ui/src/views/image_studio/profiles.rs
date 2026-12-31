use super::inspector::scan_local_safetensors;
use crate::state::{
    default_comfy_graph_edges, default_comfy_graph_nodes, GraphEdge, StudioNode, UiState,
};
use eframe::egui::{self, Color32, RichText, TextEdit};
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
fn default_temperature() -> String {
    "0.70".into()
}
fn default_control_mode() -> String {
    "canny".into()
}
fn default_control_strength() -> String {
    "0.65".into()
}
fn default_upscale_factor() -> String {
    "2.0".into()
}
fn default_ltx_stg_scale() -> String {
    "1.0".into()
}
fn default_inpaint_mask_size() -> (u32, u32) {
    (128, 128)
}
fn default_profile_schema_version() -> u32 {
    2
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageStudioProfile {
    #[serde(default = "default_profile_schema_version")]
    pub schema_version: u32,
    pub name: String,
    pub is_favorite: bool,
    pub pipeline_preset: String,
    pub model_path: String,
    pub lora_path: String,
    pub lora_scale: String,
    pub lora_mode: String,
    #[serde(default)]
    pub extra_loras: Vec<(String, String)>,
    pub width: String,
    pub height: String,
    pub steps: String,
    pub cfg_scale: String,
    pub denoise: String,
    #[serde(default = "default_temperature")]
    pub temperature: String,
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
    #[serde(default)]
    pub init_image_path: String,
    #[serde(default = "default_upscale_factor")]
    pub upscale_factor: String,
    #[serde(default)]
    pub ltx_t5_path: String,
    #[serde(default)]
    pub ltx_vae_path: String,
    #[serde(default = "default_ltx_stg_scale")]
    pub ltx_stg_scale: String,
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
    #[serde(default)]
    pub control_image_path: String,
    #[serde(default = "default_control_mode")]
    pub control_mode: String,
    #[serde(default = "default_control_strength")]
    pub control_strength: String,
    #[serde(default)]
    pub inpaint_mode: bool,
    #[serde(default = "default_inpaint_mask_size")]
    pub inpaint_mask_size: (u32, u32),
    #[serde(default)]
    pub inpaint_mask: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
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
                    schema_version: default_profile_schema_version(),
                    name: "⭐ SD 1.5 Fast Photoreal (512x512)".into(),
                    is_favorite: true,
                    pipeline_preset: "Fast 512x512".into(),
                    model_path: "models/sdxl_base_1.0.safetensors".into(),
                    lora_path: String::new(),
                    lora_scale: "0.85".into(),
                    lora_mode: "runtime".into(),
                    extra_loras: Vec::new(),
                    width: "512".into(),
                    height: "512".into(),
                    steps: "20".into(),
                    cfg_scale: "7.0".into(),
                    denoise: "1.00".into(),
                    temperature: default_temperature(),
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
                    init_image_path: String::new(),
                    upscale_factor: default_upscale_factor(),
                    ltx_t5_path: String::new(),
                    ltx_vae_path: String::new(),
                    ltx_stg_scale: default_ltx_stg_scale(),
                    motion_module_path: default_motion_module_path(),
                    i2v_source_image_path: String::new(),
                    num_frames: default_num_frames(),
                    fps: default_fps(),
                    motion_scale: default_motion_scale(),
                    camera_motion: default_camera_motion(),
                    i2v_noise_aug: default_i2v_noise_aug(),
                    canvas_zoom: default_canvas_zoom(),
                    diffusion_engine_mode: default_diffusion_engine_mode(),
                    control_image_path: String::new(),
                    control_mode: default_control_mode(),
                    control_strength: default_control_strength(),
                    inpaint_mode: false,
                    inpaint_mask_size: default_inpaint_mask_size(),
                    inpaint_mask: Vec::new(),
                },
                ImageStudioProfile {
                    schema_version: default_profile_schema_version(),
                    name: "⭐ Lustify v8 Apex SDXL (832x1216)".into(),
                    is_favorite: true,
                    pipeline_preset: "SDXL Portrait 832x1216".into(),
                    model_path: "models/lustify_v8_apex.safetensors".into(),
                    lora_path: String::new(),
                    lora_scale: "0.85".into(),
                    lora_mode: "runtime".into(),
                    extra_loras: Vec::new(),
                    width: "832".into(),
                    height: "1216".into(),
                    steps: "25".into(),
                    cfg_scale: "5.0".into(),
                    denoise: "1.00".into(),
                    temperature: default_temperature(),
                    sampler: "dpmpp_2m".into(),
                    scheduler: "karras".into(),
                    seed: "42".into(),
                    execution_target: "split-auto-fit".into(),
                    auto_fit_enabled: true,
                    use_llm_expander: false,
                    llm_checkpoint: String::new(),
                    prompt: "(photorealistic:1.2), 35mm film photography, natural lighting, sharp focus, ultra-detailed skin texture".into(),
                    negative_prompt: "blurry, low quality, deformed, watermark, cartoon, 3d render, plastic skin".into(),
                    nodes: default_comfy_graph_nodes(),
                    edges: default_comfy_graph_edges(),
                    canvas_pan: [0.0, 0.0],
                    workflow_mode: "t2i".into(),
                    init_image_path: String::new(),
                    upscale_factor: default_upscale_factor(),
                    ltx_t5_path: String::new(),
                    ltx_vae_path: String::new(),
                    ltx_stg_scale: default_ltx_stg_scale(),
                    motion_module_path: default_motion_module_path(),
                    i2v_source_image_path: String::new(),
                    num_frames: default_num_frames(),
                    fps: default_fps(),
                    motion_scale: default_motion_scale(),
                    camera_motion: default_camera_motion(),
                    i2v_noise_aug: default_i2v_noise_aug(),
                    canvas_zoom: default_canvas_zoom(),
                    diffusion_engine_mode: default_diffusion_engine_mode(),
                    control_image_path: String::new(),
                    control_mode: default_control_mode(),
                    control_strength: default_control_strength(),
                    inpaint_mode: false,
                    inpaint_mask_size: default_inpaint_mask_size(),
                    inpaint_mask: Vec::new(),
                },
                ImageStudioProfile {
                    schema_version: default_profile_schema_version(),
                    name: "⭐ SDXL Cinema Widescreen (1024x576)".into(),
                    is_favorite: true,
                    pipeline_preset: "Cinema 1024x576".into(),
                    model_path: "models/sdxl_base_1.0.safetensors".into(),
                    lora_path: String::new(),
                    lora_scale: "0.85".into(),
                    lora_mode: "runtime".into(),
                    extra_loras: Vec::new(),
                    width: "1024".into(),
                    height: "576".into(),
                    steps: "24".into(),
                    cfg_scale: "6.5".into(),
                    denoise: "1.00".into(),
                    temperature: default_temperature(),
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
                    init_image_path: String::new(),
                    upscale_factor: default_upscale_factor(),
                    ltx_t5_path: String::new(),
                    ltx_vae_path: String::new(),
                    ltx_stg_scale: default_ltx_stg_scale(),
                    motion_module_path: default_motion_module_path(),
                    i2v_source_image_path: String::new(),
                    num_frames: default_num_frames(),
                    fps: default_fps(),
                    motion_scale: default_motion_scale(),
                    camera_motion: default_camera_motion(),
                    i2v_noise_aug: default_i2v_noise_aug(),
                    canvas_zoom: default_canvas_zoom(),
                    diffusion_engine_mode: default_diffusion_engine_mode(),
                    control_image_path: String::new(),
                    control_mode: default_control_mode(),
                    control_strength: default_control_strength(),
                    inpaint_mode: false,
                    inpaint_mask_size: default_inpaint_mask_size(),
                    inpaint_mask: Vec::new(),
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

pub(super) fn with_profile_store<R>(f: impl FnOnce(&mut ProfileStore) -> R) -> R {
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

pub(super) fn save_profile_store_to_disk(store: &ProfileStore) {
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
        schema_version: default_profile_schema_version(),
        name: name.into(),
        is_favorite,
        pipeline_preset: s.pipeline_preset.clone(),
        model_path: s.model_path.clone(),
        lora_path: s.lora_path.clone(),
        lora_scale: s.lora_scale.clone(),
        lora_mode: s.lora_mode.clone(),
        extra_loras: s.extra_loras.clone(),
        width: s.width.clone(),
        height: s.height.clone(),
        steps: s.steps.clone(),
        cfg_scale: s.cfg_scale.clone(),
        denoise: s.denoise.clone(),
        temperature: s.temperature.clone(),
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
        init_image_path: s.init_image_path.clone(),
        upscale_factor: s.upscale_factor.clone(),
        ltx_t5_path: s.ltx_t5_path.clone(),
        ltx_vae_path: s.ltx_vae_path.clone(),
        ltx_stg_scale: s.ltx_stg_scale.clone(),
        motion_module_path: s.motion_module_path.clone(),
        i2v_source_image_path: s.i2v_source_image_path.clone(),
        num_frames: s.num_frames.clone(),
        fps: s.fps.clone(),
        motion_scale: s.motion_scale.clone(),
        camera_motion: s.camera_motion.clone(),
        i2v_noise_aug: s.i2v_noise_aug.clone(),
        canvas_zoom: s.canvas_zoom,
        diffusion_engine_mode: s.diffusion_engine_mode.clone(),
        control_image_path: s.control_image_path.clone(),
        control_mode: s.control_mode.clone(),
        control_strength: s.control_strength.clone(),
        inpaint_mode: s.inpaint_mode,
        inpaint_mask_size: s.inpaint_mask_size,
        inpaint_mask: s.inpaint_mask.clone(),
    }
}

pub fn apply_profile_to_state(state: &mut UiState, p: &ImageStudioProfile) {
    let s = &mut state.image_studio;
    s.pipeline_preset = p.pipeline_preset.clone();
    s.model_path = p.model_path.clone();
    s.lora_path = p.lora_path.clone();
    s.lora_scale = p.lora_scale.clone();
    s.lora_mode = p.lora_mode.clone();
    s.extra_loras = p.extra_loras.clone();
    s.width = p.width.clone();
    s.height = p.height.clone();
    s.steps = p.steps.clone();
    s.cfg_scale = p.cfg_scale.clone();
    s.denoise = p.denoise.clone();
    s.temperature = p.temperature.clone();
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
    s.init_image_path = p.init_image_path.clone();
    s.upscale_factor = p.upscale_factor.clone();
    s.ltx_t5_path = p.ltx_t5_path.clone();
    s.ltx_vae_path = p.ltx_vae_path.clone();
    s.ltx_stg_scale = p.ltx_stg_scale.clone();
    s.motion_module_path = p.motion_module_path.clone();
    s.i2v_source_image_path = p.i2v_source_image_path.clone();
    s.num_frames = p.num_frames.clone();
    s.fps = p.fps.clone();
    s.motion_scale = p.motion_scale.clone();
    s.camera_motion = p.camera_motion.clone();
    s.i2v_noise_aug = p.i2v_noise_aug.clone();
    s.canvas_zoom = p.canvas_zoom;
    s.diffusion_engine_mode = p.diffusion_engine_mode.clone();
    s.control_image_path = p.control_image_path.clone();
    s.control_mode = p.control_mode.clone();
    s.control_strength = p.control_strength.clone();
    s.inpaint_mode = p.inpaint_mode;
    s.inpaint_mask_size = p.inpaint_mask_size;
    s.inpaint_mask = p.inpaint_mask.clone();
    if !p.nodes.is_empty() {
        s.nodes = p.nodes.clone();
        s.edges = p.edges.clone();
        s.canvas_pan = p.canvas_pan;
    }
    s.needs_auto_fit = true;
    s.status_line = format!("Loaded studio profile '{}'", p.name);
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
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

fn feedback_cache() -> &'static std::sync::Mutex<Option<LearnedGenerationFeedback>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<LearnedGenerationFeedback>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

pub fn load_learned_feedback() -> LearnedGenerationFeedback {
    if let Ok(guard) = feedback_cache().lock() {
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
    }
    let loaded: LearnedGenerationFeedback = std::fs::read_to_string(feedback_store_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if let Ok(mut guard) = feedback_cache().lock() {
        *guard = Some(loaded.clone());
    }
    loaded
}

pub(super) fn save_learned_feedback(fb: &LearnedGenerationFeedback) {
    let _ = std::fs::create_dir_all(".zigma");
    if let Ok(json) = serde_json::to_string_pretty(fb) {
        let _ = std::fs::write(feedback_store_path(), json);
    }
    if let Ok(mut guard) = feedback_cache().lock() {
        *guard = Some(fb.clone());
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

pub(super) fn draw_profile_toolbar(ui: &mut egui::Ui, state: &mut UiState) {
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

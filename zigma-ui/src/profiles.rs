use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{TrainingForm, UiState};
use crate::views::image_studio::{
    apply_profile_to_state as apply_image_studio_profile,
    capture_profile_from_state as capture_image_studio_profile, ImageStudioProfile,
};
use eframe::egui::{self, Color32, RichText, TextEdit};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Full-application profile capturing Training Studio, Datasets, Checkpoints,
/// Inference, Compute Planner, Image Studio, and Worker/Cluster configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppProfile {
    pub name: String,
    pub is_favorite: bool,
    pub worker_endpoint: String,
    pub checkpoints_dir: String,
    pub datasets_dir: String,
    pub ema_alpha: f32,
    pub plot_log_y: bool,
    pub lock_x_to_max_steps: bool,
    pub circuit_breaker_enabled: bool,
    pub preflight_security_gate: bool,
    pub training: TrainingForm,
    pub inference_checkpoint: String,
    pub inference_tokenizer_path: String,
    pub inference_prompt: String,
    pub inference_custom: bool,
    pub inference_kernel_backend: String,
    pub inference_tokens: String,
    pub inference_temperature: String,
    pub inference_top_k: String,
    pub inference_top_p: String,
    #[serde(default = "default_repeat_penalty")]
    pub inference_repeat_penalty: String,
    pub inference_seed: String,
    pub inference_stop_on_double_newline: bool,
    pub inference_stop_sequence: String,
    pub planner_model: String,
    pub planner_split_mode: String,
    pub planner_split_layer: String,
    pub planner_tensor_split: String,
    pub planner_layers: String,
    pub planner_heads: String,
    pub planner_kv_heads: String,
    pub planner_hidden: String,
    pub planner_ff: String,
    pub planner_vocab_size: String,
    pub planner_batch: String,
    pub planner_seq: String,
    pub planner_lora_rank: String,
    pub planner_lora_alpha: String,
    pub planner_lora_targets: String,
    pub planner_lora_mode: String,
    pub planner_plan_path: String,
    pub image_studio: Option<ImageStudioProfile>,
}

impl Default for AppProfile {
    fn default() -> Self {
        let state = UiState::default();
        Self::capture_from_state(&state, "Default Workspace", false)
    }
}

impl AppProfile {
    pub fn capture_from_state(state: &UiState, name: impl Into<String>, is_favorite: bool) -> Self {
        let profile_name = name.into();
        let img_snap = capture_image_studio_profile(state, profile_name.clone(), is_favorite);
        Self {
            name: profile_name,
            is_favorite,
            worker_endpoint: state.worker_endpoint.clone(),
            checkpoints_dir: state.checkpoints_dir.clone(),
            datasets_dir: state.datasets_dir.clone(),
            ema_alpha: state.ema_alpha,
            plot_log_y: state.plot_log_y,
            lock_x_to_max_steps: state.lock_x_to_max_steps,
            circuit_breaker_enabled: state.circuit_breaker_enabled,
            preflight_security_gate: state.preflight_security_gate,
            training: state.training.clone(),
            inference_checkpoint: state.inference_checkpoint.clone(),
            inference_tokenizer_path: state.inference_tokenizer_path.clone(),
            inference_prompt: state.inference_prompt.clone(),
            inference_custom: state.inference_custom,
            inference_kernel_backend: state.inference_kernel_backend.clone(),
            inference_tokens: state.inference_tokens.clone(),
            inference_temperature: state.inference_temperature.clone(),
            inference_top_k: state.inference_top_k.clone(),
            inference_top_p: state.inference_top_p.clone(),
            inference_repeat_penalty: state.inference_repeat_penalty.clone(),
            inference_seed: state.inference_seed.clone(),
            inference_stop_on_double_newline: state.inference_stop_on_double_newline,
            inference_stop_sequence: state.inference_stop_sequence.clone(),
            planner_model: state.planner_model.clone(),
            planner_split_mode: state.planner_split_mode.clone(),
            planner_split_layer: state.planner_split_layer.clone(),
            planner_tensor_split: state.planner_tensor_split.clone(),
            planner_layers: state.planner_layers.clone(),
            planner_heads: state.planner_heads.clone(),
            planner_kv_heads: state.planner_kv_heads.clone(),
            planner_hidden: state.planner_hidden.clone(),
            planner_ff: state.planner_ff.clone(),
            planner_vocab_size: state.planner_vocab_size.clone(),
            planner_batch: state.planner_batch.clone(),
            planner_seq: state.planner_seq.clone(),
            planner_lora_rank: state.planner_lora_rank.clone(),
            planner_lora_alpha: state.planner_lora_alpha.clone(),
            planner_lora_targets: state.planner_lora_targets.clone(),
            planner_lora_mode: state.planner_lora_mode.clone(),
            planner_plan_path: state.planner_plan_path.clone(),
            image_studio: Some(img_snap),
        }
    }

    pub fn apply_to_state(&self, state: &mut UiState, bridge: &Bridge) {
        let prev_ckpt_dir = state.checkpoints_dir.clone();
        let prev_data_dir = state.datasets_dir.clone();

        state.worker_endpoint = self.worker_endpoint.clone();
        state.checkpoints_dir = self.checkpoints_dir.clone();
        state.datasets_dir = self.datasets_dir.clone();
        state.ema_alpha = self.ema_alpha;
        state.plot_log_y = self.plot_log_y;
        state.lock_x_to_max_steps = self.lock_x_to_max_steps;
        state.circuit_breaker_enabled = self.circuit_breaker_enabled;
        state.preflight_security_gate = self.preflight_security_gate;

        state.training = self.training.clone();
        if state.training.distributed
            && state.training.worker.trim().is_empty()
            && !state.worker_endpoint.trim().is_empty()
        {
            state.training.worker = state.worker_endpoint.clone();
        }

        state.inference_checkpoint = self.inference_checkpoint.clone();
        state.inference_tokenizer_path = self.inference_tokenizer_path.clone();
        state.inference_prompt = self.inference_prompt.clone();
        state.inference_custom = self.inference_custom;
        state.inference_kernel_backend = self.inference_kernel_backend.clone();
        state.inference_tokens = self.inference_tokens.clone();
        state.inference_temperature = self.inference_temperature.clone();
        state.inference_top_k = self.inference_top_k.clone();
        state.inference_top_p = self.inference_top_p.clone();
        state.inference_repeat_penalty = self.inference_repeat_penalty.clone();
        state.inference_seed = self.inference_seed.clone();
        state.inference_stop_on_double_newline = self.inference_stop_on_double_newline;
        state.inference_stop_sequence = self.inference_stop_sequence.clone();

        state.planner_model = self.planner_model.clone();
        state.planner_split_mode = self.planner_split_mode.clone();
        state.planner_split_layer = self.planner_split_layer.clone();
        state.planner_tensor_split = self.planner_tensor_split.clone();
        state.planner_layers = self.planner_layers.clone();
        state.planner_heads = self.planner_heads.clone();
        state.planner_kv_heads = self.planner_kv_heads.clone();
        state.planner_hidden = self.planner_hidden.clone();
        state.planner_ff = self.planner_ff.clone();
        state.planner_vocab_size = self.planner_vocab_size.clone();
        state.planner_batch = self.planner_batch.clone();
        state.planner_seq = self.planner_seq.clone();
        state.planner_lora_rank = self.planner_lora_rank.clone();
        state.planner_lora_alpha = self.planner_lora_alpha.clone();
        state.planner_lora_targets = self.planner_lora_targets.clone();
        state.planner_lora_mode = self.planner_lora_mode.clone();
        state.planner_plan_path = self.planner_plan_path.clone();

        if let Some(ref img_p) = self.image_studio {
            apply_image_studio_profile(state, img_p);
        }

        state.record_recent_worker_endpoint(&state.worker_endpoint.clone());
        state.to_persisted().save();

        if state.checkpoints_dir != prev_ckpt_dir {
            bridge.send(BridgeCommand::SetCheckpointWatchDir {
                dir: PathBuf::from(state.checkpoints_dir.trim()),
                auto_watch: state.auto_watch_checkpoints,
            });
        }
        if state.datasets_dir != prev_data_dir {
            bridge.send(BridgeCommand::ScanDatasets(PathBuf::from(
                state.datasets_dir.trim(),
            )));
        }
        state.cli_parse_status = Some(format!("Loaded app profile '{}'", self.name));
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppProfileStore {
    pub active_profile_name: String,
    pub new_profile_name_draft: String,
    pub last_used: Option<AppProfile>,
    pub profiles: Vec<AppProfile>,
}

impl Default for AppProfileStore {
    fn default() -> Self {
        let mut bpe_training = TrainingForm::default();
        bpe_training.apply_preset("50m");
        bpe_training.backend = "wgpu".into();
        bpe_training.tokenizer = "bpe".into();
        bpe_training.vocab_size = "8192".into();
        bpe_training.tokenizer_path = "data/bpe8k-canonical/tokenizer.json".into();
        bpe_training.data = "data/bpe8k-canonical/train.bin".into();
        bpe_training.val_data = "data/bpe8k-canonical/validation.bin".into();
        bpe_training.distributed = true;
        bpe_training.worker = std::env::var("ZIGMA_WORKER_ENDPOINT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:50051".into());
        bpe_training.seq_len = "256".into();
        bpe_training.batch_size = "4".into();
        bpe_training.micro_batches = "2".into();
        bpe_training.steps = "2000".into();

        let bpe_profile = AppProfile {
            name: "⭐ BPE-8k 50M Distributed".into(),
            is_favorite: true,
            datasets_dir: "./data/bpe8k-canonical".into(),
            training: bpe_training,
            ..Default::default()
        };

        Self {
            active_profile_name: "⚡ Last Used (Auto-Saved)".into(),
            new_profile_name_draft: "My Zigma Workspace".into(),
            last_used: None,
            profiles: vec![bpe_profile],
        }
    }
}

impl AppProfileStore {
    fn file_path() -> PathBuf {
        PathBuf::from(".zigma/zigma_profiles.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::file_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let _ = std::fs::create_dir_all(".zigma");
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(Self::file_path(), json);
        }
    }

    pub fn save_last_used(&mut self, state: &UiState) {
        self.last_used = Some(AppProfile::capture_from_state(
            state,
            "⚡ Last Used (Auto-Saved)",
            false,
        ));
        self.save();
    }
}

pub fn draw_global_profile_bar(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    store: &mut AppProfileStore,
) {
    let mut profile_to_apply: Option<AppProfile> = None;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("⭐ App Profile:")
                .strong()
                .color(Color32::from_rgb(255, 215, 90)),
        );

        egui::ComboBox::from_id_salt("zigma-global-app-profile-selector")
            .width(240.0)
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
                .small_button("⚡ Restore Last")
                .on_hover_text("Restore entire app state (Training, Image Studio, Inference, Planner) from last session")
                .clicked()
            {
                store.active_profile_name = "⚡ Last Used (Auto-Saved)".into();
                profile_to_apply = Some(last.clone());
            }
        }

        ui.add(
            TextEdit::singleline(&mut store.new_profile_name_draft)
                .desired_width(155.0)
                .hint_text("Profile name…"),
        );

        if ui
            .small_button("💾 Save Favorite")
            .on_hover_text("Save entire Zigma workspace (Training Studio, Image Studio, Inference, Planner, Worker IP)")
            .clicked()
        {
            let name = store.new_profile_name_draft.trim().to_string();
            if !name.is_empty() {
                let snap = AppProfile::capture_from_state(state, name.clone(), true);
                if let Some(existing) = store.profiles.iter_mut().find(|p| p.name == name) {
                    *existing = snap;
                } else {
                    store.profiles.push(snap);
                }
                store.active_profile_name = name.clone();
                store.save();
                state.cli_parse_status = Some(format!(
                    "⭐ Saved full-app profile '{name}' to .zigma/zigma_profiles.json"
                ));
            }
        }

        let can_update = store
            .profiles
            .iter()
            .any(|p| p.name == store.active_profile_name);
        if can_update {
            if ui
                .small_button("🔄 Update")
                .on_hover_text("Overwrite active profile with current app state")
                .clicked()
            {
                let name = store.active_profile_name.clone();
                let snap = AppProfile::capture_from_state(state, name.clone(), true);
                if let Some(existing) = store.profiles.iter_mut().find(|p| p.name == name) {
                    *existing = snap;
                }
                store.save();
                state.cli_parse_status = Some(format!("Updated app profile '{name}'"));
            }
            if ui
                .small_button("🗑")
                .on_hover_text("Delete active profile")
                .clicked()
            {
                let name = store.active_profile_name.clone();
                store.profiles.retain(|p| p.name != name);
                store.active_profile_name = "⚡ Last Used (Auto-Saved)".into();
                store.save();
                state.cli_parse_status = Some(format!("Deleted app profile '{name}'"));
            }
        }

        if ui
            .small_button("📤 Export")
            .on_hover_text("Export full Zigma app profile to JSON")
            .clicked()
        {
            crate::file_dialog::save_file(
                ui.ctx(),
                "profiles.export",
                Some("Export Zigma App Profile"),
                &[("JSON Profile", &["json"])],
            );
        }
        if let Some(path) = crate::file_dialog::take("profiles.export") {
            let snap = AppProfile::capture_from_state(state, "Exported Zigma Profile", true);
            if let Ok(json) = serde_json::to_string_pretty(&snap) {
                let _ = std::fs::write(&path, json);
                state.cli_parse_status =
                    Some(format!("Exported app profile to {}", path.display()));
            }
        }
        if ui
            .small_button("📥 Import")
            .on_hover_text("Import full Zigma app profile from JSON")
            .clicked()
        {
            crate::file_dialog::pick_file(
                ui.ctx(),
                "profiles.import",
                Some("Import Zigma App Profile"),
                &[("JSON Profile", &["json"])],
            );
        }
        if let Some(path) = crate::file_dialog::take("profiles.import") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(p) = serde_json::from_str::<AppProfile>(&raw) {
                    profile_to_apply = Some(p);
                }
            }
        }
    });

    if let Some(p) = profile_to_apply {
        p.apply_to_state(state, bridge);
    }
}

fn default_repeat_penalty() -> String {
    "1.12".into()
}

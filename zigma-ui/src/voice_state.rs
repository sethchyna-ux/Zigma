use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceStudioTab {
    TalkToCora,
    VoiceCloning,
    AudioDataset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceTtsBackend {
    MacOsNative,
    CandleKokoro,
    RemoteClusterNode,
}

impl VoiceTtsBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::MacOsNative => {
                if cfg!(target_os = "macos") {
                    "macOS Native (say + afplay)"
                } else {
                    "System Native (espeak-ng)"
                }
            }
            Self::CandleKokoro => "Kokoro-82M Neural (Remote/Local)",
            Self::RemoteClusterNode => "Remote Voice Clone (Cluster gRPC)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceLlmTarget {
    LocalGguf,
    RemoteNode,
}

impl VoiceLlmTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::LocalGguf => {
                if cfg!(target_os = "macos") {
                    "Local Metal GGUF (Cora)"
                } else {
                    "Local GGUF (Cora)"
                }
            }
            Self::RemoteNode => "Remote Cluster Node (gRPC)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioInputDevice {
    pub index: usize,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct VoiceTurn {
    pub is_user: bool,
    pub text: String,
    pub audio_path: Option<PathBuf>,
    pub waveform: Vec<f32>,
    pub duration_secs: f32,
    pub meta: String,
}

#[derive(Debug, Clone)]
pub struct VoiceStudioState {
    pub active_tab: VoiceStudioTab,
    pub env_probed: bool,
    pub ffmpeg_available: bool,
    pub whisper_available: bool,
    pub mic_devices: Vec<AudioInputDevice>,
    pub selected_mic_index: usize,
    pub available_voices: Vec<String>,
    pub selected_voice: String,
    pub speech_rate_wpm: u32,
    pub tts_backend: VoiceTtsBackend,
    pub whisper_model_path: String,
    pub downloading_whisper: bool,

    pub llm_target: VoiceLlmTarget,
    pub local_model_path: String,
    pub remote_node_endpoint: String,
    pub remote_model_name: String,
    pub system_prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub auto_speak_replies: bool,

    pub is_recording: bool,
    pub active_recording_path: Option<PathBuf>,
    pub is_processing: bool,
    pub is_speaking: bool,
    pub streaming_reply: String,
    pub last_waveform: Vec<f32>,
    pub turns: Vec<VoiceTurn>,

    pub text_input: String,
    pub status_line: String,
    pub error_line: Option<String>,

    // Voice Cloning & Remote Neural TTS tab
    pub tts_worker_endpoint: String,
    pub reference_wav_path: String,
    pub reference_text: String,
    pub clone_script_text: String,
    pub clone_speed: f32,
    pub clone_kokoro_voice: String,
    pub is_recording_reference: bool,

    // Audio Transcription & Dataset Builder tab
    pub transcribe_input_path: String,
    pub transcribe_output_path: String,
    pub transcribe_as_jsonl: bool,
    pub transcribe_use_remote: bool,
    pub transcribe_remote_endpoint: String,
    pub transcribe_split_silence: bool,
    pub transcribe_busy: bool,
    pub transcribe_preview: String,
}

impl Default for VoiceStudioState {
    fn default() -> Self {
        Self {
            active_tab: VoiceStudioTab::TalkToCora,
            env_probed: false,
            ffmpeg_available: false,
            whisper_available: false,
            mic_devices: Vec::new(),
            selected_mic_index: 0,
            available_voices: vec![
                "Samantha".into(),
                "Daniel".into(),
                "Karen".into(),
                "Moira".into(),
                "Alex".into(),
            ],
            selected_voice: "Samantha".into(),
            speech_rate_wpm: 195,
            tts_backend: VoiceTtsBackend::CandleKokoro,
            whisper_model_path: "models/whisper/ggml-base.en.bin".into(),
            downloading_whisper: false,

            llm_target: VoiceLlmTarget::LocalGguf,
            local_model_path: "models/cora_qwen_q4_k_m.gguf".into(),
            remote_node_endpoint: "http://127.0.0.1:50052".into(),
            remote_model_name: "cora_qwen_q4_k_m.gguf".into(),
            system_prompt: "You are Cora, a warm, witty, concise voice assistant running locally on Zigma. Keep spoken replies natural, clear, and under 3 sentences unless asked for detail.".into(),
            max_tokens: 256,
            temperature: 0.7,
            auto_speak_replies: true,

            is_recording: false,
            active_recording_path: None,
            is_processing: false,
            is_speaking: false,
            streaming_reply: String::new(),
            last_waveform: Vec::new(),
            turns: Vec::new(),

            text_input: String::new(),
            status_line: "Ready — click 🎙 Record to talk to Cora or type below.".into(),
            error_line: None,

            tts_worker_endpoint: if cfg!(target_os = "macos") {
                "http://10.77.0.2:50051".into()
            } else {
                "http://10.77.0.3:50051".into()
            },
            reference_wav_path: "models/voice/refs/cora_irish_aussie_sultry_ref.wav".into(),
            reference_text: String::new(),
            clone_script_text: "Hello! This is Cora speaking with my custom Celtic neural voice on Zigma.".into(),
            clone_speed: 0.96,
            clone_kokoro_voice: "cora_celtic_2".into(),
            is_recording_reference: false,

            transcribe_input_path: String::new(),
            transcribe_output_path: "data/transcribed_audio.jsonl".into(),
            transcribe_as_jsonl: true,
            transcribe_use_remote: false,
            transcribe_remote_endpoint: if cfg!(target_os = "macos") {
                "http://10.77.0.2:50051".into()
            } else {
                "http://10.77.0.3:50051".into()
            },
            transcribe_split_silence: false,
            transcribe_busy: false,
            transcribe_preview: String::new(),
        }
    }
}

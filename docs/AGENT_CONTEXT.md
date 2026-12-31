# Zigma Session Context & Agent Handoff (`docs/AGENT_CONTEXT.md`)

**Last updated:** 2026-12-30  
**Repo:** `<repo-root>` (Public)  
**Baseline Release:** [`v0.1.0`](https://github.com/sethchyna-ux/Zigma/releases/tag/v0.1.0)

---

## 1. Hardware & Cluster Topology

| Node | Role | Hardware / Address | Notes |
|---|---|---|---|
| **macOS Coordinator** | Stage 1 LLM (`0..split`), CLIP/Whisper towers, UI, CLI | Apple M4, **16 GiB Unified Memory** | Native Metal + MPS + FA2. Strict 16 GiB memory budget (see §6). |
| **Linux CUDA Worker** | Stage 2 LLM (`split..N`) + LM head, optional Chatterbox TTS | GTX 1070 (`sm_61`, 8 GiB VRAM), `<worker-user>@<worker-host>`, gRPC `:50051` | `zigma-node` built with `--features native-cuda` (CUDA 12.6 Conda rpath). Auth token synced at `.zigma/rpc_token` / `~/.config/zigma/rpc_token` (coordinator) and `ZIGMA_RPC_TOKEN` (worker). |
| **Android Nodes** | Remote `TokenizeBatch` gRPC workers | Pixel 8a, Pixel 10 Pro | Live-verified on Pixel 10 Pro at 63,136 tok/s with bit-exact SHA-256 parity. |

---

## 2. Reference Distributed Training Run Snapshot (Historical)

- **Run:** 200M `master_v3` interleaved corpus training (`target/release/zigma-cli`)
- **Warm-started from:** `checkpoints/zigma_200m_choochootrain/step_00003493/checkpoint.json`
- **Output dir:** `checkpoints/zigma_200m_master_v3` (checkpoint every 500 steps, keeping latest 3)
- **Pipeline:** Mac M4 (`0..10`, `2.07 GiB` static arena) ↔ Linux GTX 1070 (`10..24`, `native-cuda`, `fp16` wire, `~118 ms` RPC)
- **Config:** `seq_len=512`, `micro_batches=16` (8,192 tok/step), `lr=2e-4`, `grad_clip=1.0`, `steps=20,000` (163.8M tokens), `eval_interval=250`
- **Mid-run telemetry benchmark:**
  - **Best `val_loss` at step 4,000:** **`2.8863` (PPL `17.93`)**
  - **Train loss:** `2.6028` (20-step avg `2.3439`), `grad_norm = 0.86`, speed `~2,467–3,276 tok/s`
  - **Telemetry & logs:** `.zigma/runs/<pid>_<run_id>.metrics.jsonl`, `.zigma/logs/master_v3_200m.log`

---

## 3. Completed Engineering Milestones

### Vision-Language Model (CLIP-VLM) — Upgraded & Trained (Stage-1 + Stage-2 Complete)
- Upgraded `zigma-core/src/training/vision.rs` and `zigma-cli/src/commands/train_vision.rs` from a from-scratch ViT to **LLaVA-1.5-style frozen pretrained OpenAI CLIP ViT-B/16** (`models/vision/clip-vit-base-patch16/vision_model.safetensors`, 327 MB, Candle Metal) + **trainable 2-layer GELU multimodal projector** (`vision.norm.gamma`, `vision.mm_proj_1`, `vision.mm_proj_2`, ~1.2M params).
- Fixed Burn `Balanced vs Disabled` gradient-checkpointing mismatch via `new_with_checkpointing(...)`.
- Fixed `generate_vision_caption` to use `layers_prefix_vlm` (matching training's bidirectional visual prefix + 2D RoPE), repetition penalty `1.18`, and clean stop sequences.
- **Stage-1 (`--freeze-llm`, 2,000 steps, `2h 03m`):** `val_loss` dropped `3.9420 → 3.4825` (best at step 1750; old from-scratch ViT stalled at `3.92`).
- **Stage-2 (unfrozen 200M LLM, `llm_lr=5e-5`, `vision_lr=2e-4`, 2,000 steps, `3h 31m`):** `val_loss` dropped to **`1.4274` (PPL `4.17`)** best at step 1250, **`1.4993` (PPL `4.48`)** final at step 2000. Held-out captioning recovered fine-grained lighting and color details.

### Native Audio-Language Model (ALM) — Built & Unit-Tested
- Downloaded `openai/whisper-base.en` (`models/whisper/whisper-base.en/{model.safetensors,config.json}`, 277 MB).
- Implemented `zigma-core/src/training/audio.rs`:
  - `PretrainedWhisperAudioTower`: pure-Rust PCM16 WAV reader (+ `ffmpeg` fallback), Slaney 80-bin mel filterbank, frozen Candle Whisper `AudioEncoder` (text decoder dropped to save RAM), temporal average-pooling (`--audio-stride 8` → `~6.25` tokens/sec), 512-clip feature cache.
  - `AudioEncoderModel`: trainable Burn 2-layer GELU audio projector (`audio.norm.gamma`, `audio.mm_proj_1`, `audio.mm_proj_2`), prefix-LM masked loss, atomic SHA-256 checkpoints (`audio_meta.json`, `audio_weights.zbin`, `audio_opt_{m,v}.zbin`), and `generate_audio_response`.
- Wired CLI commands: `zigma-cli --train-audio` (`zigma-cli/src/commands/train_audio.rs`) and `zigma-cli --generate --audio <FILE>` (`zigma-cli/src/commands/generate.rs`).
- Added opt-in Voice Studio dataset logging in `zigma-ui/src/bridge/voice.rs`: when `ZIGMA_SAVE_VOICE_DATASET=1` is set, turns with audio append `(audio, text)` records to `data/voice_turns.jsonl`.
- Verified: `cargo check --workspace --all-targets` (0 warnings) and `cargo test -p zigma-core audio` (2/2 passed).

### Voice Studio, ChatML & macOS Fixes
- **Voice Studio (3 tabs):** Kokoro-82M ONNX (`.zigma/voice-venv`, `en-gb`, `0.96x`) + optional Chatterbox TTS on the remote Linux worker (`<worker-repo>/.zigma/chatterbox-venv`, voice refs in `models/voice/refs/`).
- **Fixed Qwen2 GGUF self-chat loop:** `zigma-core/src/inference/gguf_loader.rs` and `zigma-ui/src/bridge/voice.rs` now emit native ChatML (`<|im_start|>system ... <|im_end|>`) for Qwen2 GGUFs and stop defensively on `<|im_end|>`, `<|endoftext|>`, `\nUser:`, `\nHuman:`.
- **Fixed macOS Microphone permission:** Added `NSMicrophoneUsageDescription` to `zigma-ui/Info.plist`, re-signed `Zigma.app`, reset TCC (`tccutil reset Microphone com.zigma.desktop`).
- **Fixed Security Studio:** Replaced all 13 stray `"zircon-ui"` tenant labels with `"zigma-ui"` across `zigma-ui/src/bridge/{probes,checkpoints,security_probes}.rs` and guarded empty HMAC Verify clicks in `zigma-ui/src/views/security.rs`. (10 older hash-chained rows remain in `.zigma/zircon.db` `security_audits` to preserve chain validity.)

### Packaging & GitHub Release `v0.1.0`
- Added `strip = "symbols"` to `Cargo.toml` `[profile.release]`.
- Updated `scripts/bundle-macos-app.sh` to symlink `zigma-ui -> Zigma` (0 B instead of 126 MB duplicate) and run `strip -x` before signing (`Zigma.app` dropped **375 MB → 226 MB**).
- Added `scripts/release-macos.sh` to build LZMA-compressed `ULFO` DMG via `hdiutil` (no Finder/AppleScript hangs) + standalone CLI `.tar.xz` + `SHA256SUMS`.
- Published [`v0.1.0`](https://github.com/sethchyna-ux/Zigma/releases/tag/v0.1.0): `Zigma-v0.1.0-macos-arm64.dmg` (**66 MB**), `zigma-cli-v0.1.0-macos-arm64.tar.xz` (**18 MB**), `SHA256SUMS-v0.1.0.txt`.

### Other Completed Infrastructure
- **Remote Tokenizer Node (`TokenizeBatch` gRPC)** + **`GenerateTextStream`** live streaming.
- **JSON/JSONL dataset extractor** fix (supports `.json` arrays, wrapped objects, `.jsonl`, multimodal `messages`).
- **Compute Planner** UI fix (`.json` picker + background live planner).
- **Agent Chat** expanded with open-standard `SKILL.md` progressive disclosure (`.zigma/skills/`), cluster/checkpoint tools, and **🔊 Speak**.
- **Training Studio** dynamic perplexity, parameter/vocab-scaled Good/Great targets, and `🧹 Reset Graph`.
- **RPC token priority:** `ZIGMA_RPC_TOKEN` env → workspace `.zigma/rpc_token` → `~/.zigma/rpc_token` → `~/.config/zigma/rpc_token` across `zigma-core`, `zigma-cli`, and `zigma-ui`.

---

## 4. Key Checkpoints, Datasets & Assets on Disk

### Checkpoints
| Path | Description | Key Metric |
|---|---|---|
| `checkpoints/zigma_135m_fineweb_edu/step_00031250` | 135M FineWeb-Edu (16L × 768d) | `val_loss = 2.8834` (PPL `17.87`) |
| `checkpoints/zigma_200m_grown_from_135m/seed_step_00000000/step_00000000` | Grown 135M → 196.65M (`24L`, `interleave`) | `max \|logit diff\| = 0.000e0` |
| `checkpoints/zigma_200m_fineweb_edu/step_00003398` | 200M FineWeb-Edu | `val_loss = 2.8632` (PPL `17.52`) |
| `checkpoints/zigma_200m_choochootrain/step_00003493` | 200M ShareGPT Instruct | `val_loss = 1.4361` (PPL `4.20`) |
| `checkpoints/zigma_200m_clip_vlm_stage1/step_00002000` + `vision/` | CLIP-VLM Stage-1 (frozen LLM) | `val_loss = 3.4825` (best) |
| `checkpoints/zigma_200m_clip_vlm_stage2/step_00002000` + `vision/` | CLIP-VLM Stage-2 (unfrozen LLM) | **`val_loss = 1.4274` (best) / `1.4993` (final)** |
| `checkpoints/zigma_200m_master_v3/` | **Active** 200M `master_v3` run | `val_loss = 2.8863` at step 4000 |

### Datasets & Pretrained Towers
- `data/master_v3/{train.bin,val.txt,tokenizer-zigma-z2.json}`: **910.3M** interleaved 8k-BPE tokens (44% FineWeb-Edu, 42% ChooChooTrain, 13% Foundation v1, 1% Extra Clean).
- `data/vision_v1/{train,val}`: 9,764 train / 508 val, 384px RGB JPEGs + `.txt` captions.
- `data/voice_turns.jsonl`: Opt-in Voice Studio dataset log (enabled via `ZIGMA_SAVE_VOICE_DATASET=1`) for ALM training.
- `models/vision/clip-vit-base-patch16/{vision_model.safetensors,config.json}`: Frozen OpenAI CLIP ViT-B/16 (327 MB).
- `models/whisper/whisper-base.en/{model.safetensors,config.json}`: Frozen OpenAI Whisper Base.en (277 MB).
- `models/voice/`: Kokoro-82M ONNX + custom `.npy` voices + Chatterbox refs in `models/voice/refs/`.

---

## 5. Queued Next Tasks

1. **Option B Binary Compression (`v0.1.1`):** Merge `zigma-cli` into `Zigma` as a multi-call binary (when invoked via `zigma-cli -> Zigma` symlink, dispatch to CLI) so Burn/Candle/wgpu/Tokio are linked only once. Cuts `Zigma.app` to ~115 MB uncompressed and `.dmg` from **66 MB → ~33–38 MB**.
2. **Release Rebuild:** Rebuild `zigma-cli` and `Zigma.app` (`CARGO_BUILD_JOBS=6 ./scripts/bundle-macos-app.sh --release`) after audit fixes.
3. **Train Native Audio-LLM (Stage-1):** Once an audio dataset or `data/voice_turns.jsonl` is prepared, run `zigma-cli --train-audio --freeze-llm --audio-data <PATH> --warm-start <CHECKPOINT>`.
4. **Optional Model Growth:** Safe next growth sweet spot on Mac M4 (16 GiB) + GTX 1070 (8 GiB) is **~344M–400M** (`24L–28L × 1024d × 3072ff`, 16H; hard ceiling ~500M).

---

## 6. Critical Operational Rules & Gotchas

- **16 GiB Unified Memory Guardrail (Strict):**
  - **NEVER** run Metal inference (`--generate --image`, `--training-backend metal`) or release LTO (`cargo build --release`) while Metal training is active — combined peak memory triggers macOS Jetsam / WindowServer restarts.
  - Always cap Cargo jobs: `CARGO_BUILD_JOBS=2` while training is active (only `cargo check` / targeted `cargo test`), `CARGO_BUILD_JOBS=6` when idle.
  - Keep `rust-analyzer` disabled on 16 GiB macOS hosts if memory pressure is observed during large workspace builds.
- **No panics / no secrets:** Never use `.unwrap()`, `.expect()`, or `panic!()` in non-test code. Never print, log, or commit `ZIGMA_RPC_TOKEN` or `--auth-token` values.
- **Checkpoints & Serde:** Always use `CheckpointManager` for LLM checkpoints, and annotate any new persisted UI/config fields with `#[serde(default)]`.

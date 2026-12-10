# Zigma Session Context & Agent Handoff (`docs/AGENT_CONTEXT.md`)

**Last updated:** 2026-12-09 06:18 EST  
**Repo:** `/Volumes/remove/Zigma` (`https://github.com/sethchyna-ux/Zigma`, Public)  
**Git HEAD:** `a752165` on `main` (working tree clean; GitHub Release [`v0.1.0`](https://github.com/sethchyna-ux/Zigma/releases/tag/v0.1.0) published at `86e0652`)

---

## 1. Hardware & Cluster Topology

| Node | Role | Hardware / Address | Notes |
|---|---|---|---|
| **macOS Coordinator** | Stage 1 LLM (`0..split`), CLIP/Whisper towers, UI, CLI | Apple M4, **16 GiB Unified Memory** | Native Metal + MPS + FA2. Strict 16 GiB memory budget (see §6). |
| **Arch Linux Worker (`end`)** | Stage 2 LLM (`split..N`) + LM head, Chatterbox TTS | GTX 1070 (`sm_61`, 8 GiB VRAM), `chyna@10.77.0.2` (direct link) / `192.168.1.4` (LAN), gRPC `:50051` | `zigma-node` built with `--features native-cuda` (CUDA 12.6 Conda rpath). Auth token synced at `~/.zigma/rpc_token` (Mac) and `/home/chyna/.zigma/rpc_token` (Arch). |
| **Android Nodes** | Remote `TokenizeBatch` gRPC workers | Pixel 8a (`46191JEKB03027`), Pixel 10 Pro (`61260DLCH002QA`) | Live-verified on Pixel 10 Pro at 63,136 tok/s with bit-exact SHA-256 parity. |

---

## 2. Active Background Training (LIVE)

- **Run:** 200M `master_v3` interleaved corpus training (`PID 3908`, `target/release/zigma-cli`)
- **Warm-started from:** `checkpoints/zigma_200m_choochootrain/step_00003493/checkpoint.json`
- **Output dir:** `checkpoints/zigma_200m_master_v3` (checkpoint every 500 steps, keeping latest 3)
- **Pipeline:** Mac M4 (`0..10`, `2.07 GiB` static arena) ↔ Arch GTX 1070 (`10..24`, `native-cuda`, `fp16` wire, `~118 ms` RPC)
- **Config:** `seq_len=512`, `micro_batches=16` (8,192 tok/step), `lr=2e-4`, `grad_clip=1.0`, `steps=20,000` (163.8M tokens), `eval_interval=250`
- **Live Telemetry (as of 06:18 EST):**
  - **Progress:** Step **4,113 / 20,000** (`20.6%`), ETA **~14.1 hr**
  - **Best & Latest `val_loss`:** **`2.8863` (PPL `17.93`)** at step 4000
  - **Train loss:** `2.6028` (20-step avg `2.3439`), `grad_norm = 0.86`, speed `~2,467–3,276 tok/s`
  - **Telemetry stream:** `.zigma/runs/3908_run_3908_1796800239103.metrics.jsonl`
  - **Log:** `.zigma/logs/master_v3_200m.log`

---

## 3. Completed Engineering Milestones

### Vision-Language Model (CLIP-VLM) — Upgraded & Trained (Stage-1 + Stage-2 Complete)
- Upgraded `zigma-core/src/training/vision.rs` and `zigma-cli/src/commands/train_vision.rs` from a from-scratch ViT to **LLaVA-1.5-style frozen pretrained OpenAI CLIP ViT-B/16** (`models/vision/clip-vit-base-patch16/vision_model.safetensors`, 327 MB, Candle Metal) + **trainable 2-layer GELU multimodal projector** (`vision.norm.gamma`, `vision.mm_proj_1`, `vision.mm_proj_2`, ~1.2M params).
- Fixed Burn `Balanced vs Disabled` gradient-checkpointing mismatch via `new_with_checkpointing(...)`.
- Fixed `generate_vision_caption` to use `layers_prefix_vlm` (matching training's bidirectional visual prefix + 2D RoPE), repetition penalty `1.18`, and clean stop sequences.
- **Stage-1 (`--freeze-llm`, 2,000 steps, `2h 03m`):** `val_loss` dropped `3.9420 → 3.4825` (best at step 1750; old from-scratch ViT stalled at `3.92`).
- **Stage-2 (unfrozen 200M LLM, `llm_lr=5e-5`, `vision_lr=2e-4`, 2,000 steps, `3h 31m`):** `val_loss` dropped to **`1.4274` (PPL `4.17`)** best at step 1250, **`1.4993` (PPL `4.48`)** final at step 2000. Held-out Cora sample picked up `"candid raw"`, `"neon"`, `"purple"` hair details.

### Native Audio-Language Model (ALM) — Built & Unit-Tested
- Downloaded `openai/whisper-base.en` (`models/whisper/whisper-base.en/{model.safetensors,config.json}`, 277 MB).
- Implemented `zigma-core/src/training/audio.rs`:
  - `PretrainedWhisperAudioTower`: pure-Rust PCM16 WAV reader (+ `ffmpeg` fallback), Slaney 80-bin mel filterbank, frozen Candle Whisper `AudioEncoder` (text decoder dropped to save RAM), temporal average-pooling (`--audio-stride 8` → `~6.25` tokens/sec), 512-clip feature cache.
  - `AudioEncoderModel`: trainable Burn 2-layer GELU audio projector (`audio.norm.gamma`, `audio.mm_proj_1`, `audio.mm_proj_2`), prefix-LM masked loss, atomic SHA-256 checkpoints (`audio_meta.json`, `audio_weights.zbin`, `audio_opt_{m,v}.zbin`), and `generate_audio_response`.
- Wired CLI commands: `zigma-cli --train-audio` (`zigma-cli/src/commands/train_audio.rs`) and `zigma-cli --generate --audio <FILE>` (`zigma-cli/src/commands/generate.rs`).
- Added automatic Voice Studio logging in `zigma-ui/src/bridge/voice.rs`: every Voice Studio turn with audio appends `(audio, text)` records to `data/cora_voice_turns.jsonl`.
- Verified: `cargo check --workspace --all-targets` (0 warnings) and `cargo test -p zigma-core audio` (2/2 passed). **Not yet compiled into release `zigma-cli` / `Zigma.app`** (waiting for `master_v3` to finish to avoid release LTO memory pressure).

### Voice Studio, Cora Voice, ChatML & macOS Fixes
- **Voice Studio (3 tabs):** Kokoro-82M ONNX (`.zigma/voice-venv`, default Cora voice **`cora_celtic_2`**, `en-gb`, `0.96x`) + Chatterbox TTS on Arch (`/home/chyna/Zigma/.zigma/chatterbox-venv`, hybrid refs in `models/voice/refs/`).
- **Fixed Cora self-chat loop:** `zigma-core/src/inference/gguf_loader.rs` and `zigma-ui/src/bridge/voice.rs` now emit native ChatML (`<|im_start|>system ... <|im_end|>`) for Qwen2 GGUFs and stop defensively on `<|im_end|>`, `<|endoftext|>`, `\nUser:`, `\nHuman:`.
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
- **RPC token priority fix:** `~/.zigma/rpc_token` takes priority over workspace `.zigma/rpc_token` in `zigma-ui` and `zigma-core`.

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
- `data/vision_v1/{train,val}`: 9,764 train (9,500 Flickr30k + 264 Cora) / 508 val (500 Flickr30k + 8 held-out Cora), 384px RGB JPEGs.
- `data/cora_voice_turns.jsonl`: Auto-populated by Voice Studio for ALM training (once `Zigma.app` is rebuilt with `a752165`).
- `models/vision/clip-vit-base-patch16/{vision_model.safetensors,config.json}`: Frozen OpenAI CLIP ViT-B/16 (327 MB).
- `models/whisper/whisper-base.en/{model.safetensors,config.json}`: Frozen OpenAI Whisper Base.en (277 MB).
- `models/voice/`: Kokoro-82M ONNX + blended Cora `.npy` voices (`cora_celtic_2` default) + Chatterbox refs in `models/voice/refs/`.

---

## 5. Queued Next Tasks (After `master_v3` Finishes)

1. **Option B Binary Compression (`v0.1.1`):** Merge `zigma-cli` into `Zigma` as a multi-call binary (when invoked via `zigma-cli -> Zigma` symlink, dispatch to CLI) so Burn/Candle/wgpu/Tokio are linked only once. Cuts `Zigma.app` to ~115 MB uncompressed and `.dmg` from **66 MB → ~33–38 MB**.
2. **Release Rebuild with ALM + Voice Logging:** Rebuild `zigma-cli` and `Zigma.app` (`CARGO_BUILD_JOBS=6 ./scripts/bundle-macos-app.sh --release`) so both `--train-audio`/`--generate --audio` and Voice Studio's automatic `data/cora_voice_turns.jsonl` capture are live in the release binaries.
3. **Train Cora Native Audio-LLM (Stage-1):** Once `data/cora_voice_turns.jsonl` has voice turns (or with an additional audio dataset), run `zigma-cli --train-audio --freeze-llm --audio-data data/cora_voice_turns.jsonl --warm-start checkpoints/zigma_200m_master_v3/...`.
4. **Optional Model Growth:** Safe next growth sweet spot on Mac M4 (16 GiB) + GTX 1070 (8 GiB) is **~344M–400M** (`24L–28L × 1024d × 3072ff`, 16H; hard ceiling ~500M).
5. **Optional Arch Finder Sharing:** User was given the `sudo` commands to configure `/etc/samba/smb.conf`, `smbpasswd -a chyna`, and unmask/enable `avahi-daemon` + `smb` on `end` (`10.77.0.2`) so Arch appears in macOS Finder.

---

## 6. Critical Operational Rules & Gotchas

- **16 GiB Unified Memory Guardrail (Strict):**
  - **NEVER** run Metal inference (`--generate --image`, `--training-backend metal`) or release LTO (`cargo build --release`) while Metal training is active — combined peak memory triggers macOS Jetsam / WindowServer / Antigravity restarts.
  - Always cap Cargo jobs: `CARGO_BUILD_JOBS=2` while training is active (only `cargo check` / targeted `cargo test`), `CARGO_BUILD_JOBS=6` when idle.
  - Keep **`rust-analyzer` disabled** on this 16 GiB Mac (it consumed 5.7 GiB RAM and caused repeated restarts before being killed).
- **No panics / no secrets:** Never use `.unwrap()`, `.expect()`, or `panic!()` in non-test code. Never print, log, or commit `ZIGMA_RPC_TOKEN` or `--auth-token` values.
- **Git pushes without SSH passphrase prompt:** Use `git -c credential.helper='!gh auth git-credential' push https://github.com/sethchyna-ux/Zigma.git main` (`gh` CLI is logged in as `sethchyna-ux`).
- **Audible completion chime:** Play `afplay /System/Library/Sounds/Glass.aiff` after long release builds or training runs.
- **Checkpoints & Serde:** Always use `CheckpointManager` for LLM checkpoints, and annotate any new persisted UI/config fields with `#[serde(default)]`.

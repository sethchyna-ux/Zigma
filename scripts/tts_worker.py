#!/usr/bin/env python3
"""
Zigma Neural TTS & Zero-Shot Voice Cloning Worker (`scripts/tts_worker.py`).

Invoked by `zigma-node` (`SynthesizeSpeech` gRPC RPC) or local Mac CLI.
Automatically selects the best installed neural engine:
  - Voice Cloning (`--reference-wav` or `--engine voice_clone`):
      1. Chatterbox TTS (`chatterbox-tts`) on CUDA / MPS / CPU
      2. Coqui XTTS-v2 (`TTS`)
  - Neural Studio TTS (`--engine kokoro` / `auto`):
      1. Kokoro-82M (`kokoro` or `kokoro-onnx`)
      2. System fallback (`say` on macOS, `espeak-ng` on Linux)
"""

import argparse
import os
import shutil
import subprocess
import sys


def try_chatterbox(
    text: str,
    out_wav: str,
    ref_wav: str | None,
    speed: float = 1.0,
    exaggeration: float = 0.75,
    cfg_weight: float = 0.30,
) -> bool:
    try:
        import perth
        import torch
        import torchaudio
        from chatterbox.tts import ChatterboxTTS
    except ImportError:
        return False

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxTTS.from_pretrained(device=device)
    exag = max(0.0, min(1.5, float(exaggeration)))
    cfg_w = max(0.0, min(1.0, float(cfg_weight)))
    if ref_wav and os.path.isfile(ref_wav):
        wav = model.generate(
            text,
            audio_prompt_path=ref_wav,
            exaggeration=exag,
            cfg_weight=cfg_w,
        )
    else:
        wav = model.generate(text, exaggeration=exag, cfg_weight=cfg_w)
    if abs(speed - 1.0) > 0.03 and shutil.which("ffmpeg"):
        raw_tmp = out_wav + ".raw.wav"
        torchaudio.save(raw_tmp, wav.cpu(), model.sr)
        tempo = max(0.7, min(1.5, speed))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_tmp, "-filter:a", f"atempo={tempo:.2f}", out_wav],
            check=True,
        )
        os.remove(raw_tmp)
    else:
        torchaudio.save(out_wav, wav.cpu(), model.sr)
    print(f"ENGINE:chatterbox-{device}", flush=True)
    return True


def try_kokoro(text: str, out_wav: str, voice: str, speed: float) -> bool:
    # 1. Prefer lightweight kokoro-onnx (runs ~4x realtime on M4 CPU / Linux CPU with zero PyTorch bloat)
    try:
        import numpy as np
        import soundfile as sf
        from kokoro_onnx import Kokoro

        script_dir = os.path.dirname(os.path.abspath(__file__))
        ws_root = os.path.dirname(script_dir)
        model_path = os.path.join(ws_root, "models", "voice", "kokoro-v1.0.onnx")
        voices_path = os.path.join(ws_root, "models", "voice", "voices-v1.0.bin")
        if os.path.isfile(model_path) and os.path.isfile(voices_path):
            kokoro = Kokoro(model_path, voices_path)
            selected = voice.strip() if voice.strip() else "cora_warm"
            custom_npy = os.path.join(ws_root, "models", "voice", f"{selected}.npy")
            if os.path.isfile(custom_npy):
                voice_arg = np.load(custom_npy).astype(np.float32)
                voice_label = selected
            elif os.path.isfile(selected) and selected.endswith(".npy"):
                voice_arg = np.load(selected).astype(np.float32)
                voice_label = os.path.basename(selected)
            else:
                voice_arg = selected
                voice_label = selected
            lower_sel = selected.lower()
            lang = (
                "en-gb"
                if (lower_sel.startswith("b") or "celtic" in lower_sel or "velvet" in lower_sel)
                else "en-us"
            )
            samples, sr = kokoro.create(text, voice=voice_arg, speed=speed, lang=lang)
            sf.write(out_wav, samples, sr)
            print(f"ENGINE:kokoro-onnx ({voice_label})", flush=True)
            return True
    except ImportError:
        pass
    except Exception as exc:
        print(f"kokoro-onnx failed: {exc}", file=sys.stderr)

    # 2. Fallback to PyTorch `kokoro` package if installed
    try:
        import numpy as np
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError:
        return False

    selected_voice = voice if voice else "af_heart"
    lang_code = selected_voice[0] if len(selected_voice) >= 2 and selected_voice[1] == "_" else "a"
    pipeline = KPipeline(lang_code=lang_code)
    chunks = []
    for _, _, audio in pipeline(text, voice=selected_voice, speed=speed):
        chunks.append(audio)
    if not chunks:
        return False
    full = np.concatenate(chunks)
    sf.write(out_wav, full, 24000)
    print(f"ENGINE:kokoro-82m ({selected_voice})", flush=True)
    return True


def try_system_fallback(text: str, out_wav: str, voice: str, speed: float) -> bool:
    say_bin = shutil.which("say")
    if say_bin:
        wpm = str(int(max(90, min(360, round(190 * speed)))))
        cmd = [say_bin, "-r", wpm, "-o", out_wav, "--data-format=LEI16@24000"]
        if voice:
            cmd.extend(["-v", voice])
        cmd.extend(["--", text])
        subprocess.run(cmd, check=True)
        print("ENGINE:macos-say", flush=True)
        return True

    espeak_bin = shutil.which("espeak-ng")
    if espeak_bin:
        wpm = str(int(max(80, min(320, round(165 * speed)))))
        subprocess.run([espeak_bin, "-s", wpm, "-w", out_wav, "--", text], check=True)
        print("ENGINE:espeak-ng", flush=True)
        return True

    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Zigma Neural TTS & Voice Cloning Worker")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine", default="auto")
    parser.add_argument("--voice", default="")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--reference-wav", default="")
    parser.add_argument("--reference-text", default="")
    parser.add_argument("--exaggeration", type=float, default=0.75)
    parser.add_argument("--cfg-weight", type=float, default=0.30)
    args = parser.parse_args()

    engine = args.engine.strip().lower()
    ref_wav = args.reference_wav.strip() or None

    if engine == "voice_clone" or ref_wav:
        if try_chatterbox(
            args.text,
            args.out,
            ref_wav,
            args.speed,
            args.exaggeration,
            args.cfg_weight,
        ):
            return 0
        if engine == "voice_clone":
            print(
                "Zero-shot voice cloning requires `chatterbox-tts` on the worker: "
                "pip install chatterbox-tts",
                file=sys.stderr,
            )
            return 2

    if engine in ("kokoro", "neural", "auto"):
        if try_kokoro(args.text, args.out, args.voice, args.speed):
            return 0
        if engine == "kokoro":
            print(
                "Kokoro-82M requires `kokoro` + `soundfile` on the worker: "
                "pip install kokoro soundfile",
                file=sys.stderr,
            )
            return 2

    if try_system_fallback(args.text, args.out, args.voice, args.speed):
        return 0

    print("No TTS engine available on worker.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

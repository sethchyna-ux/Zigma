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


def try_chatterbox(text: str, out_wav: str, ref_wav: str | None) -> bool:
    try:
        import torch
        import torchaudio
        from chatterbox.tts import ChatterboxTTS
    except ImportError:
        return False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxTTS.from_pretrained(device=device)
    if ref_wav and os.path.isfile(ref_wav):
        wav = model.generate(text, audio_prompt_path=ref_wav)
    else:
        wav = model.generate(text)
    torchaudio.save(out_wav, wav.cpu(), model.sr)
    print(f"ENGINE:chatterbox-{device}", flush=True)
    return True


def try_kokoro(text: str, out_wav: str, voice: str, speed: float) -> bool:
    try:
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError:
        return False

    import numpy as np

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
        cmd.append(text)
        subprocess.run(cmd, check=True)
        print("ENGINE:macos-say", flush=True)
        return True

    espeak_bin = shutil.which("espeak-ng")
    if espeak_bin:
        wpm = str(int(max(80, min(320, round(165 * speed)))))
        subprocess.run([espeak_bin, "-s", wpm, "-w", out_wav, text], check=True)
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
    args = parser.parse_args()

    engine = args.engine.strip().lower()
    ref_wav = args.reference_wav.strip() or None

    if engine == "voice_clone" or ref_wav:
        if try_chatterbox(args.text, args.out, ref_wav):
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

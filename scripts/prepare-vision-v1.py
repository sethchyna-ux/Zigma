#!/usr/bin/env python3
"""
Builds `data/vision_v1/{train,val}` for Zigma VLM Stage-1 alignment:
  - Streams ~10,000 diverse general captioned images from HuggingFace (Flickr30k / COCO)
  - Mixes in local `data/cora_sdxl_train_images` (3x upsampled in train, 8 held-out in val)
  - Saves compact 384px-max RGB JPEGs + matching `.txt` caption files.
"""

import glob
import io
import os
import random
import shutil
import sys
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(os.environ.get("ZIGMA_REPO_ROOT", Path(__file__).resolve().parent.parent))
OUT_ROOT = REPO_ROOT / "data" / "vision_v1"
TRAIN_DIR = OUT_ROOT / "train"
VAL_DIR = OUT_ROOT / "val"
CORA_DIR = REPO_ROOT / "data" / "cora_sdxl_train_images"

TARGET_GENERAL_TRAIN = 9500
TARGET_GENERAL_VAL = 500
CORA_TRAIN_REPEATS = 3
MAX_EDGE = 384


def save_rgb_jpeg(img: Image.Image, dest: Path) -> None:
    rgb = img.convert("RGB")
    rgb.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    rgb.save(dest, format="JPEG", quality=90, optimize=True)


def add_cora_pairs() -> tuple[int, int]:
    imgs = sorted(
        p
        for ext in ("png", "jpg", "jpeg", "webp")
        for p in glob.glob(str(CORA_DIR / f"*.{ext}"))
    )
    paired = []
    for p in imgs:
        txt = Path(p).with_suffix(".txt")
        if txt.is_file():
            cap = txt.read_text(encoding="utf-8", errors="replace").strip()
            if len(cap) >= 10:
                paired.append((Path(p), cap))

    rng = random.Random(42)
    rng.shuffle(paired)
    val_count = min(8, max(1, len(paired) // 10))
    val_items = paired[:val_count]
    train_items = paired[val_count:]

    t_written = 0
    for rep in range(CORA_TRAIN_REPEATS):
        for idx, (img_p, cap) in enumerate(train_items):
            stem = f"cora_r{rep}_{idx:04d}"
            with Image.open(img_p) as im:
                save_rgb_jpeg(im, TRAIN_DIR / f"{stem}.jpg")
            (TRAIN_DIR / f"{stem}.txt").write_text(cap + "\n", encoding="utf-8")
            t_written += 1

    v_written = 0
    for idx, (img_p, cap) in enumerate(val_items):
        stem = f"cora_val_{idx:04d}"
        with Image.open(img_p) as im:
            save_rgb_jpeg(im, VAL_DIR / f"{stem}.jpg")
        (VAL_DIR / f"{stem}.txt").write_text(cap + "\n", encoding="utf-8")
        v_written += 1

    print(f"[Cora] Staged {t_written} train pairs ({len(train_items)} unique x{CORA_TRAIN_REPEATS}) + {v_written} val pairs")
    return t_written, v_written


def extract_caption(row: dict) -> str:
    for key in (
        "original_alt_text",
        "alt_text",
        "caption",
        "captions",
        "caption_0",
        "answer",
        "text",
        "sentence",
        "sentences",
    ):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 10:
            return val.strip()
        if isinstance(val, list) and val:
            first = val[0]
            if isinstance(first, str) and len(first.strip()) >= 10:
                return first.strip()
            if isinstance(first, dict):
                for sub in ("raw", "text", "caption"):
                    s = first.get(sub)
                    if isinstance(s, str) and len(s.strip()) >= 10:
                        return s.strip()
    return ""


def open_general_stream():
    from datasets import load_dataset

    candidates = [
        ("AnyModal/flickr30k", None, "train"),
        ("jxie/flickr8k", None, "train"),
        ("lmms-lab/COCO-Caption2017", None, "val"),
    ]
    for repo, cfg, split in candidates:
        try:
            print(f"[HF] Trying streaming dataset: {repo} ({split})...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            it = iter(ds)
            first = next(it)
            if "image" in first and extract_caption(first):
                print(f"[HF] Connected to {repo} ({split})!", flush=True)
                return repo, first, it
        except Exception as exc:
            print(f"[HF] Skipping {repo}: {exc}", flush=True)
    raise RuntimeError("Could not connect to any public HuggingFace vision caption dataset")


def main() -> int:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    cora_t, cora_v = add_cora_pairs()

    repo, first_row, stream_it = open_general_stream()
    gen_t = 0
    gen_v = 0
    total_needed = TARGET_GENERAL_TRAIN + TARGET_GENERAL_VAL

    def process_row(row: dict, idx: int) -> None:
        nonlocal gen_t, gen_v
        cap = extract_caption(row)
        img_obj = row.get("image")
        if not cap or img_obj is None:
            return
        if isinstance(img_obj, bytes):
            im = Image.open(io.BytesIO(img_obj))
        elif isinstance(img_obj, dict) and img_obj.get("bytes"):
            im = Image.open(io.BytesIO(img_obj["bytes"]))
        elif isinstance(img_obj, Image.Image):
            im = img_obj
        else:
            return

        if gen_v < TARGET_GENERAL_VAL and idx % 20 == 0:
            stem = f"gen_val_{gen_v:05d}"
            save_rgb_jpeg(im, VAL_DIR / f"{stem}.jpg")
            (VAL_DIR / f"{stem}.txt").write_text(cap + "\n", encoding="utf-8")
            gen_v += 1
        elif gen_t < TARGET_GENERAL_TRAIN:
            stem = f"gen_tr_{gen_t:05d}"
            save_rgb_jpeg(im, TRAIN_DIR / f"{stem}.jpg")
            (TRAIN_DIR / f"{stem}.txt").write_text(cap + "\n", encoding="utf-8")
            gen_t += 1

    process_row(first_row, 0)
    idx = 1
    for row in stream_it:
        if gen_t >= TARGET_GENERAL_TRAIN and gen_v >= TARGET_GENERAL_VAL:
            break
        try:
            process_row(row, idx)
        except Exception:
            pass
        idx += 1
        if (gen_t + gen_v) % 1000 == 0 and (gen_t + gen_v) > 0:
            print(
                f"[Progress] general={gen_t + gen_v}/{total_needed} (train={gen_t}, val={gen_v})",
                flush=True,
            )

    print(
        f"DONE! Source={repo} | Train={gen_t + cora_t} pairs ({gen_t} general + {cora_t} Cora) "
        f"| Val={gen_v + cora_v} pairs ({gen_v} general + {cora_v} Cora)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

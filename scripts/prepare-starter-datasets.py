#!/usr/bin/env python3
"""Download and format open starter slices for Zigma Vision, Video, and Assistant training.

Zero third-party Python dependencies (uses stdlib urllib/json/hashlib).
Datasets:
  - Vision:    HuggingFaceH4/llava-instruct-mix-vsft (default/train) -> data/starter_vision/
  - Video:     TIGER-Lab/VideoFeedback (real/train, direct .mp4)     -> data/starter_video/
  - Assistant: LDJnr/Capybara (default/train, multi-turn chat)       -> data/starter_assistant/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "Zigma-Dataset-Prep/1.0"


def fetch_json(url: str, retries: int = 3) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}")


def download_file(url: str, dest: Path, retries: int = 3) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return len(data)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}")


def fetch_hf_rows(dataset: str, config: str, split: str, count: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < count:
        batch = min(100, count - len(rows))
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": batch}
        )
        payload = fetch_json(f"{HF_ROWS_URL}?{qs}")
        chunk = [item["row"] for item in payload.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def prepare_vision(out_dir: Path, count: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[vision] Fetching {count} rows from HuggingFaceH4/llava-instruct-mix-vsft ...")
    rows = fetch_hf_rows("HuggingFaceH4/llava-instruct-mix-vsft", "default", "train", count)
    saved = 0
    skipped = 0
    for idx, row in enumerate(rows):
        images = row.get("images") or []
        messages = row.get("messages") or []
        if not images or not isinstance(images[0], dict) or not images[0].get("src"):
            skipped += 1
            continue
        turns = []
        for msg in messages:
            role = msg.get("role", "user")
            parts = [
                c.get("text", "").strip()
                for c in (msg.get("content") or [])
                if c.get("type") == "text" and c.get("text")
            ]
            text = " ".join(p for p in parts if p).strip()
            if text:
                prefix = "User" if role == "user" else "Assistant"
                turns.append(f"{prefix}: {text}")
        if not turns:
            skipped += 1
            continue
        stem = f"llava_{idx:05d}"
        img_path = out_dir / f"{stem}.jpg"
        txt_path = out_dir / f"{stem}.txt"
        try:
            if not img_path.exists() or img_path.stat().st_size == 0:
                download_file(images[0]["src"], img_path)
            txt_path.write_text("\n".join(turns) + "\n", encoding="utf-8")
            saved += 1
        except Exception as exc:
            skipped += 1
            if img_path.exists():
                img_path.unlink(missing_ok=True)
            print(f"[vision] skip {stem}: {exc}", file=sys.stderr)
    summary = {
        "dataset": "HuggingFaceH4/llava-instruct-mix-vsft",
        "split": "default/train",
        "output_dir": str(out_dir),
        "saved_pairs": saved,
        "skipped": skipped,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[vision] Ready: {saved} image+caption pairs in {out_dir} (skipped={skipped})")
    return summary


def prepare_video(out_dir: Path, count: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Over-fetch slightly so we can skip any unreachable URLs and still hit `count`.
    fetch_n = min(max(count * 2, count + 10), 200)
    print(f"[video] Fetching up to {fetch_n} rows from TIGER-Lab/VideoFeedback (real/train) ...")
    rows = fetch_hf_rows("TIGER-Lab/VideoFeedback", "real", "train", fetch_n)
    saved = 0
    skipped = 0
    seen_ids: set[str] = set()
    for row in rows:
        if saved >= count:
            break
        vid_id = str(row.get("id") or f"vid_{saved:04d}").strip()
        url = str(row.get("video link") or "").strip()
        prompt = str(row.get("text prompt") or "").strip()
        if not url or not prompt or vid_id in seen_ids:
            skipped += 1
            continue
        seen_ids.add(vid_id)
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in vid_id)
        mp4_path = out_dir / f"{safe_id}.mp4"
        txt_path = out_dir / f"{safe_id}.txt"
        try:
            if not mp4_path.exists() or mp4_path.stat().st_size == 0:
                download_file(url, mp4_path)
            if mp4_path.stat().st_size < 1024:
                raise ValueError("downloaded mp4 too small")
            txt_path.write_text(prompt + "\n", encoding="utf-8")
            saved += 1
        except Exception as exc:
            skipped += 1
            if mp4_path.exists():
                mp4_path.unlink(missing_ok=True)
            print(f"[video] skip {safe_id}: {exc}", file=sys.stderr)
    summary = {
        "dataset": "TIGER-Lab/VideoFeedback",
        "split": "real/train",
        "output_dir": str(out_dir),
        "saved_clips": saved,
        "skipped": skipped,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[video] Ready: {saved} mp4+caption clips in {out_dir} (skipped={skipped})")
    return summary


def prepare_assistant(out_dir: Path, count: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[assistant] Fetching {count} dialogues from LDJnr/Capybara (default/train) ...")
    rows = fetch_hf_rows("LDJnr/Capybara", "default", "train", count)
    blocks: list[str] = []
    for row in rows:
        conv = row.get("conversation") or []
        turns = []
        for turn in conv:
            u = str(turn.get("input") or "").strip()
            a = str(turn.get("output") or "").strip()
            if u and a:
                turns.append(f"User: {u}\nAssistant: {a}")
        if turns:
            blocks.append("\n".join(turns) + "\n<|endoftext|>\n")
    val_n = max(1, len(blocks) // 20)
    train_blocks = blocks[:-val_n] if len(blocks) > val_n else blocks
    val_blocks = blocks[-val_n:]
    train_path = out_dir / "capybara_train.txt"
    val_path = out_dir / "capybara_val.txt"
    train_path.write_text("\n".join(train_blocks), encoding="utf-8")
    val_path.write_text("\n".join(val_blocks), encoding="utf-8")
    summary = {
        "dataset": "LDJnr/Capybara",
        "split": "default/train",
        "train_path": str(train_path),
        "train_dialogues": len(train_blocks),
        "train_bytes": train_path.stat().st_size,
        "train_sha256": sha256_file(train_path),
        "val_path": str(val_path),
        "val_dialogues": len(val_blocks),
        "val_bytes": val_path.stat().st_size,
        "val_sha256": sha256_file(val_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[assistant] Ready: {len(train_blocks)} train ({train_path.stat().st_size:,} B) + "
        f"{len(val_blocks)} val ({val_path.stat().st_size:,} B) in {out_dir}"
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare starter Vision, Video, and Assistant datasets for Zigma.")
    ap.add_argument("--vision", action="store_true", help="Download Vision starter slice (llava-instruct-mix-vsft)")
    ap.add_argument("--video", action="store_true", help="Download Video starter slice (VideoFeedback real .mp4)")
    ap.add_argument("--assistant", action="store_true", help="Download General Assistant starter slice (Capybara)")
    ap.add_argument("--all", action="store_true", help="Download all three starter slices")
    ap.add_argument("--vision-count", type=int, default=100)
    ap.add_argument("--video-count", type=int, default=24)
    ap.add_argument("--assistant-count", type=int, default=1000)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    args = ap.parse_args()

    run_all = args.all or not (args.vision or args.video or args.assistant)
    if run_all or args.vision:
        prepare_vision(args.data_root / "starter_vision", args.vision_count)
    if run_all or args.video:
        prepare_video(args.data_root / "starter_video", args.video_count)
    if run_all or args.assistant:
        prepare_assistant(args.data_root / "starter_assistant", args.assistant_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

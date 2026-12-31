#!/usr/bin/env python3
"""Build data/zigma-foundation-v2-train/ from HuggingFace FineWeb-Edu (sample-10BT)
using Zigma's exact 8192-vocab HF BPE tokenizer and uint16 BinaryTokenStream format.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(os.environ.get("ZIGMA_REPO_ROOT", Path(__file__).resolve().parent.parent))
OUT_DIR = ROOT / "data" / "zigma-foundation-v2-train"
SRC_TOK = ROOT / "data" / "zigma-foundation-v1-train" / "tokenizer.json"
SRC_META = ROOT / "data" / "zigma-foundation-v1-train" / "train.bin.meta.json"
PARQUET_URL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/"
    "resolve/refs%2Fconvert%2Fparquet/sample-10BT/train/0000.parquet"
)
PARQUET_PATH = OUT_DIR / "fineweb_edu_0000.parquet"
TRAIN_BIN = OUT_DIR / "train.bin"
TRAIN_META = OUT_DIR / "train.bin.meta.json"
VAL_TXT = OUT_DIR / "val.txt"

TARGET_TRAIN_TOKENS = 400_000_000
TARGET_VAL_BYTES = 5_000_000
MIN_SCORE = 3.0
BATCH_DOCS = 2048


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_TOK, OUT_DIR / "tokenizer.json")
    src_meta = json.loads(SRC_META.read_text())
    tokenizer_id = src_meta["tokenizer_id"]
    vocab_size = int(src_meta["vocab_size"])

    if not PARQUET_PATH.is_file() or PARQUET_PATH.stat().st_size < 2_000_000_000:
        print(f"[1/3] Downloading FineWeb-Edu sample-10BT shard 0000.parquet...", flush=True)
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-o", str(PARQUET_PATH), PARQUET_URL],
            check=True,
        )
    print(
        f"[1/3] Shard ready: {PARQUET_PATH.stat().st_size / 1e9:.2f} GB",
        flush=True,
    )

    print(f"[2/3] Tokenizing up to {TARGET_TRAIN_TOKENS:,} tokens (vocab={vocab_size})...", flush=True)
    tok = Tokenizer.from_file(str(OUT_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == vocab_size, (
        f"vocab mismatch: {tok.get_vocab_size()} != {vocab_size}"
    )

    pf = pq.ParquetFile(PARQUET_PATH)
    cols = ["text", "score"] if "score" in pf.schema.names else ["text"]
    hasher = hashlib.sha256()
    total_tokens = 0
    val_bytes = 0
    docs_used = 0
    t0 = time.time()

    with open(TRAIN_BIN, "wb") as f_bin, open(VAL_TXT, "w", encoding="utf-8") as f_val:
        for batch in pf.iter_batches(batch_size=BATCH_DOCS, columns=cols):
            texts = batch.column("text").to_pylist()
            scores = (
                batch.column("score").to_pylist()
                if "score" in cols
                else [5.0] * len(texts)
            )
            train_chunk = []
            for text, score in zip(texts, scores):
                if not text or len(text) < 200:
                    continue
                if score is not None and score < MIN_SCORE:
                    continue
                cleaned = text.strip() + "\n\n"
                if val_bytes < TARGET_VAL_BYTES:
                    f_val.write(cleaned)
                    val_bytes += len(cleaned.encode("utf-8"))
                else:
                    train_chunk.append(cleaned)
                    docs_used += 1

            if not train_chunk:
                continue

            encs = tok.encode_batch(train_chunk)
            flat_ids = []
            for enc in encs:
                flat_ids.extend(enc.ids)

            if total_tokens + len(flat_ids) > TARGET_TRAIN_TOKENS:
                flat_ids = flat_ids[: TARGET_TRAIN_TOKENS - total_tokens]

            arr = np.asarray(flat_ids, dtype=np.uint16)
            raw = arr.tobytes()
            f_bin.write(raw)
            hasher.update(raw)
            total_tokens += len(arr)

            if total_tokens % 20_000_000 < len(arr) or total_tokens >= TARGET_TRAIN_TOKENS:
                elapsed = time.time() - t0
                rate = total_tokens / max(elapsed, 1e-3) / 1e6
                print(
                    f"  tokenized {total_tokens:,} / {TARGET_TRAIN_TOKENS:,} tokens "
                    f"({docs_used:,} docs, {rate:.2f}M tok/s)",
                    flush=True,
                )

            if total_tokens >= TARGET_TRAIN_TOKENS:
                break

    meta = {
        "version": 1,
        "vocab_size": vocab_size,
        "tokenizer_id": tokenizer_id,
        "tokenizer_kind": "hf-bpe",
        "token_count": total_tokens,
        "bin_sha256": f"sha256:{hasher.hexdigest()}",
    }
    TRAIN_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[3/3] Wrote {TRAIN_BIN} ({TRAIN_BIN.stat().st_size / 1e6:.1f} MB) and {TRAIN_META}", flush=True)
    print(f"      Wrote {VAL_TXT} ({VAL_TXT.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Clean up the 2.15 GB raw parquet cache after successful verification
    if TRAIN_BIN.stat().st_size == total_tokens * 2 and total_tokens > 0:
        PARQUET_PATH.unlink(missing_ok=True)
        print("      Removed temporary fineweb_edu_0000.parquet", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

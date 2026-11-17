python3 - << 'EOF'
import json, re, pathlib

# 1. Point this to your 160 MB JSON file
RAW_JSON_PATH = pathlib.Path("/Volumes/remove/Zigma/data/train.json")
OUT_DIR       = pathlib.Path("/Volumes/remove/Zigma/data/bpe8k")
OUT_DIR.mkdir(parents=True, exist_ok=True)

train_out = (OUT_DIR / "train_clean.txt").open("w", encoding="utf-8")
val_out   = (OUT_DIR / "val_clean.txt").open("w", encoding="utf-8")

# Priority order of fields to extract from each JSON record
TEXT_KEYS = ("text", "chosen", "prompt", "caption", "output", "response", "content", "instruction")

def extract_from_obj(obj):
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, dict):
        # If it's an instruction/response or prompt/chosen pair, join them cleanly
        if "prompt" in obj and "chosen" in obj and isinstance(obj["prompt"], str) and isinstance(obj["chosen"], str):
            return f"{obj['prompt'].strip()}\n{obj['chosen'].strip()}"
        if "instruction" in obj and "output" in obj and isinstance(obj["instruction"], str) and isinstance(obj["output"], str):
            return f"{obj['instruction'].strip()}\n{obj['output'].strip()}"
        for k in TEXT_KEYS:
            if k in obj and isinstance(obj[k], str) and len(obj[k].strip()) > 0:
                return obj[k].strip()
        # Fallback: join all string values except known metadata/rejected keys
        parts = [
            v.strip() for k, v in obj.items()
            if isinstance(v, str) and k not in ("rejected", "id", "hash", "source", "model") and len(v.strip()) > 3
        ]
        return "\n".join(parts)
    return ""

count = 0
bytes_written = 0

def write_record(text):
    global count, bytes_written
    # Clean escaped newlines and leftover JSON quote artifacts
    text = text.replace("\\n", "\n").replace("\\t", " ").strip()
    if len(text) < 10:
        return
    count += 1
    line = text + "\n\n"
    bytes_written += len(line.encode("utf-8"))
    # Deterministic 98% train / 2% validation split (every 50th record goes to val)
    if count % 50 == 0:
        val_out.write(line)
    else:
        train_out.write(line)

raw_bytes = RAW_JSON_PATH.read_bytes()
text_data = raw_bytes.decode("utf-8", errors="ignore").lstrip()

# Case A: Standard JSON array `[ {...}, {...} ]` or top-level dict
if text_data.startswith("[") or text_data.startswith("{"):
    try:
        parsed = json.loads(text_data)
        if isinstance(parsed, dict):
            # Look for the main list inside a top-level dict (e.g. {"data": [...]})
            for v in parsed.values():
                if isinstance(v, list):
                    parsed = v
                    break
        if isinstance(parsed, list):
            for item in parsed:
                write_record(extract_from_obj(item))
    except json.JSONDecodeError:
        # Case B: JSONL (one JSON object per line)
        for line in text_data.splitlines():
            line = line.strip().rstrip(",")
            if not line or line in ("[", "]"):
                continue
            try:
                write_record(extract_from_obj(json.loads(line)))
            except Exception:
                pass

train_out.close()
val_out.close()
print(f"Extracted {count:,} clean records ({bytes_written / (1024*1024):.2f} MiB) into {OUT_DIR}")
EOF
#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash scripts/audit-vision-dataset.sh TRAIN_DIR [VALIDATION_DIR]" >&2
  exit 2
fi

train_dir=$1
val_dir=${2:-}

if [[ ! -d "$train_dir" ]]; then
  echo "dataset directory does not exist: $train_dir" >&2
  exit 1
fi

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/zigma-vision-audit.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

audit_dir() {
  local label=$1
  local dir=$2
  local image_list="$tmp_dir/${label}.images"
  local hash_list="$tmp_dir/${label}.hashes"
  local image_count=0
  local caption_count=0
  local missing_caption=0
  local zero_byte=0
  local decode_fail=0

  if [[ ! -d "$dir" ]]; then
    echo "[$label] missing directory: $dir" >&2
    return 1
  fi

  find "$dir" -maxdepth 1 -type f \( \
    -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \
  \) -print0 > "$image_list"

  while IFS= read -r -d '' image; do
    image_count=$((image_count + 1))
    caption="${image%.*}.txt"
    if [[ -f "$caption" ]]; then
      caption_count=$((caption_count + 1))
      if [[ ! -s "$caption" ]]; then
        echo "[$label] empty caption: $caption"
      fi
    else
      missing_caption=$((missing_caption + 1))
      echo "[$label] missing caption: $image"
    fi

    if [[ ! -s "$image" ]]; then
      zero_byte=$((zero_byte + 1))
      echo "[$label] zero-byte image: $image"
    fi

    if command -v sips >/dev/null 2>&1; then
      if ! sips -g pixelWidth -g pixelHeight "$image" >/dev/null 2>&1; then
        decode_fail=$((decode_fail + 1))
        echo "[$label] unreadable image: $image"
      fi
    else
      file_type=$(file -b "$image")
      if [[ "$file_type" == "empty" || "$file_type" == "data" ]]; then
        decode_fail=$((decode_fail + 1))
        echo "[$label] unrecognized image: $image ($file_type)"
      fi
    fi

    shasum -a 256 "$image" | awk -v p="$image" '{print $1 "\t" p}' >> "$hash_list"
  done < "$image_list"

  while IFS= read -r -d '' caption; do
    stem=${caption%.txt}
    if [[ ! -f "$stem.png" && ! -f "$stem.jpg" && ! -f "$stem.jpeg" && ! -f "$stem.webp" ]]; then
      echo "[$label] orphan text: $caption"
    fi
  done < <(find "$dir" -maxdepth 1 -type f -name '*.txt' -print0)

  echo "[$label] images=$image_count captions=$caption_count missing_captions=$missing_caption zero_byte_images=$zero_byte decode_failures=$decode_fail"
  sort "$hash_list" | awk -F '\t' '
    { count[$1]++; paths[$1] = paths[$1] "\n  " $2 }
    END { for (hash in count) if (count[hash] > 1) print "duplicate_image_hash=" hash paths[hash] }
  '
}

audit_dir train "$train_dir"

if [[ -n "$val_dir" ]]; then
  audit_dir validation "$val_dir"
  overlap=$(join -t $'\t' -j 1 <(sort "$tmp_dir/train.hashes") <(sort "$tmp_dir/validation.hashes") | wc -l | tr -d ' ')
  echo "cross_split_duplicate_image_hashes=$overlap"
fi

echo "dataset_audit_complete=true"

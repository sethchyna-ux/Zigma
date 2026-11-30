#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash scripts/audit-video-dataset.sh VIDEO_DIR [MIN_FRAMES]" >&2
  exit 2
fi

video_dir=$1
min_frames=${2:-2}

if [[ ! -d "$video_dir" ]]; then
  echo "video dataset directory does not exist: $video_dir" >&2
  exit 1
fi

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/zigma-video-audit.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT
hash_list="$tmp_dir/video.hashes"
touch "$hash_list"

clip_count=0
caption_count=0
missing_caption=0
short_clips=0
decode_failures=0

while IFS= read -r -d '' clip; do
  clip_count=$((clip_count + 1))
  caption="${clip%.*}.txt"
  if [[ -f "$caption" && -s "$caption" ]]; then
    caption_count=$((caption_count + 1))
  else
    missing_caption=$((missing_caption + 1))
    echo "[video] missing or empty sibling caption: $clip"
  fi

  if [[ ! -s "$clip" ]]; then
    decode_failures=$((decode_failures + 1))
    echo "[video] zero-byte clip: $clip"
    continue
  fi

  if command -v ffprobe >/dev/null 2>&1; then
    frames=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 "$clip" 2>/dev/null || echo "0")
    if [[ ! "$frames" =~ ^[0-9]+$ || "$frames" -eq 0 ]]; then
      decode_failures=$((decode_failures + 1))
      echo "[video] unreadable stream: $clip"
    elif [[ "$frames" -lt "$min_frames" ]]; then
      short_clips=$((short_clips + 1))
      echo "[video] clip has fewer than $min_frames frames ($frames): $clip"
    fi
  fi

  shasum -a 256 "$clip" | awk -v p="$clip" '{print $1 "\t" p}' >> "$hash_list"
done < <(find "$video_dir" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.webm' -o -iname '*.mkv' -o -iname '*.gif' \) -print0)

while IFS= read -r -d '' subdir; do
  frame_cnt=$(find "$subdir" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \) | wc -l | tr -d ' ')
  if [[ "$frame_cnt" -gt 0 ]]; then
    clip_count=$((clip_count + 1))
    stem=$(basename "$subdir")
    if [[ ( -f "$video_dir/$stem.txt" && -s "$video_dir/$stem.txt" ) || ( -f "$subdir/caption.txt" && -s "$subdir/caption.txt" ) ]]; then
      caption_count=$((caption_count + 1))
    else
      missing_caption=$((missing_caption + 1))
      echo "[video] missing caption for frame directory: $subdir"
    fi
    if [[ "$frame_cnt" -lt "$min_frames" ]]; then
      short_clips=$((short_clips + 1))
      echo "[video] frame directory has fewer than $min_frames frames ($frame_cnt): $subdir"
    fi
  fi
done < <(find "$video_dir" -mindepth 1 -maxdepth 1 -type d -print0)

echo "[video] clips=$clip_count captions=$caption_count missing_captions=$missing_caption short_clips=$short_clips decode_failures=$decode_failures"
sort "$hash_list" | awk -F '\t' '
  { count[$1]++; paths[$1] = paths[$1] "\n  " $2 }
  END { for (hash in count) if (count[hash] > 1) print "duplicate_video_hash=" hash paths[hash] }
'
echo "video_dataset_audit_complete=true"

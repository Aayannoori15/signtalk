#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p models
OUT=models/hand_landmarker.task
URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if [[ -f "$OUT" ]] && [[ "$(wc -c < "$OUT")" -gt 1000000 ]]; then
  echo "already have $OUT"
  exit 0
fi
curl -L --fail -o "$OUT" "$URL"
echo "saved $OUT"

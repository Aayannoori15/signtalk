#!/usr/bin/env bash
# Extract MediaPipe 21-landmark (63-D) feature vectors from FiftyOne Voxel51/WLASL dataset
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "───────────────────────────────────────────────────────────────" >&2
echo "DEPRECATED: this is the frame-level WLASL path. Use scripts/extract_words.sh." >&2
echo "It classifies single frames (no movement) and splits over frames" >&2
echo "(test videos leak into training). See CLAUDE.md." >&2
echo "───────────────────────────────────────────────────────────────" >&2

if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${CONDA_PREFIX}/bin/python" ]; then
  PY=$(command -v python3 || command -v python)
else
  PY="${CONDA_PREFIX}/bin/python"
fi

MAX="${MAX_SAMPLES:-0}"
MAX_FRAMES="${MAX_FRAMES:-30}"
OUT="${OUT_NPZ:-$PWD/data/landmarks_wlasl.npz}"

echo "Using Python: $PY"
echo "Extracting landmarks from FiftyOne WLASL dataset..."

ARGS=()
if [ "$MAX" -gt 0 ]; then
  ARGS+=("--max-samples" "$MAX")
fi
if [ "$MAX_FRAMES" -gt 0 ]; then
  ARGS+=("--max-frames" "$MAX_FRAMES")
fi

if [ ${#ARGS[@]} -gt 0 ]; then
  "$PY" src/extract_landmarks_wlasl.py --out "$OUT" "${ARGS[@]}" "$@"
else
  "$PY" src/extract_landmarks_wlasl.py --out "$OUT" "$@"
fi

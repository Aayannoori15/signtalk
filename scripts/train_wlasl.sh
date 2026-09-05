#!/usr/bin/env bash
# Train Random Forest + MLP ensemble model on extracted WLASL landmarks
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "───────────────────────────────────────────────────────────────" >&2
echo "DEPRECATED: this is the frame-level WLASL path. Use scripts/train_words.sh." >&2
echo "It classifies single frames (no movement) and splits over frames" >&2
echo "(test videos leak into training). See CLAUDE.md." >&2
echo "───────────────────────────────────────────────────────────────" >&2

if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${CONDA_PREFIX}/bin/python" ]; then
  PY=$(command -v python3 || command -v python)
else
  PY="${CONDA_PREFIX}/bin/python"
fi

NPZ="${NPZ_PATH:-$PWD/data/landmarks_wlasl.npz}"
OUT="${MODEL_OUT:-$PWD/models/ensemble.joblib}"

if [ ! -f "$NPZ" ]; then
  echo "Landmarks file $NPZ missing."
  echo "Run landmark extraction first: bash scripts/extract_wlasl.sh"
  exit 1
fi

echo "Using Python: $PY"
echo "Training RF + MLP ensemble model on $NPZ..."
"$PY" src/train.py --npz "$NPZ" --out "$OUT"

cp -f "$OUT" models/jetson_bundle/ensemble.joblib
if [ -f models/ensemble.json ]; then
  cp -f models/ensemble.json models/jetson_bundle/ensemble.json
fi

echo "Successfully trained and updated $OUT!"

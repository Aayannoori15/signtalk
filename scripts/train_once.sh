#!/usr/bin/env bash
# Train on Mac or Jetson. Writes models/ensemble.joblib
#   conda activate YOUR_ENV
#   bash scripts/train_once.sh
# Skip re-extract if landmarks exist: SKIP_EXTRACT=1 bash scripts/train_once.sh
# Full image set: MAX_PER_CLASS=0 bash scripts/train_once.sh
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
mkdir -p "$MPLCONFIGDIR" models/jetson_bundle data

DATA=""
for cand in \
  "$PWD/archive/asl_alphabet_train/asl_alphabet_train" \
  "$PWD/data/raw/asl_alphabet_train/asl_alphabet_train" \
  "$PWD/data/raw/asl_alphabet_train" \
  "$PWD/data/raw"
do
  if [ -d "$cand/A" ]; then
    DATA="$cand"
    break
  fi
done

if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${CONDA_PREFIX}/bin/python" ]; then
  PY=$(command -v python3 || command -v python)
else
  PY="${CONDA_PREFIX}/bin/python"
fi
echo "python: $PY"

MAX="${MAX_PER_CLASS:-800}"
NPZ="$PWD/data/landmarks.npz"

if [ ! -f models/hand_landmarker.task ]; then
  bash scripts/download_hand_model.sh || true
fi

need_extract=1
if [ "${SKIP_EXTRACT:-0}" = 1 ] && [ -f "$NPZ" ]; then
  need_extract=0
fi
if [ -f "$NPZ" ] && [ "${FORCE_EXTRACT:-0}" != 1 ]; then
  echo "found $NPZ — skipping extract (set FORCE_EXTRACT=1 to redo)"
  need_extract=0
fi

if [ "$need_extract" = 1 ]; then
  if [ -z "$DATA" ]; then
    echo "Dataset not found. Need archive/asl_alphabet_train/asl_alphabet_train/A/*.jpg"
    exit 1
  fi
  echo "extracting landmarks (max_per_class=$MAX) from $DATA"
  "$PY" src/extract_landmarks.py --data "$DATA" --out "$NPZ" --max-per-class "$MAX"
fi

echo "training ensemble"
"$PY" src/train.py --npz "$NPZ" --out models/ensemble.joblib
cp -f models/ensemble.joblib models/jetson_bundle/ensemble.joblib
if [ -f models/ensemble.json ]; then
  cp -f models/ensemble.json models/jetson_bundle/ensemble.json
fi
echo "DONE: models/ensemble.joblib"

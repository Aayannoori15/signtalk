#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MAX="${MAX_PER_CLASS:-800}"

if ! find data/raw -type d -name A 2>/dev/null | grep -q .; then
  echo "No ASL image folders under data/raw (expected .../A/*.jpg)."
  echo "Run: bash scripts/download_dataset.sh"
  echo "Or unzip grassknoted/asl-alphabet so data/raw/asl_alphabet_train/A exists."
  exit 1
fi

python -c "import mediapipe" >/dev/null
[[ -f models/hand_landmarker.task ]] || bash scripts/download_hand_model.sh

python src/extract_landmarks.py --data data/raw --max-per-class "$MAX"
python src/train.py
echo "weights: $ROOT/models/ensemble.joblib"

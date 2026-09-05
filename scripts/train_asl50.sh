#!/usr/bin/env bash
# Build, train and evaluate the 50-sign ASL Signs model.
# Writes to models/asl50/ rather than models/, so the live demo model is only
# replaced deliberately once these numbers have been looked at.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_env.sh"
cd "$ROOT"
mkdir -p models/asl50

CAP="${CAP:-40}"
EPOCHS="${EPOCHS:-120}"

"$PY" src/build_asl50.py --out data/asl50_clips.npz --cap "$CAP"
"$PY" src/train_clips.py --npz data/asl50_clips.npz --out models/asl50 \
      --epochs "$EPOCHS" --skip-baseline
"$PY" src/eval_daily.py --npz data/asl50_clips.npz \
      --ckpt models/asl50/sign_gru.pt --out models/asl50/report.json

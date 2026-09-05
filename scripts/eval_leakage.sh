#!/usr/bin/env bash
# Reproduce the frame-split vs video-split gap that invalidated the original
# WLASL accuracy number. Writes models/leakage_report.json.
set -euo pipefail
source "$(dirname "$0")/_env.sh"

GLOSSES="${GLOSSES:-100}"
NPZ="${NPZ:-data/wlasl${GLOSSES}_clips.npz}"
exec "$PY" src/eval_leakage.py --npz "$NPZ" "$@"

#!/usr/bin/env bash
# Encode WLASL videos into clip-level landmark features.
#
#   bash scripts/extract_words.sh              # WLASL100 (default)
#   GLOSSES=300 bash scripts/extract_words.sh  # WLASL300
#   GLOSSES=0   bash scripts/extract_words.sh  # all 2000 glosses (slow)
set -euo pipefail
source "$(dirname "$0")/_env.sh"

GLOSSES="${GLOSSES:-100}"
WORKERS="${WORKERS:-$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1 ))}"
MAX_READ="${MAX_READ:-48}"

exec "$PY" src/extract_clips.py \
  --glosses "$GLOSSES" --workers "$WORKERS" --max-read "$MAX_READ" "$@"

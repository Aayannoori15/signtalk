#!/usr/bin/env bash
# Train the word-level models (pooled RF+MLP baseline and temporal BiGRU)
# on a video-disjoint split, and write models/metrics.json.
set -euo pipefail
source "$(dirname "$0")/_env.sh"

GLOSSES="${GLOSSES:-100}"
NPZ="${NPZ:-data/wlasl${GLOSSES}_clips.npz}"
EPOCHS="${EPOCHS:-120}"

if [ ! -f "$NPZ" ]; then
  echo "missing $NPZ — run: GLOSSES=$GLOSSES bash scripts/extract_words.sh" >&2
  exit 1
fi

exec "$PY" src/train_clips.py --npz "$NPZ" --epochs "$EPOCHS" "$@"

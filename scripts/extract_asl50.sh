#!/usr/bin/env bash
# ASL Signs -> data/asl50_clips.npz, the 50-sign everyday vocabulary.
# Resumable: Kaggle rate-limits per-file competition downloads, so this
# checkpoints to data/asl_signs/shards/ and can be re-run to continue.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_env.sh"
cd "$ROOT"
PER_SIGN="${PER_SIGN:-40}"
PER_UNKNOWN="${PER_UNKNOWN:-9}"
exec "$PY" src/asl_signs.py --out data/asl50_clips.npz \
  --per-sign "$PER_SIGN" --per-unknown "$PER_UNKNOWN" --workers 3

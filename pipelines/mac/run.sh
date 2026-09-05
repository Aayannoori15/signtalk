#!/usr/bin/env bash
# Serve the demo on http://127.0.0.1:8000 (word mode by default).
set -euo pipefail
source "$(cd "$(dirname "$0")/../.." && pwd)/scripts/_env.sh"

if [ ! -f models/sign_gru.pt ] && [ ! -f models/ensemble.joblib ]; then
  echo "no model yet. Train one first:" >&2
  echo "  word path:   bash scripts/extract_words.sh && bash scripts/train_words.sh" >&2
  echo "  letter path: bash scripts/train_letters.sh" >&2
  exit 1
fi
[ -f models/sign_gru.pt ]   || echo "note: no word model — word mode will report it as unavailable" >&2
[ -f models/ensemble.joblib ] || echo "note: no letter model — letter mode will report it as unavailable" >&2

exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port "${PORT:-8000}"

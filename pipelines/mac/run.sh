#!/usr/bin/env bash
# Serve the demo on http://127.0.0.1:8000.
set -euo pipefail
source "$(cd "$(dirname "$0")/../.." && pwd)/scripts/_env.sh"

if [ ! -f models/sign_gru.pt ]; then
  echo "no model yet. Train one first:" >&2
  echo "  bash scripts/extract_asl50.sh && bash scripts/train_asl50.sh" >&2
  exit 1
fi

exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port "${PORT:-8000}"

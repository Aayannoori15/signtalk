#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ ! -f models/ensemble.joblib ]]; then
  echo "missing models/ensemble.joblib — run: bash scripts/train_once.sh"
  exit 1
fi
export PYTHONPATH="$ROOT"
exec python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000

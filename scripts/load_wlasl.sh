#!/usr/bin/env bash
# Load Voxel51/WLASL dataset via FiftyOne HuggingFace loader and launch FiftyOne App
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${CONDA_PREFIX}/bin/python" ]; then
  PY=$(command -v python3 || command -v python)
else
  PY="${CONDA_PREFIX}/bin/python"
fi

echo "Using Python: $PY"

MAX="${MAX_SAMPLES:-0}"
TOKEN="${HF_TOKEN:-}"

ARGS=()
if [ "$MAX" -gt 0 ]; then
  ARGS+=("--max-samples" "$MAX")
fi
if [ -n "$TOKEN" ]; then
  ARGS+=("--token" "$TOKEN")
fi

if [ ${#ARGS[@]} -gt 0 ]; then
  "$PY" scripts/load_wlasl_fiftyone.py "${ARGS[@]}" "$@"
else
  "$PY" scripts/load_wlasl_fiftyone.py "$@"
fi

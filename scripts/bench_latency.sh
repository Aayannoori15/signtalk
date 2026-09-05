#!/usr/bin/env bash
# Server-side latency budget: inference, segmentation lag, Ollama composition.
# Writes models/latency_report.json.
set -euo pipefail
source "$(dirname "$0")/_env.sh"

exec "$PY" src/bench_latency.py "$@"

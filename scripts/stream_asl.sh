#!/usr/bin/env bash
# Fetch every clip for the 50-sign vocabulary in ONE request.
#
# scripts/_env.sh leaves the shell in its own directory, which has silently
# broken several launches in this project. Resolve ROOT first, source second,
# cd last — in that order — so the interpreter is chosen without moving us.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_env.sh"
cd "$ROOT"
exec "$PY" "$ROOT/src/stream_extract.py" \
  --per-unknown "${PER_UNKNOWN:-20}" --workers "${WORKERS:-4}"

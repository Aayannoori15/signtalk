#!/usr/bin/env bash
# Wait for the extractor to finish, then train. Lets the whole run — download,
# build, train, evaluate — complete unattended overnight.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
while pgrep -f "asl_signs.py" >/dev/null; do sleep 60; done
echo "extractor finished at $(date '+%H:%M') — training" >&2
exec bash "$ROOT/scripts/train_asl50.sh"

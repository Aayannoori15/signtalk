#!/usr/bin/env bash
# Reference sign animations for the demo UI -> frontend/sign_guides.json.
# Re-run whenever the deployed vocabulary changes.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/scripts/_env.sh"
exec "$PY" src/build_sign_guides.py "$@"

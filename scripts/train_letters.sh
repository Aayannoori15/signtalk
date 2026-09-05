#!/usr/bin/env bash
# Fingerspelling path (ASL Alphabet images -> 63-D frames -> RF+MLP ensemble).
# Unchanged in substance; this is the letter model the demo falls back to.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
exec bash scripts/train_once.sh "$@"

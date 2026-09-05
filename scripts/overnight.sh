#!/usr/bin/env bash
# Unattended: finish the download, train, evaluate, calibrate, and promote the
# model only if it earns it. Safe to run with nobody watching.
#
# The extraction has a deadline. Kaggle's rate limit is not under our control,
# so a run that waits indefinitely for the last few hundred clips would leave
# nothing trained by morning. At the deadline we train on whatever landed.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_env.sh"
cd "$ROOT"

DEADLINE_S="${DEADLINE_S:-16200}"   # 4.5 h of downloading, then move on
# One cap for BOTH builds. They must differ ONLY in the split, or the
# comparison in phase 5 is not protocol-matched and the promotion decision
# is meaningless. Capping the named signs while `cap_per_gloss` exempts
# `unknown` also inverts the class balance: at --cap 40 against the full
# download the reject class goes from a fifth of training to seven tenths,
# and the model answers `unknown` to everything. That is what 0 means here
# now that the download has finished: use every clip.
CAP="${CAP:-0}"
LOG=/tmp/overnight.log
say() { echo "[$(date '+%H:%M')] $*" | tee -a "$LOG"; }

say "phase 1: extraction (deadline ${DEADLINE_S}s)"
( sleep "$DEADLINE_S" && pkill -f asl_signs.py 2>/dev/null && echo "[deadline] extraction stopped" >> "$LOG" ) &
WATCHDOG=$!
"$PY" src/asl_signs.py --out data/asl50_clips.npz --per-sign 40 --per-unknown 9 --workers 3 >> "$LOG" 2>&1
kill "$WATCHDOG" 2>/dev/null
say "phase 1 done"

say "phase 2: build + train (participant-disjoint — the honest protocol)"
"$PY" src/build_asl50.py --out data/asl50_clips.npz --cap "$CAP" >> "$LOG" 2>&1
"$PY" src/train_clips.py --npz data/asl50_clips.npz --out models/asl50 \
      --epochs 120 --skip-baseline >> "$LOG" 2>&1
"$PY" src/eval_daily.py --npz data/asl50_clips.npz \
      --ckpt models/asl50/sign_gru.pt --out models/asl50/report.json >> "$LOG" 2>&1

say "phase 3: same data under the OLD protocol, for a fair comparison"
"$PY" src/build_asl50.py --out data/asl50_clipsplit.npz --cap "$CAP" --mode clip >> "$LOG" 2>&1
"$PY" src/train_clips.py --npz data/asl50_clipsplit.npz --out models/asl50_clipsplit \
      --epochs 120 --skip-baseline >> "$LOG" 2>&1
"$PY" src/eval_daily.py --npz data/asl50_clipsplit.npz \
      --ckpt models/asl50_clipsplit/sign_gru.pt --out models/asl50_clipsplit/report.json >> "$LOG" 2>&1

say "phase 4: calibrate the confidence threshold for THIS model"
"$PY" src/calibrate_conf.py --npz data/asl50_clips.npz \
      --ckpt models/asl50/sign_gru.pt --split val >> "$LOG" 2>&1

say "phase 5: promotion decision"
"$PY" scripts/promote.py >> "$LOG" 2>&1
say "overnight run complete"

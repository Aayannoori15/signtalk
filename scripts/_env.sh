# Shared interpreter resolution. Source this, do not execute it.
#
# Picks the first Python that can actually import the pipeline's dependencies,
# so a shell without the conda env activated still runs the right one.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.mplcache}"
# MediaPipe is chatty on stderr; keep it to warnings and above.
export GLOG_minloglevel="${GLOG_minloglevel:-2}"

pick_python() {
  local cands=()
  [ -n "${SIGNTALK_PYTHON:-}" ] && cands+=("$SIGNTALK_PYTHON")
  [ -n "${CONDA_PREFIX:-}" ] && cands+=("$CONDA_PREFIX/bin/python")
  cands+=("$(command -v python3 || true)" "$(command -v python || true)")
  cands+=(/opt/anaconda3/bin/python "$HOME/miniconda3/bin/python" "$HOME/anaconda3/bin/python")
  for c in "${cands[@]}"; do
    [ -x "$c" ] || continue
    if "$c" -c "import numpy, cv2, mediapipe" >/dev/null 2>&1; then
      echo "$c"; return 0
    fi
  done
  echo "no Python with numpy+opencv+mediapipe found." >&2
  echo "Activate your env, or set SIGNTALK_PYTHON=/path/to/python." >&2
  return 1
}
PY="$(pick_python)" || exit 1
echo "python: $PY"

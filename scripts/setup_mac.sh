#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "Using conda env: ${CONDA_DEFAULT_ENV:-not-activated}"
pip install numpy opencv-python scikit-learn joblib fastapi "uvicorn[standard]" websockets python-multipart tqdm
# Keep conda MediaPipe 1.x (tasks API). Only install if missing.
python -c "import mediapipe" 2>/dev/null || pip install mediapipe
bash scripts/download_hand_model.sh || echo "hand model download failed — extract will retry"
bash scripts/download_piper.sh || echo "piper download failed (DNS/network). Retry later."
echo "Mac setup done."
echo "If DNS blocks PyPI: retry on another network. Dataset is separate: bash scripts/download_dataset.sh"

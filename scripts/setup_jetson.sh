#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "Using conda env: ${CONDA_DEFAULT_ENV:-not-activated}"
pip install numpy scikit-learn joblib fastapi "uvicorn[standard]" websockets python-multipart tqdm
python -c "import cv2" 2>/dev/null || pip install opencv-python
python -c "import mediapipe" 2>/dev/null || pip install mediapipe || echo "mediapipe pip failed; web UI still works"
bash scripts/download_hand_model.sh || true
bash scripts/download_piper.sh || true
command -v aplay >/dev/null || echo "Need aplay: sudo apt install alsa-utils"

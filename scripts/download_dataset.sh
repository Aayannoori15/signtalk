#!/usr/bin/env bash
# Optional. Needs network + ~/.kaggle/kaggle.json
# Or unzip the Kaggle ASL alphabet yourself into data/raw/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/raw

if find data/raw -type d -name A | grep -q .; then
  echo "dataset already present under data/raw"
  exit 0
fi

if command -v kaggle >/dev/null 2>&1 && [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
  kaggle datasets download -d grassknoted/asl-alphabet -p data/raw --unzip
  echo "dataset in $ROOT/data/raw"
  exit 0
fi

cat <<'EOF'
kaggle CLI not configured (and kaggle is optional).

1. Open https://www.kaggle.com/datasets/grassknoted/asl-alphabet
2. Download and unzip
3. Put the train folders here so you have:
   data/raw/asl_alphabet_train/A/*.jpg
   (and B, C, … Z, del, space)

Then: bash scripts/train.sh
EOF
exit 1

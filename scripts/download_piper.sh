#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p tools/piper models

sys="$(uname -s)"
arch="$(uname -m)"
VER="2023.11.14-2"

if [[ "$sys" == "Darwin" ]]; then
  if [[ "$arch" == "arm64" ]]; then
    url="https://github.com/rhasspy/piper/releases/download/${VER}/piper_macos_aarch64.tar.gz"
  else
    url="https://github.com/rhasspy/piper/releases/download/${VER}/piper_macos_x64.tar.gz"
  fi
else
  if [[ "$arch" == "aarch64" || "$arch" == "arm64" ]]; then
    url="https://github.com/rhasspy/piper/releases/download/${VER}/piper_linux_aarch64.tar.gz"
  else
    url="https://github.com/rhasspy/piper/releases/download/${VER}/piper_linux_x86_64.tar.gz"
  fi
fi

echo "Piper: $url"
curl -L --fail -o /tmp/piper.tgz "$url"
rm -rf /tmp/piper-extract
mkdir -p /tmp/piper-extract
tar -xzf /tmp/piper.tgz -C /tmp/piper-extract
# tarball contains a piper/ directory
if [[ -d /tmp/piper-extract/piper ]]; then
  rm -rf "$ROOT/tools/piper"
  mv /tmp/piper-extract/piper "$ROOT/tools/piper"
else
  rm -rf "$ROOT/tools/piper"
  mkdir -p "$ROOT/tools/piper"
  mv /tmp/piper-extract/* "$ROOT/tools/piper/"
fi
chmod +x "$ROOT/tools/piper/piper"
if command -v file >/dev/null; then
  echo "binary: $(file "$ROOT/tools/piper/piper")"
fi

VOICE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
curl -L --fail -o models/en_US-lessac-medium.onnx "$VOICE/en_US-lessac-medium.onnx"
curl -L --fail -o models/en_US-lessac-medium.onnx.json "$VOICE/en_US-lessac-medium.onnx.json"
echo "Piper ready: $ROOT/tools/piper/piper"

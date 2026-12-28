#!/bin/bash
# birdeye installer (macOS)
# Usage: bash install.sh [--no-link]
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "python3 not found. Please install it first (recommended: brew install python@3.13)"; exit 1; }

echo "-> using $PY ($($PY -V))"
if [ ! -x ".venv/bin/python" ]; then
  "$PY" -m venv .venv
fi
echo "-> installing dependencies: numpy / Pillow / scipy / torch / transformers"
.venv/bin/pip install -q --disable-pip-version-check --upgrade pip >/dev/null 2>&1 || true
.venv/bin/pip install -q --disable-pip-version-check numpy Pillow scipy torch torchvision transformers
echo "-> installing optional non-bird filter dependency: clip (OpenAI CLIP, ~340MB weights on first use)"
.venv/bin/pip install -q --disable-pip-version-check clip || echo "  ! clip not installed; non-bird photos will not be auto-skipped"

echo "-> compiling macOS native bridge (Vision + ImageIO)"
if ! command -v swiftc >/dev/null 2>&1; then
  echo "swiftc not found. Install Xcode or Command Line Tools: xcode-select --install"
  exit 1
fi
mkdir -p bin
swiftc -O swift/VisionBridge.swift -o bin/visionbridge
echo "  ✓ bin/visionbridge"

# bin/birdeye is already in the repo; it resolves paths relative to itself, no hard-coded local paths
chmod +x bin/birdeye

if [ "$1" != "--no-link" ]; then
  TARGET=/usr/local/bin/birdeye
  if mkdir -p /usr/local/bin 2>/dev/null && ln -sf "$HERE/bin/birdeye" "$TARGET" 2>/dev/null; then
    echo "  OK: linked to $TARGET (you can now run birdeye directly)"
  else
    echo "  ! cannot write to /usr/local/bin; add $HERE/bin/birdeye to PATH manually"
  fi
fi

echo
echo "Installation complete. Try:"
echo "  birdeye scan ~/Pictures/birds -r -o ~/birds-culling --write-xmp"

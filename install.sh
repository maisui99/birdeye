#!/bin/bash
# birdeye 安装脚本（macOS）
# 用法：bash install.sh [--no-link]
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

PY=""
for c in python3.12 python3.11 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "找不到 python3，请先安装（推荐 Homebrew: brew install python@3.12）"; exit 1; }

echo "→ 使用 $PY ($($PY -V))"
if [ ! -x ".venv/bin/python" ]; then
  "$PY" -m venv .venv
fi
echo "→ 安装依赖 numpy / Pillow / scipy"
.venv/bin/pip install -q --disable-pip-version-check --upgrade pip >/dev/null 2>&1 || true
.venv/bin/pip install -q --disable-pip-version-check numpy Pillow scipy

echo "→ 编译 macOS 原生桥接程序 (Vision + ImageIO)"
if ! command -v swiftc >/dev/null 2>&1; then
  echo "找不到 swiftc。请安装 Xcode 或 Command Line Tools：xcode-select --install"
  exit 1
fi
mkdir -p bin
swiftc -O swift/VisionBridge.swift -o bin/visionbridge
echo "  ✓ bin/visionbridge"

cat > bin/birdeye <<EOF
#!/bin/bash
export PYTHONPATH="$HERE/src"
exec "$HERE/.venv/bin/python" -m birdeye "\$@"
EOF
chmod +x bin/birdeye

if [ "$1" != "--no-link" ]; then
  TARGET=/usr/local/bin/birdeye
  if mkdir -p /usr/local/bin 2>/dev/null && ln -sf "$HERE/bin/birdeye" "$TARGET" 2>/dev/null; then
    echo "  ✓ 已链接到 $TARGET（现在可以直接敲 birdeye）"
  else
    echo "  ! 无法写入 /usr/local/bin，可手动把 $HERE/bin/birdeye 加入 PATH"
  fi
fi

echo
echo "安装完成。试运行："
echo "  birdeye scan ~/Pictures/鸟类 -r -o ~/鸟类筛选 --write-xmp"

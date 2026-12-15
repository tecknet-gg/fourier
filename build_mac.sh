#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3)"
fi

if [ ! -d ".build-venv" ]; then
  "$PYTHON" -m venv ".build-venv"
fi

".build-venv/bin/python" -m pip install --upgrade pip pyinstaller >/dev/null
rm -rf build dist
".build-venv/bin/python" -m PyInstaller --noconfirm --clean --windowed --name "Fourier Odd Harmonics" fourier.py
codesign --force --deep --sign - "dist/Fourier Odd Harmonics.app"
ditto -c -k --sequesterRsrc --keepParent "dist/Fourier Odd Harmonics.app" "dist/Fourier-Odd-Harmonics-macOS.zip"
cp fourier.py "dist/fourier.py"
echo "Built dist/Fourier Odd Harmonics.app"
echo "Built dist/Fourier-Odd-Harmonics-macOS.zip"

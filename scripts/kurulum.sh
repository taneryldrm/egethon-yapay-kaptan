#!/usr/bin/env bash
# Ekip kurulumu: sanal ortam + paketler + ham AIS verisi (GitHub Release) + Claude hafızası.
#   bash scripts/kurulum.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="taneryldrm/egethon-yapay-kaptan"
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
if [ ! -d data/raw/ais ] || [ -z "$(ls -A data/raw/ais 2>/dev/null)" ]; then
  echo "Ham AIS verisi indiriliyor (~203 MB)…"
  mkdir -p data/raw
  if command -v gh >/dev/null; then
    gh release download veri-v1 -R "$REPO" -p ais_veri.zip -D data/raw --clobber
  else
    curl -L -o data/raw/ais_veri.zip "https://github.com/$REPO/releases/download/veri-v1/ais_veri.zip"
  fi
  (cd data/raw && unzip -q -o ais_veri.zip)
fi
bash scripts/hafiza_kur.sh
echo "Hazır. Görüntüleyici: .venv/bin/python run.py --serve  →  http://127.0.0.1:8765/viewer/"

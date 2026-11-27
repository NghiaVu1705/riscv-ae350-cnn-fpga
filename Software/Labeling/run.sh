#!/bin/bash
# Chạy server gán nhãn: ./run.sh [--port 8000] [--tunnel]
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[*] Dựng môi trường ảo .venv ..."
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
exec .venv/bin/python app.py "$@"

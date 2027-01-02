#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY_BIN="$(command -v python3.12 || command -v python3 || true)"
if [ -z "$PY_BIN" ]; then
  echo "Python 3.12+ is required. Install it and re-run this script."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "First-time setup: creating .venv..."
  "$PY_BIN" -m venv .venv
fi

if [ ! -f ".venv/.deps_installed_v2" ]; then
  echo "Installing lightweight GGUF tools (one-time)..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.deps_installed_v2
fi

exec .venv/bin/python simple_gui.py

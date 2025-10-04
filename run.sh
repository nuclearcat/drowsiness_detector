#!/usr/bin/env bash
set -euo pipefail

VENV_DIR=".venv"
VENV_BIN="$VENV_DIR/bin/activate"

if [[ ! -d "$VENV_DIR" ]]; then
    python3 -m venv "$VENV_DIR"
    source "$VENV_BIN"
    if [[ -f "requirements.txt" ]]; then
        pip install --upgrade pip
        pip install -r requirements.txt
    else
        echo "requirements.txt not found; skipping dependency installation" >&2
    fi
else
    source "$VENV_BIN"
fi

exec python sleep_detector.py --eye-min-width-ratio 0.12 --eye-min-height-ratio 0.08 --sleep-threshold 15 "$@"
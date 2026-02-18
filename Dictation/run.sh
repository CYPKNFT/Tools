#!/bin/bash
# Activate venv and launch dictation.
# Usage: ./run.sh [model]
# Models: tiny | base (default) | small | medium | large

DIR="$(cd "$(dirname "$0")" && pwd)"
source "$DIR/venv/bin/activate"
python3 "$DIR/dictate.py" "${1:-base}"

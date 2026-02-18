#!/bin/bash
# Start the dictation daemon (model stays loaded, hotkey active).
# Usage: ./run_daemon.sh [model]
# Models: tiny | base (default) | small | medium | large

DIR="$(cd "$(dirname "$0")" && pwd)"
export DICTATION_MODEL="${1:-base}"
exec "$DIR/venv/bin/python3" "$DIR/dictate_daemon.py"

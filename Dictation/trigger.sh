#!/bin/bash
# Poke the dictation daemon via Unix socket.
# Use this with external hotkey tools (Hammerspoon, skhd, Shortcuts, etc.)
# if pynput's built-in hotkey doesn't work for you.

python3 -c "
import socket, sys
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect('/tmp/dictate.sock')
    s.close()
except Exception:
    sys.exit(1)
" 2>/dev/null || echo "[dictation] Daemon not running. Start with: ./run_daemon.sh"

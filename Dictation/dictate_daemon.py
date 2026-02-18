#!/usr/bin/env python3
"""
Background dictation daemon.

Keeps Whisper model hot in memory via MLX (Apple Silicon GPU).
Trigger via global hotkey (Right Shift + /) or Unix socket (/tmp/dictate.sock).
Transcribed text is pasted into the active field and Enter is pressed.
Press hotkey again while recording to cancel.

Env vars:
  DICTATION_MODEL        tiny | base (default) | small | medium | large
  DICTATION_SILENCE_THR  Silence threshold (default 500)
  DICTATION_SILENCE_SEC  Seconds of silence before stop (default 1.0)
"""

import os
import signal
import socket
import subprocess
import sys
import threading
import time

import mlx_whisper
import numpy as np
import pyaudio

# ── Configuration ───────────────────────────────────────────────

MODEL       = os.environ.get("DICTATION_MODEL", "base")
RATE        = 16_000
CHANNELS    = 1
CHUNK       = 1024
SILENCE_THR = int(os.environ.get("DICTATION_SILENCE_THR", "500"))
SILENCE_SEC = float(os.environ.get("DICTATION_SILENCE_SEC", "1.0"))
SOCK_PATH   = "/tmp/dictate.sock"
PID_PATH    = "/tmp/dictate.pid"

MLX_MODELS = {
    "tiny":   "mlx-community/whisper-tiny",
    "base":   "mlx-community/whisper-base-mlx",
    "small":  "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large":  "mlx-community/whisper-large-v3-mlx",
}

HALLUCINATIONS = frozenset({
    "", ".", "...", "you", "You",
    "Thank you.", "Thanks for watching!",
    "Thank you for watching!",
})

# ── Audio feedback ──────────────────────────────────────────────

def _play(name):
    subprocess.Popen(
        ["afplay", f"/System/Library/Sounds/{name}.aiff"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

def snd_start():  _play("Tink")
def snd_done():   _play("Pop")
def snd_cancel(): _play("Morse")
def snd_error():  _play("Basso")

# ── Daemon ──────────────────────────────────────────────────────

class Daemon:
    def __init__(self):
        self._repo   = MLX_MODELS.get(MODEL, MODEL)
        self._pa     = None
        self._state  = "idle"
        self._cancel = threading.Event()
        self._lock   = threading.Lock()

    @staticmethod
    def _log(msg):
        print(f"[dictation] {msg}", flush=True)

    def load(self):
        self._log(f"Loading model '{MODEL}' ({self._repo})…")
        mlx_whisper.transcribe(
            np.zeros(RATE, dtype=np.float32),
            path_or_hf_repo=self._repo,
            language="en",
        )
        self._pa = pyaudio.PyAudio()
        self._log("Model loaded — ready.")

    # — audio pipeline —

    def _record(self):
        stream = self._pa.open(
            format=pyaudio.paInt16, channels=CHANNELS,
            rate=RATE, input=True, frames_per_buffer=CHUNK,
        )
        frames, silent_chunks, heard = [], 0, False
        limit = int(SILENCE_SEC * RATE / CHUNK)

        try:
            while not self._cancel.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                except OSError:
                    continue
                loud = np.abs(np.frombuffer(data, dtype=np.int16)).mean() >= SILENCE_THR
                if loud:
                    silent_chunks = 0
                    heard = True
                    frames.append(data)
                elif heard:
                    silent_chunks += 1
                    frames.append(data)
                    if silent_chunks >= limit:
                        break
        finally:
            stream.stop_stream()
            stream.close()

        if self._cancel.is_set():
            return None
        return frames if heard else None

    def _transcribe(self, frames):
        audio = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=self._repo,
            language="en", condition_on_previous_text=False,
        )
        return result["text"].strip()

    @staticmethod
    def _type_and_send(text):
        subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE).communicate(text.encode("utf-8"))
        time.sleep(0.05)
        subprocess.run(["osascript", "-e",
            'tell application "System Events" to keystroke "v" using command down\n'
            'delay 0.05\n'
            'tell application "System Events" to keystroke return'])

    # — trigger —

    def trigger(self):
        with self._lock:
            if self._state == "recording":
                self._cancel.set()
                snd_cancel()
                return
            if self._state != "idle":
                return
            self._state = "recording"
            self._cancel.clear()
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _pipeline(self):
        try:
            snd_start()
            t0 = time.perf_counter()
            frames = self._record()

            if frames is None:
                with self._lock:
                    self._state = "idle"
                return

            with self._lock:
                self._state = "transcribing"
            text = self._transcribe(frames)

            if text and text not in HALLUCINATIONS:
                self._type_and_send(text)
                snd_done()
                self._log(f"Sent: {text} ({time.perf_counter()-t0:.1f}s)")
            else:
                snd_cancel()
        except Exception as e:
            snd_error()
            self._log(f"Error: {e}")
        finally:
            with self._lock:
                self._state = "idle"

    # — listeners —

    def _socket_server(self):
        if os.path.exists(SOCK_PATH):
            os.unlink(SOCK_PATH)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(SOCK_PATH)
        srv.listen(1)
        while True:
            conn, _ = srv.accept()
            conn.close()
            self.trigger()

    def _hotkey_listener(self):
        try:
            from pynput import keyboard
        except ImportError:
            self._log("pynput not installed — hotkey disabled (socket still works)")
            threading.Event().wait()
            return

        rshift = False

        def on_press(key):
            nonlocal rshift
            if key == keyboard.Key.shift_r:
                rshift = True
            elif rshift and getattr(key, "char", None) == "/":
                self.trigger()

        def on_release(key):
            nonlocal rshift
            if key == keyboard.Key.shift_r:
                rshift = False

        try:
            with keyboard.Listener(on_press=on_press, on_release=on_release) as li:
                self._log("Hotkey: Right Shift + /")
                li.join()
        except Exception as e:
            self._log(f"Hotkey failed ({e}) — socket still works")
            threading.Event().wait()

    def run(self):
        self.load()
        subprocess.Popen(["osascript", "-e",
            'display notification "Right Shift + / to dictate" with title "Dictation Ready"'])
        threading.Thread(target=self._socket_server, daemon=True).start()
        self._hotkey_listener()

# ── Entry ───────────────────────────────────────────────────────

def _kill_old():
    if os.path.exists(PID_PATH):
        try:
            old = int(open(PID_PATH).read().strip())
            os.kill(old, signal.SIGTERM)
            time.sleep(0.5)
            try: os.kill(old, signal.SIGKILL)
            except ProcessLookupError: pass
        except (ValueError, ProcessLookupError, PermissionError):
            pass
        os.unlink(PID_PATH)
    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)

def _cleanup(*_):
    for p in (SOCK_PATH, PID_PATH):
        try: os.unlink(p)
        except FileNotFoundError: pass
    sys.exit(0)

if __name__ == "__main__":
    _kill_old()
    with open(PID_PATH, "w") as f:
        f.write(str(os.getpid()))
    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)
    Daemon().run()

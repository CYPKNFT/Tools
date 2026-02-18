#!/usr/bin/env python3
"""
Offline speech-to-text dictation using mlx-whisper.
Runs entirely on-device via Apple Silicon GPU — no network calls after initial model download.

Dependencies: mlx-whisper, pyaudio, numpy
System deps:  portaudio (via brew)
"""

import os
import sys
import subprocess

import numpy as np
import pyaudio
import mlx_whisper

# --- Configuration ---

RATE = 16000            # Whisper expects 16kHz audio
CHANNELS = 1            # Mono input
CHUNK = 1024            # Frames per buffer read
FORMAT = pyaudio.paInt16

SILENCE_THRESHOLD = 500  # Mean amplitude below this = silence
SILENCE_SECONDS = 1.0    # Silence duration that triggers transcription

MLX_MODELS = {
    "tiny":   "mlx-community/whisper-tiny",
    "base":   "mlx-community/whisper-base-mlx",
    "small":  "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large":  "mlx-community/whisper-large-v3-mlx",
}

# Whisper sometimes hallucinates these on near-silent input
HALLUCINATION_FILTER = {"", ".", "...", "you", "Thank you.", "Thanks for watching!"}


def warm_model(model_repo):
    print(f"Loading Whisper model '{model_repo}'...")
    silence = np.zeros(RATE, dtype=np.float32)
    mlx_whisper.transcribe(silence, path_or_hf_repo=model_repo, language="en")
    print("Model loaded.\n")


def is_silent(chunk, threshold=SILENCE_THRESHOLD):
    return np.abs(chunk).mean() < threshold


def record_until_silence(stream):
    """Record from mic until speech is followed by SILENCE_SECONDS of quiet."""
    frames = []
    silent_chunks = 0
    silence_limit = int(SILENCE_SECONDS * RATE / CHUNK)
    heard_speech = False

    while True:
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
        except OSError:
            continue

        audio = np.frombuffer(data, dtype=np.int16)

        if is_silent(audio):
            silent_chunks += 1
            if heard_speech:
                frames.append(data)
                if silent_chunks >= silence_limit:
                    break
        else:
            silent_chunks = 0
            heard_speech = True
            frames.append(data)

    return frames, heard_speech


def transcribe(model_repo, frames):
    """Convert frames to float32 numpy array and run mlx-whisper."""
    audio = np.frombuffer(b"".join(frames), dtype=np.int16)
    audio = audio.astype(np.float32) / 32768.0
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_repo,
        language="en",
        condition_on_previous_text=False,
    )
    return result["text"].strip()


def clipboard_copy(text):
    """Copy text to macOS clipboard via pbcopy."""
    proc = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE)
    proc.communicate(text.encode("utf-8"))
    return proc.returncode == 0


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "base"
    model_repo = MLX_MODELS.get(model_name, model_name)
    warm_model(model_repo)

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    print("=" * 50)
    print("  OFFLINE DICTATION (mlx-whisper)")
    print("=" * 50)
    print(f"  Model: {model_name} ({model_repo})")
    print()
    print("  HOW IT WORKS:")
    print("  1. Speak into your mic")
    print("  2. Stop talking — after 1s of silence,")
    print("     it automatically transcribes what you said")
    print("  3. Text is printed and copied to clipboard")
    print("  4. Then it listens again — just start talking")
    print()
    print("  Press Ctrl+C to quit.")
    print("=" * 50)
    print()

    try:
        while True:
            print("Listening... (speak now)")
            frames, heard_speech = record_until_silence(stream)

            if not heard_speech:
                continue

            print("Transcribing...")
            text = transcribe(model_repo, frames)

            if text and text not in HALLUCINATION_FILTER:
                print(f"\n>>> {text}\n")
                if clipboard_copy(text):
                    print("(Copied to clipboard)\n")
            else:
                print("(No speech detected)\n")

    except KeyboardInterrupt:
        print("\n\nStopping...")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    main()

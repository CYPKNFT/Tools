# Offline Dictation

Local speech-to-text using [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on Apple Silicon. After the one-time model download, everything runs on-device via Metal GPU. No data leaves your machine.

## Architecture

```
dictate.py          — Terminal mode: mic → Whisper → clipboard
dictate_daemon.py   — Daemon mode:  hotkey → mic → Whisper → type into active field
run.sh              — Terminal mode launcher
run_daemon.sh       — Daemon mode launcher
trigger.sh          — Poke daemon via Unix socket (for external hotkey tools)
venv/               — Isolated Python environment (not committed)
```

### Daemon pipeline

1. Model loads once on startup via MLX (Apple Silicon GPU) and stays in memory
2. **Ctrl+Option+D** triggers recording (or socket trigger)
3. You hear a "Tink" sound — speak now
4. Stop talking — 1s of silence auto-stops recording
5. Leading silence is trimmed, audio is passed directly as a numpy array (no temp files)
6. mlx-whisper transcribes on Metal GPU
7. Text is pasted directly into the active text field (clipboard + Cmd+V)
8. You hear a "Pop" sound — done
9. Press **Ctrl+Option+D** again while recording to cancel

## Dependencies

| Dependency | Type | Purpose |
|---|---|---|
| `portaudio` | System (brew) | C library for mic access |
| `mlx-whisper` | Python | Speech recognition (Apple Silicon GPU) |
| `mlx` | Python | Apple ML framework (pulled by mlx-whisper) |
| `pyaudio` | Python | Python bindings for portaudio |
| `numpy` | Python | Audio buffer operations |
| `pynput` | Python | Global hotkey listener (daemon mode) |

## Install

```bash
brew install portaudio
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Usage

### Daemon mode (recommended)

```bash
./run_daemon.sh            # base model (default)
./run_daemon.sh tiny       # faster, slightly less accurate
```

Then press **Ctrl+Option+D** anywhere to dictate. Text types directly into whatever field has focus.

### Terminal mode

```bash
./run.sh                   # base model
./run.sh small             # larger model
```

Runs in the terminal — text goes to clipboard only.

### Socket trigger (alternative hotkey tools)

If pynput's hotkey doesn't work (permissions issues, etc.), the daemon also listens on a Unix socket:

```bash
./trigger.sh
```

Wire this up with **Hammerspoon**, **skhd**, or **macOS Shortcuts**:

**Hammerspoon** (`~/.hammerspoon/init.lua`):
```lua
hs.hotkey.bind({"ctrl", "alt"}, "d", function()
    hs.execute("/path/to/Tools/dictation/trigger.sh")
end)
```

**skhd** (`~/.skhdrc`):
```
ctrl + alt - d : /path/to/Tools/dictation/trigger.sh
```

### Available models

| Model | HuggingFace repo | Speed | Notes |
|---|---|---|---|
| `tiny` | `mlx-community/whisper-tiny` | Fastest | Good for short dictation |
| `base` | `mlx-community/whisper-base` | Fast | Good balance (default) |
| `small` | `mlx-community/whisper-small` | Medium | Better accuracy |
| `medium` | `mlx-community/whisper-medium` | Slow | High accuracy |
| `large` | `mlx-community/whisper-large-v3` | Slowest | Best accuracy |

Models are downloaded once from HuggingFace on first use and cached locally.

## macOS Permissions

The daemon needs these permissions in **System Settings > Privacy & Security**:

| Permission | Why |
|---|---|
| **Input Monitoring** | pynput needs to see the hotkey |
| **Accessibility** | Simulating Cmd+V to paste text |
| **Microphone** | Recording audio |

Grant these to your **Terminal app** (or whatever app runs the daemon).

## Configuration

Environment variables (set before launching or export in your shell):

| Variable | Default | Effect |
|---|---|---|
| `DICTATION_MODEL` | `base` | Whisper model name |
| `DICTATION_SILENCE_THR` | `500` | Lower = more sensitive to quiet speech |
| `DICTATION_SILENCE_SEC` | `1.0` | Seconds of silence before transcription triggers |

## Troubleshooting

**Hotkey not working:**
- Grant Input Monitoring + Accessibility to your terminal app in System Settings
- Restart the daemon after granting permissions

**No mic input:**
```bash
osascript -e "set volume input volume 100"
```

**Wrong input device (e.g. BlackHole intercepting):**
```bash
brew install switchaudio-osx
SwitchAudioSource -t input -s "MacBook Pro Microphone"
```

**Whisper hallucinates on silence:** The script filters known hallucinations. Add more to `HALLUCINATIONS` in `dictate_daemon.py` if needed.

**Text not typing:** Make sure your cursor is in a text field when the transcription finishes. The text is also on your clipboard — you can always Cmd+V manually.

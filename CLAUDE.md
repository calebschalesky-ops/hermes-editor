# hermes-editor: instructions for Claude

An AI video editor: raw footage + a plain-words brief in, a finished video and captioned shorts out.
It never posts anything (tests/test_safety.py enforces that). See README.md for how it works.

## Mac setup (Apple Silicon, the main machine)

```bash
brew install uv git ffmpeg-full   # ffmpeg-full: has libass, which burns in captions
cd ~/Code/hermes-editor
uv sync                           # Python 3.12 venv in .venv, mlx-whisper, pytest
uv run pytest -q                  # all tests should pass
```

Run it with `uv run`:
```bash
uv run python -m hermes_editor path/to/clips --brief "..." [--brand path/to/brand.json] [--shorts 2]
uv run python -m hermes_editor.web --brand path/to/brand.json   # local page at http://127.0.0.1:8640
```

What is different on a Mac (all automatic):
- **ffmpeg**: Homebrew's plain `ffmpeg` has no libass, so the `subtitles` filter is missing and
  captions fail. `ffmpeg-full` is keg-only (not on the PATH); `hermes_editor/__init__.py` puts
  `/opt/homebrew/opt/ffmpeg-full/bin` first on the PATH when it exists. `HERMES_FFMPEG_DIR` overrides.
- **Encoder**: `render.video_encoder_args()` picks Apple's hardware encoder `h264_videotoolbox`
  (`-b:v 10M -maxrate 12M`; VideoToolbox has no CRF). `HERMES_ENCODER=videotoolbox-hevc` gives
  HEVC tagged `hvc1` (plays in QuickTime and Instagram); `HERMES_ENCODER=x264` forces software.
  Other platforms default to libx264 CRF 18, as before.
- **Captions/transcription**: `analyze.transcribe()` uses mlx-whisper on Apple Silicon (Mac GPU),
  default model `mlx-community/whisper-small.en-mlx` (~0.5 GB, downloaded on first run into
  `~/.cache/huggingface`). Small keeps the fanless MacBook Air cool; for harder audio set
  `HERMES_WHISPER_MODEL=mlx-community/whisper-large-v3-turbo`. Windows/Linux keep faster-whisper
  (CUDA, else CPU). `HERMES_TRANSCRIBER=faster-whisper` forces that path.
- **Fanless Mac**: one edit at a time; no long background batches.

## Windows / Linux

`pip install -r requirements.txt` (platform markers pick faster-whisper), ffmpeg with libass on the
PATH, then `python -m hermes_editor ...`.

## Rules
- Dependencies live in `pyproject.toml` (uv); keep `requirements.txt` in step for the Windows pip setup.
- Never add code that uploads, posts or signs in anywhere.
- `.env` and `.venv/` are git-ignored; never commit keys.

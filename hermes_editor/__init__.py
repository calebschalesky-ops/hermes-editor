"""Hermes: an AI video editor for your own footage. Its only outputs are files on disk."""
import os
import sys
from pathlib import Path

__version__ = "0.1.0"

# Homebrew's plain `ffmpeg` is built without libass, so it cannot burn captions. Its `ffmpeg-full`
# formula can, but is keg-only (not on the PATH). When it is installed, put it first so every
# ffmpeg/ffprobe call in the package uses it. HERMES_FFMPEG_DIR points somewhere else instead.
if sys.platform == "darwin":
    for _d in (os.environ.get("HERMES_FFMPEG_DIR"), "/opt/homebrew/opt/ffmpeg-full/bin",
               "/usr/local/opt/ffmpeg-full/bin"):
        if _d and (Path(_d) / "ffmpeg").is_file():
            os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")
            break

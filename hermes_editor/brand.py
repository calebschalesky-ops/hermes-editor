"""A brand profile: how every video from one business should look and sound.

    python -m hermes_editor CLIPS --brand path/to/brand.json --brief "..."

brand.json lives next to its fonts, logo and music; relative paths in it are read
from that folder. Every field is optional; a missing field keeps Hermes's default.

{
  "name": "Acme Studio",
  "font": "Montserrat ExtraBold",     caption + overlay font family (as the .ttf names it)
  "fonts_dir": "fonts",               folder of .ttf/.otf files shipped with the brand
  "caption_color": "#FFFFFF",
  "highlight_color": "#5a828f",       the word being spoken lights up in this colour ("" = off)
  "outline_color": "#000000",
  "uppercase": true,
  "letter_spacing": 2,                extra space between letters, in pixels at 1080 wide
  "caption_scale": 1.0,
  "overlay_box_color": "#727f5f",     box behind on-screen text overlays
  "overlay_text_color": "#FFFFFF",
  "logo": "logo-white.png",           end card logo (and the default for --logo)
  "end_card": {"title": "...", "subtitle": "...", "seconds": 2.5,
               "background": "#000000", "title_color": "#FFFFFF",
               "subtitle_color": "#dae2ac", "rule_color": "#5a828f", "font_file": "fonts/x.ttf"},
  "music_dir": "music",               tracks the editor may choose from
  "music_db": -16,                    music level under speech (ducks further while someone talks)
  "names": "Acme, Jo",                proper nouns for the transcriber
  "house_style": "plain-words rules the editor always follows unless the brief overrides them"
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

AUDIO_EXT = {".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg"}
FONT_EXT = {".ttf", ".otf"}


@dataclass
class Brand:
    name: str = ""
    font: str = "Arial"
    fonts_dir: Path | None = None
    caption_color: str = "#FFFFFF"
    highlight_color: str = ""
    outline_color: str = "#000000"
    uppercase: bool = False
    letter_spacing: float = 0.0
    caption_scale: float = 1.0
    overlay_box_color: str = "#000000"
    overlay_text_color: str = "#FFFFFF"
    logo: Path | None = None
    end_card: dict = field(default_factory=dict)
    music_dir: Path | None = None
    music_db: float = -16.0
    names: str = ""
    house_style: str = ""

    def font_files(self) -> list[Path]:
        if not self.fonts_dir or not self.fonts_dir.is_dir():
            return []
        return sorted(p for p in self.fonts_dir.iterdir() if p.suffix.lower() in FONT_EXT)

    def tracks(self) -> list[str]:
        if not self.music_dir or not self.music_dir.is_dir():
            return []
        return sorted(p.name for p in self.music_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)

    def track_path(self, name: str) -> Path | None:
        if not name or not self.music_dir:
            return None
        p = self.music_dir / name
        return p if p.is_file() else None


DEFAULT = Brand()


def load(path: str | Path | None) -> Brand:
    if not path:
        return Brand()
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent

    def rel(v):
        return (base / v).resolve() if v else None

    ec = dict(d.get("end_card") or {})
    if ec.get("font_file"):
        ec["font_file"] = str(rel(ec["font_file"]))
    return Brand(
        name=str(d.get("name", "")),
        font=str(d.get("font", "Arial")),
        fonts_dir=rel(d.get("fonts_dir")),
        caption_color=d.get("caption_color", "#FFFFFF"),
        highlight_color=d.get("highlight_color", ""),
        outline_color=d.get("outline_color", "#000000"),
        uppercase=bool(d.get("uppercase", False)),
        letter_spacing=float(d.get("letter_spacing", 0)),
        caption_scale=float(d.get("caption_scale", 1.0)),
        overlay_box_color=d.get("overlay_box_color", "#000000"),
        overlay_text_color=d.get("overlay_text_color", "#FFFFFF"),
        logo=rel(d.get("logo")),
        end_card=ec,
        music_dir=rel(d.get("music_dir")),
        music_db=float(d.get("music_db", -16)),
        names=str(d.get("names", "")),
        house_style=str(d.get("house_style", "")),
    )


def rgb(hex_: str) -> tuple[int, int, int]:
    h = hex_.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"not a hex colour: {hex_!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def ass_colour(hex_: str, alpha: int = 0) -> str:
    """#RRGGBB -> ASS &HAABBGGRR (alpha 0 = opaque)."""
    r, g, b = rgb(hex_)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"

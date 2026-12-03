import json

from hermes_editor import brand as B
from hermes_editor import edl as E
from hermes_editor import render as R


def test_ass_colour_is_bgr():
    assert B.ass_colour("#5a828f") == "&H008F825A"


def test_load_resolves_paths(tmp_path):
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts" / "X.ttf").write_bytes(b"")
    (tmp_path / "brand.json").write_text(json.dumps({"font": "X", "fonts_dir": "fonts", "uppercase": True}))
    b = B.load(tmp_path / "brand.json")
    assert b.uppercase and [f.name for f in b.font_files()] == ["X.ttf"]


def test_highlight_lights_each_word_in_turn():
    cue = {"s": 0.0, "e": 1.5, "text": "fly high", "ws": [(0.0, 0.5), (0.7, 1.2)]}
    out = R.ass([cue], 1080, 1920, B.Brand(highlight_color="#dae2ac", uppercase=True))
    events = [l for l in out.splitlines() if l.startswith("Dialogue: 0")]
    assert len(events) == 2
    assert "{\\c&HACE2DA&\\fscx112\\fscy112}FLY{\\c&HFFFFFF&\\fscx100\\fscy100} HIGH" in events[0]
    assert "FLY {\\c&HACE2DA&\\fscx112\\fscy112}HIGH" in events[1]


def test_overlay_lands_on_output_timeline():
    pieces = [R.Piece("a.mp4", 2.0, 4.0, True), R.Piece("b.mp4", 10.0, 13.0, True)]
    ov = [E.Overlay("b.mp4", 11.0, 1.5, "FIRST CATCH EVER"), E.Overlay("c.mp4", 1.0, 1.0, "gone")]
    assert R.place_overlays(ov, pieces) == [(3.0, 4.5, "FIRST CATCH EVER")]


def test_edl_round_trips_overlays_and_music():
    d = {"cuts": [{"clip": "a.mp4", "in": 0, "out": 3}], "music": "upbeat.mp3",
         "overlays": [{"clip": "a.mp4", "at": 1, "seconds": 2, "text": "SOAR"}]}
    e = E.from_dict(d, {"a.mp4": 5.0})
    assert e.music == "upbeat.mp3" and e.overlays[0].text == "SOAR"
    assert E.from_dict(e.to_dict(), {"a.mp4": 5.0}).overlays == e.overlays

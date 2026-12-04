"""EDL -> finished files, with ffmpeg.

One filter graph and one encode per output: every piece is trimmed from the
source, colour and exposure matched to the other clips, scaled onto the canvas
and joined with a concat filter (no concat-by-copy, which clicks at AAC joins).
Loudness is two-pass loudnorm to the EDL target (-14 LUFS by default): pass 1
measures the exact signal pass 2 will receive. Captions are transcribed from the
rendered master's own audio, so they cannot drift across joins, then burned in
from an ASS file declared at the real frame size and also saved as .srt.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import brand as B
from . import edl as E

FPS = 30


def _has_encoder(name: str) -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return f" {name} " in r.stdout


def video_encoder_args() -> list[str]:
    """Video encode settings. HERMES_ENCODER picks one: "videotoolbox" (Apple hardware H.264),
    "videotoolbox-hevc" (Apple hardware HEVC, tagged hvc1 so QuickTime and phone apps play it) or
    "x264" (software). "auto", the default, uses VideoToolbox H.264 on a Mac whose ffmpeg has it,
    otherwise x264. The hardware encoder is fast and keeps a fanless Mac cool; it has no CRF,
    so it is rate-controlled with a target bitrate under the same 12M cap as x264."""
    choice = os.environ.get("HERMES_ENCODER", "auto").lower()
    if choice == "auto":
        choice = "videotoolbox" if sys.platform == "darwin" and _has_encoder("h264_videotoolbox") else "x264"
    if choice == "videotoolbox-hevc":
        v = ["-c:v", "hevc_videotoolbox", "-b:v", "8M", "-maxrate", "12M", "-bufsize", "24M", "-tag:v", "hvc1"]
    elif choice == "videotoolbox":
        v = ["-c:v", "h264_videotoolbox", "-b:v", "10M", "-maxrate", "12M", "-bufsize", "24M", "-profile:v", "high"]
    else:
        # The bitrate cap keeps busy footage a sane size: uncapped CRF 18 made 287 MB from 50 s of 1080p animation.
        v = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "12M", "-bufsize", "24M"]
    return [*v, "-pix_fmt", "yuv420p", "-r", str(FPS)]


ENC_V = video_encoder_args()
ENC_A = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
Q = ["-hide_banner", "-nostats", "-y"]


@dataclass
class Piece:
    clip: str
    a: float
    b: float
    join_before: bool  # True when this piece starts a new clip (a real edit), not a pause trim


# ---- pure planning (tested offline) ---------------------------------------------------

def pieces_for(cut: E.Cut, silences: list[list[float]]) -> list[tuple[float, float]]:
    """Source ranges for one cut, with every internal pause longer than the pace
    allows shortened to that cap (half kept on each side, so no word is clipped)."""
    cap = E.PAUSE_CAP[cut.pace]
    ranges, start = [], cut.in_s
    for s0, s1 in silences:
        s0, s1 = max(s0, cut.in_s), min(s1, cut.out_s)
        if s1 - s0 <= cap or s0 <= cut.in_s + 0.01 or s1 >= cut.out_s - 0.01:
            continue
        ranges.append((start, s0 + cap / 2))
        start = s1 - cap / 2
    ranges.append((start, cut.out_s))
    return [(round(a, 3), round(b, 3)) for a, b in ranges if b - a > 0.05]


def plan_pieces(cuts: list[E.Cut], inv: dict) -> list[Piece]:
    sil = {c["id"]: c["silences"] for c in inv["clips"]}
    out = []
    for cut in cuts:
        for i, (a, b) in enumerate(pieces_for(cut, sil[cut.clip])):
            out.append(Piece(cut.clip, a, b, i == 0))
    return out


def grade(clip: dict, ref: dict) -> str:
    """Exposure by gamma (never an additive lift) and a small chroma shift toward the
    other clips: 80% of the way to the median, capped at +-12 luma / +-3 chroma."""
    parts = []
    y = clip.get("luma")
    if y is not None and ref.get("luma") is not None:
        d = max(-12.0, min(12.0, 0.8 * (ref["luma"] - y)))
        yn = min(max((y - 16) / 219, 0.02), 0.98)
        yt = min(max((y + d - 16) / 219, 0.02), 0.98)
        g = math.log(yn) / math.log(yt)
        if abs(g - 1) > 0.01:
            parts.append(f"eq=gamma={g:.3f}")
    du = dv = 0
    if clip.get("u") is not None and ref.get("u") is not None:
        du = round(max(-3, min(3, 0.8 * (ref["u"] - clip["u"]))))
        dv = round(max(-3, min(3, 0.8 * (ref["v"] - clip["v"]))))
    if du or dv:
        parts.append(f"lutyuv=u=val{du:+d}:v=val{dv:+d}")
    return ",".join(parts)


def reference(clips: list[dict]) -> dict:
    def med(k):
        vals = [c[k] for c in clips if c.get(k) is not None]
        return statistics.median(vals) if vals else None
    return {"luma": med("luma"), "u": med("u"), "v": med("v")}


def canvas_for(clips: list[dict]) -> tuple[int, int]:
    sizes = {(c["width"], c["height"]) for c in clips}
    if len(sizes) == 1:
        w, h = sizes.pop()
        return w - w % 2, h - h % 2
    portrait = sum(c["height"] > c["width"] for c in clips) > len(clips) / 2
    return (1080, 1920) if portrait else (1920, 1080)


def same_shape(clip: dict, canvas: tuple[int, int]) -> bool:
    """True when the clip has the canvas's aspect ratio (within 1%), so it scales with no bars."""
    W, H = canvas
    w, h = clip.get("width"), clip.get("height")
    return not (w and h) or abs(w * H - h * W) <= 0.01 * w * H


def fit_chain(i: int, canvas: tuple[int, int], fill: bool, same: bool) -> str:
    """Scale piece i's (graded, denoised) video onto the canvas. Fill crops to the canvas;
    otherwise a same-shape clip just scales, and a different-shape clip sits full-height (or
    full-width) over a blurred, darkened copy of itself instead of black bars."""
    W, H = canvas
    if fill:
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},unsharp=5:5:0.7:5:5:0"
    if same:
        return (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
                "unsharp=5:5:0.7:5:5:0")
    return (f"split[bg{i}][fg{i}];"
            f"[bg{i}]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"boxblur=40:2,eq=brightness=-0.25[bb{i}];"
            f"[fg{i}]scale={W}:{H}:force_original_aspect_ratio=decrease,unsharp=5:5:0.7:5:5:0[ff{i}];"
            f"[bb{i}][ff{i}]overlay=(W-w)/2:(H-h)/2")


def build_graph(pieces: list[Piece], by_id: dict, ref: dict, canvas: tuple[int, int], fill: bool,
                end_png: str | None, end_s: float, video: bool = True,
                loud: str = "", gain_db: float = 0.0, music: str | None = None,
                music_db: float = -16.0, speech: bool = True) -> tuple[list[str], str]:
    """Return (ffmpeg input args, filter_complex). Outputs are [vout] and [aout].
    Pieces from clips with no audio track get a silent input of the same length."""
    W, H = canvas
    args, chains, labels = [], [], []
    for i, p in enumerate(pieces):
        args += ["-ss", f"{p.a:.3f}", "-t", f"{p.b - p.a:.3f}", "-i", by_id[p.clip]["path"]]
    n_in = len(pieces)
    for i, p in enumerate(pieces):
        d = p.b - p.a
        if by_id[p.clip].get("has_audio", True):
            fade = min(0.015, d / 4)
            chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,highpass=f=80,"
                          f"equalizer=f=250:t=q:w=1:g=-1.5,equalizer=f=2800:t=q:w=1:g=2.5,"
                          f"afade=t=in:d={fade:.3f},afade=t=out:st={d - fade:.3f}:d={fade:.3f},"
                          f"atrim=0:{d:.3f},asetpts=PTS-STARTPTS[a{i}]")
        else:
            args += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            chains.append(f"[{n_in}:a]aformat=channel_layouts=stereo,atrim=0:{d:.3f},asetpts=PTS-STARTPTS[a{i}]")
            n_in += 1
        if video:
            g = grade(by_id[p.clip], ref)
            fit = fit_chain(i, canvas, fill, same_shape(by_id[p.clip], canvas))
            chains.append(f"[{i}:v]{g + ',' if g else ''}hqdn3d=0.8:0.6:0:0,{fit},"
                          f"setsar=1,fps={FPS},format=yuv420p,trim=0:{d:.3f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(i)
    n = len(pieces)
    if end_png:
        args += ["-loop", "1", "-t", f"{end_s:.3f}", "-i", end_png,
                 "-f", "lavfi", "-t", f"{end_s:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        chains.append(f"[{n_in + 1}:a]aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{n}]")
        if video:
            chains.append(f"[{n_in}:v]scale={W}:{H},setsar=1,fps={FPS},format=yuv420p,"
                          f"fade=t=in:st=0:d=0.4,setpts=PTS-STARTPTS[v{n}]")
        labels.append(n)
    vox = "vox" if music else "acat"
    if video:
        ins = "".join(f"[v{i}][a{i}]" for i in labels)
        chains.append(f"{ins}concat=n={len(labels)}:v=1:a=1[vout][{vox}]")
    else:
        ins = "".join(f"[a{i}]" for i in labels)
        chains.append(f"{ins}concat=n={len(labels)}:v=0:a=1[{vox}]")
    if music:
        chains += music_chains(args, music, sum(p.b - p.a for p in pieces) + end_s, music_db, speech)
    # Gain to the target first, then a -2 dBFS limiter: that holds the crest factor low enough
    # for loudnorm to stay in linear mode (one constant gain) instead of riding the level.
    chains.append("[acat]acompressor=threshold=-24dB:ratio=3:attack=10:release=150:makeup=1,"
                  f"volume={gain_db:.2f}dB,alimiter=limit=0.794:level=0{',' + loud if loud else ''}[aout]")
    return args, ";".join(chains)


def music_chains(args: list[str], track: str, total: float, music_db: float, speech: bool) -> list[str]:
    """Lay a music bed under [vox] and output [acat]. With speech, the music sits at music_db and
    ducks further whenever someone talks (sidechain); with no speech, the music carries the clip and
    the ambient sound sits under it. The track loops if it is shorter than the edit and fades out."""
    idx = args.count("-i")
    args += ["-stream_loop", "-1", "-t", f"{total:.3f}", "-i", track]
    fade = min(1.5, total / 4)
    mus = (f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total:.3f},asetpts=PTS-STARTPTS,"
           f"afade=t=in:d=0.25,afade=t=out:st={total - fade:.3f}:d={fade:.3f}")
    if speech:
        return [f"[vox]asplit=2[vx][sc]",
                f"{mus},volume={music_db:.1f}dB[mus]",
                "[mus][sc]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350[duck]",
                "[vx][duck]amix=inputs=2:normalize=0:duration=first[acat]"]
    return ["[vox]volume=-9dB[vx]", f"{mus}[mus]",
            "[vx][mus]amix=inputs=2:normalize=0:duration=first[acat]"]


def loudnorm_pass2(m: dict, target: float) -> str:
    return (f"loudnorm=I={target}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
            f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
            f"offset={m['target_offset']}:linear=true:print_format=json,aresample=48000")


def parse_loudnorm(stderr: str) -> dict:
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr)
    if not blocks:
        raise RuntimeError("loudnorm printed no measurement")
    return json.loads(blocks[-1])


# ---- captions ----------------------------------------------------------------------

def _core(w: str) -> str:
    return re.sub(r"^\W+|\W+$", "", w)


def _ends_sentence(w: str) -> bool:
    return w.rstrip("\"')]”’")[-1:] in ".?!"


def fix_case(words: list[dict], names: str | list[str] = "") -> list[dict]:
    """Whisper capitalises the first word of each of its segments, which often lands
    mid-sentence ("the man Files the charge"). Lower-case a capitalised word unless it starts
    a sentence, is "I"/"I'm"-style, is an acronym or mixed-case name ("AI", "McKay"), is in
    `names` (the transcriber's --names), or is a word said more than once and capitalised
    every time. A name said once and not in `names` is lower-cased: pass it in --names."""
    if isinstance(names, str):
        names = re.split(r"[,\s]+", names)
    keep = {n.lower() for n in names if n}
    seen: dict[str, list[bool]] = {}
    for w in words:
        c = _core(w["w"])
        if c:
            seen.setdefault(c.lower(), []).append(c[0].isupper())
    out, prev = [], None
    for w in words:
        c = _core(w["w"])
        lower = (prev is not None and not _ends_sentence(prev) and c[:1].isupper()
                 and not (c == "I" or c.startswith(("I'", "I’")))
                 and not (len(c) > 1 and (c.isupper() or not c[1:].islower()))
                 and c.lower() not in keep
                 and not (len(seen[c.lower()]) > 1 and all(seen[c.lower()])))
        if lower:
            i = w["w"].index(c[0])
            w = {**w, "w": w["w"][:i] + c[0].lower() + w["w"][i + 1:]}
        out.append(w)
        prev = w["w"]
    return out


def make_cues(words: list[dict], joins: list[float], max_chars: int, max_lines: int = 2,
              min_d: float = 1.2, max_d: float = 5.5, names: str | list[str] = "") -> list[dict]:
    """Group words into cues: at most `max_lines` lines of `max_chars`, 1.2-5.5 s each,
    and no cue straddling a join. A word belongs to the side of a join its midpoint is on.
    Mid-sentence capitals from the transcriber are fixed first (see fix_case)."""
    words = fix_case(words, names)

    def seg(t):
        return sum(t >= j for j in joins)
    cues, cur = [], []

    def flush():
        if cur:
            cues.append({"s": cur[0]["s"], "e": cur[-1]["e"], "words": list(cur)})
            cur.clear()

    for w in words:
        mid = (w["s"] + w["e"]) / 2
        if cur:
            text = " ".join(x["w"] for x in cur + [w])
            same = seg((cur[0]["s"] + cur[0]["e"]) / 2) == seg(mid)
            if (not same or len(wrap(text, max_chars)) > max_lines or w["e"] - cur[0]["s"] > max_d
                    or (cur[-1]["w"][-1:] in ".?!" and cur[-1]["e"] - cur[0]["s"] >= min_d)):
                flush()
        cur.append(w)
    flush()
    for prev, c in zip(cues, cues[1:]):  # no one-word orphans: borrow a word from the cue before
        same = seg(prev["words"][-1]["s"]) == seg(c["words"][0]["s"])
        if len(c["words"]) == 1 and len(prev["words"]) > 3 and same and prev["words"][-1]["w"][-1:] not in ".?!":
            c["words"].insert(0, prev["words"].pop())
            prev["e"], c["s"] = prev["words"][-1]["e"], c["words"][0]["s"]
    for i, c in enumerate(cues):  # stretch short cues into the gap after them, never past a join
        c["ws"] = [(w["s"], w["e"]) for w in c["words"]]
        c["words"] = [w["w"] for w in c["words"]]
        limit = cues[i + 1]["s"] if i + 1 < len(cues) else c["e"] + min_d
        nxt = [j for j in joins if j > c["e"]]
        if nxt:
            limit = min(limit, nxt[0])
        if c["e"] - c["s"] < min_d:
            c["e"] = round(min(limit, c["s"] + min_d), 3)
        c["text"] = "\n".join(wrap(" ".join(c.pop("words")), max_chars))
    return cues


def wrap(text: str, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


def _ts(t: float, sep: str = ",") -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt(cues: list[dict]) -> str:
    return "".join(f"{i}\n{_ts(c['s'])} --> {_ts(c['e'])}\n{c['text']}\n\n" for i, c in enumerate(cues, 1))


def _inline(hex_: str) -> str:
    r, g, b = B.rgb(hex_)
    return f"&H{b:02X}{g:02X}{r:02X}&"


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\\", "/")


def _t(x: float) -> str:
    cs = int(round(max(0.0, x) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass(cues: list[dict], W: int, H: int, brand: B.Brand | None = None,
        overlays: list[tuple[float, float, str]] = ()) -> str:
    """Captions (bottom, clear of the Reels/Shorts buttons) and on-screen text overlays (top third,
    on a brand-colour box) as one ASS file. With a highlight colour, each word lights up while it
    is spoken."""
    b = brand or B.DEFAULT
    portrait = H > W
    size = round((W * 0.062 if portrait else H * 0.05) * b.caption_scale)
    margin_v = round(H * (0.24 if portrait else 0.08))  # clears the Shorts/Reels UI at the bottom
    spacing = round(b.letter_spacing * W / 1080, 1)
    side = round(W * .06)
    ov = round(size * 1.1)
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, "
            "Spacing, Alignment, MarginL, MarginR, MarginV, BorderStyle, Outline, Shadow\n"
            f"Style: Cap,{b.font},{size},{B.ass_colour(b.caption_color)},{B.ass_colour(b.outline_color)},"
            f"{B.ass_colour(b.outline_color, 0x80)},-1,{spacing},2,{side},{side},{margin_v},1,{max(2, size // 12)},"
            f"{max(1, size // 30)}\n"
            f"Style: Ovl,{b.font},{ov},{B.ass_colour(b.overlay_text_color)},{B.ass_colour(b.overlay_box_color)},"
            f"{B.ass_colour(b.overlay_box_color)},-1,{spacing},8,{side},{side},{round(H * (0.17 if portrait else 0.1))},"
            f"3,{max(6, ov // 3)},0\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Text\n")
    up = (lambda x: x.upper()) if b.uppercase else (lambda x: x)
    lines = []
    for c in cues:
        text = _clean(up(c["text"]))
        ws = c.get("ws") or []
        rows = [r.split(" ") for r in text.split("\n")]
        n = sum(len(r) for r in rows)
        if not b.highlight_color or n != len(ws) or n == 0:
            lines.append(f"Dialogue: 0,{_t(c['s'])},{_t(c['e'])},Cap,{text.replace(chr(10), chr(92) + 'N')}\n")
            continue
        hl, base = _inline(b.highlight_color), _inline(b.caption_color)
        for k in range(n):
            s0 = c["s"] if k == 0 else ws[k][0]
            s1 = c["e"] if k == n - 1 else ws[k + 1][0]
            if s1 - s0 < 0.02:
                continue
            out, j = [], 0
            for r in rows:
                toks = []
                for tok in r:
                    toks.append(f"{{\\c{hl}\\fscx112\\fscy112}}{tok}{{\\c{base}\\fscx100\\fscy100}}" if j == k else tok)
                    j += 1
                out.append(" ".join(toks))
            lines.append(f"Dialogue: 0,{_t(s0)},{_t(s1)},Cap," + "\\N".join(out) + "\n")
    for s0, s1, text in overlays:
        lines.append(f"Dialogue: 1,{_t(s0)},{_t(s1)},Ovl,{{\\fad(150,150)}}{_clean(up(text))}\n")
    return head + "".join(lines)


def place_overlays(overlays: list, pieces: list[Piece]) -> list[tuple[float, float, str]]:
    """Map overlays anchored in source time onto this output's timeline. One that falls in a trimmed
    pause moves to the start of the next piece of the same clip (if within a second); one outside
    every piece is not in this output."""
    spans, t = [], 0.0
    for p in pieces:
        spans.append((p.clip, p.a, p.b, t))
        t += p.b - p.a
    out = []
    for o in overlays:
        hit = next(((t0 + o.at - a) for clip, a, b, t0 in spans if clip == o.clip and a - 0.05 <= o.at < b), None)
        if hit is None:
            hit = next((t0 for clip, a, b, t0 in spans if clip == o.clip and 0 < a - o.at <= 1.0), None)
        if hit is not None:
            s0 = max(0.0, hit)
            out.append((round(s0, 3), round(min(s0 + o.seconds, t), 3), o.text))
    return out


# ---- end card ----------------------------------------------------------------------

def end_card_png(card: E.EndCard, W: int, H: int, path: Path, logo: Path | None = None,
                 brand: B.Brand | None = None) -> str:
    from PIL import Image, ImageDraw, ImageFont
    b = brand or B.DEFAULT
    ec = b.end_card
    im = Image.new("RGB", (W, H), B.rgb(ec["background"]) if ec.get("background") else (11, 15, 20))
    d = ImageDraw.Draw(im)
    if logo and logo.exists():
        lg = Image.open(logo).convert("RGBA")
        lg.thumbnail((int(W * 0.4), int(H * 0.22)))
        im.paste(lg, ((W - lg.width) // 2, int(H * 0.36) - lg.height - int(H * 0.03)), lg)

    files = [ec["font_file"]] if ec.get("font_file") else [str(f) for f in b.font_files()]

    def font(px):
        for name in (*files, "bahnschrift.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(name, px)
            except OSError:
                continue
        return ImageFont.load_default(size=px)

    gold = B.rgb(ec["title_color"]) if ec.get("title_color") else (212, 175, 55)
    grey = B.rgb(ec["subtitle_color"]) if ec.get("subtitle_color") else (200, 204, 210)
    rule = B.rgb(ec["rule_color"]) if ec.get("rule_color") else gold
    big = min(W, H) * 0.11
    title_f = font(int(big))
    while d.textlength(card.title, font=title_f) > W * 0.88 and big > 12:
        big *= 0.92
        title_f = font(int(big))
    sub_f = font(max(int(big * 0.36), int(W * 0.036)))
    y = H * 0.44 - big / 2
    d.text(((W - d.textlength(card.title, font=title_f)) / 2, y), card.title, font=title_f, fill=gold)
    ry = y + big * 1.45
    d.line((W * 0.38, ry, W * 0.62, ry), fill=rule, width=max(3, W // 360))
    if card.subtitle:
        d.text(((W - d.textlength(card.subtitle, font=sub_f)) / 2, ry + W * 0.035), card.subtitle, font=sub_f, fill=grey)
    im.save(path)
    return str(path)


# ---- running ffmpeg ----------------------------------------------------------------

def ff(args: list[str], cwd: str | None = None) -> subprocess.CompletedProcess:
    r = subprocess.run(["ffmpeg", *Q, *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + r.stderr[-2500:])
    return r


def measure(path: Path, target: float = -14.0) -> dict:
    r = ff(["-i", str(path), "-af", f"loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    m = parse_loudnorm(r.stderr)
    return {"lufs": float(m["input_i"]), "true_peak": float(m["input_tp"]), "lra": float(m["input_lra"])}


def duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def render(pieces: list[Piece], inv: dict, out: Path, work: Path, canvas: tuple[int, int], fill: bool,
           end_card: E.EndCard | None, lufs: float, captions: bool, transcribe, log=print,
           names: str = "", brand: B.Brand | None = None, music: Path | None = None,
           overlays: list[tuple[float, float, str]] = ()) -> dict:
    """Render one timeline to `out` (+ `out`.srt). Returns a report of what was measured."""
    work.mkdir(parents=True, exist_ok=True)
    by_id = {c["id"]: c for c in inv["clips"]}
    ref = reference(list(by_id.values()))
    W, H = canvas
    logo = Path(inv["folder"]) / end_card.logo if end_card and end_card.logo and inv.get("folder") else None
    png = end_card_png(end_card, W, H, work / f"{out.stem}.endcard.png", logo, brand) if end_card else None
    from .analyze import has_speech
    speech = any(has_speech(by_id[p.clip]) for p in pieces if "words" in by_id[p.clip])
    mus = dict(music=str(music) if music else None, music_db=(brand or B.DEFAULT).music_db, speech=speech)
    end_s = end_card.seconds if end_card else 0.0

    measure_ln = f"loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json"

    def measure_chain(gain):
        args, fc = build_graph(pieces, by_id, ref, canvas, fill, png, end_s, video=False, loud=measure_ln, gain_db=gain,
                               **mus)
        return parse_loudnorm(ff([*args, "-filter_complex", fc, "-map", "[aout]", "-f", "null", "-"]).stderr)

    log(f"  {out.name}: loudness pass 1 (measure)")
    i0 = float(measure_chain(0.0)["input_i"])
    if math.isfinite(i0):
        gain = max(-20.0, min(30.0, lufs - i0))
        m1 = measure_chain(gain)  # measure exactly what pass 2's loudnorm will receive
        loud = loudnorm_pass2(m1, lufs)
    else:  # nothing but silence (every clip mute): no level to normalise
        gain, m1, loud = 0.0, {"input_i": "-inf"}, ""

    log(f"  {out.name}: pass 2 (render)")
    clean = work / f"{out.stem}.clean.mp4"
    args, fc = build_graph(pieces, by_id, ref, canvas, fill, png, end_s, loud=loud, gain_db=gain, **mus)
    r2 = ff([*args, "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]", *ENC_V, *ENC_A,
             "-movflags", "+faststart", str(clean)])
    m2 = parse_loudnorm(r2.stderr) if loud else {}

    joins, t = [], 0.0
    for p in pieces:
        if p.join_before and t > 0:
            joins.append(round(t, 3))
        t += p.b - p.a
    if end_card:
        joins.append(round(t, 3))

    report = {"file": out.name, "pieces": len(pieces), "joins": joins,
              "loudnorm": {"type": m2.get("normalization_type"), "pass1_input_i": m1["input_i"]}}
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    cues = []
    if captions:
        log(f"  {out.name}: captions from the rendered audio")
        words = transcribe(clean)
        cues = make_cues(words, joins, max_chars=(18 if (brand and brand.uppercase) else 26) if H > W else 39,
                         names=names)
        srt_path = out.with_suffix(".srt")
        srt_path.write_text(srt(cues), encoding="utf-8")
        report["captions"] = {"cues": len(cues), "srt": srt_path.name}
    if overlays:
        report["overlays"] = [{"s": a, "e": b_, "text": t} for a, b_, t in overlays]
    if cues or overlays:
        ass_name = f"{out.stem}.ass"
        (work / ass_name).write_text(ass(cues, W, H, brand, overlays), encoding="utf-8")
        fonts = work / "fonts"
        fonts.mkdir(exist_ok=True)
        for f in (brand.font_files() if brand else []):
            if not (fonts / f.name).exists():
                (fonts / f.name).write_bytes(f.read_bytes())
        # Run from the work folder so the subtitles filter gets bare relative names (no drive-letter escaping).
        ff(["-i", str(clean.resolve()), "-vf", f"subtitles={ass_name}:fontsdir=fonts", *ENC_V, "-c:a", "copy",
            "-movflags", "+faststart", str(tmp.resolve())], cwd=str(work))
    else:
        tmp.write_bytes(clean.read_bytes())
    os.replace(tmp, out)  # write to .tmp and swap: ffmpeg truncates on open
    report["duration"] = round(duration(out), 2)
    report.update(measure(out, lufs))
    return report

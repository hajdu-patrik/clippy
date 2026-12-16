"""Animated word-by-word captions + hook and CTA overlays as an ASS subtitle file (1080x1920)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .playbook import CAPTION_SIDE_MARGIN
from .text import clean_text, ends_clause

PLAY_W, PLAY_H = 1080, 1920
CAPTION_SIZES = (56, 100)
CAPTION_POSITIONS = (0.40, 0.78)
CAPTION_BANDS: dict[str, tuple[float, float]] = {
    "above_device": (0.14, 0.25),
    "top": (0.12, 0.24),
    "middle": (0.44, 0.56),
    "lower": (0.66, 0.78),
    "bottom": (0.74, 0.84),
}


@dataclass(frozen=True)
class ForbiddenZone:
    """A normalised [0..1] rectangle (top-left x, y, w, h) that captions must never overlap during [start, end]."""

    x: float
    y: float
    w: float
    h: float
    start: float = 0.0
    end: float | None = None
    label: str = ""

    def active(self, t0: float, t1: float) -> bool:
        if self.end is not None and t0 >= self.end:
            return False
        return t1 > self.start

    def pixels(self, frame: tuple[int, int]) -> tuple[float, float, float, float]:
        fw, fh = frame
        return (self.x * fw, self.y * fh, (self.x + self.w) * fw, (self.y + self.h) * fh)


@dataclass
class CaptionStyle:
    font: str = "Arial Black"
    size: int = 84
    highlight: str = "yellow"
    text_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline_width: int = 7
    box: bool = False
    box_color: str = "#000000"
    uppercase: bool = True
    max_words: int = 3
    max_chars: int = 18
    margin_v: int = 560
    side_margin: int = CAPTION_SIDE_MARGIN
    hook_seconds: float = 3.0
    cta_seconds: float = 3.0
    lead: float = 0.05
    speaker_colors: bool = True
    gap: float = 0.5
    max_hold: float | None = None
    band: str | tuple[float, float] | None = None
    forbidden_zones: tuple[ForbiddenZone, ...] = ()
    suppress_spans: tuple[tuple[float, float], ...] = ()

    @property
    def font_name(self) -> str:
        """The font as a safe ASS style field (a comma would shift every column after it)."""
        return re.sub(r"[^\w \-]", "", self.font)[:40].strip() or "Arial Black"


def caption_size(value) -> int | None:
    """A chosen caption size kept inside what stays readable and on the frame; None when none is chosen."""
    try:
        return max(CAPTION_SIZES[0], min(CAPTION_SIZES[1], round(float(value))))
    except (TypeError, ValueError):
        return None


def caption_position(value) -> float | None:
    """A chosen height of the caption's bottom edge (share of the frame from the top), kept clear of the platforms' own
    buttons and text; None when none is chosen."""
    try:
        return round(max(CAPTION_POSITIONS[0], min(CAPTION_POSITIONS[1], float(value))), 2)
    except (TypeError, ValueError):
        return None


COLORS = {
    "yellow": "&H0000F0FF",
    "orange": "&H00008CFF",
    "red": "&H003C3CFF",
    "green": "&H0000FF5A",
    "cyan": "&H00FFE000",
    "blue": "&H00FF7A2A",
    "purple": "&H00FF55B4",
    "pink": "&H00994DFF",
    "white": "&H00FFFFFF",
}
NAMED_HEX = {
    "yellow": "#FFF000", "sárga": "#FFF000", "sarga": "#FFF000", "gold": "#FFD700", "arany": "#FFD700",
    "orange": "#FF8C00", "narancs": "#FF8C00", "narancssárga": "#FF8C00", "narancssarga": "#FF8C00",
    "red": "#FF3C3C", "piros": "#FF3C3C", "vörös": "#E02424", "voros": "#E02424", "crimson": "#DC143C",
    "green": "#5AFF00", "zöld": "#5AFF00", "zold": "#5AFF00", "lime": "#84CC16",
    "cyan": "#00E0FF", "cián": "#00E0FF", "cian": "#00E0FF", "türkiz": "#00E0FF", "turkiz": "#00E0FF",
    "blue": "#2A7AFF", "kék": "#2A7AFF", "kek": "#2A7AFF",
    "purple": "#B455FF", "lila": "#B455FF", "violet": "#8B5CF6",
    "pink": "#FF4D99", "rózsaszín": "#FF4D99", "rozsaszin": "#FF4D99", "magenta": "#FF2E93",
    "white": "#FFFFFF", "fehér": "#FFFFFF", "feher": "#FFFFFF",
    "black": "#000000", "fekete": "#000000",
    "gray": "#9CA3AF", "grey": "#9CA3AF", "szürke": "#9CA3AF", "szurke": "#9CA3AF",
}
HEX_RE = re.compile(r"^#?[0-9A-Fa-f]{6}$")
SHORT_HEX_RE = re.compile(r"^#?[0-9A-Fa-f]{3}$")
SPEAKER_PALETTE = ("yellow", "cyan", "green", "orange", "red")


def normalize_hex(value: str | None) -> str | None:
    """Normalises a #RRGGBB, #RGB, or English/Hungarian colour name into #RRGGBB; None when unknown."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    low = raw.lower()
    if low in NAMED_HEX:
        return NAMED_HEX[low]
    if HEX_RE.fullmatch(raw):
        return f"#{raw.lstrip('#').upper()}"
    if SHORT_HEX_RE.fullmatch(raw):
        h = raw.lstrip("#").upper()
        return f"#{h[0]*2}{h[1]*2}{h[2]*2}"
    return None


def normalize_highlight(value: str | None) -> str | None:
    """Normalises a caption highlight colour to a preset name (when known) or #RRGGBB."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    low = raw.lower()
    if low in COLORS:
        return low
    alias = {
        "sárga": "yellow", "sarga": "yellow", "narancs": "orange", "narancssárga": "orange", "narancssarga": "orange",
        "piros": "red", "vörös": "red", "voros": "red", "zöld": "green", "zold": "green",
        "cián": "cyan", "cian": "cyan", "türkiz": "cyan", "turkiz": "cyan",
        "kék": "blue", "kek": "blue", "lila": "purple", "rózsaszín": "pink", "rozsaszin": "pink",
        "fehér": "white", "feher": "white",
    }
    if low in alias:
        return alias[low]
    return normalize_hex(raw)


def highlight_ass(value: str) -> str:
    """ASS &H00BBGGRR colour for a highlight preset name or #RRGGBB hex string."""
    low = str(value or "").strip().lower()
    if low in COLORS:
        return COLORS[low]
    hx = normalize_hex(value)
    if hx:
        return f"&H00{hx[5:7]}{hx[3:5]}{hx[1:3]}".upper()
    return COLORS["yellow"]


def highlight_hex(value: str) -> str:
    """#RRGGBB colour for a highlight preset name or hex string (for UI previews)."""
    low = str(value or "").strip().lower()
    if low in NAMED_HEX:
        return NAMED_HEX[low]
    return normalize_hex(value) or "#FFF000"
MUTE_WORDS = frozenset({
    "a", "az", "egy", "és", "is", "de", "hogy", "ha", "mint", "meg", "vagy", "be", "ki", "le", "fel",
    "the", "an", "and", "or", "to", "of", "in", "on", "at", "for", "with", "is", "are", "was", "it",
})


def _emphatic(word: str) -> bool:
    plain = re.sub(r"[^\wáéíóöőúüű!?]", "", word.lower())
    return any(c.isdigit() for c in word) or word.rstrip("\"”)'").endswith(("!", "?")) or (len(plain) >= 4 and plain not in MUTE_WORDS)


def face_safe_margin(an, base_margin: int) -> int:
    """Nudge caption vertical margin below low faces while keeping captions above the bottom 20% UI safe zone."""
    bottoms = [max(f.y + f.h for f in fl) for fl in getattr(an, "faces", ()) if fl]
    if not bottoms:
        return base_margin
    bottoms.sort()
    med_bottom = bottoms[len(bottoms) // 2]
    caption_top_ratio = 1.0 - (base_margin + 140) / PLAY_H
    if med_bottom > caption_top_ratio:
        return max(400, int((1.0 - min(0.79, med_bottom + 0.02)) * PLAY_H) - 100)
    return base_margin


def resolve_band(band: str | tuple[float, float] | None) -> tuple[float, float] | None:
    if band is None:
        return None
    if isinstance(band, str):
        return CAPTION_BANDS.get(band.strip().lower())
    lo, hi = float(band[0]), float(band[1])
    return (min(lo, hi), max(lo, hi))


def rects_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return (a[0] - pad) < b[2] and (a[2] + pad) > b[0] and (a[1] - pad) < b[3] and (a[3] + pad) > b[1]


def caption_bbox(text: str, size: int, margin_v: int, style: CaptionStyle,
                 frame: tuple[int, int] = (PLAY_W, PLAY_H)) -> tuple[float, float, float, float]:
    """Conservative pixel bounding box (x0, y0, x1, y1) for an Alignment=2 caption anchored at `margin_v`."""
    fw, fh = frame
    usable_w = max(120.0, fw - 2 * style.side_margin)
    char_w = size * 0.66
    est_w = max(char_w * 2, len(text) * char_w)
    lines = max(1, int(est_w // usable_w) + (1 if est_w > usable_w else 0))
    box_w = min(usable_w, est_w)
    pad = (20 if style.box else max(6, style.outline_width)) + 6
    box_h = lines * size * 1.15 + 2 * pad
    y1 = fh - margin_v
    y0 = y1 - box_h
    cx = fw / 2.0
    x0 = max(0.0, cx - box_w / 2.0 - pad)
    x1 = min(float(fw), cx + box_w / 2.0 + pad)
    return (x0, y0, x1, y1)


def safe_placement(text: str, start: float, end: float, style: CaptionStyle,
                   zones: Sequence[ForbiddenZone], frame: tuple[int, int] = (PLAY_W, PLAY_H),
                   band: str | tuple[float, float] | None = None) -> tuple[int, int]:
    """Returns `(margin_v, font_size)` whose caption box intersects no active forbidden zone."""
    fw, fh = frame
    active = [z.pixels(frame) for z in zones if z.active(start, end)]
    band_span = resolve_band(band)
    size = style.size

    if band_span is not None:
        lo_y, hi_y = band_span[0] * fh, band_span[1] * fh
        preferred_mv = round(fh - hi_y)
        box = caption_bbox(text, size, preferred_mv, style, frame)
        if box[1] < lo_y:
            avail_h = max(32.0, hi_y - lo_y)
            scale = avail_h / max(1.0, box[3] - box[1])
            size = max(28, min(size, int(size * scale)))
            box = caption_bbox(text, size, preferred_mv, style, frame)
        if not any(rects_intersect(box, z, pad=4.0) for z in active):
            return preferred_mv, size
    else:
        preferred_mv = style.margin_v
        box = caption_bbox(text, size, preferred_mv, style, frame)
        if not any(rects_intersect(box, z, pad=4.0) for z in active):
            return preferred_mv, size

    for candidate_size in (size, max(36, int(size * 0.8)), max(28, int(size * 0.62))):
        best_mv: int | None = None
        best_dist = float("inf")
        min_mv = round(0.06 * fh)
        max_mv = round(0.88 * fh)
        for mv in range(min_mv, max_mv + 1, 12):
            box = caption_bbox(text, candidate_size, mv, style, frame)
            if box[1] < 0.02 * fh or box[3] > 0.98 * fh:
                continue
            if not any(rects_intersect(box, z, pad=4.0) for z in active):
                dist = abs(mv - preferred_mv)
                if dist < best_dist:
                    best_dist, best_mv = dist, mv
        if best_mv is not None:
            return best_mv, candidate_size
    return preferred_mv, max(28, int(size * 0.65))


def _esc(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _ts(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _wrap(text: str, width: int = 18) -> str:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return r"\N".join(lines)


def _overlay(text: str) -> str:
    """Long overlay texts get a smaller font instead of being cut off."""
    wrapped = _wrap(_esc(clean_text(text)))
    n = wrapped.count(r"\N") + 1
    size = "" if n <= 3 else r"\fs66"
    if n > 4:
        wrapped = _wrap(_esc(clean_text(text)), width=24)
        size = r"\fs58"
    return size, wrapped


@dataclass(frozen=True)
class TextEvent:
    """Free text on the frame: centre position in pixels of the frame, colours as #RRGGBB."""

    text: str
    start: float
    end: float
    x: float
    y: float
    size: int = 72
    color: str = "#FFFFFF"
    box: bool = True
    box_color: str = "#000000"
    uppercase: bool = False
    font: str = "Arial Black"
    width: float = 0.85
    animation: str = "fade"


def ass_color(hex_color: str) -> str:
    """#RRGGBB -> ASS &H00BBGGRR&."""
    h = hex_color.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


ENTRANCES = {
    "none": "",
    "fade": r"\fad(120,200)",
    "pop": r"\fad(60,150)\fscx40\fscy40\t(0,140,\fscx112\fscy112)\t(140,240,\fscx100\fscy100)",
    "slide": r"\fad(100,150)",
    "typewriter": r"\fad(0,200)",
}
TYPEWRITER_SECONDS = 1.4


def _text_events(e: TextEvent, play_w: int = PLAY_W) -> list[str]:
    chars = max(6, int(e.width * play_w / (e.size * 0.62)))
    body = _wrap(_esc(clean_text(e.text.upper() if e.uppercase else e.text)), width=chars)
    font = CaptionStyle(font=e.font).font_name
    place = (rf"\move({e.x:.0f},{e.y + 160:.0f},{e.x:.0f},{e.y:.0f},0,300)" if e.animation == "slide"
             else rf"\pos({e.x:.0f},{e.y:.0f})")
    tags = (rf"\an5{place}\fn{font}\fs{e.size}\1c{ass_color(e.color)}"
            rf"\3c{ass_color(e.box_color if e.box else '#000000')}{ENTRANCES.get(e.animation, '')}")
    style = "Box" if e.box else "Plain"
    if e.animation != "typewriter":
        return [f"Dialogue: 2,{_ts(e.start)},{_ts(e.end)},{style},,0,0,0,,{{{tags}}}{body}"]
    parts = re.split(r"( |\\N)", body)
    count = (len(parts) + 1) // 2
    step = min(TYPEWRITER_SECONDS, 0.5 * (e.end - e.start)) / max(1, count)
    lines = []
    for i in range(1, count + 1):
        start = e.start + (i - 1) * step
        end = e.start + i * step if i < count else e.end
        lines.append(f"Dialogue: 2,{_ts(start)},{_ts(end)},{style},,0,0,0,,{{{tags}}}{''.join(parts[:2 * i - 1])}")
    return lines


NO_BREAK_AFTER = frozenset({
    "a", "az", "egy", "és", "de", "hogy", "ha", "mint", "vagy", "se", "sem",
    "the", "an", "and", "or", "to", "of", "in", "on", "for",
})


def group_words(words: list[dict], max_words: int, max_chars: int, gap: float = 0.5) -> list[list[dict]]:
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        if cur:
            chars = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
            prev = cur[-1]
            breaks = (
                len(cur) >= max_words
                or chars > max_chars
                or w["start"] - prev["end"] > gap
                or ends_clause(prev["word"])
            )
            if breaks:
                orphan = (len(cur) >= 2 and not ends_clause(prev["word"]) and w["start"] - prev["end"] <= gap
                          and re.sub(r"[^\wáéíóöőúüű]", "", prev["word"].lower()) in NO_BREAK_AFTER)
                if orphan:
                    carry = cur.pop()
                    groups.append(cur)
                    cur = [carry]
                else:
                    groups.append(cur)
                    cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def build_ass(words: list[dict], clip_start: float, clip_end: float, style: CaptionStyle,
              hook: str = "", cta: str = "", texts: tuple[TextEvent, ...] = (),
              frame: tuple[int, int] = (PLAY_W, PLAY_H)) -> str:
    """words: absolute-time words; output times are relative to clip_start; `frame` is the video's size."""
    hl = highlight_ass(style.highlight)
    primary = ass_color(normalize_hex(style.text_color) or "#FFFFFF").rstrip("&")
    outline_col = ass_color(normalize_hex(style.box_color if style.box else style.outline_color) or "#000000").rstrip("&")
    back_col = ass_color(normalize_hex(style.box_color) or "#000000").rstrip("&") if style.box else "&H80000000"
    border_style = 3 if style.box else 1
    outline_w = 18 if style.box else max(0, min(20, int(style.outline_width)))
    shadow_w = 0 if style.box else (3 if outline_w > 0 else 0)
    duration = clip_end - clip_start
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {frame[0]}
PlayResY: {frame[1]}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style.font_name},{style.size},{primary},{primary},{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},2,{style.side_margin},{style.side_margin},{style.margin_v},1
Style: Hook,{style.font_name},82,&H00FFFFFF,&H00FFFFFF,&H00000000,&H26000000,-1,0,0,0,100,100,0,0,3,22,0,8,60,60,280,1
Style: Cta,{style.font_name},72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H002A2AE0,-1,0,0,0,100,100,0,0,3,22,0,8,60,60,280,1
Style: Box,{style.font_name},72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,3,22,0,5,0,0,0,1
Style: Plain,{style.font_name},72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    rel = []
    for w in words:
        if w["end"] <= clip_start or w["start"] >= clip_end:
            continue
        mid = 0.5 * (w["start"] + w["end"]) - clip_start
        if any(a <= mid <= b for a, b in style.suppress_spans):
            continue
        s = max(0.0, w["start"] - clip_start - style.lead)
        if rel:
            s = max(s, rel[-1]["start"] + 0.02)
        rel.append({"start": s, "end": max(s + 0.05, w["end"] - clip_start), "word": w["word"],
                    "speaker": w.get("speaker", "")})
    groups = group_words(rel, style.max_words, style.max_chars, gap=style.gap)
    seen_speakers = list(dict.fromkeys(w["speaker"] for w in rel if w.get("speaker")))
    multi_speaker = style.speaker_colors and len(seen_speakers) >= 2
    speaker_hl = {sp: (hl if i == 0 else COLORS[SPEAKER_PALETTE[i % len(SPEAKER_PALETTE)]])
                  for i, sp in enumerate(seen_speakers)}
    place_aware = bool(style.forbidden_zones or style.band is not None)
    for gi, grp in enumerate(groups):
        next_start = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else duration
        last_end = grp[-1]["end"]
        if style.max_hold is not None:
            group_end = min(next_start, last_end + style.max_hold, duration)
        else:
            group_end = next_start if next_start - last_end < 0.6 else last_end + 0.3
            group_end = min(group_end, duration)
            group_end = max(group_end, min(next_start, grp[0]["start"] + 0.35))
        tokens = [_esc(w["word"].upper() if style.uppercase else w["word"]) for w in grp]
        pos_tag = ""
        fs_tag = ""
        if place_aware:
            mv, fs = safe_placement(" ".join(tokens), grp[0]["start"], group_end, style,
                                    style.forbidden_zones, frame=frame, band=style.band)
            y_pos = frame[1] - mv
            fs_tag = rf"\fs{fs}" if fs != style.size else ""
            pos_tag = rf"\an2\pos({frame[0] // 2},{y_pos}){fs_tag}"
        for k, w in enumerate(grp):
            start = w["start"] if k else grp[0]["start"]
            end = grp[k + 1]["start"] if k + 1 < len(grp) else group_end
            if end - start < 0.04:
                continue
            word_hl = speaker_hl.get(w.get("speaker", ""), hl) if multi_speaker else hl
            pop = 114 if _emphatic(w["word"]) else 104
            parts = []
            for j, tok in enumerate(tokens):
                if j == k:
                    parts.append(rf"{{\c{word_hl}\fscx{pop}\fscy{pop}\t(0,90,\fscx100\fscy100)}}{tok}{{\r{fs_tag}\blur0.6}}")
                else:
                    parts.append(tok)
            events.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Cap,,0,0,0,,{{{pos_tag}\\blur0.6}}{' '.join(parts)}")

    if hook:
        hook_end = min(style.hook_seconds, duration)
        fs, txt = _overlay(hook)
        events.append(rf"Dialogue: 1,{_ts(0)},{_ts(hook_end)},Hook,,0,0,0,,{{\fad(120,250){fs}}}{txt}")
    if cta:
        cta_start = max(0.0, duration - style.cta_seconds)
        fs, txt = _overlay(cta)
        events.append(rf"Dialogue: 1,{_ts(cta_start)},{_ts(duration)},Cta,,0,0,0,,{{\fad(200,0){fs}}}{txt}")
    for e in texts:
        events.extend(_text_events(e, frame[0]))
    return header + "\n".join(events) + "\n"


def write_ass(path: Path, *args, **kwargs) -> Path:
    path.write_text(build_ass(*args, **kwargs), encoding="utf-8-sig")
    return path

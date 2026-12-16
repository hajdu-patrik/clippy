from __future__ import annotations

import re

from clippy.captions import (PLAY_H, PLAY_W, CaptionStyle, ForbiddenZone, build_ass, caption_bbox, rects_intersect,
                             safe_placement)
from clippy.editing.timeline import Box, CaptionLayer, Cut, TimeRange, Timeline


def _words(text: str, start: float = 0.0, step: float = 0.35, gap_after: dict[int, float] | None = None) -> list[dict]:
    out, t = [], start
    for i, w in enumerate(text.split()):
        out.append({"word": w, "start": round(t, 3), "end": round(t + step - 0.04, 3)})
        t += step + (gap_after or {}).get(i, 0.0)
    return out


def _parse_ass_time(s: str) -> float:
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def test_caption_box_never_intersects_any_forbidden_zone_across_every_frame():
    phone_screen = ForbiddenZone(x=0.14, y=0.27, w=0.72, h=0.58, label="phone")
    header = ForbiddenZone(x=0.0, y=0.0, w=1.0, h=0.12, label="header")
    lower_cta = ForbiddenZone(x=0.1, y=0.86, w=0.8, h=0.12, start=2.0, end=5.0, label="cta")
    zones = (phone_screen, header, lower_cta)

    style = CaptionStyle(size=72, max_chars=16, gap=0.4, max_hold=0.35, band="above_device", forbidden_zones=zones)
    words = _words("Nyisd meg az oldalt és nyomd meg hogy jelentkezem most kész!", gap_after={3: 0.55})
    ass = build_ass(words, 0.0, 6.0, style, frame=(PLAY_W, PLAY_H))

    dialogues = [line for line in ass.splitlines() if line.startswith("Dialogue: 0,")]
    assert dialogues
    for line in dialogues:
        parts = line.split(",", 9)
        t0, t1, body = _parse_ass_time(parts[1]), _parse_ass_time(parts[2]), parts[9]
        pos_m = re.search(r"\\pos\((\d+),(\d+)\)", body)
        assert pos_m is not None
        y_pos = int(pos_m.group(2))
        fs_m = re.search(r"\\fs(\d+)", body)
        fs = int(fs_m.group(1)) if fs_m else style.size
        plain = re.sub(r"\{[^}]*\}", "", body).strip()
        box = caption_bbox(plain, fs, PLAY_H - y_pos, style, (PLAY_W, PLAY_H))
        for z in zones:
            if z.active(t0, t1):
                assert not rects_intersect(box, z.pixels((PLAY_W, PLAY_H))), (plain, box, z)


def test_default_position_moves_away_when_forbidden_zone_covers_lower_third():
    button_zone = ForbiddenZone(x=0.1, y=0.62, w=0.8, h=0.18, label="button")
    style = CaptionStyle(size=80, margin_v=560)
    mv, fs = safe_placement("CLICK NOW", 0.0, 2.0, style, (button_zone,), (PLAY_W, PLAY_H))
    box = caption_bbox("CLICK NOW", fs, mv, style, (PLAY_W, PLAY_H))
    assert not rects_intersect(box, button_zone.pixels((PLAY_W, PLAY_H)))


def test_suppress_spans_and_max_hold_and_timeline_serialization():
    words = _words("Első sor. Panel szöveg itt. Utolsó sor!", gap_after={1: 0.6, 4: 0.6})
    style = CaptionStyle(max_chars=16, gap=0.4, max_hold=0.35, suppress_spans=((1.2, 2.6),))
    ass = build_ass(words, 0.0, 6.0, style)
    assert "PANEL" not in ass
    assert "ELSŐ" in ass and "UTOLSÓ" in ass

    tl = Timeline(cut=Cut(source=TimeRange(start=0.0, end=5.0)),
                  layers=(CaptionLayer(id="captions", band="above_device", max_chars=16,
                                       forbidden=(Box(x=0.15, y=0.28, w=0.7, h=0.55),)),))
    reloaded = Timeline.from_json(tl.to_json())
    cap = reloaded.layer("captions")
    assert cap.band == "above_device" and cap.max_chars == 16 and len(cap.forbidden) == 1

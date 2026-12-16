"""High-precision Pillow/NumPy compositor for narrated promos: branded panels, beat-synced 4K footage reel,
supersampled phone rig with browser chrome and social-app mockups, word-highlighted caption pill, diagonal stripe
wipes, animated closing card and procedural SFX synthesis."""

from __future__ import annotations

import itertools
import math
import subprocess
import wave
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ...tools import atomic_path, ffmpeg_path, probe_video

OUT_W, OUT_H = 1080, 1920
LOGICAL_W, LOGICAL_H = 440, 956
SAFE_TOP = 62
VIEWPORT_H = 810
PHONE_PX = 2.1
PHONE_BASE_SCALE = 1.5 / PHONE_PX
PHONE_TOP_Y = 402
MAX_CAMERA_ZOOM = 1.18
DEFAULT_RAMP = 0.9
SFX_SR = 48000


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def ease_out(t: float) -> float:
    x = 1.0 - clamp(t)
    return 1.0 - x * x * x


def ease_back(t: float) -> float:
    x = clamp(t)
    c1 = 1.70158
    return 1.0 + (c1 + 1.0) * (x - 1.0) ** 3 + c1 * (x - 1.0) ** 2


def smoothstep(t: float) -> float:
    x = clamp(t)
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class BrandPalette:
    ink: tuple[int, int, int] = (21, 19, 19)
    accent: tuple[int, int, int] = (242, 193, 78)
    paper: tuple[int, int, int] = (243, 237, 226)
    white: tuple[int, int, int] = (255, 255, 255)
    danger: tuple[int, int, int] = (235, 40, 62)
    font_path: Path | None = None
    ui_font_path: Path | None = None
    logo_path: Path | None = None
    progress_bar: bool = False
    vignette: bool = True


@dataclass(frozen=True)
class FootageClip:
    path: Path
    start: float
    duration: float
    cx: float = 0.5
    zoom: float = 1.0
    beats: int | None = None


@dataclass(frozen=True)
class CameraWindow:
    start: float
    end: float
    target_xy: tuple[float, float]
    zoom: float = 1.16
    ramp: float = DEFAULT_RAMP


@dataclass(frozen=True)
class SfxCue:
    kind: str
    at: float
    gain: float = 1.0


def _resolve_font_file(explicit: Path | None, fallback_dir: Path | None, ui: bool = False) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    candidates: list[Path] = []
    if ui:
        candidates.extend([
            Path("C:/Windows/Fonts/seguisb.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ])
    else:
        if fallback_dir is not None and fallback_dir.is_dir():
            for ext in ("*.ttf", "*.otf"):
                candidates.extend(sorted(fallback_dir.glob(ext)))
        candidates.extend([
            Path("C:/Windows/Fonts/ariblk.ttf"),
            Path("C:/Windows/Fonts/impact.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ])
    return next((p for p in candidates if p.is_file()), None)


def group_caption_words(words: Sequence[dict], max_chars: int = 16, gap: float = 0.4) -> list[list[dict]]:
    """Merges hyphen-split words and splits spoken words into short caption chunks (<= `max_chars` or at pauses)."""
    merged: list[dict] = []
    for raw in words:
        tok = str(raw.get("word") or "").strip()
        if not tok:
            continue
        item = {"word": tok, "start": float(raw["start"]), "end": float(raw["end"])}
        if merged and merged[-1]["word"].endswith("-"):
            prev = merged[-1]
            stem = prev["word"]
            keep_hyphen = len(stem) <= 8 and any(ch.isalpha() for ch in stem)
            joined = (stem if keep_hyphen and "-" in stem[:-1] or stem.upper() in ("GOOGLE-", "E-MAIL-") else stem[:-1]) + tok
            prev["word"] = joined
            prev["end"] = max(prev["end"], item["end"])
        else:
            merged.append(item)

    groups: list[list[dict]] = []
    for w in merged:
        if (groups
                and len(" ".join(x["word"] for x in groups[-1])) + len(w["word"]) <= max_chars
                and groups[-1][-1]["word"][-1] not in ".!?:,"
                and w["start"] - groups[-1][-1]["end"] < gap):
            groups[-1].append(w)
        else:
            groups.append([w])
    return groups


def _paste_alpha(frame: Image.Image, layer: Image.Image, x: int, y: int) -> None:
    fw, fh = frame.size
    lw, lh = layer.size
    if x >= fw or y >= fh or x + lw <= 0 or y + lh <= 0:
        return
    sx = max(0, -x)
    sy = max(0, -y)
    dx = max(0, x)
    dy = max(0, y)
    cw = min(lw - sx, fw - dx)
    ch = min(lh - sy, fh - dy)
    if cw > 0 and ch > 0:
        frame.alpha_composite(layer, dest=(dx, dy), source=(sx, sy, sx + cw, sy + ch))


class PromoCanvas:
    """Cached Pillow renderer for Neo-brutalist panels, headers, captions, wipes, notifications and closing cards."""

    def __init__(self, palette: BrandPalette, fonts_dir: Path | None = None) -> None:
        self.palette = palette
        self._main_font_file = _resolve_font_file(palette.font_path, fonts_dir, ui=False)
        self._ui_font_file = _resolve_font_file(palette.ui_font_path, fonts_dir, ui=True) or self._main_font_file
        self._cache: dict = {}

    def font(self, size: int, ui: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        sz = max(8, int(round(size)))
        key = ("font", ui, sz)
        if key not in self._cache:
            fpath = self._ui_font_file if ui else self._main_font_file
            self._cache[key] = ImageFont.truetype(str(fpath), sz) if fpath else ImageFont.load_default()
        return self._cache[key]

    def load_image(self, path: Path, size: tuple[int, int] | None = None, rgba: bool = False) -> Image.Image:
        key = ("img", str(path), size, rgba)
        if key not in self._cache:
            im = Image.open(path).convert("RGBA" if rgba else "RGB")
            if size is not None and im.size != size:
                im = im.resize(size, Image.LANCZOS)
            self._cache[key] = im
        return self._cache[key]

    def logo(self, size: int) -> Image.Image | None:
        if self.palette.logo_path is None or not self.palette.logo_path.is_file():
            return None
        sz = max(8, int(round(size)))
        return self.load_image(self.palette.logo_path, (sz, sz), rgba=True)

    def panel(self, lines: Sequence[str], size: int, fill: tuple[int, int, int] | None = None,
              ink: tuple[int, int, int] | None = None, pad: tuple[int, int] = (46, 34),
              shadow: int = 12, border: int = 6, max_width: int = 960, gap: float = 0.16) -> Image.Image:
        """Draws a 2x supersampled solid card with hard offset shadow and crisp border."""
        p = self.palette
        fill_c = fill if fill is not None else p.paper
        ink_c = ink if ink is not None else p.ink
        clean_lines = tuple(str(x) for x in lines if str(x)) or (" ",)
        key = ("panel", clean_lines, int(size), fill_c, ink_c, pad, shadow, border, max_width, gap)
        if key in self._cache:
            return self._cache[key]
        scale = 2
        z = int(size)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        while z > 16 and max(probe.textlength(line, font=self.font(z)) for line in clean_lines) > max_width - 2 * pad[0]:
            z -= 2
        fnt = self.font(z * scale)
        asc = int(z * 0.74)
        lh = int(asc + z * gap + 10)
        w = int(max(probe.textlength(line, font=self.font(z)) for line in clean_lines)) + 2 * pad[0]
        h = asc + lh * (len(clean_lines) - 1) + 2 * pad[1]
        lay = Image.new("RGBA", ((w + shadow) * scale, (h + shadow) * scale), (0, 0, 0, 0))
        draw = ImageDraw.Draw(lay)
        if shadow > 0:
            draw.rectangle((shadow * scale, shadow * scale, (w + shadow) * scale, (h + shadow) * scale),
                           fill=p.ink + (255,))
        if border > 0:
            draw.rectangle((0, 0, w * scale, h * scale), fill=p.ink + (255,))
        draw.rectangle((border * scale, border * scale, (w - border) * scale, (h - border) * scale),
                       fill=fill_c + (255,))
        for idx, line in enumerate(clean_lines):
            draw.text((w * scale / 2.0, (pad[1] + asc + idx * lh) * scale), line, font=fnt, fill=ink_c, anchor="ms")
        out = lay.resize((w + shadow, h + shadow), Image.LANCZOS)
        self._cache[key] = out
        return out

    def place_panel(self, frame: Image.Image, layer: Image.Image, cx: float, cy: float, tau: float,
                    rot: float = 0.0, kind: str = "slam") -> None:
        if tau < 0.0:
            return
        if kind == "slam":
            scale = 1.0 + 0.55 * (1.0 - ease_out(clamp(tau / 0.16)))
            alpha = clamp(tau / 0.06)
            dx = 0.0
        else:
            scale = 1.0
            alpha = 1.0
            dx = -1100.0 * (1.0 - ease_out(clamp(tau / 0.22)))
        im = layer.rotate(rot, resample=Image.BICUBIC, expand=True) if rot else layer
        if scale > 1.002:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BICUBIC)
        if alpha < 0.999:
            im = im.copy()
            im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
        _paste_alpha(frame, im, int(cx - im.width / 2.0 + dx), int(cy - im.height / 2.0))

    def draw_vignette(self, frame: Image.Image, top_alpha: int = 58, bottom_alpha: int = 128) -> None:
        """Applies subtle top/bottom vertical vignette gradients so overlaid panels stay high-contrast."""
        if not self.palette.vignette:
            return
        key = ("vignette", frame.size, top_alpha, bottom_alpha)
        if key not in self._cache:
            w, h = frame.size
            alpha = Image.new("L", (1, h), 0)
            top_h = int(h * 0.24)
            bot_y = int(h * 0.56)
            bot_h = max(1, h - bot_y)
            for y in range(top_h):
                v = int(top_alpha * (1.0 - y / max(1, top_h)) ** 1.6)
                alpha.putpixel((0, y), v)
            for y in range(bot_y, h):
                v = int(bottom_alpha * ((y - bot_y) / bot_h) ** 1.5)
                alpha.putpixel((0, y), max(alpha.getpixel((0, y)), v))
            grad = Image.new("RGBA", (w, h), self.palette.ink + (255,))
            grad.putalpha(alpha.resize((w, h), Image.BILINEAR))
            self._cache[key] = grad
        frame.alpha_composite(self._cache[key])

    def draw_header_scrim(self, frame: Image.Image, solid_until: int = 384, fade: int = 18) -> None:
        """Lays a clean dark backdrop behind the step header and caption band so a zoomed phone never overlaps text."""
        key = ("scrim", frame.size, solid_until, fade)
        if key not in self._cache:
            w, h = frame.size
            alpha = Image.new("L", (1, h), 0)
            for y in range(h):
                alpha.putpixel((0, y), int(250 * (1.0 - clamp((y - solid_until) / max(1, fade)))))
            layer = Image.new("RGBA", (w, h), (12, 10, 12, 255))
            layer.putalpha(alpha.resize((w, h), Image.BILINEAR))
            self._cache[key] = layer
        frame.alpha_composite(self._cache[key])

    def draw_step_header(self, frame: Image.Image, badge: str, label: str, t_badge: float, t_label: float,
                         slide_label: bool = True) -> None:
        self.draw_header_scrim(frame)
        kind = "slide" if slide_label else "slam"
        self.place_panel(frame, self.panel([label], 96, max_width=700), 652, 185, t_label, 0.0, kind)
        badge_size = 112 if len(badge) < 2 else 92
        self.place_panel(frame, self.panel([badge], badge_size, fill=self.palette.accent, pad=(36, 30)),
                         150, 185, max(t_badge, 0.3))

    def draw_caption_pill(self, frame: Image.Image, groups: Sequence[Sequence[dict]], t: float,
                          y: int = 330, max_hold: float = 0.35, font_size: int = 58) -> None:
        """Draws the word-highlighted caption pill in its dedicated band above the device."""
        p = self.palette
        for idx, grp in enumerate(groups):
            next_start = groups[idx + 1][0]["start"] if idx + 1 < len(groups) else 1e9
            end_t = min(grp[-1]["end"] + max_hold, next_start)
            if grp[0]["start"] - 0.04 <= t < end_t - 0.04:
                active = max((k for k, w in enumerate(grp) if w["start"] - 0.04 <= t), default=0)
                key = ("cap", tuple(w["word"] for w in grp), active, font_size)
                if key not in self._cache:
                    fnt = self.font(font_size)
                    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
                    sp = 16
                    widths = [probe.textlength(w["word"].upper(), font=fnt) for w in grp]
                    total_w = int(sum(widths) + sp * (len(widths) - 1))
                    pill = Image.new("RGBA", (total_w + 52, 92), (0, 0, 0, 0))
                    draw = ImageDraw.Draw(pill)
                    draw.rectangle((0, 0, total_w + 51, 91), fill=p.ink + (255,))
                    x = 26.0
                    for k, w in enumerate(grp):
                        color = p.accent if k == active else p.paper
                        draw.text((x, 68), w["word"].upper(), font=fnt, fill=color, anchor="ls")
                        x += widths[k] + sp
                    if pill.width > 860:
                        pill = pill.resize((860, max(1, int(92 * 860 / pill.width))), Image.LANCZOS)
                    self._cache[key] = pill
                pill = self._cache[key]
                frame.alpha_composite(pill, (frame.width // 2 - pill.width // 2, int(y - pill.height / 2)))
                return

    def draw_progress_bar(self, frame: Image.Image, progress: float) -> None:
        if not self.palette.progress_bar:
            return
        p = clamp(progress)
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rectangle((0, 0, frame.width, 8), fill=self.palette.ink + (160,))
        if p > 0.0:
            draw.rectangle((0, 0, int(frame.width * p), 8), fill=self.palette.accent + (255,))

    def draw_stripe_wipe(self, frame: Image.Image, progress: float) -> None:
        """Sweeps three diagonal brand stripes across the frame when `0 < progress < 1`."""
        if not (0.0 < progress < 1.0):
            return
        w, h = frame.size
        p = self.palette
        draw = ImageDraw.Draw(frame)
        x = -1500.0 + progress * 4100.0
        for off, width, col in ((0, 620, p.ink), (-560, 560, p.accent), (-700, 150, p.paper)):
            draw.polygon([(x + off + 420, 0), (x + off + width + 420, 0),
                          (x + off + width - 420, h), (x + off - 420, h)], fill=col + (255,))

    def draw_notification_overlay(self, frame: Image.Image, t_since: float, *, image_path: Path | None = None,
                                  title: str = "", body: str = "") -> None:
        if t_since <= 0.0:
            return
        if image_path is not None and image_path.is_file():
            card = self.load_image(image_path, (1040, 307), rgba=True)
        else:
            card = self._build_notification_card(title, body)
        k = ease_back(clamp(t_since / 0.34))
        shake = 11.0 * math.sin(t_since * 95.0) * max(0.0, 1.0 - t_since / 0.75)
        pulse = 1.0 + 0.05 * math.sin(math.pi * clamp((t_since - 1.2) / 0.3))
        im = card.resize((int(card.width * pulse), int(card.height * pulse)), Image.BICUBIC) if pulse > 1.002 else card
        x = int(frame.width / 2.0 - im.width / 2.0 + shake)
        y = int(-330 + k * 790 - (im.height - card.height) / 2.0)
        _paste_alpha(frame, im, x, y)

    def _build_notification_card(self, title: str, body: str) -> Image.Image:
        key = ("notif_card", title, body)
        if key not in self._cache:
            p = self.palette
            w, h = 1040, 260
            card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(card)
            draw.rounded_rectangle((8, 10, w - 2, h - 2), radius=46, fill=(0, 0, 0, 110))
            draw.rounded_rectangle((0, 0, w - 10, h - 12), radius=46, fill=p.paper + (246,), outline=p.ink + (255,), width=4)
            lg = self.logo(116)
            tx = 56
            if lg is not None:
                card.alpha_composite(lg, (44, (h - 12 - lg.height) // 2))
                tx = 190
            else:
                draw.rounded_rectangle((40, 44, 62, h - 56), radius=10, fill=p.accent + (255,))
                tx = 88
            draw.text((tx, 76), title[:36], font=self.font(44, ui=True), fill=p.ink, anchor="lm")
            draw.text((tx, 148), body[:48], font=self.font(34, ui=True), fill=(55, 52, 50), anchor="lm")
            self._cache[key] = card
        return self._cache[key]

    def draw_confetti(self, frame: Image.Image, t_since: float, origin: tuple[float, float] = (540.0, 1150.0),
                      count: int = 90) -> None:
        if not (0.0 < t_since < 1.9):
            return
        p = self.palette
        colors = (p.accent, p.white, p.danger, p.ink)
        draw = ImageDraw.Draw(frame)
        ox, oy = origin
        for i in range(count):
            g = i * 2.399
            v = 620.0 + (i * 83 % 640)
            x = ox + math.cos(g) * v * t_since
            y = oy + math.sin(g) * v * t_since - 260.0 * t_since + 1150.0 * t_since * t_since
            w = 11.0 + i % 10
            h = w * abs(math.cos(t_since * 9.0 + i)) * 0.9 + 2.0
            if 0.0 < y < frame.height:
                draw.rectangle((x - w, y - h, x + w, y + h), fill=colors[i % 4] + (255,))

    def _stripe_bg_array(self) -> np.ndarray:
        key = ("stripe_bg", self.palette.accent)
        if key not in self._cache:
            base = self.palette.accent
            alt = tuple(max(0, c - 7) for c in base)
            yy, xx = np.mgrid[0:OUT_H, 0:OUT_W + 96]
            arr = np.empty((OUT_H, OUT_W + 96, 3), dtype=np.uint8)
            arr[:] = base
            arr[((xx + yy) % 96) < 48] = alt
            self._cache[key] = arr
        return self._cache[key]

    def draw_closing_card(self, t_local: float, t_global: float, *, headline_lines: Sequence[str], url_text: str,
                          cta_panel: str = "", cta_lines: Sequence[str] = (),
                          legal_lines: Sequence[str] = ()) -> Image.Image:
        """Renders the animated diagonal-stripe closing card with pop-in logo, title panels, URL and legal copy."""
        p = self.palette
        stripes = self._stripe_bg_array()
        off = int(t_global * 32.0) % 96
        fr = Image.fromarray(np.ascontiguousarray(stripes[:, off:off + OUT_W])).convert("RGBA")
        pop_scale = ease_back(clamp(t_local / 0.34))
        if pop_scale > 0.05:
            lg = self.logo(int(240 * pop_scale))
            if lg is not None:
                fr.alpha_composite(lg, (OUT_W // 2 - lg.width // 2, 370 - lg.height // 2))
        if headline_lines:
            self.place_panel(fr, self.panel(headline_lines, 112), 540, 690, t_local + 0.05, -2.0)
        if url_text:
            self.place_panel(fr, self.panel([url_text], 140, fill=p.ink, ink=p.accent), 540, 985, t_local - 0.18)
        draw = ImageDraw.Draw(fr)
        y = 1150
        if cta_panel:
            self.place_panel(fr, self.panel([cta_panel], 74, fill=p.paper, ink=p.ink, pad=(36, 26)),
                             540, 1210, t_local - 0.32, -1.5)
            y = 1360
        for line in cta_lines:
            draw.text((540, y), line, font=self.font(40), fill=p.ink, anchor="mm")
            y += 62
        if cta_lines:
            y += 40
        for line in legal_lines:
            draw.text((540, y), line, font=self.font(30 if cta_panel else 25), fill=p.ink, anchor="mm")
            y += 44 if cta_panel else 40
        return fr


def draw_heart(draw: ImageDraw.ImageDraw, cx: float, cy: float, radius: float,
               fill: tuple[int, int, int, int], outline: tuple[int, int, int, int] = (255, 255, 255, 0)) -> None:
    pts = [
        (cx + radius * 0.062 * 16.0 * (math.sin(a) ** 3),
         cy - radius * 0.062 * (13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a)))
        for a in (i * math.pi / 40.0 for i in range(81))
    ]
    draw.polygon(pts, fill=fill)
    if outline[3] > 0:
        draw.line(pts + [pts[0]], fill=outline, width=5, joint="curve")


class PhoneRig:
    """Supersampled titanium phone frame (2.1x internal scale) with Safari browser chrome, app mockups, tap dots
    and smooth keyframed affine camera."""

    def __init__(self, canvas: PromoCanvas, px: float = PHONE_PX) -> None:
        self.canvas = canvas
        self.px = px
        self.sw = round(LOGICAL_W * px)
        self.sh = round(LOGICAL_H * px)
        self.base_scale = 1.5 / px
        self._cache: dict = {}

    def q(self, v: float) -> int:
        return round(v * self.px)

    def _rounded_mask(self, size: tuple[int, int], rad: int) -> Image.Image:
        key = ("rr", size, rad)
        if key not in self._cache:
            ss = 3
            mask = Image.new("L", (size[0] * ss, size[1] * ss), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] * ss - 1, size[1] * ss - 1),
                                                   radius=rad * ss, fill=255)
            self._cache[key] = mask.resize(size, Image.LANCZOS)
        return self._cache[key]

    def _bezel(self) -> Image.Image:
        key = "bezel"
        if key not in self._cache:
            m1, m2 = 10, 7
            w, h = self.sw + 2 * (m1 + m2), self.sh + 2 * (m1 + m2)
            rad = self.q(62)
            out = Image.new("RGBA", (w + 80, h + 80), (0, 0, 0, 0))
            shadow = Image.new("L", out.size, 0)
            shadow.paste(self._rounded_mask((w, h), rad + m1 + m2), (40 + 14, 40 + 18))
            out.paste(Image.new("RGBA", out.size, self.canvas.palette.ink + (255,)), (0, 0), shadow)
            metal = Image.new("RGB", (w, h))
            md = ImageDraw.Draw(metal)
            for i in range(w):
                v = 150 + int(70 * abs(math.sin(i / w * math.pi * 2.2)))
                md.line((i, 0, i, h), fill=(v, v - 4, v - 12))
            bd = ImageDraw.Draw(out)
            for yy, hh in ((250, 52), (345, 95), (460, 95)):
                bd.rounded_rectangle((34, 40 + yy, 44, 40 + yy + hh), radius=4, fill=(140, 136, 128, 255))
            bd.rounded_rectangle((36 + w, 40 + 390, 46 + w, 40 + 540), radius=4, fill=(140, 136, 128, 255))
            out.paste(metal, (40, 40), self._rounded_mask((w, h), rad + m1 + m2))
            out.paste((6, 6, 8), (40 + m2, 40 + m2), self._rounded_mask((w - 2 * m2, h - 2 * m2), rad + m1))
            self._cache[key] = out
        return self._cache[key]

    def evaluate_camera(self, u: float, windows: Sequence[CameraWindow]) -> tuple[float, tuple[float, float], float]:
        weights = [smoothstep((u - w.start + w.ramp) / max(0.1, w.ramp))
                   * (1.0 - smoothstep((u - w.end) / max(0.1, w.ramp))) for w in windows]
        m = max(weights, default=0.0)
        if m <= 1e-4:
            return 1.0, (LOGICAL_W / 2.0, LOGICAL_H / 2.0), 0.0
        total_w = sum(weights)
        fx = sum(v * w.target_xy[0] for v, w in zip(weights, windows)) / total_w
        fy = sum(v * w.target_xy[1] for v, w in zip(weights, windows)) / total_w
        z = sum(v * min(MAX_CAMERA_ZOOM, max(1.0, w.zoom)) for v, w in zip(weights, windows)) / total_w
        return 1.0 + (z - 1.0) * m, (fx, fy), m

    def composite(self, frame: Image.Image, screen: Image.Image, dx: float = 0.0, dy: float = 0.0,
                  cam: tuple[float, tuple[float, float], float] = (1.0, (220.0, 478.0), 0.0)) -> None:
        bezel = self._bezel().copy()
        bezel.paste(screen, (57, 57), self._rounded_mask((self.sw, self.sh), self.q(62)))
        zm, (fx, fy), m = cam
        s_ = self.base_scale * zm
        lx, ly = 57.0 + fx * self.px, 57.0 + fy * self.px
        x0 = OUT_W / 2.0 - ((self.sw + 34) / 2.0 + 40) * self.base_scale
        y0 = PHONE_TOP_Y - 40.0 * self.base_scale
        px, py = x0 + lx * self.base_scale, y0 + ly * self.base_scale
        tx = px + (OUT_W / 2.0 - px) * 0.8 * m - lx * s_ + dx
        ty = py + (1230.0 - py) * 0.6 * m - ly * s_ + dy
        if tx > OUT_W or tx + bezel.width * s_ < 0 or ty > OUT_H:
            return
        if abs(zm - 1.0) <= 1e-4:
            scaled = bezel.resize((max(1, int(round(bezel.width * s_))), max(1, int(round(bezel.height * s_)))),
                                  Image.BICUBIC)
            _paste_alpha(frame, scaled, int(round(tx)), int(round(ty)))
            return
        warped = bezel.transform((OUT_W, OUT_H), Image.AFFINE,
                                 (1.0 / s_, 0.0, -tx / s_, 0.0, 1.0 / s_, -ty / s_), Image.BICUBIC)
        frame.alpha_composite(warped)

    def draw_tap_dot(self, screen: Image.Image, pos_xy: tuple[float, float], u: float, at: float) -> None:
        if not (at - 0.5 < u < at + 0.35):
            return
        e = ease_out(clamp((u - at + 0.5) / 0.42))
        x = pos_xy[0] * self.px + 90.0 * (1.0 - e)
        y = pos_xy[1] * self.px + 190.0 * (1.0 - e)
        pressed = at <= u < at + 0.16
        rad = (15.0 if pressed else 20.0) * self.px
        overlay = Image.new("RGBA", screen.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if u >= at:
            p = clamp((u - at) / 0.35)
            ring_r = (20.0 + 30.0 * p) * self.px
            ring_a = int(190 * (1.0 - p))
            draw.ellipse((x - ring_r, y - ring_r, x + ring_r, y + ring_r),
                         outline=self.canvas.palette.accent + (ring_a,), width=max(3, int(3.5 * self.px)))
        draw.ellipse((x - rad, y - rad, x + rad, y + rad),
                     fill=(21, 19, 19, 125), outline=(255, 255, 255, 255), width=5)
        merged = Image.alpha_composite(screen.convert("RGBA"), overlay).convert("RGB")
        screen.paste(merged)

    def safari_screen(self, img_path: Path, url: str = "", bg_rgb: tuple[int, int, int] | None = None,
                      status_dark: Path | None = None, status_light: Path | None = None) -> Image.Image:
        """Wraps a captured webpage viewport in an iPhone Safari frame (status bar + floating bottom URL bar)."""
        bg = bg_rgb if bg_rgb is not None else self.canvas.palette.paper
        key = ("safari", str(img_path), url, bg, str(status_dark or ""), str(status_light or ""))
        if key in self._cache:
            return self._cache[key]
        src = Image.open(img_path).convert("RGB")
        scr = Image.new("RGB", (self.sw, self.sh), bg)
        scr.paste(src.resize((self.sw, self.q(VIEWPORT_H)), Image.LANCZOS), (0, self.q(SAFE_TOP)))
        sample_x = min(src.width - 1, 440)
        sample_y = min(src.height - 1, 6)
        dark = src.getpixel((sample_x, sample_y))[0] < 140
        if dark:
            scr.paste(src.getpixel((min(src.width - 1, 8), sample_y)), (0, 0, self.sw, self.q(SAFE_TOP)))
        s2 = self.px * 2.0
        chrome = Image.new("RGBA", (self.sw * 2, self.sh * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(chrome)

        def pill(a: float, b: float, c_: float, e: float, rad: float, fill: tuple[int, int, int, int],
                 outline: tuple[int, int, int, int]) -> None:
            d.rounded_rectangle((a * s2, b * s2, c_ * s2, e * s2), radius=rad * s2, fill=fill, outline=outline, width=2)

        pill(18, 880, 66, 928, 24, (255, 255, 255, 235), (0, 0, 0, 28))
        pill(76, 880, 364, 928, 24, (255, 255, 255, 245), (0, 0, 0, 28))
        pill(374, 880, 422, 928, 24, (255, 255, 255, 235), (0, 0, 0, 28))
        d.line([(45 * s2, 896 * s2), (37 * s2, 904 * s2), (45 * s2, 912 * s2)],
               fill=(40, 40, 44, 255), width=max(2, int(2.4 * s2)), joint="curve")
        for j in range(3):
            cx = (390 + j * 8) * s2
            cy = 904 * s2
            rr = 1.9 * s2
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(40, 40, 44, 255))
        if url:
            d.text((220 * s2, 904 * s2), url, font=self.canvas.font(int(17 * s2), ui=True),
                   fill=(25, 25, 28, 255), anchor="mm")
        chrome_small = chrome.resize((self.sw, self.sh), Image.LANCZOS)
        scr.paste(chrome_small, (0, 0), chrome_small)
        bar_path = status_light if dark else status_dark
        if bar_path is not None and bar_path.is_file():
            bar = self.canvas.load_image(bar_path, (self.sw, self.sh), rgba=True)
            scr.paste(bar, (0, 0), bar)
        self._cache[key] = scr
        return scr

    def app_screen(self, inner_rgb: np.ndarray, overlays: Sequence[Path], tap_keys: Sequence[str],
                   tap_positions: dict[str, tuple[float, float]], tap_times: Sequence[float], u: float, *,
                   inner_badge: tuple[str, str] | None = None,
                   heart_color: tuple[int, int, int] = (254, 44, 85), like_index: int = 1,
                   sheet_index: int = 2) -> Image.Image:
        """Composes a moving inner clip with transparent app UI layers, sliding share sheet, heart pop and tap dots."""
        scr = Image.fromarray(inner_rgb).convert("RGBA")
        if scr.size != (self.sw, self.sh):
            scr = scr.resize((self.sw, self.sh), Image.LANCZOS)
        stage = sum(u >= t for t in tap_times)
        if inner_badge is not None:
            top_txt, main_txt = inner_badge
            if main_txt:
                p1 = self.canvas.panel([main_txt], self.q(38), fill=self.canvas.palette.accent,
                                       pad=(30, 24), shadow=8, border=4, max_width=self.sw - 52)
                scr.alpha_composite(p1, (max(0, self.sw // 2 - p1.width // 2), self.q(470) - p1.height // 2))
            if top_txt:
                p0 = self.canvas.panel([top_txt], self.q(20), fill=self.canvas.palette.ink,
                                       ink=self.canvas.palette.accent, pad=(20, 14), shadow=0, border=0,
                                       max_width=self.sw)
                scr.alpha_composite(p0, (max(0, self.sw // 2 - p0.width // 2), self.q(428) - p0.height // 2))
        if overlays:
            base_idx = min(stage, min(2, len(overlays) - 1))
            scr.alpha_composite(self.canvas.load_image(overlays[base_idx], (self.sw, self.sh), rgba=True))
            if stage >= sheet_index + 1 and len(overlays) >= 4 and len(tap_times) > sheet_index:
                e = ease_out(clamp((u - tap_times[sheet_index]) / 0.32))
                sheet_idx = 3 if stage == sheet_index + 1 else min(4, len(overlays) - 1)
                sheet = self.canvas.load_image(overlays[sheet_idx], (self.sw, self.sh), rgba=True)
                h0 = self.q(622)
                dy = int((self.sh - h0) * (1.0 - e))
                scr.alpha_composite(Image.new("RGBA", (self.sw, self.sh), (0, 0, 0, int(80 * e))))
                if self.sh - dy > h0:
                    scr.alpha_composite(sheet.crop((0, h0, self.sw, self.sh - dy)), (0, h0 + dy))
        if len(tap_times) > like_index and 0.0 <= u - tap_times[like_index] < 0.8:
            z = (u - tap_times[like_index]) / 0.8
            r_ = max(1.0, self.q(62) * ease_back(clamp(z / 0.35)))
            hl = Image.new("RGBA", (self.sw, self.sh), (0, 0, 0, 0))
            draw_heart(ImageDraw.Draw(hl), self.sw / 2.0, self.sh * 0.34 - self.q(50) * z * z,
                       r_, heart_color + (255,), (255, 255, 255, 0))
            fade = 1.0 - clamp((z - 0.5) / 0.5)
            hl.putalpha(hl.getchannel("A").point(lambda v: int(v * fade)))
            scr.alpha_composite(hl)
        rgb = scr.convert("RGB")
        for key, tt in zip(tap_keys, tap_times):
            pos = tap_positions.get(key)
            if pos is not None:
                self.draw_tap_dot(rgb, pos, u, tt)
        return rgb


class FootageReel:
    """Streams beat-synced crops from a cycle of high-res footage clips using lanczos + gentle sharpening."""

    def __init__(self, clips: Sequence[FootageClip], width: int, height: int, fps: int, bpm: float = 96.0) -> None:
        self.clips = tuple(clips)
        self.width = width
        self.height = height
        self.fps = fps
        self.beat_sec = 60.0 / max(40.0, float(bpm))
        self._dims: dict[Path, tuple[int, int]] = {}
        self._iter = self._stream()

    def _source_dims(self, path: Path) -> tuple[int, int]:
        if path not in self._dims:
            info = probe_video(path)
            self._dims[path] = (int(info.get("width") or 1920), int(info.get("height") or 1080))
        return self._dims[path]

    def _stream(self) -> Iterator[np.ndarray]:
        if not self.clips:
            blank = np.full((self.height, self.width, 3), 20, dtype=np.uint8)
            while True:
                yield blank
        beat_idx = 0
        frame_idx = 0
        for clip in itertools.cycle(self.clips):
            beats = clip.beats if clip.beats is not None else (2 if clip.duration > self.beat_sec * 1.15 else 1)
            beat_idx += max(1, int(beats))
            next_frame = round(beat_idx * self.beat_sec * self.fps)
            count = max(1, next_frame - frame_idx)
            frame_idx = next_frame
            slow = max(1.0, (count / self.fps) / max(0.05, clip.duration))
            sw, sh = self._source_dims(clip.path)
            ch = max(2, int(sh / max(1.0, clip.zoom)) // 2 * 2)
            cw = max(2, min(sw, int(ch * self.width / self.height) // 2 * 2))
            ch = min(sh, ch)
            x = int(min(max(0.0, clip.cx * sw - cw / 2.0), max(0, sw - cw)))
            y = max(0, (sh - ch) // 2)
            vf = (f"setpts=(PTS-STARTPTS)*{slow:.4f},fps={self.fps},"
                  f"crop={cw}:{ch}:{x}:{y},scale={self.width}:{self.height}:flags=lanczos,unsharp=5:5:0.5")
            cmd = [ffmpeg_path(), "-hide_banner", "-v", "error", "-ss", f"{clip.start:.4f}", "-i", str(clip.path),
                   "-vf", vf, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            raw = subprocess.run(cmd, capture_output=True).stdout
            frame_bytes = self.width * self.height * 3
            decoded = len(raw) // frame_bytes
            if decoded <= 0:
                blank = np.full((self.height, self.width, 3), 20, dtype=np.uint8)
                for _ in range(count):
                    yield blank
                continue
            arr = np.frombuffer(raw[:decoded * frame_bytes], dtype=np.uint8).reshape(decoded, self.height, self.width, 3)
            for k in range(count):
                yield arr[min(k, decoded - 1)]

    def next_frame(self) -> np.ndarray:
        return next(self._iter)


def blur_backdrop(rgb: np.ndarray, ink: tuple[int, int, int] = (21, 19, 19), darken: float = 0.45) -> Image.Image:
    """Blurs and tints a moving footage frame behind a phone scene."""
    h, w = rgb.shape[:2]
    small = Image.fromarray(rgb).resize((max(16, w // 4), max(16, h // 4)), Image.BILINEAR)
    blurred = small.filter(ImageFilter.GaussianBlur(6)).resize((w, h), Image.BILINEAR)
    return Image.blend(blurred, Image.new("RGB", (w, h), ink), clamp(darken)).convert("RGBA")


def synthesize_promo_sfx(duration: float, cues: Sequence[SfxCue], out_wav: Path, sr: int = SFX_SR) -> Path:
    """Synthesises clean, royalty-free UI SFX (notification chime, swipe whoosh, tap click, like chime, success triad)."""
    total = max(1, int(round(max(0.1, duration) * sr)))
    buf = np.zeros(total, dtype=np.float32)
    rng = np.random.default_rng(7)

    def mix(at: float, wave_seg: np.ndarray) -> None:
        i0 = int(round(at * sr))
        if i0 >= total or i0 + len(wave_seg) <= 0:
            return
        src_start = max(0, -i0)
        dst_start = max(0, i0)
        length = min(len(wave_seg) - src_start, total - dst_start)
        if length > 0:
            buf[dst_start:dst_start + length] += wave_seg[src_start:src_start + length]

    def vec(sec: float) -> np.ndarray:
        return np.arange(max(1, int(round(sec * sr))), dtype=np.float64) / sr

    def chime(at: float, freqs: Sequence[float], amp: float) -> None:
        for k, freq in enumerate(freqs):
            x = vec(0.9)
            tone = (amp * np.sin(2.0 * np.pi * freq * x) * np.exp(-x * 7.0)
                    + amp * 0.3 * np.sin(4.0 * np.pi * freq * x) * np.exp(-x * 11.0))
            mix(at + k * 0.11, tone.astype(np.float32))

    for cue in cues:
        g = float(cue.gain)
        if cue.kind == "notification":
            chime(cue.at, (1318.5, 1760.0), 0.16 * g)
            x = vec(0.5)
            vib = 0.05 * g * np.sign(np.sin(2.0 * np.pi * 150.0 * x)) * (np.sin(2.0 * np.pi * 4.0 * x) > 0)
            mix(cue.at, vib.astype(np.float32))
        elif cue.kind == "whoosh":
            x = vec(0.46)
            noise = np.convolve(rng.standard_normal(len(x)), np.ones(9) / 9.0, mode="same")
            mix(cue.at - 0.23, (0.16 * g * noise * (np.sin(np.pi * x / 0.46) ** 2)).astype(np.float32))
        elif cue.kind == "tap":
            x = vec(0.05)
            mix(cue.at, (0.22 * g * np.sin(2.0 * np.pi * (1500.0 - 9000.0 * x) * x) * np.exp(-x * 95.0)).astype(np.float32))
        elif cue.kind == "like":
            chime(cue.at, (987.0,), 0.07 * g)
        elif cue.kind == "success":
            chime(cue.at, (784.0, 988.0, 1319.0), 0.12 * g)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_wav) as tmp:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(buf, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return out_wav

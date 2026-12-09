"""Shared look of the demo: the backdrop, the app window frame, the caption row, the cursor and video overlays.

python stage.py backdrop writes the backdrop the cards are recorded on.
"""
import math
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("CLIPPY_DEMO_WORK") or ROOT / "data" / "demo").resolve()
W, H = 3840, 2160
FPS = 60
WIN_X, WIN_W = 288, 3264
BAR_Y, BAR_H = 54, 60
WIN_Y = BAR_Y + BAR_H
WIN_H = 1836
RADIUS = 34
ROW_Y = 2053
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "SegUIVar.ttf"
WINE = (158, 29, 62)
WINE_TEXT = (235, 141, 166)


def ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def font(size: float, weight: int = 400, display: bool = True) -> ImageFont.FreeTypeFont:
    """Segoe UI Variable at a weight, with the display or the text cut of its letters."""
    f = ImageFont.truetype(str(FONT), round(size))
    values = []
    for axis in f.get_variation_axes():
        name = axis["name"] if isinstance(axis["name"], str) else axis["name"].decode()
        values.append(weight if "eight" in name else (36 if display else 10.5) if "ptical" in name else axis["default"])
    f.set_variation_by_axes(values)
    return f


def _glows() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[:] = (11, 10, 12)
    for cx, cy, rx, ry, colour, power in ((0.08, 0.05, 0.62, 0.95, (78, 13, 34), 1.6), (0.98, 1.02, 0.55, 0.85, (54, 10, 26), 1.6),
                                          (0.55, 0.45, 0.9, 0.9, (10, 8, 12), 1.0)):
        distance = np.sqrt(((x - W * cx) / (W * rx)) ** 2 + ((y - H * cy) / (H * ry)) ** 2)
        base += (np.clip(1 - distance, 0, 1) ** power)[..., None] * np.array(colour, np.float32)
    return base


def backdrop_clean() -> np.ndarray:
    """Graphite with wine glows, without dither: what the cards are recorded on (noise makes capture three times slower)."""
    return np.clip(np.rint(_glows()), 0, 255).astype(np.uint8)


def backdrop() -> np.ndarray:
    """The same backdrop dithered, so the dark gradient does not band after encoding."""
    rng = np.random.default_rng(7)
    noise = rng.uniform(-0.5, 0.5, (H, W, 1)).astype(np.float32) + rng.uniform(-0.35, 0.35, (H, W, 3)).astype(np.float32)
    return np.clip(np.rint(_glows() + noise), 0, 255).astype(np.uint8)


def dither_residual() -> np.ndarray:
    """What to add to a frame recorded on the clean backdrop to get the dithered one."""
    return backdrop().astype(np.int16) - backdrop_clean().astype(np.int16)


def rounded_mask(w: int, h: int, r: int, corners=(True, True, True, True)) -> np.ndarray:
    s = 4
    m = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * s - 1, h * s - 1), r * s, fill=255, corners=corners)
    return np.asarray(m.resize((w, h), Image.LANCZOS), np.float32) / 255.0


def window_base(bg: np.ndarray) -> np.ndarray:
    """The backdrop with the window's shadow, its top bar and a hairline border; the app goes into the hole."""
    img = Image.fromarray(bg).convert("RGB")
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((WIN_X, BAR_Y + 46, WIN_X + WIN_W, WIN_Y + WIN_H + 46), RADIUS + 8, fill=200)
    shadow = shadow.filter(ImageFilter.GaussianBlur(70))
    img.paste((0, 0, 0), (0, 0), shadow)
    s = 2
    top = Image.new("RGB", (WIN_W * s, (BAR_H + WIN_H) * s), (24, 23, 26))
    d = ImageDraw.Draw(top)
    d.rectangle((0, 0, WIN_W * s, BAR_H * s), fill=(18, 17, 19))
    d.line((0, BAR_H * s - 1, WIN_W * s, BAR_H * s - 1), fill=(50, 47, 53), width=2)
    for i, c in enumerate(((92, 87, 98), (72, 68, 77), (56, 53, 60))):
        cx = (44 + i * 40) * s
        d.ellipse((cx - 11 * s, BAR_H * s / 2 - 11 * s, cx + 11 * s, BAR_H * s / 2 + 11 * s), fill=c)
    pw, ph = 620 * s, 38 * s
    d.rounded_rectangle((WIN_W * s / 2 - pw / 2, BAR_H * s / 2 - ph / 2, WIN_W * s / 2 + pw / 2, BAR_H * s / 2 + ph / 2), 12 * s, fill=(33, 31, 35))
    d.text((WIN_W * s / 2, BAR_H * s / 2 - 1 * s), "127.0.0.1:7860", font=font(25 * s, 500, False), fill=(157, 153, 162), anchor="mm")
    top = top.resize((WIN_W, BAR_H + WIN_H), Image.LANCZOS)
    mask = Image.fromarray((rounded_mask(WIN_W, BAR_H + WIN_H, RADIUS) * 255).astype(np.uint8))
    border = Image.new("L", (W, H), 0)
    ImageDraw.Draw(border).rounded_rectangle((WIN_X - 2, BAR_Y - 2, WIN_X + WIN_W + 1, WIN_Y + WIN_H + 1), RADIUS + 2, fill=255)
    img.paste((58, 54, 62), (0, 0), border)
    img.paste(top, (WIN_X, BAR_Y), mask)
    return np.asarray(img).copy()


@lru_cache(maxsize=None)
def content_mask() -> np.ndarray:
    return rounded_mask(WIN_W, WIN_H, RADIUS, corners=(False, False, True, True))[..., None]


def blend(dst: np.ndarray, src: np.ndarray, x: int, y: int, alpha=None) -> None:
    """src (h, w, 3) uint8 over dst at x, y with optional alpha (h, w, 1) float or a scalar; clipped to the frame."""
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    if alpha is None:
        dst[y0:y1, x0:x1] = s
        return
    a = alpha if np.isscalar(alpha) else alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    region = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = np.rint(region + (s.astype(np.float32) - region) * a).astype(np.uint8)


def place_app(frame: np.ndarray, shot: np.ndarray, cam, scale: float) -> None:
    """Crop the camera rectangle (CSS px) out of the capture and fit it into the window."""
    x, y, w, h = (v * scale for v in cam)
    if w > WIN_W * 1.02:
        crop = shot[max(0, math.floor(y)):math.ceil(y + h), max(0, math.floor(x)):math.ceil(x + w)]
        out = cv2.resize(crop, (WIN_W, WIN_H), interpolation=cv2.INTER_AREA)
    else:
        fit = np.array([[WIN_W / w, 0, -x * WIN_W / w], [0, WIN_H / h, -y * WIN_H / h]], np.float32)
        out = cv2.warpAffine(shot, fit, (WIN_W, WIN_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    r = RADIUS + 2
    y0 = WIN_Y + WIN_H - r
    corners = [(frame[y0:y0 + r, cx:cx + r].copy(), cx) for cx in (WIN_X, WIN_X + WIN_W - r)]
    frame[WIN_Y:WIN_Y + WIN_H, WIN_X:WIN_X + WIN_W] = out
    mask = content_mask()
    for under, cx in corners:
        share = mask[WIN_H - r:, cx - WIN_X:cx - WIN_X + r]
        tile = frame[y0:y0 + r, cx:cx + r].astype(np.float32)
        frame[y0:y0 + r, cx:cx + r] = np.rint(under + (tile - under) * share).astype(np.uint8)


def to_frame(px: float, py: float, cam) -> tuple[float, float]:
    """A point in CSS px of the app to its place in the 4K frame under this camera."""
    x, y, w, h = cam
    return WIN_X + (px - x) * WIN_W / w, WIN_Y + (py - y) * WIN_H / h


@lru_cache(maxsize=None)
def cursor_sprite() -> tuple[np.ndarray, np.ndarray]:
    s = 4
    size = 96
    img = Image.new("RGBA", (size * s, size * s), (0, 0, 0, 0))
    pts = [(4, 3), (4, 71), (21, 55), (33, 82), (45, 77), (33, 51), (56, 51)]
    scaled = [(x * s, y * s) for x, y in pts]
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(x + 3 * s, y + 5 * s) for x, y in scaled], fill=(0, 0, 0, 120))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(4 * s)))
    d = ImageDraw.Draw(img)
    d.polygon(scaled, fill=(255, 255, 255, 255))
    d.line(scaled + [scaled[0]], fill=(16, 15, 18, 255), width=5 * s, joint="curve")
    arr = np.asarray(img.resize((size, size), Image.LANCZOS), np.float32)
    return arr[..., :3].astype(np.uint8), arr[..., 3:] / 255.0


def draw_cursor(frame: np.ndarray, fx: float, fy: float, click_age: int, opacity: float = 1.0) -> None:
    if 0 <= click_age < 26:
        k = click_age / 26
        r = 16 + 62 * (1 - (1 - k) ** 3)
        a = (1 - k) ** 1.5 * 0.85
        pad = int(r + 12)
        ring = Image.new("L", (pad * 2, pad * 2), 0)
        ImageDraw.Draw(ring).ellipse((pad - r, pad - r, pad + r, pad + r), outline=255, width=7)
        alpha = np.asarray(ring.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255.0 * a * opacity
        colour = np.empty((pad * 2, pad * 2, 3), np.uint8)
        colour[:] = WINE_TEXT
        blend(frame, colour, int(round(fx)) - pad, int(round(fy)) - pad, alpha)
    rgb, alpha = cursor_sprite()
    press = 0.92 if 0 <= click_age < 6 else 1.0
    if press != 1.0:
        n = round(rgb.shape[0] * press)
        rgb = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (n, n), interpolation=cv2.INTER_AREA)[..., None]
    blend(frame, rgb, int(round(fx)) - 4, int(round(fy)) - 3, alpha * opacity)


@lru_cache(maxsize=None)
def caption_sprite(num: str, title: str, sub: str) -> tuple[np.ndarray, np.ndarray]:
    s = 2
    tf, sf, nf = font(50 * s, 650), font(40 * s, 400, False), font(40 * s, 700)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    tw = probe.textlength(title, font=tf)
    sw = probe.textlength(sub, font=sf) if sub else 0
    badge = 76 * s if num else 0
    gap = 26 * s
    width = int(badge + (gap if num else 0) + tw + (gap * 1.3 + sw if sub else 0) + 8 * s)
    height = 96 * s
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = 0
    if num:
        d.ellipse((0, height / 2 - badge / 2, badge, height / 2 + badge / 2), fill=WINE + (255,))
        d.text((badge / 2, height / 2 - 2 * s), num, font=nf, fill=(255, 255, 255, 255), anchor="mm")
        x = badge + gap
    d.text((x, height / 2 - 2 * s), title, font=tf, fill=(236, 235, 238, 255), anchor="lm")
    if sub:
        d.text((x + tw + gap * 1.3, height / 2), sub, font=sf, fill=(157, 153, 162, 255), anchor="lm")
    arr = np.asarray(img.resize((width // s, height // s), Image.LANCZOS), np.float32)
    return arr[..., :3].astype(np.uint8), arr[..., 3:] / 255.0


@lru_cache(maxsize=None)
def badge_sprite(text: str) -> tuple[np.ndarray, np.ndarray]:
    s = 2
    f = font(38 * s, 650)
    tw = ImageDraw.Draw(Image.new("L", (8, 8))).textlength(text, font=f)
    width, height = int(tw + 64 * s), 70 * s
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, height - 1), 18 * s, fill=(33, 31, 35, 255), outline=(90, 40, 56, 255), width=2 * s)
    d.text((width / 2, height / 2 - 2 * s), text, font=f, fill=WINE_TEXT + (255,), anchor="mm")
    arr = np.asarray(img.resize((width // s, height // s), Image.LANCZOS), np.float32)
    return arr[..., :3].astype(np.uint8), arr[..., 3:] / 255.0


def draw_row(frame: np.ndarray, caption, badge, alpha: float = 1.0, shift: float = 0.0) -> None:
    if caption:
        rgb, a = caption_sprite(*caption)
        blend(frame, rgb, WIN_X + 6, int(ROW_Y - rgb.shape[0] / 2 + shift), a * alpha)
    if badge:
        rgb, a = badge_sprite(badge)
        blend(frame, rgb, WIN_X + WIN_W - rgb.shape[1] - 6, int(ROW_Y - rgb.shape[0] / 2), a)


def overlay_video(frame: np.ndarray, picture: np.ndarray, x: float, y: float, w: float, h: float, radius: float, alpha: float = 1.0,
                  clip_rect=None, corners=(True, True, True, True)) -> None:
    """A video picture into a rounded rectangle of the frame; clip_rect keeps it inside the window when scrolled."""
    w_i, h_i = max(2, int(round(w))), max(2, int(round(h)))
    interp = cv2.INTER_AREA if picture.shape[1] > w_i else cv2.INTER_CUBIC
    pic = cv2.resize(picture, (w_i, h_i), interpolation=interp)
    mask = rounded_mask(w_i, h_i, max(0, int(round(radius))), tuple(corners))[..., None] * alpha
    xi, yi = int(round(x)), int(round(y))
    if clip_rect:
        cx0, cy0, cx1, cy1 = clip_rect
        keep = np.zeros((h_i, w_i, 1), np.float32)
        keep[max(0, cy0 - yi):max(0, cy1 - yi), max(0, cx0 - xi):max(0, cx1 - xi)] = 1
        mask = mask * keep
    blend(frame, pic, xi, yi, mask)


if __name__ == "__main__" and sys.argv[1:] == ["backdrop"]:
    WORK.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(WORK / "backdrop.png"), cv2.cvtColor(backdrop_clean(), cv2.COLOR_RGB2BGR))
    print(WORK / "backdrop.png")

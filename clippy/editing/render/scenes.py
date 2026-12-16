"""Scene compositor for narrated promos: phone bezel, supersampled screen frames, word-triggered tap indicators,
smooth keyframed camera (<= 1.18x, 0.9 s ramp), notification banners, confetti, diagonal wipe and weak-shot filter."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

MAX_ZOOM = 1.18
DEFAULT_RAMP = 0.9
TAP_LEAD = 0.5
TAP_HOLD = 0.35
MIN_LUMA = 38.0
MIN_SHARPNESS = 45.0
EVENT_SFX = {"tap": "click", "notification": "ding", "confetti": "ding", "wipe": "whoosh"}


@dataclass(frozen=True)
class CameraMove:
    enter: float
    exit: float
    target_x: float = 0.5
    target_y: float = 0.5
    zoom: float = 1.16
    ramp: float = DEFAULT_RAMP


@dataclass(frozen=True)
class SceneEvent:
    on_word: str
    do: str
    offset: float = 0.25
    target: str = ""
    text: str = ""


@dataclass(frozen=True)
class ResolvedEvent:
    do: str
    at: float
    target: str = ""
    target_xy: tuple[float, float] | None = None
    text: str = ""


@dataclass(frozen=True)
class PhoneLayout:
    """Screen rectangle inside the 1080x1920 output frame."""

    x: int = 210
    y: int = 490
    width: int = 660
    height: int = 1215
    bezel: int = 18
    radius: int = 42

    def screen_point(self, nx: float, ny: float) -> tuple[float, float]:
        """Maps normalised [0..1] viewport coordinates to exact output canvas pixel coordinates."""
        return (self.x + float(nx) * self.width, self.y + float(ny) * self.height)

    def forbidden_rect(self, frame: tuple[int, int] = (1080, 1920)) -> tuple[float, float, float, float]:
        fw, fh = frame
        pad = self.bezel
        return (max(0.0, (self.x - pad) / fw), max(0.0, (self.y - pad) / fh),
                min(1.0, (self.width + 2 * pad) / fw), min(1.0, (self.height + 2 * pad) / fh))


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def smoothstep(v: float) -> float:
    x = _clamp(v)
    return x * x * (3.0 - 2.0 * x)


def camera_zoom(t: float, move: CameraMove | None) -> tuple[float, float, float]:
    """Returns `(zoom, cx, cy)` at time `t`; zoom never exceeds MAX_ZOOM (1.18x) and ramps smoothly over `ramp` s."""
    if move is None:
        return 1.0, 0.5, 0.5
    target_zoom = min(MAX_ZOOM, max(1.0, float(move.zoom)))
    ramp = max(0.1, float(move.ramp))
    w_in = smoothstep((t - move.enter + ramp) / ramp)
    w_out = 1.0 - smoothstep((t - move.exit) / ramp)
    weight = w_in * w_out
    zoom = 1.0 + (target_zoom - 1.0) * weight
    cx = 0.5 + (_clamp(move.target_x) - 0.5) * weight
    cy = 0.5 + (_clamp(move.target_y) - 0.5) * weight
    return round(zoom, 6), round(cx, 6), round(cy, 6)


def project_point(px: float, py: float, size: tuple[int, int], zoom: float, cx: float, cy: float) -> tuple[float, float]:
    """Projects a pre-camera canvas pixel `(px, py)` to its post-camera output pixel coordinate."""
    w, h = size
    if zoom <= 1.0001:
        return px, py
    crop_w = w / zoom
    crop_h = h / zoom
    x0 = _clamp(cx * w - crop_w / 2.0, 0.0, w - crop_w)
    y0 = _clamp(cy * h - crop_h / 2.0, 0.0, h - crop_h)
    return ((px - x0) * zoom, (py - y0) * zoom)


def apply_camera(frame: np.ndarray, zoom: float, cx: float, cy: float, *,
                 header_band_height: int = 0, header_bgr: tuple[int, int, int] = (14, 16, 22)) -> np.ndarray:
    """Applies smooth zoom toward `(cx, cy)` and optionally lays a solid dark header band so zoomed content stays clear."""
    h, w = frame.shape[:2]
    out = frame
    if zoom > 1.0005:
        crop_w = max(2, int(round(w / zoom)))
        crop_h = max(2, int(round(h / zoom)))
        x0 = int(round(_clamp(cx * w - crop_w / 2.0, 0.0, w - crop_w)))
        y0 = int(round(_clamp(cy * h - crop_h / 2.0, 0.0, h - crop_h)))
        patch = frame[y0:y0 + crop_h, x0:x0 + crop_w]
        out = cv2.resize(patch, (w, h), interpolation=cv2.INTER_LANCZOS4)
    else:
        out = frame.copy()
    if header_band_height > 0:
        band_h = min(h, int(header_band_height))
        out[:band_h, :] = header_bgr
    return out


def _fold(word: str) -> str:
    s = unicodedata.normalize("NFKD", (word or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s)


def resolve_events(events: Sequence[SceneEvent], words: Sequence[dict],
                   targets: dict[str, tuple[float, float]] | None = None,
                   default_time: float = 0.0) -> list[ResolvedEvent]:
    """Resolves word-triggered events onto exact output timestamps and normalised target coordinates."""
    tmap = targets or {}
    folded_words = [(_fold(str(w.get("word") or "")), float(w["start"])) for w in words]
    resolved: list[ResolvedEvent] = []
    for ev in events:
        needle = _fold(ev.on_word)
        at = default_time
        if needle:
            match = next((t for w, t in folded_words if w == needle or (len(needle) >= 4 and needle in w)), None)
            if match is not None:
                at = match
        at = round(max(0.0, at + float(ev.offset)), 3)
        resolved.append(ResolvedEvent(do=ev.do, at=at, target=ev.target, target_xy=tmap.get(ev.target), text=ev.text))
    return resolved


def sfx_for_events(events: Sequence[ResolvedEvent]) -> list[dict]:
    """Maps visual scene events to automatic built-in sound effect cues."""
    cues: list[dict] = []
    for ev in events:
        sound = EVENT_SFX.get(ev.do)
        if sound is not None:
            cues.append({"sound": sound, "at": ev.at, "gain_db": -10.0})
    return cues


def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    r = min(radius, w // 2, h // 2)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def compose_phone(canvas: np.ndarray, screen: np.ndarray, layout: PhoneLayout = PhoneLayout(),
                  bezel_bgr: tuple[int, int, int] = (24, 26, 32),
                  border_bgr: tuple[int, int, int] = (72, 76, 92)) -> np.ndarray:
    """Places a supersampled screen frame inside a rounded dark phone bezel on `canvas`."""
    out = canvas.copy()
    h, w = out.shape[:2]
    bx0 = max(0, layout.x - layout.bezel)
    by0 = max(0, layout.y - layout.bezel)
    bx1 = min(w, layout.x + layout.width + layout.bezel)
    by1 = min(h, layout.y + layout.height + layout.bezel)
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 0 or bh <= 0:
        return out

    bezel_mask = _rounded_mask(bw, bh, layout.radius + layout.bezel // 2)
    roi = out[by0:by1, bx0:bx1]
    roi[bezel_mask > 0] = bezel_bgr
    contours, _ = cv2.findContours(bezel_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, contours, -1, border_bgr, 2, cv2.LINE_AA)

    sx0, sy0 = max(0, layout.x), max(0, layout.y)
    sx1, sy1 = min(w, layout.x + layout.width), min(h, layout.y + layout.height)
    sw, sh = sx1 - sx0, sy1 - sy0
    if sw > 0 and sh > 0:
        fitted = cv2.resize(screen, (sw, sh), interpolation=cv2.INTER_LANCZOS4)
        smask = _rounded_mask(sw, sh, layout.radius)
        sroi = out[sy0:sy1, sx0:sx1]
        sroi[smask > 0] = fitted[smask > 0]
    return out


def tap_indicator_state(t: float, tap_time: float, target_px: tuple[float, float],
                        start_offset: tuple[float, float] = (90.0, 140.0)) -> tuple[float, float, float] | None:
    """Returns `(x, y, phase)` for a tap indicator that glides in 0.5 s before `tap_time` and lands on `target_px`."""
    if t < tap_time - TAP_LEAD or t > tap_time + TAP_HOLD:
        return None
    tx, ty = target_px
    if t < tap_time:
        p = smoothstep((t - (tap_time - TAP_LEAD)) / TAP_LEAD)
        x = tx + start_offset[0] * (1.0 - p)
        y = ty + start_offset[1] * (1.0 - p)
        return (x, y, 0.0)
    press = _clamp((t - tap_time) / TAP_HOLD)
    return (tx, ty, press)


def draw_tap(frame: np.ndarray, x: float, y: float, press: float,
             accent_bgr: tuple[int, int, int] = (0, 224, 255)) -> np.ndarray:
    """Draws the tap indicator and expanding press ripple centred at `(round(x), round(y))`."""
    out = frame.copy()
    cx, cy = int(round(x)), int(round(y))
    overlay = out.copy()
    if press > 0.0:
        ring_r = int(round(20 + 46 * press))
        cv2.circle(overlay, (cx, cy), ring_r, accent_bgr, 4, cv2.LINE_AA)
        alpha = max(0.0, 0.85 * (1.0 - press))
        cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0.0, out)
    dot_r = 16 if press < 0.2 else max(10, int(round(16 * (1.0 - 0.3 * press))))
    cv2.circle(out, (cx, cy), dot_r + 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), dot_r, accent_bgr, -1, cv2.LINE_AA)
    return out


def draw_notification(frame: np.ndarray, title: str, body: str, progress: float, *,
                      bg_bgr: tuple[int, int, int] = (24, 26, 36),
                      accent_bgr: tuple[int, int, int] = (0, 224, 255)) -> np.ndarray:
    """Slides a branded push notification card into the upper screen with subtle entry vibration."""
    out = frame.copy()
    h, w = out.shape[:2]
    p = smoothstep(progress)
    card_w = min(w - 80, 920)
    card_h = 170
    shake = int(round(6.0 * math.sin(progress * 28.0) * max(0.0, 1.0 - progress * 2.5)))
    x0 = (w - card_w) // 2 + shake
    y0 = int(round(-card_h + (240 + card_h) * p))
    if y0 + card_h <= 0 or y0 >= h:
        return out
    cy0, cy1 = max(0, y0), min(h, y0 + card_h)
    cx0, cx1 = max(0, x0), min(w, x0 + card_w)
    if cy1 <= cy0 or cx1 <= cx0:
        return out
    mask = _rounded_mask(cx1 - cx0, cy1 - cy0, 28)
    roi = out[cy0:cy1, cx0:cx1]
    roi[mask > 0] = bg_bgr
    cv2.rectangle(out, (cx0 + 24, cy0 + 28), (cx0 + 36, min(cy1 - 28, cy0 + card_h - 28)), accent_bgr, -1)
    cv2.putText(out, title[:42], (cx0 + 56, cy0 + 72), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, body[:56], (cx0 + 56, cy0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 215, 225), 2, cv2.LINE_AA)
    return out


def draw_confetti(frame: np.ndarray, t_since: float, origin: tuple[float, float] = (540.0, 860.0),
                  count: int = 60, seed: int = 7) -> np.ndarray:
    """Deterministic seeded confetti burst over `frame` for `0 <= t_since <= 2.2` seconds."""
    if t_since < 0.0 or t_since > 2.2:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-math.pi * 0.92, -math.pi * 0.08, count)
    speeds = rng.uniform(320.0, 980.0, count)
    sizes = rng.integers(8, 18, count)
    palette = ((0, 224, 255), (60, 140, 255), (90, 255, 110), (255, 120, 210), (255, 255, 255))
    ox, oy = origin
    gravity = 920.0
    for i in range(count):
        vx = math.cos(angles[i]) * speeds[i]
        vy = math.sin(angles[i]) * speeds[i]
        px = int(round(ox + vx * t_since))
        py = int(round(oy + vy * t_since + 0.5 * gravity * t_since * t_since))
        if 0 <= px < w and 0 <= py < h:
            sz = int(sizes[i])
            cv2.rectangle(out, (px - sz // 2, py - sz // 3), (px + sz // 2, py + sz // 3), palette[i % len(palette)], -1)
    return out


def diagonal_wipe(frame_a: np.ndarray, frame_b: np.ndarray, progress: float) -> np.ndarray:
    """Smooth diagonal wipe from `frame_a` to `frame_b` (`progress` in 0..1)."""
    p = smoothstep(progress)
    if p <= 0.0:
        return frame_a.copy()
    if p >= 1.0:
        return frame_b.copy()
    h, w = frame_a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    diag = (xx / max(1, w) + yy / max(1, h)) * 0.5
    mask = diag <= p
    out = frame_a.copy()
    out[mask] = frame_b[mask]
    return out


def shot_quality(frame: np.ndarray) -> tuple[float, float]:
    """Returns `(mean_luma, laplacian_sharpness)` to reject dark or motion-blurred footage under captions."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    luma = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return round(luma, 2), round(sharpness, 2)


def is_usable_shot(frame: np.ndarray, min_luma: float = MIN_LUMA, min_sharpness: float = MIN_SHARPNESS) -> bool:
    luma, sharpness = shot_quality(frame)
    return luma >= min_luma and sharpness >= min_sharpness


def filter_usable_frames(frames: Sequence[np.ndarray], min_luma: float = MIN_LUMA,
                         min_sharpness: float = MIN_SHARPNESS) -> list[int]:
    return [i for i, f in enumerate(frames) if is_usable_shot(f, min_luma=min_luma, min_sharpness=min_sharpness)]

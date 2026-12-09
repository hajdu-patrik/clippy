"""cv2.warpAffine's Lanczos scale-and-shift, byte for byte, in a fraction of its time."""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from .tools import log

PHASES = 32
STEPS = np.arange(-3, 5)
FLAGS = {"flags": cv2.INTER_LANCZOS4, "borderMode": cv2.BORDER_REPLICATE}
TILE_X, TILE_Y = 64, 32
MAX_REDO = 0.25
_local = threading.local()
_checked: list[bool] = []
_check_lock = threading.Lock()


def _taps() -> np.ndarray:
    """OpenCV's interpolateLanczos4 for the 32 sub-pixel phases, with its float32 roundings."""
    s45 = 0.70710678118654752440084436210485
    cs = ((1, 0), (-s45, -s45), (0, 1), (s45, -s45), (-1, 0), (s45, s45), (0, -1), (-s45, s45))
    taps = np.zeros((PHASES, 8), np.float32)
    for i in range(PHASES):
        x = np.float32(i / PHASES)
        y0 = -(float(x) + 3) * math.pi * 0.25
        s0, c0 = math.sin(y0), math.cos(y0)
        total = np.float32(0)
        for k in range(8):
            d = np.float32(x + np.float32(3 - k))
            y = -float(d) * math.pi * 0.25
            taps[i, k] = (np.float32((cs[k][0] * s0 + cs[k][1] * c0) / (y * y)) if abs(d) >= np.float32(1e-6)
                          else np.float32(1e30))
            total = np.float32(total + taps[i, k])
        taps[i] *= np.float32(1) / total
    return taps


def _kernels(taps: np.ndarray) -> np.ndarray:
    """OpenCV's 8-bit 8x8 kernels: the float products rounded to 1/32768, the centre corrected to a sum of one."""
    w = np.rint(taps[:, None, :, None] * taps[None, :, None, :] * np.float32(32768)).astype(np.int64)
    diff = w.sum(axis=(2, 3)) - 32768
    centre = w[:, :, 4:6, 4:6].reshape(PHASES, PHASES, 4)
    pick = np.where(diff < 0, centre.argmax(axis=2), centre.argmin(axis=2))
    i, j = np.indices((PHASES, PHASES))
    w[i, j, 4 + pick // 2, 4 + pick % 2] -= diff
    return w


def _bounds(taps: np.ndarray) -> tuple[float, float]:
    """How far the rounded 8-bit sum can be from the separable float one: per unit of local contrast, and at most
    from float32 arithmetic (doubled for safety)."""
    t = taps.astype(np.float64)
    rest = _kernels(taps) - t[:, None, :, None] * t[None, :, None, :] * 32768
    reach = np.abs(t).sum(axis=1).max()
    slope = np.abs(rest).sum(axis=(2, 3)).max() / 32768 / 2
    margin = 2 * (18 * reach * reach * 255 * 2.0 ** -24 + 255 * np.abs(rest.sum(axis=(2, 3))).max() / 32768)
    return float(slope), float(margin)


TAPS = _taps()
SLOPE, MARGIN = _bounds(TAPS)
LIMIT = (np.arange(256) * SLOPE + MARGIN).astype(np.float32).reshape(1, 256)


def _grid(m: np.ndarray, width: int, height: int):
    """warpAffine's fixed-point source position of every output column and row: whole pixel and 1/32 phase."""
    a, b, c, d, e, f = (float(v) for v in m.ravel())
    det = a * e - b * d
    det = 1.0 / det if det != 0 else 0.0
    a, b, d, e = e * det, b * -det, d * -det, a * det
    c, f = -a * c - b * f, -d * c - e * f
    x = (np.rint(c * 1024).astype(np.int64) + 16 + np.rint(a * np.arange(width, dtype=np.float64) * 1024)
         .astype(np.int64)) >> 5
    y = (np.rint((e * np.arange(height, dtype=np.float64) + f) * 1024).astype(np.int64) + 16) >> 5
    return x >> 5, x & 31, y >> 5, y & 31


def _buffer(name: str, shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
    """Per-thread scratch arrays: fresh multi-megabyte arrays every frame cost page faults that threads queue on."""
    n = math.prod(shape)
    held = getattr(_local, name, None)
    if held is None or held.size < n or held.dtype != dtype:
        held = np.empty(n, dtype)
        setattr(_local, name, held)
    return held[:n].reshape(shape)


def _bands(pos: np.ndarray, phase: np.ndarray, size: int, lo: int, tile: int):
    """The 8-tap rows of the separable pass as dense tiles: (start, end, first input, end input) and the weights."""
    n = len(pos)
    taps = np.clip(pos[:, None] + STEPS, 0, size - 1) - lo
    starts = np.arange(0, n, tile)
    ends = np.minimum(starts + tile, n)
    k0, k1 = taps[starts, 0], taps[ends - 1, -1] + 1
    width = int((k1 - k0).max())
    which = np.arange(n) // tile
    at = (which[:, None] * tile + (np.arange(n) % tile)[:, None]) * width + taps - k0[which][:, None]
    w = np.bincount(at.ravel(), TAPS[phase].ravel(), len(starts) * tile * width).astype(np.float32)
    return list(zip(starts.tolist(), ends.tolist(), k0.tolist(), k1.tolist())), w.reshape(len(starts), tile, width)


def _fast(src: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Separable float32 Lanczos through banded matrix products; a pixel whose float sum lies too close to a rounding
    edge for the bound to decide gets OpenCV's own integer sum (cv2.remap on warpAffine's fixed-point map)."""
    ow, oh = size
    H, W = src.shape[:2]
    sx, fx, sy, fy = _grid(m, ow, oh)
    if max(abs(int(sx[0])), abs(int(sx[-1])), abs(int(sy[0])), abs(int(sy[-1]))) > 30000:
        return None
    r0, r1 = min(H - 1, max(0, int(sy[0]) - 3)), max(0, min(H - 1, int(sy[-1]) + 4))
    c0, c1 = min(W - 1, max(0, int(sx[0]) - 3)), max(0, min(W - 1, int(sx[-1]) + 4))
    win = src[r0:r1 + 1, c0:c1 + 1]
    nr, nc = win.shape[:2]
    planes = _buffer("planes", (3, nr, nc))
    np.copyto(planes, win.transpose(2, 0, 1))
    planes = planes.reshape(3 * nr, nc)
    across = _buffer("across", (3 * nr, ow))
    tiles, w = _bands(sx, fx, W, c0, TILE_X)
    for k, (a, b, k0, k1) in enumerate(tiles):
        np.matmul(planes[:, k0:k1], w[k, :b - a, :k1 - k0].T, out=across[:, a:b])
    across = across.reshape(3, nr, ow)
    full = _buffer("full", (3, oh, ow))
    tiles, w = _bands(sy, fy, H, r0, TILE_Y)
    for k, (a, b, k0, k1) in enumerate(tiles):
        np.matmul(w[k, :b - a, :k1 - k0], across[:, k0:k1], out=full[:, a:b])
    kernel = np.ones((8, 8), np.uint8)
    spread = cv2.subtract(cv2.dilate(win, kernel, anchor=(3, 3)), cv2.erode(win, kernel, anchor=(3, 3)))
    s0, s1, s2 = cv2.split(spread)
    spread = cv2.transpose(cv2.max(cv2.max(s0, s1), s2))
    near = cv2.transpose(np.take(spread, np.clip(sx, c0, c1) - c0, axis=0))
    near = np.take(near, np.clip(sy, r0, r1) - r0, axis=0)
    limit = cv2.LUT(near, LIMIT, dst=_buffer("limit", (oh, ow)))
    high = _buffer("high", (oh, ow), np.uint8)
    unsure = _buffer("unsure", (oh, ow), np.uint8)
    other = _buffer("other", (oh, ow), np.uint8)
    out = []
    for ch in range(3):
        low = cv2.subtract(full[ch], limit, dtype=cv2.CV_8U)
        high = cv2.add(full[ch], limit, dst=high, dtype=cv2.CV_8U)
        if ch:
            other = cv2.compare(low, high, cv2.CMP_NE, dst=other)
            unsure = cv2.bitwise_or(unsure, other, dst=unsure)
        else:
            unsure = cv2.compare(low, high, cv2.CMP_NE, dst=unsure)
        out.append(low)
    img = cv2.merge(out)
    redo = cv2.findNonZero(unsure)
    if redo is None:
        return img
    n = len(redo)
    if n > MAX_REDO * ow * oh:
        return None
    rx, ry = redo[:, 0, 0], redo[:, 0, 1]
    pad = -n % 1024
    px, py = np.pad(rx, (0, pad), mode="edge"), np.pad(ry, (0, pad), mode="edge")
    xy = np.stack([sx[px], sy[py]], axis=-1).astype(np.int16).reshape(-1, 1024, 2)
    phase = (fy[py] * PHASES + fx[px]).astype(np.uint16).reshape(-1, 1024)
    img[ry, rx] = cv2.remap(src, xy, phase, cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]
    return img


def _self_check() -> bool:
    """The replica of OpenCV's tables and coordinates is checked against this OpenCV once, before it is trusted."""
    img = cv2.GaussianBlur(np.random.default_rng(7).integers(0, 256, (90, 160, 3), np.uint8), (0, 0), 1.5)
    for sx, sy, tx, ty in ((2.3, 2.3, -40.0, -10.0), (0.7, 0.75, 3.5, -2.25), (1.37, 1.6, 10.0, 20.0)):
        m = np.float32([[sx, 0, tx], [0, sy, ty]])
        if not np.array_equal(_fast(img, m, (96, 120)), cv2.warpAffine(img, m, (96, 120), **FLAGS)):
            log("[render] the fast Lanczos warp does not match this OpenCV: using cv2.warpAffine")
            return False
    return True


def _trusted() -> bool:
    if not _checked:
        with _check_lock:
            if not _checked:
                _checked.append(_self_check())
    return _checked[0]


def warp(src: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """cv2.warpAffine(src, m, size, INTER_LANCZOS4, BORDER_REPLICATE), the same bytes; a scale and shift of a BGR
    frame takes the fast path."""
    if (src.dtype == np.uint8 and src.ndim == 3 and src.shape[2] == 3 and m[0, 1] == 0 and m[1, 0] == 0
            and m[0, 0] > 0 and m[1, 1] > 0 and _trusted()):
        out = _fast(src, m, size)
        if out is not None:
            return out
    return cv2.warpAffine(src, m, size, **FLAGS)

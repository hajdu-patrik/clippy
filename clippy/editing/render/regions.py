"""Where a hidden region is on the frame, and the filters that hide it: a patch is cut out, blurred or pixelated and
laid back over the picture while the span lasts, at a fixed place or along a face track."""

from __future__ import annotations

from dataclasses import dataclass

from ...facetracks import FaceTrack
from ...tools import ClippyError
from ...tracking import Cover, Followed
from ..timeline import RegionLayer
from .graph import Expr, Filter

BASE_W, BASE_H = 1080, 1920
PADDING = 0.3
MAX_KEYS = 48
GRACE = 0.3
MIN_PATCH = 16
BLUR_SHARE = (0.1, 0.3)
BLOCK_SHARE = (0.08, 0.2)
MIN_BLOCK = 8


@dataclass(frozen=True)
class Placement:
    """The patch: its size in pixels, the expressions of its top-left corner and the time it is on."""

    width: int
    height: int
    x: str
    y: str
    start: float
    end: float

    def enable(self) -> Expr:
        return Expr.between(self.start, self.end)

    def filters(self, layer: RegionLayer) -> list[Filter]:
        """The patch's own filters: what makes it unreadable, after it has been cut out."""
        shortest = min(self.width, self.height)
        if layer.effect == "blur":
            share = BLUR_SHARE[0] + (BLUR_SHARE[1] - BLUR_SHARE[0]) * layer.strength
            return [Filter.of("gblur", sigma=round(max(6.0, share * shortest), 1))]
        share = BLOCK_SHARE[0] + (BLOCK_SHARE[1] - BLOCK_SHARE[0]) * layer.strength
        block = max(MIN_BLOCK, round(share * shortest))
        small = (max(2, round(self.width / block)), max(2, round(self.height / block)))
        return [Filter.of("scale", *small, flags="area"), Filter.of("scale", self.width, self.height, flags="neighbor")]


def even(value: float, low: int, high: int) -> int:
    return int(min(max(round(value / 2) * 2, low), high - high % 2))


def lerp_expr(points: list[tuple[float, float]]) -> str:
    """A value that moves in a straight line between the points (time, value), and holds the first before and the
    last after."""
    if len({round(v, 1) for _, v in points}) == 1:
        return f"{points[0][1]:.1f}"
    expr = f"{points[-1][1]:.1f}"
    for (t0, v0), (t1, v1) in reversed(list(zip(points, points[1:]))):
        slope = (v1 - v0) / (t1 - t0)
        expr = f"if(lt(t,{t1:.3f}),({v0:.1f}+({slope:.3f})*(t-{t0:.3f})),{expr})"
    return f"if(lt(t,{points[0][0]:.3f}),{points[0][1]:.1f},{expr})"


def thinned(items: list, limit: int) -> list:
    if len(items) <= limit:
        return items
    picks = sorted({round(i * (len(items) - 1) / (limit - 1)) for i in range(limit)})
    return [items[i] for i in picks]


def box_placement(layer: RegionLayer, size: tuple[int, int], window: tuple[float, float]) -> Placement:
    w, h = size
    box = layer.box
    pw, ph = even(box.w * w, MIN_PATCH, w), even(box.h * h, MIN_PATCH, h)
    x, y = min(max(round(box.x * w), 0), w - pw), min(max(round(box.y * h), 0), h - ph)
    return Placement(pw, ph, str(x), str(y), *window)


def track_placement(layer: RegionLayer, track: FaceTrack, size: tuple[int, int], window: tuple[float, float],
                    hold: bool = False) -> Placement:
    """`hold`: the path is one the tracker made from the span's start, so the patch stays where it was last seen to the
    span's end instead of ending with the path."""
    w, h = size
    if w > h:
        raise ClippyError(key="edit.track_format")
    top = round((BASE_H - h) * 0.4) if (w, h) != (BASE_W, BASE_H) else 0
    start, end = window if hold else (max(window[0], track.start - GRACE), min(window[1], track.end + GRACE))
    if end <= start:
        raise ClippyError(key="edit.track_absent", track=track.id, start=round(track.start, 1), end=round(track.end, 1))
    smooth = track.smoothed()
    samples = list(zip(smooth.times, smooth.boxes))
    seen = thinned([s for s in samples if start - 0.2 <= s[0] <= end + 0.2]
                   or [min(samples, key=lambda s: abs(s[0] - start))], MAX_KEYS)
    pw = even(max(b[2] for _, b in seen) * BASE_W * (1 + 2 * PADDING), MIN_PATCH, w)
    ph = even(max(b[3] for _, b in seen) * BASE_H * (1 + 2 * PADDING), MIN_PATCH, h)
    xs, ys = [], []
    for t, (bx, by, bw, bh) in seen:
        cx, cy = (bx + bw / 2) * BASE_W, (by + bh / 2) * BASE_H - top
        xs.append((t, min(max(cx - pw / 2, 0), w - pw)))
        ys.append((t, min(max(cy - ph / 2, 0), h - ph)))
    return Placement(pw, ph, lerp_expr(xs), lerp_expr(ys), start, end)


def cover_placement(cover: Cover, size: tuple[int, int], window: tuple[float, float]) -> Placement | None:
    """The patch that hides the area being searched while a followed thing is lost, or None when it is off the frame."""
    w, h = size
    top = round((BASE_H - h) * 0.4) if (w, h) != (BASE_W, BASE_H) else 0
    fx, fy, fw, fh = cover.box
    x0, y0 = max(0.0, fx * BASE_W), max(0.0, fy * BASE_H - top)
    x1, y1 = min(float(w), (fx + fw) * BASE_W), min(float(h), (fy + fh) * BASE_H - top)
    start, end = max(window[0], cover.start), min(window[1], cover.end)
    if x1 - x0 < 1 or y1 - y0 < 1 or end <= start:
        return None
    pw, ph = even(x1 - x0, MIN_PATCH, w), even(y1 - y0, MIN_PATCH, h)
    return Placement(pw, ph, str(min(max(round(x0), 0), w - pw)), str(min(max(round(y0), 0), h - ph)), start, end)


def followed_placements(layer: RegionLayer, path: Followed, size: tuple[int, int], window: tuple[float, float]) -> list[Placement]:
    """A run of the path is a patch that moves with the thing and holds where it was last seen to the run's end; a
    stretch where the thing was lost is a patch over the area searched, which grows in steps until it is found again."""
    out = []
    last = len(path.runs) - 1
    for n, run in enumerate(path.runs):
        open_end = n == last and not any(c.start >= run.end - 1e-6 for c in path.covers)
        span = (window[0] if n == 0 else max(window[0], run.start), window[1] if open_end else min(window[1], run.end))
        if span[1] > span[0]:
            out.append(track_placement(layer, run.track, size, span, hold=True))
    out += [p for c in path.covers if (p := cover_placement(c, size, window)) is not None]
    return out


def placements(layer: RegionLayer, tracks: dict[int, FaceTrack], key: str, size: tuple[int, int], duration: float,
               followed: dict[str, Followed] | None = None) -> list[Placement]:
    """Every patch a region needs: one for a fixed box or a face track, several for a followed thing."""
    if not layer.follow:
        return [placement(layer, tracks, key, size, duration)]
    path = (followed or {}).get(layer.id)
    if path is None or not path.runs:
        raise ClippyError(key="edit.follow_lost", layer=layer.id)
    window = (layer.span.start, min(layer.span.end, duration)) if layer.span else (0.0, duration)
    return followed_placements(layer, path, size, window)


def placement(layer: RegionLayer, tracks: dict[int, FaceTrack], key: str, size: tuple[int, int],
              duration: float) -> Placement:
    window = (layer.span.start, min(layer.span.end, duration)) if layer.span else (0.0, duration)
    if layer.track is None:
        return box_placement(layer, size, window)
    if layer.base != key:
        raise ClippyError(key="edit.track_stale", layer=layer.id)
    track = tracks.get(layer.track)
    if track is None:
        raise ClippyError(key="edit.no_track", track=layer.track, known=", ".join(map(str, sorted(tracks))) or "none")
    return track_placement(layer, track, size, window)

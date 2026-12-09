"""Helpers that turn recorded segments into the list of frame descriptions build.py renders."""
import json

from stage import WORK

VIEW_W, VIEW_H = 1280, 720
FULL = [0, 0, VIEW_W, VIEW_H]
CLIPS = WORK / "clips"


def meta(segment: str) -> dict:
    return json.loads((WORK / "seg" / segment / "meta.json").read_text(encoding="utf-8"))


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 4 * x * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def cam_around(cx: float, cy: float, zoom: float) -> list[float]:
    """The camera rectangle (CSS px) of this zoom centred on a point, kept inside the page."""
    w, h = VIEW_W / zoom, VIEW_H / zoom
    return [min(VIEW_W - w, max(0, cx - w / 2)), min(VIEW_H - h, max(0, cy - h / 2)), w, h]


def cam_track(keys: list[tuple[int, list[float]]], n: int) -> list[list[float]]:
    """A camera per frame from (frame, camera) keys with eased moves between them; it holds before the first and after the last."""
    out = []
    for i in range(n):
        if i <= keys[0][0]:
            out.append(list(keys[0][1]))
        elif i >= keys[-1][0]:
            out.append(list(keys[-1][1]))
        else:
            (f0, c0), (f1, c1) = next(pair for pair in zip(keys, keys[1:]) if pair[0][0] <= i <= pair[1][0])
            k = ease((i - f0) / max(1, f1 - f0))
            out.append([a + (b - a) * k for a, b in zip(c0, c1)])
    return out


def app(segment: str, frames: list[int], cams: list[list[float]], cap=None, badge=None) -> list[dict]:
    return [{"k": "app", "seg": segment, "i": int(i), "cam": cam, "caps": [[list(cap), 1.0, 0.0]] if cap else [], "badge": badge}
            for i, cam in zip(frames, cams)]


def card(segment: str, frames: list[int]) -> list[dict]:
    return [{"k": "card", "seg": segment, "i": int(i)} for i in frames]


def cap_in(frames: list[dict], n: int = 24) -> list[dict]:
    """The caption of these frames rises in over the first n."""
    for j, f in enumerate(frames[:n]):
        k = ease((j + 1) / n)
        f["caps"] = [[c, a * k, (1 - k) * 26] for c, a, _ in f["caps"]]
    return frames


def cap_out(frames: list[dict], n: int = 14) -> list[dict]:
    for j, f in enumerate(frames[-n:]):
        k = 1 - ease((j + 1) / n)
        f["caps"] = [[c, a * k, s] for c, a, s in f["caps"]]
    return frames


def cross(a: list[dict], b: list[dict], n: int = 24) -> list[dict]:
    """a then b, the last n frames of a dissolving into the first n of b."""
    n = min(n, len(a), len(b))
    mixed = [{**a[len(a) - n + j], "mix": [b[j], ease((j + 1) / (n + 1))]} for j in range(n)]
    return a[:len(a) - n] + mixed + b[n:]


def fade(frames: list[dict], head: int = 0, tail: int = 0) -> list[dict]:
    for j in range(head):
        frames[j]["fade"] = ease((j + 1) / head)
    for j in range(tail):
        frames[len(frames) - 1 - j]["fade"] = ease((j + 1) / tail)
    return frames


def resample(lo: int, hi: int, n: int) -> list[int]:
    """n frame numbers spread evenly over lo..hi-1: how a long wait is shown in a short time."""
    if hi - lo <= 1:
        return [lo] * n
    return [min(hi - 1, lo + round(j * (hi - 1 - lo) / max(1, n - 1))) for j in range(n)]


def seconds_between(segment: dict, lo: int, hi: int) -> float:
    return (segment["frames"][hi - 1]["real"] - segment["frames"][lo]["real"]) / 1000


def overlay(frames: list[dict], pictures: str, start: int, rect, radius: float, count: int, fade_in: int = 10, fade_out: int = 10, **extra) -> None:
    """Play the numbered pictures in a folder over frames[start:start + count], one picture per frame."""
    for j in range(min(count, len(frames) - start)):
        a = min(1.0, (j + 1) / fade_in if fade_in else 1.0, (count - j) / fade_out if fade_out else 1.0)
        frames[start + j].setdefault("ov", []).append({"src": pictures, "i": j, "rect": list(rect), "radius": radius, "a": a, **extra})


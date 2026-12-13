"""Following a box from frame to frame. A `Tracker` starts from a box on one frame and, for each next frame, gives where
the box went, how sure it is and the area it searched; a face is followed by detecting faces (the one nearest the last
box that still looks like it, with template matching bridging frames without a detection), anything else by template
matching, which needs nothing the interpreter has not got already. `follow` turns the frames into runs where the target
was sure and covers where it was lost, so that a loss is never silent. The limits are first guesses; those measured on
one real clip are named in docs/quality.md."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol, Sequence

import cv2
import numpy as np

from .facetracks import TRACK_STEP, FaceTrack
from .tools import ClippyError

Rect = tuple[float, float, float, float]
Faces = Callable[[np.ndarray], Sequence[tuple[Rect, float]]]
MIN_CONFIDENCE = 0.6
SEARCH = 0.6
MIN_SIDE = 8
FLAT = 2.0
FACE_IOU = 0.3
FACE_REACH = 1.0
REACH_GROWTH = 0.15
MIN_LOOK = 0.63
BRIDGE_FRAMES = 10
GRACE = 0.4
COVER_STEP = 0.5
MAX_PATCHES = 12


@dataclass(frozen=True)
class Tracked:
    box: Rect
    confidence: float
    area: Rect | None = None

    def found(self, minimum: float = MIN_CONFIDENCE) -> bool:
        return self.confidence >= minimum


class Tracker(Protocol):
    def start(self, frame: np.ndarray, box: Rect) -> None:
        """Takes the box (x, y, w, h in pixels) on this frame as the thing to follow."""

    def update(self, frame: np.ndarray) -> Tracked:
        """Where the box is on the next frame, and the confidence in [0, 1] that it is still the same thing. `area`
        is the part of the frame that was searched, when the tracker can say."""


def grey(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def crop_box(image: np.ndarray, box: Rect) -> Rect:
    height, width = image.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, round(x))), int(max(0, round(y)))
    x1, y1 = int(min(width, round(x + w))), int(min(height, round(y + h)))
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        raise ClippyError(key="error.track_box", min=MIN_SIDE)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


class TemplateTracker:
    """Template matching in a window around the last box. The window grows while the target is lost, so it can be found
    again; the template becomes the last sure patch, never one of a weak match."""

    def __init__(self, search: float = SEARCH):
        self.search = search
        self.template: np.ndarray | None = None
        self.box: Rect = (0.0, 0.0, 0.0, 0.0)
        self.lost = 0

    def start(self, frame: np.ndarray, box: Rect) -> None:
        image = grey(frame)
        self.box = crop_box(image, box)
        x, y, w, h = (int(v) for v in self.box)
        self.template, self.lost = image[y:y + h, x:x + w].astype(np.float32), 0

    def update(self, frame: np.ndarray) -> Tracked:
        if self.template is None:
            raise ClippyError(key="error.track_not_started")
        image = grey(frame)
        height, width = image.shape
        x, y, w, h = self.box
        reach = self.search * max(w, h) * (1 + self.lost)
        x0, y0 = int(max(0, x - reach)), int(max(0, y - reach))
        x1, y1 = int(min(width, x + w + reach)), int(min(height, y + h + reach))
        area = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        window = image[y0:y1, x0:x1].astype(np.float32)
        th, tw = self.template.shape
        if window.shape[0] < th or window.shape[1] < tw:
            self.lost += 1
            return Tracked(self.box, 0.0, area)
        scores = cv2.matchTemplate(window, self.template, cv2.TM_CCOEFF_NORMED)
        _, best, _, at = cv2.minMaxLoc(scores)
        confidence = float(min(max(best, 0.0), 1.0)) if np.isfinite(best) else 0.0
        if window[at[1]:at[1] + th, at[0]:at[0] + tw].std() < FLAT:
            confidence = 0.0
        if confidence < MIN_CONFIDENCE:
            self.lost += 1
            return Tracked(self.box, confidence, area)
        self.lost = 0
        self.box = (float(x0 + at[0]), float(y0 + at[1]), float(tw), float(th))
        self.template = image[int(self.box[1]):int(self.box[1]) + th, int(self.box[0]):int(self.box[0]) + tw].astype(np.float32)
        return Tracked(self.box, confidence, area)


def colour_look(frame: np.ndarray, box: Rect) -> np.ndarray:
    """What a face looks like in colour: a normalised hue and saturation histogram of its box."""
    height, width = frame.shape[:2]
    x, y, w, h = box
    patch = frame[int(max(0, y)):int(min(height, y + h)), int(max(0, x)):int(min(width, x + w))]
    hist = cv2.calcHist([cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)], [0, 1], None, [12, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)


def colour_match(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _overlap(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)


def face_in(faces: Sequence[tuple[Rect, float]], box: Rect) -> tuple[Rect, float] | None:
    """The detected face that the box holds (the one it overlaps most, at least FACE_IOU), or None."""
    best = max(faces, key=lambda f: _overlap(f[0], box), default=None)
    return best if best is not None and _overlap(best[0], box) >= FACE_IOU else None


class FaceFollower:
    """A face followed by detection: on each frame the face nearest the last box that looks like it (colour, so a
    cut to another person is not followed), within a reach that grows with the frames lost; a frame without a detection
    is bridged by template matching for a few frames, then the face is lost."""

    def __init__(self, detect: Faces, growth: float = REACH_GROWTH, likeness: float = MIN_LOOK):
        self.detect, self.growth, self.likeness = detect, growth, likeness
        self.box: Rect = (0.0, 0.0, 0.0, 0.0)
        self.look: np.ndarray | None = None
        self.bridge = TemplateTracker()
        self.lost = self.unseen = 0

    def start(self, frame: np.ndarray, box: Rect) -> None:
        held = face_in(self.detect(frame), box)
        if held is None:
            raise ClippyError(key="error.track_no_face")
        self.box, self.look, self.lost, self.unseen = held[0], colour_look(frame, held[0]), 0, 0
        self._anchor(frame)

    def _anchor(self, frame: np.ndarray) -> None:
        try:
            self.bridge.start(frame, self.box)
        except ClippyError:
            self.bridge.template = None

    def update(self, frame: np.ndarray) -> Tracked:
        if self.look is None:
            raise ClippyError(key="error.track_not_started")
        x, y, w, h = self.box
        reach = max(w, h) * (FACE_REACH + self.growth * self.lost)
        near = []
        for face, score in self.detect(frame):
            distance = float(np.hypot(face[0] + face[2] / 2 - x - w / 2, face[1] + face[3] / 2 - y - h / 2))
            if distance <= reach and colour_match(self.look, colour_look(frame, face)) >= self.likeness:
                near.append((distance, face, score))
        if near:
            _, face, score = min(near, key=lambda n: n[0])
            self.box, self.lost, self.unseen = face, 0, 0
            self._anchor(frame)
            return Tracked(face, max(score, MIN_CONFIDENCE))
        self.unseen += 1
        if self.unseen <= BRIDGE_FRAMES and self.bridge.template is not None:
            bridged = self.bridge.update(frame)
            if bridged.found():
                self.box, self.lost = bridged.box, 0
                return bridged
        self.lost += 1
        wide = max(w, h) * (FACE_REACH + self.growth * self.lost)
        return Tracked(self.box, 0.0, (x - wide, y - wide, w + 2 * wide, h + 2 * wide))


def chosen(frame: np.ndarray, box: Rect, detect: Faces) -> Tracker:
    """The face follower when the box holds a face on this first frame, the template tracker for anything else."""
    return FaceFollower(detect) if face_in(detect(frame), box) is not None else TemplateTracker()


@dataclass(frozen=True)
class Run:
    """A stretch where the target was sure: its samples (seconds, fractions of the frame) and the time it is on."""

    track: FaceTrack
    start: float
    end: float


@dataclass(frozen=True)
class Cover:
    """A stretch where the target was lost: the box (fractions of the frame) that hides what was being searched."""

    start: float
    end: float
    box: Rect


@dataclass(frozen=True)
class Followed:
    runs: tuple[Run, ...]
    covers: tuple[Cover, ...] = ()
    sure: float = 1.0
    regained: bool = True

    @property
    def lost_seconds(self) -> float:
        return round(sum(c.end - c.start for c in self.covers), 1)


def _fractions(box: Rect, size: tuple[int, int]) -> Rect:
    return box[0] / size[0], box[1] / size[1], box[2] / size[0], box[3] / size[1]


def _union(boxes: Iterable[Rect]) -> Rect:
    items = list(boxes)
    x0, y0 = min(b[0] for b in items), min(b[1] for b in items)
    x1, y1 = max(b[0] + b[2] for b in items), max(b[1] + b[3] for b in items)
    return x0, y0, x1 - x0, y1 - y0


def _capped(runs: list[Run], covers: list[Cover], until: float) -> tuple[list[Run], list[Cover]]:
    """At most MAX_PATCHES runs and covers: what comes after the last one kept is hidden as one cover over the union of
    their boxes, which is the safe side."""
    if len(runs) + len(covers) <= MAX_PATCHES:
        return runs, covers
    ordered = sorted([*runs, *covers], key=lambda item: item.start)
    keep, rest = ordered[:MAX_PATCHES - 1], ordered[MAX_PATCHES - 1:]
    boxes = [b for item in rest for b in (item.track.boxes if isinstance(item, Run) else [item.box])]
    merged = Cover(rest[0].start, until, _union(boxes))
    return [i for i in keep if isinstance(i, Run)], [*(i for i in keep if isinstance(i, Cover)), merged]


def follow(frames: Iterable[tuple[float, np.ndarray]], box: Rect, tracker: Tracker | None = None, rate: float = 25.0,
           minimum: float = MIN_CONFIDENCE, grace: float = GRACE, until: float | None = None) -> Followed | None:
    """The path of `box`, given on the first frame. Where the tracker is sure the samples (every `TRACK_STEP` seconds)
    make a run; when it is not sure for longer than `grace` seconds the patch holds its last place for the grace and
    then covers the area that was searched, in steps that grow, until the target is found again. `until` is when the
    span ends. None when there were no frames."""
    tracker = tracker or TemplateTracker()
    stride = max(1, round(rate * TRACK_STEP))
    size, total, sure, last_t = None, 0, 0, 0.0
    runs: list[Run] = []
    covers: list[Cover] = []
    samples: list[tuple[float, Rect]] = []
    run_start = 0.0
    lost_at: float | None = None
    areas: list[tuple[float, Rect]] = []
    held: tuple[float, Rect] | None = None

    def close_run(end: float, lost: bool = True) -> None:
        if lost and held is not None and (not samples or samples[-1][0] < held[0]):
            samples.append(held)
        if samples:
            runs.append(Run(FaceTrack(0, tuple(round(t, 3) for t, _ in samples), tuple(b for _, b in samples)), run_start, end))
        samples.clear()

    def close_cover(first: float, end: float) -> None:
        if not areas:
            return
        for step in range(int((end - first) / COVER_STEP) + 1):
            a, b = first + step * COVER_STEP, min(end, first + (step + 1) * COVER_STEP)
            inside = [r for t, r in areas if a <= t < b + 1e-9] or [areas[-1][1]]
            if b <= a:
                continue
            area = _fractions(_union(inside), size)
            if covers and covers[-1].end == a and covers[-1].box == area:
                covers[-1] = Cover(covers[-1].start, b, area)
            else:
                covers.append(Cover(a, b, area))
        areas.clear()

    for k, (t, frame) in enumerate(frames):
        if size is None:
            size = (frame.shape[1], frame.shape[0])
            tracker.start(frame, box)
            result = Tracked(box, 1.0)
            run_start = t
        else:
            result = tracker.update(frame)
        total, last_t = total + 1, t
        if result.found(minimum):
            sure += 1
            if lost_at is not None:
                if t - lost_at > grace:
                    close_run(lost_at + grace)
                    close_cover(lost_at + grace, t)
                    run_start = t
                    held = None
                lost_at = None
                areas.clear()
            fraction = _fractions(result.box, size)
            held = (t, fraction)
            if k % stride == 0 or not samples:
                samples.append(held)
        else:
            if lost_at is None:
                lost_at = t
            if t - lost_at >= grace - 1e-6:
                x, y, w, h = result.area or _default_area(result.box, tracker)
                areas.append((t, (max(0.0, x), max(0.0, y), min(size[0], x + w) - max(0.0, x), min(size[1], y + h) - max(0.0, y))))
    if size is None:
        return None
    end = max(until if until is not None else 0.0, last_t + 1.0 / rate)
    regained = lost_at is None or last_t - lost_at <= grace
    if lost_at is not None and not regained:
        close_run(lost_at + grace)
        close_cover(lost_at + grace, end)
    else:
        close_run(end, lost=False)
    runs, covers = _capped(runs, covers, end)
    return Followed(tuple(runs), tuple(covers), sure / total, regained)


def _default_area(box: Rect, tracker: Tracker) -> Rect:
    lost = getattr(tracker, "lost", 1)
    reach = SEARCH * max(box[2], box[3]) * (1 + lost)
    return box[0] - reach, box[1] - reach, box[2] + 2 * reach, box[3] + 2 * reach

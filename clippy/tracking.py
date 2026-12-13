"""Following a box from frame to frame. A `Tracker` starts from a box on one frame and, for each next frame, gives where
the box went and how sure it is; the baseline looks for the first frame's patch with template matching, which needs
nothing the interpreter has not got already. The limits are first guesses, not calibrated on real footage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import cv2
import numpy as np

from .facetracks import TRACK_STEP, FaceTrack
from .tools import ClippyError

Rect = tuple[float, float, float, float]
MIN_CONFIDENCE = 0.6
SEARCH = 0.6
ADAPT_ABOVE = 0.85
ADAPT = 0.15
MIN_SIDE = 8


@dataclass(frozen=True)
class Tracked:
    box: Rect
    confidence: float

    def found(self, minimum: float = MIN_CONFIDENCE) -> bool:
        return self.confidence >= minimum


class Tracker(Protocol):
    def start(self, frame: np.ndarray, box: Rect) -> None:
        """Takes the box (x, y, w, h in pixels) on this frame as the thing to follow."""

    def update(self, frame: np.ndarray) -> Tracked:
        """Where the box is on the next frame, and the confidence in [0, 1] that it is still the same thing."""


def grey(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


class TemplateTracker:
    """Template matching in a window around the last box. The window grows while the target is lost, so it can be found
    again; the template follows slow changes of the target, but never while the match is weak."""

    def __init__(self, search: float = SEARCH):
        self.search = search
        self.template: np.ndarray | None = None
        self.box: Rect = (0.0, 0.0, 0.0, 0.0)
        self.lost = 0

    def start(self, frame: np.ndarray, box: Rect) -> None:
        image = grey(frame)
        height, width = image.shape
        x, y, w, h = box
        x0, y0 = int(max(0, round(x))), int(max(0, round(y)))
        x1, y1 = int(min(width, round(x + w))), int(min(height, round(y + h)))
        if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
            raise ClippyError(key="error.track_box", min=MIN_SIDE)
        self.template = image[y0:y1, x0:x1].astype(np.float32)
        self.box, self.lost = (float(x0), float(y0), float(x1 - x0), float(y1 - y0)), 0

    def update(self, frame: np.ndarray) -> Tracked:
        if self.template is None:
            raise ClippyError(key="error.track_not_started")
        image = grey(frame)
        height, width = image.shape
        x, y, w, h = self.box
        reach = self.search * max(w, h) * (1 + self.lost)
        x0, y0 = int(max(0, x - reach)), int(max(0, y - reach))
        x1, y1 = int(min(width, x + w + reach)), int(min(height, y + h + reach))
        window = image[y0:y1, x0:x1].astype(np.float32)
        th, tw = self.template.shape
        if window.shape[0] < th or window.shape[1] < tw:
            self.lost += 1
            return Tracked(self.box, 0.0)
        scores = cv2.matchTemplate(window, self.template, cv2.TM_CCOEFF_NORMED)
        _, best, _, at = cv2.minMaxLoc(scores)
        confidence = float(min(max(best, 0.0), 1.0)) if np.isfinite(best) else 0.0
        if confidence < MIN_CONFIDENCE:
            self.lost += 1
            return Tracked(self.box, confidence)
        self.lost = 0
        self.box = (float(x0 + at[0]), float(y0 + at[1]), float(tw), float(th))
        if confidence >= ADAPT_ABOVE:
            patch = image[int(self.box[1]):int(self.box[1]) + th, int(self.box[0]):int(self.box[0]) + tw]
            self.template = (1 - ADAPT) * self.template + ADAPT * patch.astype(np.float32)
        return Tracked(self.box, confidence)


def follow(frames: Iterable[tuple[float, np.ndarray]], box: Rect, tracker: Tracker | None = None,
           rate: float = 25.0, minimum: float = MIN_CONFIDENCE) -> FaceTrack | None:
    """The path of `box`, given on the first frame, as a track of fractions of the frame sampled every `TRACK_STEP`
    seconds. Only frames where the tracker is sure count; after it loses the target the path ends there. None when
    there were no frames."""
    tracker = tracker or TemplateTracker()
    stride = max(1, round(rate * TRACK_STEP))
    times, boxes, size = [], [], None
    for k, (t, frame) in enumerate(frames):
        if size is None:
            size = (frame.shape[1], frame.shape[0])
            tracker.start(frame, box)
            result = Tracked(box, 1.0)
        else:
            result = tracker.update(frame)
            if not result.found(minimum):
                break
        if k % stride == 0:
            x, y, w, h = result.box
            times.append(round(t, 3))
            boxes.append((x / size[0], y / size[1], w / size[0], h / size[1]))
    return FaceTrack(0, tuple(times), tuple(boxes)) if times else None

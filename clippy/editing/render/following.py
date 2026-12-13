"""The path of a box that follows a moving thing: the base render's frames over the region's span go through a
tracker, which starts from the box the region was given at the span's start. A box that holds a face is followed by
detecting faces, anything else by template matching."""

from __future__ import annotations

from itertools import chain
from typing import Callable, Iterator

import cv2
import numpy as np

from ...analysis import Decoder, FaceDetector
from ...optional_trackers import chosen_by_option
from ...tracking import Faces, Followed, follow
from ..timeline import RegionLayer, Timeline
from .base import BaseRender
from .regions import BASE_H, BASE_W

FOLLOW_WIDTH = 270


def frames_of(base: BaseRender, start: float, end: float) -> Iterator[tuple[float, np.ndarray]]:
    """The base's frames from `start` to `end` seconds, at a quarter of the frame's size, with their times."""
    w = FOLLOW_WIDTH
    h = round(w * BASE_H / BASE_W)
    buffer = bytearray(w * h * 3)
    with Decoder(base.video, start, end - start, w, h, base.rate) as decoder:
        k = 0
        while decoder.read(memoryview(buffer)):
            yield start + k / base.fps, np.frombuffer(buffer, np.uint8).reshape(h, w, 3).copy()
            k += 1


def detector(width: int, height: int) -> Faces:
    """The analysis' own face detector (YuNet where its model is there) on frames of this size."""
    found = FaceDetector(width, height)
    return lambda frame: [((f[0], f[1], f[2], f[3]), f[4]) for f in found.detect(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))]


def follow_region(layer: RegionLayer, timeline: Timeline, base: BaseRender,
                  faces: Callable[[int, int], Faces] | None = None, tracker: tuple[str, str] = ("auto", "")) -> Followed | None:
    """The layer's box moved along the frames of its span, as fractions of the base frame; `tracker` is the option
    naming the tracker and the path of its model."""
    width, height = timeline.size
    top = round((BASE_H - height) * 0.4) if (width, height) != (BASE_W, BASE_H) else 0
    start, end = (layer.span.start, min(layer.span.end, base.duration)) if layer.span else (0.0, base.duration)
    box = layer.box
    w, h = FOLLOW_WIDTH, round(FOLLOW_WIDTH * BASE_H / BASE_W)
    rect = (box.x * w, (box.y * height + top) / BASE_H * h, box.w * w, box.h * height / BASE_H * h)
    frames = frames_of(base, start, end)
    first = next(frames, None)
    if first is None:
        return None
    chosen = chosen_by_option(*tracker, first[1], rect, (faces or detector)(w, h))
    return follow(chain([first], frames), rect, chosen, rate=base.fps, until=end)

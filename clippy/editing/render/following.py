"""The path of a box that is not a face: the base render's frames over the region's span go through the tracker, which
starts from the box the region was given at the span's start."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from ...analysis import Decoder
from ...facetracks import FaceTrack
from ...tracking import follow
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


def follow_region(layer: RegionLayer, timeline: Timeline, base: BaseRender) -> FaceTrack | None:
    """The layer's box moved along the frames of its span, as fractions of the base frame."""
    width, height = timeline.size
    top = round((BASE_H - height) * 0.4) if (width, height) != (BASE_W, BASE_H) else 0
    start, end = (layer.span.start, min(layer.span.end, base.duration)) if layer.span else (0.0, base.duration)
    box = layer.box
    w, h = FOLLOW_WIDTH, round(FOLLOW_WIDTH * BASE_H / BASE_W)
    rect = (box.x * w, (box.y * height + top) / BASE_H * h, box.w * w, box.h * height / BASE_H * h)
    return follow(frames_of(base, start, end), rect, rate=base.fps)

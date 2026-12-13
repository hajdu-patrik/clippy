"""Face tracks as the viewer sees them: where each tracked face is in the 9:16 frame of the base render, over the clip's
output time. The analysis tracks faces in the source frame; the camera crop decides where they land in the frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import ClipAnalysis
from .compositing import CropCompositor
from .director import FramePlan, _smooth_series

TRACK_STEP = 0.1
MIN_VISIBLE = 0.5
SMOOTH_SECONDS = 0.4


@dataclass(frozen=True)
class FaceTrack:
    """`boxes` are (x, y, w, h) as fractions of the frame, one per time in `times` (output seconds, ascending)."""

    id: int
    times: tuple[float, ...]
    boxes: tuple[tuple[float, float, float, float], ...]

    @property
    def start(self) -> float:
        return self.times[0]

    @property
    def end(self) -> float:
        return self.times[-1]

    def gap_within(self, start: float, end: float) -> float:
        """The longest stretch between two samples inside [start, end] in which the face was not seen."""
        inside = [t for t in self.times if start <= t <= end]
        return max((b - a for a, b in zip(inside, inside[1:])), default=0.0)

    def seen_in(self, start: float, end: float) -> bool:
        return self.start < end and start < self.end

    def smoothed(self, span: float = SMOOTH_SECONDS) -> "FaceTrack":
        """The same samples with the camera's own median and mean smoothing applied to the position and size."""
        k = max(3, int(round(span / TRACK_STEP)) | 1)
        columns = np.asarray(self.boxes, dtype=float).T
        smooth = [_smooth_series(list(c), k) for c in columns]
        return FaceTrack(self.id, self.times, tuple(tuple(float(v) for v in row) for row in np.stack(smooth, axis=1)))

    def to_dict(self) -> dict:
        return {"id": self.id, "times": list(self.times), "boxes": [list(b) for b in self.boxes]}

    @classmethod
    def from_dict(cls, raw: dict) -> "FaceTrack":
        return cls(int(raw["id"]), tuple(float(t) for t in raw["times"]),
                   tuple(tuple(float(v) for v in b) for b in raw["boxes"]))


def in_frame(an: ClipAnalysis, face, plan: FramePlan) -> tuple[float, float, float, float] | None:
    """A face of the analysis as a box of the camera's 9:16 crop, or None when the shot is not a crop or too little of
    the face is inside it."""
    if plan.mode != "crop":
        return None
    x0, y0, cw, ch = CropCompositor.window(an.width, an.height, plan)
    x, y = (face.x * an.width - x0) / cw, (face.y * an.height - y0) / ch
    w, h = face.w * an.width / cw, face.h * an.height / ch
    left, top, right, bottom = max(x, 0.0), max(y, 0.0), min(x + w, 1.0), min(y + h, 1.0)
    if right <= left or bottom <= top or (right - left) * (bottom - top) < MIN_VISIBLE * w * h:
        return None
    return left, top, right - left, bottom - top


def output_tracks(an: ClipAnalysis, plans: Sequence[FramePlan], frames: Sequence[tuple[int, int]]) -> tuple[FaceTrack, ...]:
    """The tracks of a render: `frames` are the source frame ranges that make the output, in the order they play."""
    stride = max(1, round(an.fps * TRACK_STEP))
    seen: dict[int, tuple[list[float], list[tuple]]] = {}
    out = 0
    for first, last in frames:
        for j in range(first, min(last, an.n_frames)):
            if out % stride == 0 and plans:
                plan = plans[min(j, len(plans) - 1)]
                for face in an.faces[j]:
                    box = in_frame(an, face, plan)
                    if box is not None:
                        times, boxes = seen.setdefault(face.track, ([], []))
                        times.append(round(out / an.fps, 3))
                        boxes.append(tuple(round(v, 4) for v in box))
            out += 1
    return tuple(FaceTrack(tid, tuple(times), tuple(boxes)) for tid, (times, boxes) in sorted(seen.items())
                 if len(times) >= 2)

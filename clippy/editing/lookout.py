"""The pictures the edit planner may look at: a few frames of the clip, evenly spread, small enough for any model."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..llm import MAX_IMAGES
from ..tools import ffmpeg_path

MAX_FRAMES = MAX_IMAGES
LONG_SIDE = 512
SCALE = f"scale=w='min({LONG_SIDE},iw)':h='min({LONG_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"


def times(length: float) -> list[float]:
    """The middles of up to MAX_FRAMES equal parts of a clip of `length` seconds, about one frame a second."""
    if length <= 0:
        return []
    count = max(1, min(MAX_FRAMES, round(length)))
    return [round(length * (i + 0.5) / count, 2) for i in range(count)]


def frames(video: Path, at: list[float]) -> list[tuple[float, bytes]]:
    """A JPEG frame of `video` for each time in `at`, its long side at most LONG_SIDE pixels; a time that gives no
    frame is left out."""
    found = []
    for t in at:
        proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, t):.2f}",
                               "-i", str(video), "-frames:v", "1", "-vf", SCALE, "-q:v", "4", "-f", "image2pipe",
                               "-c:v", "mjpeg", "-"], capture_output=True, timeout=60)
        if proc.returncode == 0 and proc.stdout:
            found.append((t, proc.stdout))
    return found


def note(shown: list[float]) -> str:
    """What the model is told about the pictures: which frames they are and what they do not show."""
    stamps = ", ".join(f"{t:g} s" for t in shown)
    return (f"PICTURES: the {len(shown)} attached pictures are frames of this clip in order, taken at {stamps} "
            "(seconds of the clip as the viewer sees them). They show the plain picture: the layers of the state "
            "(texts, captions, stickers, effects) are not drawn on them. Use them to see what is on screen; the "
            "state and the transcript stay the source for layers and words.")

"""Disk cache of the face and shot analysis: the same span of the same video file is analysed once."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .analysis import ClipAnalysis, FaceObs, analyze
from .storage import Storage
from .tools import atomic_write_text, check_stop, log

ANALYSIS_VERSION = 1
FALLBACK_DETECTOR = "haar"


def cache_name(video: Path, start: float, duration: float) -> str:
    """`<stem>.<hash>.json`: the hash covers the resolved path, size, mtime, span and format version, never the path."""
    path = video.resolve()
    stat = path.stat()
    raw = json.dumps([ANALYSIS_VERSION, str(path), stat.st_size, stat.st_mtime_ns, float(start), float(duration)])
    return f"{video.stem}.{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}.json"


def encode(an: ClipAnalysis) -> str:
    faces = [[[float(f.x), float(f.y), float(f.w), float(f.h), float(f.score), float(f.eye_y), int(f.track),
               float(f.mouth)] for f in frame] for frame in an.faces]
    return json.dumps({"version": ANALYSIS_VERSION, "fps": float(an.fps), "n_frames": int(an.n_frames),
                       "width": int(an.width), "height": int(an.height), "cuts": [int(c) for c in an.cuts],
                       "detector": str(an.detector), "faces": faces}, separators=(",", ":"), allow_nan=False)


def _float(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    return float(value)


def _int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("not an integer")
    return value


def decode(text: str) -> ClipAnalysis:
    """Raises ValueError (or a subclass, KeyError, TypeError) for anything that is not exactly what `encode` wrote."""
    data = json.loads(text)
    if data["version"] != ANALYSIS_VERSION or not isinstance(data["detector"], str):
        raise ValueError("another format")
    faces = []
    for frame in data["faces"]:
        row = []
        for x, y, w, h, score, eye_y, track, mouth in frame:
            row.append(FaceObs(_float(x), _float(y), _float(w), _float(h), _float(score), _float(eye_y), _int(track),
                               _float(mouth)))
        faces.append(row)
    return ClipAnalysis(_float(data["fps"]), _int(data["n_frames"]), _int(data["width"]), _int(data["height"]), faces,
                        [_int(c) for c in data["cuts"]], data["detector"])


@dataclass(frozen=True)
class Prepared:
    """An analysis and the file it still has to be stored in (None: read from the cache, or not to be stored)."""

    analysis: ClipAnalysis
    file: Path | None = None


def prepare(storage: Storage, video: Path, start: float, duration: float, compute=None) -> Prepared:
    """The stored analysis of this span, else a computed one that `keep` stores: nothing is written here, so a
    background thread that outlives its job leaves no file behind. The Haar fallback detector is not stored, so
    YuNet results replace it later."""
    check_stop()
    compute = compute or analyze
    try:
        file = storage.cache("analysis") / cache_name(video, start, duration)
    except OSError:
        return Prepared(compute(video, start, duration))
    try:
        return Prepared(decode(file.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    an = compute(video, start, duration)
    return Prepared(an, file if an.detector != FALLBACK_DETECTOR else None)


def keep(prepared: Prepared, video: Path) -> ClipAnalysis:
    """Stores a computed analysis on the job's own thread, unless its chat was deleted meanwhile (the stop check) or
    the video is gone. A failed write never fails the caller."""
    check_stop()
    if prepared.file is not None and video.is_file():
        try:
            atomic_write_text(prepared.file, encode(prepared.analysis))
        except (OSError, ValueError, TypeError) as exc:
            log(f"[analysis] cache not written ({type(exc).__name__})")
    return prepared.analysis


def cached_analysis(storage: Storage, video: Path, start: float, duration: float, compute=None) -> ClipAnalysis:
    return keep(prepare(storage, video, start, duration, compute), video)

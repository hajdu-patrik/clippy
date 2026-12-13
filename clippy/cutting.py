"""Where sound may be cut without a cutoff. A clip's last word is followed by its own decay (the room, a breath, a
laugh dying out): `natural_end` finds where that has settled to the noise floor, and `guard_overlap` keeps a join's
crossfade from starting before the outgoing sound has ended. A sound that never settles (music, a held tone) is
capped, so a join is never moved far for it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import HOP, envelope
from .tools import ClippyError

NOISE_PERCENTILE = 10
NOISE_MARGIN_DB = 6.0
SMOOTHING = 0.05
QUIET_HOLD = 0.1
SAFETY_TAIL = 0.05
MAX_TAIL = 1.5
MIN_OVERLAP = 0.04
MIN_RANGE_DB = 20.0


def noise_floor(env_db: np.ndarray) -> float:
    """The level of the quietest tenth of an envelope: the room tone the sound decays into."""
    return float(np.percentile(env_db, NOISE_PERCENTILE)) if len(env_db) else -90.0


def smooth(env_db: np.ndarray, hop: float) -> np.ndarray:
    """An envelope averaged over SMOOTHING seconds, its ends held at their own level."""
    k = max(1, int(round(SMOOTHING / hop)))
    if k <= 1 or len(env_db) < 2:
        return env_db
    padded = np.pad(env_db, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def natural_end(env_db: np.ndarray, hop: float, last_word_end: float, start: float = 0.0,
                floor_db: float | None = None) -> float:
    """The time a clip can end without a cutoff: the last word's decay has settled to the noise floor and stayed
    there for a hold, plus a short safety tail; never before the last word's end plus the tail, never later than
    MAX_TAIL after it. `env_db` starts at `start` seconds."""
    floor = noise_floor(env_db) if floor_db is None else floor_db
    level = smooth(env_db, hop)
    hold = max(1, int(round(QUIET_HOLD / hop)))
    first = min(len(level), max(0, int(round((last_word_end - start) / hop))))
    quiet = level[first:] <= floor + NOISE_MARGIN_DB
    settled = len(quiet)
    for j in range(len(quiet) - hold + 1):
        if quiet[j:j + hold].all():
            settled = j
            break
    end = start + (first + settled) * hop + QUIET_HOLD + SAFETY_TAIL
    return round(min(last_word_end + MAX_TAIL, max(last_word_end + SAFETY_TAIL, end)), 3)


def last_sound_end(env_db: np.ndarray, hop: float) -> float | None:
    """Where the last sound of a stretch of audio ends, or None when it cannot be told: the sound runs into the end
    of it, or it holds one level all through (a tone, a steady bed) and has nothing to settle from."""
    if len(env_db) < 2:
        return None
    level = smooth(env_db, hop)
    floor = noise_floor(level)
    if float(level.max()) - floor < MIN_RANGE_DB:
        return None
    loud = np.flatnonzero(level > floor + NOISE_MARGIN_DB)
    hold = max(1, int(round(QUIET_HOLD / hop)))
    if not len(loud) or loud[-1] >= len(level) - hold:
        return None
    return round((int(loud[-1]) + 1) * hop, 3)


def guard_overlap(total: float, overlap: float, sound_end: float | None) -> float:
    """The crossfade length for a join that starts `overlap` seconds before the end of a stretch `total` seconds long
    whose sound ends at `sound_end`: shortened so the crossfade starts at or after that end, but never below
    MIN_OVERLAP (a crossfade needs some length) or above what was asked."""
    if sound_end is None:
        return overlap
    return min(overlap, max(MIN_OVERLAP, total - sound_end))


def offset_overlap(total: float, overlap: float, lead: float, lag: float, sound_end: float | None, length: float,
                   incoming_end: float | None) -> tuple[float, float, float]:
    """The sound of a join set against its picture, for a stretch `total` seconds long whose picture crossfades over
    `overlap` seconds into one `length` seconds long: (the sound's crossfade length, silence to add after the incoming
    sound, seconds to cut from its end). A lead starts the incoming sound earlier (a J-cut), by a longer crossfade, but
    never before the outgoing sound has ended and never past half of either stretch; a lag keeps the outgoing sound
    longer (an L-cut), by a shorter and later crossfade, but never cuts into the incoming sound, whose end must be
    known, and never below MIN_OVERLAP. With neither, the crossfade is the picture's."""
    if lead > 0:
        wide = max(overlap, min(guard_overlap(total, overlap + lead, sound_end), min(length, total) / 2))
        return wide, wide - overlap, 0.0
    if lag > 0 and incoming_end is not None:
        cut = max(0.0, min(lag, length - incoming_end, overlap - MIN_OVERLAP))
        return overlap - cut, 0.0, cut
    return overlap, 0.0, 0.0


def segment_sound_end(path: Path, length: float) -> float | None:
    """Where the sound of a file ends within its first `length` seconds (None when it cannot be told or read)."""
    try:
        return last_sound_end(envelope(path, 0.0, length), HOP)
    except ClippyError:
        return None

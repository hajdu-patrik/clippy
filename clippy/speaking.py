"""Who is speaking, from picture and sound together: each face track's mouth motion is correlated with the voice's
energy over a sliding window, the active speaker is the track that leads the others for a sustained stretch (a short
noise never switches it), and a stretch in which two visible faces both take their turns is an exchange. The limits
are first guesses, not measured."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import ClipAnalysis

WINDOW = 1.0
ACTIVE_MIN = 0.3
LEAD_MARGIN = 0.15
HOLD = 0.8
MIN_VOICE_RANGE_DB = 6.0
EXCHANGE_WINDOW = 4.0
EXCHANGE_SHARE = 0.2
EXCHANGE_MIN = 3.0
EXCHANGE_GAP = 0.5
BOTH_VISIBLE = 0.6
NONE = -1


@dataclass(frozen=True)
class Cue:
    """Per frame the active speaker's track (NONE when no one has led yet), and the frame spans of the exchanges."""

    speaker: np.ndarray
    exchanges: tuple[tuple[int, int], ...] = ()


def voice_per_frame(env_db: np.ndarray, hop: float, fps: float, n: int) -> np.ndarray:
    """The voice's energy sampled at each of `n` frames."""
    env = np.asarray(env_db, dtype=float)
    index = np.minimum((np.arange(n) / fps / hop).astype(int), len(env) - 1)
    return env[index]


def windowed_correlation(x: np.ndarray, y: np.ndarray, size: int) -> np.ndarray:
    """Pearson correlation of two series over a centred window of `size` samples (shorter at the ends); 0 where either
    does not vary."""
    n = len(x)
    lo = np.maximum(0, np.arange(n) - size // 2)
    hi = np.minimum(n, np.arange(n) + size // 2 + 1)

    def total(v: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(v)])
        return c[hi] - c[lo]

    count = hi - lo
    sx, sy, sxy, sxx, syy = total(x), total(y), total(x * y), total(x * x), total(y * y)
    cov = count * sxy - sx * sy
    var = (count * sxx - sx * sx) * (count * syy - sy * sy)
    return np.where(var > 1e-12, cov / np.sqrt(np.maximum(var, 1e-12)), 0.0)


def scores_of(an: ClipAnalysis, env_db: np.ndarray, hop: float) -> dict[int, np.ndarray]:
    """For each face track the per-frame score in 0..1: how well its mouth motion follows the voice over the window,
    damped by how much of the window the face is seen. Empty when the voice is steady or there is none."""
    env = np.asarray(env_db, dtype=float)
    if not an.n_frames or len(env) < 2 or float(np.ptp(env)) < MIN_VOICE_RANGE_DB:
        return {}
    voice = voice_per_frame(env, hop, an.fps, an.n_frames)
    size = max(3, int(WINDOW * an.fps))
    mouth: dict[int, np.ndarray] = {}
    seen: dict[int, np.ndarray] = {}
    for i, faces in enumerate(an.faces):
        for f in faces:
            mouth.setdefault(f.track, np.zeros(an.n_frames))[i] = f.mouth
            seen.setdefault(f.track, np.zeros(an.n_frames))[i] = 1.0
    out = {}
    for track in mouth:
        share = np.convolve(seen[track], np.ones(size) / size, mode="same")
        out[track] = np.clip(windowed_correlation(mouth[track], voice, size), 0.0, 1.0) * np.clip(share, 0.0, 1.0)
    return out


def active_speaker(scores: dict[int, np.ndarray], fps: float) -> np.ndarray:
    """The track that speaks at each frame: one takes over only after leading the current speaker by LEAD_MARGIN, and
    being active, for HOLD seconds without a break."""
    if not scores:
        return np.zeros(0, dtype=int)
    n = len(next(iter(scores.values())))
    tracks = sorted(scores)
    hold = max(1, int(HOLD * fps))
    out = np.full(n, NONE, dtype=int)
    current, challenger, run = NONE, NONE, 0
    for i in range(n):
        best = max(tracks, key=lambda t: (scores[t][i], -t))
        top = scores[best][i]
        if current == NONE:
            if top >= ACTIVE_MIN:
                current = best
        elif best != current and top >= ACTIVE_MIN and top >= scores[current][i] + LEAD_MARGIN:
            run = run + 1 if challenger == best else 1
            challenger = best
            if run >= hold:
                current, challenger, run = best, NONE, 0
        else:
            challenger, run = NONE, 0
        out[i] = current
    return out


def exchange_spans(scores: dict[int, np.ndarray], an: ClipAnalysis) -> tuple[tuple[int, int], ...]:
    """Frame spans of at least EXCHANGE_MIN seconds in which two faces that are both in the picture each speak for a
    share of the last EXCHANGE_WINDOW seconds: an exchange between them."""
    n = an.n_frames
    if len(scores) < 2 or not n:
        return ()
    size = max(1, int(EXCHANGE_WINDOW * an.fps))
    kernel = np.ones(size) / size
    seen = {t: np.zeros(n) for t in scores}
    for i, faces in enumerate(an.faces):
        for f in faces:
            if f.track in seen and f.h >= 0.05:
                seen[f.track][i] = 1.0
    talking = {t: np.convolve((scores[t] >= ACTIVE_MIN).astype(float), kernel, mode="same") >= EXCHANGE_SHARE
               for t in scores}
    visible = {t: np.convolve(seen[t], kernel, mode="same") >= BOTH_VISIBLE for t in scores}
    both = np.zeros(n, dtype=bool)
    tracks = sorted(scores)
    for a, b in ((a, b) for k, a in enumerate(tracks) for b in tracks[k + 1:]):
        both |= talking[a] & talking[b] & visible[a] & visible[b]
    gap, minimum = int(EXCHANGE_GAP * an.fps), int(EXCHANGE_MIN * an.fps)
    spans: list[list[int]] = []
    start = None
    for i, on in enumerate(list(both) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if spans and start - spans[-1][1] <= gap:
                spans[-1][1] = i
            else:
                spans.append([start, i])
            start = None
    return tuple((a, b) for a, b in spans if b - a >= minimum)


def cue_for(an: ClipAnalysis, env_db: np.ndarray, hop: float) -> Cue:
    scores = scores_of(an, env_db, hop)
    return Cue(active_speaker(scores, an.fps), exchange_spans(scores, an))

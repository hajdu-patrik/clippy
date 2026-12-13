"""What a stretch of a video sounds like, as one validated label: how loud and how dynamic it is, where the reactions
(laughter, applause, a shout) peak, which pauses are dramatic and which are dead air, how fast it is spoken, and
where its last word's sound settles. Read from the envelope and the reactions the pipeline already has."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Literal, Sequence

import numpy as np
from pydantic import Field, model_validator

from .audio import HOP
from .cutting import MAX_TAIL, MIN_RANGE_DB, NOISE_MARGIN_DB, natural_end, noise_floor, smooth
from .editing.timeline import Frozen
from .signals import TAG_LEVEL, Signals

PEAK_KINDS = ("laughter", "applause", "cheer", "shout", "gasp", "loud", "excited", "fast")
REACTION_KINDS = frozenset({"laughter", "applause", "cheer", "shout", "gasp"})
CURVES = (("laughter", "laughter"), ("applause", "applause"), ("cheer", "cheer"), ("shout", "shout"),
          ("gasp", "gasp"), ("loud", "loud"), ("excited", "pitch"), ("fast", "fast"))
MAX_PEAKS = 8
PEAK_GAP = 1.0
SAID_LAUGH = 0.8
MIN_SILENCE = 0.35
SPEECH_BEFORE, SPEECH_AFTER, REACTION_AFTER = 0.5, 0.5, 1.0
RANGE_LOW, RANGE_HIGH = 10, 90
NOISY_RANGE_DB = 12.0
NOISY_MUSIC = 0.5
CLASS_EDGES = (0.25, 0.5, 0.75)
INTENSITY_WEIGHTS = (0.5, 0.35, 0.15)
SWING_DB = 30.0


class AcousticPeak(Frozen):
    t: float = Field(ge=0)
    kind: Literal[PEAK_KINDS]
    strength: float = Field(ge=0, le=1)


class Silence(Frozen):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    kind: Literal["dramatic", "dead"]

    @model_validator(mode="after")
    def _ordered(self) -> "Silence":
        if self.end < self.start:
            raise ValueError("a silence ends after it starts")
        return self


class Tail(Frozen):
    last_word_end: float = Field(ge=0)
    natural_end: float = Field(ge=0)
    floor_db: float

    @model_validator(mode="after")
    def _after_the_word(self) -> "Tail":
        if self.natural_end < self.last_word_end:
            raise ValueError("the natural end is not before the last word's end")
        return self


class AcousticLabel(Frozen):
    block_id: int = Field(ge=0)
    rms_mean_db: float
    rms_p90_db: float
    dynamic_range_db: float = Field(ge=0)
    peaks: tuple[AcousticPeak, ...] = ()
    silences: tuple[Silence, ...] = ()
    intensity: float = Field(ge=0, le=1)
    intensity_class: Literal["low", "medium", "high", "peak"]
    tail: Tail
    speech_rate: float = Field(ge=0)
    noisy: bool


def intensity_class(intensity: float) -> str:
    return ("low", "medium", "high", "peak")[sum(intensity >= edge for edge in CLASS_EDGES)]


class Acoustics:
    """The sound of one video: its envelope (`env_db` from `origin` seconds, one value per `hop`), its reactions and
    its words. `label` describes any stretch of it."""

    def __init__(self, env_db: np.ndarray, hop: float = HOP, origin: float = 0.0, signals: Signals | None = None,
                 words: Sequence[dict] = ()):
        self.env, self.hop, self.origin, self.signals = np.asarray(env_db, dtype=float), hop, origin, signals
        self.words = list(words)
        self.starts = [float(w["start"]) for w in self.words]
        self.ends = [float(w["end"]) for w in self.words]
        self.floor = noise_floor(self.env)
        self.loud = float(np.percentile(self.env, RANGE_HIGH)) if len(self.env) else self.floor
        self.quiet = smooth(self.env, hop) <= self.floor + NOISE_MARGIN_DB

    def _index(self, t: float) -> int:
        return min(len(self.env), max(0, int(round((t - self.origin) / self.hop))))

    def _peaks(self, start: float, end: float) -> list[AcousticPeak]:
        found: list[AcousticPeak] = []
        sig = self.signals
        if sig is None:
            return found
        a, b = max(0, int(start / sig.hop)), max(1, int(end / sig.hop) + 1)
        for kind, name in CURVES:
            values = np.asarray(getattr(sig, name) or [], dtype=float)[a:b]
            for i in range(len(values)):
                v = float(values[i])
                left = values[i - 1] if i else -1.0
                right = values[i + 1] if i + 1 < len(values) else -1.0
                t = (a + i) * sig.hop
                if v >= TAG_LEVEL and v >= left and v > right and start <= t <= end:
                    found.append(AcousticPeak(t=round(t, 3), kind=kind, strength=round(min(1.0, v), 3)))
        found += [AcousticPeak(t=round(t, 3), kind="laughter", strength=SAID_LAUGH) for t in sig.laughs
                  if start <= t <= end]
        found.sort(key=lambda p: -p.strength)
        kept: list[AcousticPeak] = []
        for p in found:
            if all(abs(p.t - q.t) >= PEAK_GAP or p.kind != q.kind for q in kept):
                kept.append(p)
        return sorted(kept[:MAX_PEAKS], key=lambda p: (p.t, p.kind))

    def _word_near(self, lo: float, hi: float, ends: bool) -> bool:
        times = self.ends if ends else self.starts
        i = bisect_left(times, lo)
        return i < len(times) and times[i] <= hi

    def _silences(self, start: float, end: float, reactions: list[AcousticPeak]) -> list[Silence]:
        if float(self.env.max(initial=-90.0)) - self.floor < MIN_RANGE_DB:
            return []
        a, b = self._index(start), self._index(end)
        quiet, out, run = self.quiet[a:b], [], None
        for i, q in enumerate([*quiet, False]):
            if q and run is None:
                run = i
            elif not q and run is not None:
                s, e = self.origin + (a + run) * self.hop, self.origin + (a + i) * self.hop
                run = None
                if e - s < MIN_SILENCE:
                    continue
                before = self._word_near(s - SPEECH_BEFORE, s + 0.15, ends=True)
                after = (self._word_near(e - 0.15, e + SPEECH_AFTER, ends=False)
                         or any(e - 0.1 <= p.t <= e + REACTION_AFTER for p in reactions))
                out.append(Silence(start=round(s, 3), end=round(e, 3),
                                   kind="dramatic" if before and after else "dead"))
        return out

    def _tail(self, start: float, end: float) -> Tail:
        i = bisect_right(self.ends, end + 0.05) - 1
        last = self.ends[i] if i >= 0 and self.ends[i] > start else end
        last = min(last, end)
        a, b = self._index(last - 0.2), self._index(last + MAX_TAIL + 0.5)
        settled = natural_end(self.env[a:b], self.hop, last, self.origin + a * self.hop, self.floor)
        return Tail(last_word_end=round(last, 3), natural_end=settled, floor_db=round(self.floor, 2))

    def _rate(self, start: float, end: float) -> float:
        lo, hi = bisect_left(self.starts, start), bisect_right(self.starts, end)
        inside = [k for k in range(lo, hi) if self.ends[k] <= end + 0.05]
        if len(inside) < 2:
            return 0.0
        return round(len(inside) / max(0.5, self.ends[inside[-1]] - self.starts[inside[0]]), 3)

    def _music(self, start: float, end: float) -> float:
        sig = self.signals
        if sig is None or not sig.music:
            return 0.0
        a, b = int(start / sig.hop), max(int(start / sig.hop) + 1, int(end / sig.hop) + 1)
        values = np.asarray(sig.music[a:b], dtype=float)
        return float((values >= TAG_LEVEL).mean()) if len(values) else 0.0

    def label(self, block_id: int, start: float, end: float) -> AcousticLabel:
        a, b = self._index(start), max(self._index(start) + 1, self._index(end))
        span = self.env[a:b] if len(self.env) else np.full(1, -90.0)
        if not len(span):
            span = np.full(1, -90.0)
        mean, p90 = float(span.mean()), float(np.percentile(span, RANGE_HIGH))
        swing = max(0.0, p90 - float(np.percentile(span, RANGE_LOW)))
        peaks = self._peaks(start, end)
        silences = self._silences(start, end, [p for p in peaks if p.kind in REACTION_KINDS])
        reach = max(1e-6, self.loud - self.floor)
        energy = float(np.clip((p90 - self.floor) / reach, 0.0, 1.0))
        reaction = max((p.strength for p in peaks), default=0.0)
        w_energy, w_reaction, w_swing = INTENSITY_WEIGHTS
        level = round(float(np.clip(w_energy * energy + w_reaction * reaction + w_swing * min(1.0, swing / SWING_DB),
                                    0.0, 1.0)), 3)
        rate = self._rate(start, end)
        noisy = (rate > 0 and swing < NOISY_RANGE_DB) or self._music(start, end) >= NOISY_MUSIC
        return AcousticLabel(block_id=block_id, rms_mean_db=round(mean, 2), rms_p90_db=round(p90, 2),
                             dynamic_range_db=round(swing, 2), peaks=tuple(peaks), silences=tuple(silences),
                             intensity=level, intensity_class=intensity_class(level), tail=self._tail(start, end),
                             speech_rate=rate, noisy=noisy)

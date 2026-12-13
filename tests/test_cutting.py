import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from clippy import cutting
from clippy.audio import HOP, envelope_db
from clippy.editing.assets import AssetKind
from clippy.editing.render import layers
from clippy.editing.render.base import BaseRender
from clippy.editing.render.graph import FilterGraph
from clippy.editing.render.layers import CompileContext, SequenceStage
from clippy.editing.timeline import Bumper, Cut, TimeRange, Timeline, Transition

SR = 16000


def tone(seconds: float, level: float = 0.3, decay_from: float | None = None, tau: float = 0.15,
         floor: float = 0.0008) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    gain = np.ones_like(t) if decay_from is None else np.exp(-np.clip(t - decay_from, 0.0, None) / tau)
    noise = np.random.default_rng(3).normal(0.0, floor, len(t))
    return (level * np.sin(2 * np.pi * 220 * t) * gain + noise).astype(np.float32)


def test_a_decaying_tone_ends_after_the_last_word_and_after_the_decay_settled():
    env = envelope_db(tone(4.0, decay_from=1.0), SR, HOP)
    end = cutting.natural_end(env, HOP, last_word_end=1.0)
    assert 1.0 + cutting.SAFETY_TAIL < end <= 1.0 + cutting.MAX_TAIL
    floor = cutting.noise_floor(env)
    at_end = env[int(end / HOP):]
    assert at_end.max() <= floor + cutting.NOISE_MARGIN_DB + 1.0
    before = env[int(1.1 / HOP):int((end - cutting.QUIET_HOLD - cutting.SAFETY_TAIL - 0.2) / HOP)]
    assert before.max() > floor + cutting.NOISE_MARGIN_DB


def test_a_word_followed_by_silence_gets_only_the_hold_and_the_safety_tail():
    samples = tone(3.0, floor=0.0)
    samples[int(1.0 * SR):] = 0.0
    end = cutting.natural_end(envelope_db(samples, SR, HOP), HOP, last_word_end=1.0)
    assert abs(end - (1.0 + cutting.QUIET_HOLD + cutting.SAFETY_TAIL)) < 0.03


def test_a_sound_that_never_settles_is_capped_not_followed():
    samples = tone(5.0)
    samples[:SR] = tone(1.0, level=0.0)
    env = envelope_db(samples, SR, HOP)
    assert cutting.natural_end(env, HOP, last_word_end=1.0) == 1.0 + cutting.MAX_TAIL


def test_natural_end_reads_an_envelope_that_starts_later():
    env = envelope_db(tone(3.0, decay_from=0.5), SR, HOP)
    assert cutting.natural_end(env, HOP, last_word_end=10.5, start=10.0) > 10.5 + cutting.SAFETY_TAIL


def test_the_last_sound_of_a_segment_is_found_only_when_it_settles():
    burst = tone(3.0, floor=0.0)
    burst[int(1.5 * SR):] = 0.0
    assert abs(cutting.last_sound_end(envelope_db(burst, SR, HOP), HOP) - 1.5) < 0.1
    assert cutting.last_sound_end(envelope_db(tone(3.0), SR, HOP), HOP) is None
    assert cutting.last_sound_end(envelope_db(tone(3.0, floor=0.0) * 0.0, SR, HOP), HOP) is None
    assert cutting.last_sound_end(envelope_db(tone(3.0, floor=0.0), SR, HOP)[:1], HOP) is None


def test_a_crossfade_is_shortened_to_start_at_the_sound_end_but_never_below_the_minimum():
    assert cutting.guard_overlap(5.0, 1.0, None) == 1.0
    assert cutting.guard_overlap(5.0, 1.0, 2.0) == 1.0
    assert abs(5.0 - cutting.guard_overlap(5.0, 1.0, 4.6) - 4.6) < 1e-9
    assert cutting.guard_overlap(5.0, 1.0, 4.99) == cutting.MIN_OVERLAP
    assert cutting.guard_overlap(5.0, 0.02, 4.99) == 0.02


class Assets:
    def __init__(self, kind, duration):
        self.item = SimpleNamespace(path=Path("attachment"), kind=kind, duration=duration)

    def require(self, *_):
        return self.item


def sequence(monkeypatch, last_word_end, intro=None, outro=None, with_video=False):
    monkeypatch.setattr(layers, "probe_media", lambda path: {"audio": True, "duration": 2.0})
    monkeypatch.setattr(layers, "segment_sound_end", lambda path, length: 2.5)
    base = BaseRender(Path("base.mkv"), 5.0, 25.0, "25", [{"start": 0.2, "end": last_word_end, "word": "go"}],
                      ((0.0, 5.0),), {})
    timeline = Timeline(cut=Cut(source=TimeRange(start=0, end=5)), intro=intro, outro=outro)
    ctx = CompileContext(FilterGraph(), timeline, base, Assets(AssetKind.VIDEO, 3.0), Path("."))
    g = ctx.graph
    video = g.input(base.video).video if with_video else None
    result = SequenceStage().apply(ctx, video, g.input(base.video).audio)
    return g.filter_complex(), result


def bumper(seconds):
    return Bumper(asset="a", transition=Transition(kind="fade", duration=seconds), duration=3.0)


def test_the_crossfade_into_an_outro_waits_for_the_last_word(monkeypatch):
    graph, result = sequence(monkeypatch, 4.6, outro=bumper(1.0))
    assert [float(x) for x in re.findall(r"acrossfade=d=([\d.]+)", graph)] == [0.4]
    assert abs(result.duration - 7.6) < 1e-9


def test_a_crossfade_that_already_starts_after_the_last_word_is_unchanged(monkeypatch):
    graph, result = sequence(monkeypatch, 2.0, outro=bumper(1.0))
    assert [float(x) for x in re.findall(r"acrossfade=d=([\d.]+)", graph)] == [1.0]
    assert abs(result.duration - 7.0) < 1e-9


def test_picture_and_sound_are_shortened_together(monkeypatch):
    graph, result = sequence(monkeypatch, 4.6, outro=bumper(1.0), with_video=True)
    assert [float(x) for x in re.findall(r"xfade=transition=fade:duration=([\d.]+)", graph)] == [0.4]
    assert [float(x) for x in re.findall(r"acrossfade=d=([\d.]+)", graph)] == [0.4]


def test_the_crossfade_out_of_an_intro_waits_for_the_sound_of_the_intro(monkeypatch):
    graph, result = sequence(monkeypatch, 2.0, intro=bumper(1.0))
    assert [float(x) for x in re.findall(r"acrossfade=d=([\d.]+)", graph)] == [0.5]
    assert abs(result.duration - 7.5) < 1e-9


def test_the_sound_of_an_intro_moves_with_the_clip_when_an_outro_follows(monkeypatch):
    graph, result = sequence(monkeypatch, 4.6, intro=bumper(1.0), outro=bumper(1.0))
    assert [float(x) for x in re.findall(r"acrossfade=d=([\d.]+)", graph)] == [0.5, 0.4]

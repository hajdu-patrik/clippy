import numpy as np
import pytest
from pydantic import ValidationError

from clippy.acoustics import Acoustics, AcousticLabel, AcousticPeak, Silence, Tail, intensity_class
from clippy.audio import HOP, envelope_db
from clippy.signals import Signals

SR = 16000
SIGNAL_HOP = 0.5


def noise(seconds: float, level: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, level, int(SR * seconds)).astype(np.float32)


def scene(tail_speech: bool = True) -> np.ndarray:
    """A noise burst (0-1 s), a gap of 1.2 s, then speech-like noise (2.2-3.5 s), or nothing after the gap."""
    parts = [noise(1.0, 0.3, 1), noise(1.2, 0.0005, 2), noise(1.3, 0.2, 3) if tail_speech else noise(1.3, 0.0005, 4)]
    return np.concatenate(parts)


WORDS = [{"word": "first", "start": 0.1, "end": 0.9}, {"word": "second", "start": 2.3, "end": 3.4}]


def acoustics(samples, words=WORDS, signals=None) -> Acoustics:
    return Acoustics(envelope_db(samples, SR, HOP), HOP, 0.0, signals, words)


def curve(length: int, **at) -> list[float]:
    values = [0.0] * length
    for t, v in at.items():
        values[int(float(t[1:].replace("_", ".")) / SIGNAL_HOP)] = v
    return values


def test_a_pause_between_two_speeches_is_dramatic():
    label = acoustics(scene()).label(0, 0.0, 3.5)
    assert [s.kind for s in label.silences] == ["dramatic"]
    silence = label.silences[0]
    assert abs(silence.start - 1.0) < 0.1 and abs(silence.end - 2.2) < 0.1
    assert label.tail.last_word_end == 3.4 and label.tail.natural_end > 3.4


def test_a_pause_with_nothing_after_it_is_dead_air():
    label = acoustics(scene(tail_speech=False), words=WORDS[:1]).label(0, 0.0, 3.5)
    assert [s.kind for s in label.silences] == ["dead"]


def test_a_pause_with_no_speech_before_it_is_dead_air():
    label = acoustics(scene(), words=WORDS[1:]).label(1, 0.0, 3.5)
    assert [s.kind for s in label.silences] == ["dead"]


def test_a_pause_followed_by_a_reaction_instead_of_words_is_dramatic():
    samples = scene()
    reaction = Signals(hop=SIGNAL_HOP, laughter=curve(8, t2_5=0.9))
    label = acoustics(samples, words=WORDS[:1], signals=reaction).label(2, 0.0, 3.5)
    assert [s.kind for s in label.silences] == ["dramatic"]
    assert [(p.kind, p.t) for p in label.peaks] == [("laughter", 2.5)]


def test_peaks_carry_their_kind_time_and_strength_in_time_order_and_only_inside_the_span():
    sig = Signals(hop=SIGNAL_HOP, laughter=curve(8, t1_0=0.6), shout=curve(8, t0_5=0.8, t3_5=0.9))
    sig.laughs = [2.0, 9.0]
    label = acoustics(scene(), signals=sig).label(3, 0.0, 3.0)
    assert [(p.kind, p.t) for p in label.peaks] == [("shout", 0.5), ("laughter", 1.0), ("laughter", 2.0)]
    assert label.peaks[0].strength == 0.8


def test_a_loud_busy_stretch_is_more_intense_than_a_calm_one():
    samples = np.concatenate([noise(3.0, 0.02, 5), noise(3.0, 0.4, 6), noise(3.0, 0.0005, 7)])
    sound = acoustics(samples, words=[])
    calm, loud = sound.label(0, 0.0, 3.0), sound.label(1, 3.0, 6.0)
    assert calm.intensity < loud.intensity and loud.intensity_class in ("high", "peak")
    assert [intensity_class(x) for x in (0.0, 0.3, 0.6, 0.9)] == ["low", "medium", "high", "peak"]


def test_the_speaking_rate_counts_words_over_the_time_they_take():
    words = [{"word": "w", "start": 0.5 * i, "end": 0.5 * i + 0.3} for i in range(7)]
    label = acoustics(noise(4.0, 0.2, 8), words=words).label(0, 0.0, 4.0)
    assert 1.8 < label.speech_rate < 2.4
    assert acoustics(noise(4.0, 0.2, 8), words=[]).label(0, 0.0, 4.0).speech_rate == 0.0


def test_a_flat_bed_under_speech_is_noisy_and_a_clean_voice_is_not():
    steady = acoustics(noise(4.0, 0.2, 9), words=[{"word": "a", "start": 0.0, "end": 1.0},
                                                    {"word": "b", "start": 1.2, "end": 2.0}])
    assert steady.label(0, 0.0, 4.0).noisy
    assert not acoustics(scene()).label(0, 0.0, 3.5).noisy


def test_a_label_is_validated():
    label = acoustics(scene()).label(5, 0.0, 3.5)
    assert AcousticLabel.model_validate(label.model_dump()) == label
    with pytest.raises(ValidationError):
        AcousticLabel.model_validate({**label.model_dump(), "intensity": 1.5})
    with pytest.raises(ValidationError):
        AcousticLabel.model_validate({**label.model_dump(), "intensity_class": "huge"})
    with pytest.raises(ValidationError):
        AcousticPeak(t=1.0, kind="boom", strength=0.5)
    with pytest.raises(ValidationError):
        Silence(start=2.0, end=1.0, kind="dead")
    with pytest.raises(ValidationError):
        Tail(last_word_end=3.0, natural_end=2.0, floor_db=-60.0)

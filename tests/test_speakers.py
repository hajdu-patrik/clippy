import wave

import numpy as np
import pytest

from clippy import speakers, voiceprint
from clippy.highlights import find_highlights

RATE = 16000


@pytest.fixture(autouse=True)
def no_voice_model(monkeypatch):
    monkeypatch.setattr(voiceprint, "_ready", False)


def voice(seconds, pitch, bright, rng):
    t = np.arange(int(seconds * RATE)) / RATE
    wobble = 1 + 0.03 * np.sin(2 * np.pi * 5 * t)
    sound = sum((bright ** k) * np.sin(2 * np.pi * pitch * k * wobble * t + rng.uniform(0, 6)) for k in range(1, 12))
    return 0.2 * sound / np.abs(sound).max() + 0.003 * rng.standard_normal(len(t))


def two_voices(path, turns=16, seconds=3.0):
    rng = np.random.default_rng(3)
    parts, sentences = [], []
    for i in range(turns):
        low = i % 2 == 0
        parts.append(voice(seconds, 110 if low else 240, 0.45 if low else 0.85, rng))
        parts.append(np.zeros(int(0.3 * RATE)))
        start = i * (seconds + 0.3)
        sentences.append({"start": start, "end": start + seconds, "text": f"sentence {i}."})
    audio = np.concatenate(parts)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((audio * 32767).astype(np.int16).tobytes())
    return sentences


def test_two_different_voices_are_told_apart(tmp_path):
    sentences = two_voices(tmp_path / "talk.wav")
    turns = speakers.speaker_turns(tmp_path / "talk.wav", sentences)
    assert turns == ["A", "B"] * 8


def test_one_voice_gets_no_labels(tmp_path):
    rng = np.random.default_rng(5)
    audio = np.concatenate([voice(3.0, 120, 0.5, rng) for _ in range(14)])
    with wave.open(str(tmp_path / "one.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((audio * 32767).astype(np.int16).tobytes())
    sentences = [{"start": 3.0 * i, "end": 3.0 * i + 2.9, "text": "x."} for i in range(14)]
    assert set(speakers.speaker_turns(tmp_path / "one.wav", sentences)) == {""}


def test_the_picker_sees_who_speaks():
    seen = []

    class LLM:
        backend = "ollama"

        def describe(self):
            return "fake"

        def chat_json(self, system, prompt, **kwargs):
            seen.append((system, prompt))
            return {}

    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, w in enumerate(["Why", "not?", "Because."] * 6)]
    find_highlights({"segments": [{"words": words}], "language": "en"}, LLM(), max_clips=1, min_len=2, max_len=9,
                    speakers=lambda sents: ["A" if i % 2 == 0 else "B" for i in range(len(sents))])
    system, window = seen[0]
    assert "told apart by their voices" in system and "] A: Why not?" in window and "] B: Because." in window
    find_highlights({"segments": [{"words": words}], "language": "en"}, LLM(), max_clips=1, min_len=2, max_len=9,
                    speakers=lambda sents: ["A"] * len(sents))
    assert "told apart" not in seen[-1][0] and "A: " not in seen[-1][1]


def voices(plan, rng, noise=0.5, dim=voiceprint.DIM):
    centres = rng.standard_normal((4, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    rows = centres[plan] + noise * rng.standard_normal((len(plan), dim)) / np.sqrt(dim)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_voice_prints_in_two_groups_become_two_speakers():
    rng = np.random.default_rng(1)
    plan = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1] * 8)
    turns = speakers.turns_of(voices(plan, rng), np.full(len(plan), 4.0))
    assert [t == turns[0] for t in turns] == [bool(p == plan[0]) for p in plan]
    assert set(turns) == {"A", "B"}


def test_voice_prints_of_one_voice_say_nothing():
    rng = np.random.default_rng(2)
    plan = np.zeros(80, int)
    assert set(speakers.turns_of(voices(plan, rng, noise=1.0), np.full(80, 4.0))) == {""}


def test_four_voices_are_found():
    rng = np.random.default_rng(3)
    plan = np.array([0, 1, 2, 3] * 30)
    assert set(speakers.turns_of(voices(plan, rng), np.full(len(plan), 4.0))) == {"A", "B", "C", "D"}


def test_a_lone_unsure_sentence_takes_the_voice_of_its_neighbours_and_a_clear_long_one_does_not():
    rng = np.random.default_rng(4)
    plan = np.array([0, 1] * 40)
    emb = voices(plan, rng, noise=0.3)
    seconds = np.full(len(plan), 5.0)
    mixed = emb.copy()
    mixed[20] = (emb[20] + emb[21]) / 2
    seconds[20] = 1.6
    turns = speakers.turns_of(mixed, seconds)
    assert turns[19] == turns[20] or turns[20] == turns[21]
    assert turns[18] != turns[19] and turns[22] != turns[21]


def test_sentences_too_short_for_a_voice_print_carry_on_the_speaker_before():
    rng = np.random.default_rng(5)
    plan = np.array([0] * 10 + [1] * 10 + [0] * 10 + [1] * 10 + [0] * 10 + [1] * 10)
    emb = voices(plan, rng)
    seconds = np.full(len(plan), 4.0)
    emb[15] = np.nan
    seconds[15] = 0.4
    turns = speakers.turns_of(emb, seconds)
    assert turns[15] == turns[14] == turns[16]


def test_runs_and_changes_follow_the_turns():
    sentences = [{"start": i * 2.0, "end": i * 2.0 + 1.5, "text": "x."} for i in range(6)]
    turns = ["", "A", "A", "B", "B", "A"]
    assert speakers.runs(sentences, turns) == [
        {"speaker": "A", "start": 2.0, "end": 5.5, "first": 1, "last": 2},
        {"speaker": "B", "start": 6.0, "end": 9.5, "first": 3, "last": 4},
        {"speaker": "A", "start": 10.0, "end": 11.5, "first": 5, "last": 5}]
    assert speakers.changes(sentences, turns) == [5.75, 9.75]
    assert speakers.changes(sentences, [""] * 6) == []


def test_the_cache_name_carries_the_model_only_when_it_is_there(monkeypatch):
    assert speakers.method() == ""
    monkeypatch.setattr(voiceprint, "_ready", True)
    assert speakers.method() == voiceprint.TAG


def test_without_the_voice_model_the_mfcc_way_still_tells_two_voices_apart(tmp_path):
    sentences = two_voices(tmp_path / "talk.wav")
    assert speakers.speaker_turns(tmp_path / "talk.wav", sentences) == ["A", "B"] * 8


def test_a_failing_voice_model_falls_back_to_mfcc(tmp_path, monkeypatch):
    sentences = two_voices(tmp_path / "talk.wav")
    monkeypatch.setattr(voiceprint, "_ready", True)

    def broken(path, spans):
        raise RuntimeError("boom")
        yield

    monkeypatch.setattr(voiceprint, "stream", broken)
    assert speakers.speaker_turns(tmp_path / "talk.wav", sentences) == ["A", "B"] * 8


def test_the_stream_cuts_each_span_out_of_the_file(tmp_path):
    sentences = two_voices(tmp_path / "talk.wav", turns=4, seconds=2.0)
    got = dict(voiceprint.stream(tmp_path / "talk.wav", [(s["start"], s["end"]) for s in sentences]))
    assert set(got) == {0, 1, 2, 3}
    assert all(abs(len(x) - 2.0 * RATE) < RATE * 0.05 for x in got.values())
    assert np.abs(got[0]).max() > 0.05


def test_the_filterbank_is_the_kaldi_one():
    torch = pytest.importorskip("torch")
    kaldi = pytest.importorskip("torchaudio.compliance.kaldi")
    x = np.random.default_rng(6).standard_normal(RATE * 2).astype(np.float32) * 0.1
    ref = kaldi.fbank(torch.from_numpy(x * 32768).unsqueeze(0), num_mel_bins=80, frame_length=25, frame_shift=10,
                      dither=0.0, sample_frequency=RATE, window_type="povey").numpy()
    assert np.abs(voiceprint.fbank(x) - (ref - ref.mean(axis=0))).max() < 0.02


@pytest.mark.skipif(not voiceprint.MODEL_PATH.is_file(), reason="the speaker voice model is not downloaded")
def test_the_model_gives_a_unit_voice_print_and_the_same_one_twice(monkeypatch):
    monkeypatch.setattr(voiceprint, "_ready", None)
    assert voiceprint.ready()
    rng = np.random.default_rng(7)
    a, b = voice(3.0, 110, 0.45, rng), voice(3.0, 240, 0.85, rng)
    ea, ea2, eb = voiceprint.embed(a), voiceprint.embed(a), voiceprint.embed(b)
    assert ea.shape == (voiceprint.DIM,) and abs(np.linalg.norm(ea) - 1) < 1e-4
    assert float(ea @ ea2) > 0.999 and float(ea @ eb) < 0.99
    assert voiceprint.embed(a[:800]) is None

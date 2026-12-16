from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from clippy import music, separation
from clippy.tools import ClippyError, probe_media

SR = 22050


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def synth_beat_track(bpm: float, bars: int, loud_bars: set[int] | None = None, sr: int = SR) -> np.ndarray:
    beat_sec = 60.0 / bpm
    total_beats = bars * 4
    total_sec = total_beats * beat_sec
    sig = np.zeros(int(round(total_sec * sr)), dtype=np.float32)
    click_len = int(0.06 * sr)
    t_click = np.arange(click_len) / sr
    kick = (np.sin(2.0 * np.pi * (140.0 * np.exp(-18.0 * t_click) + 45.0) * t_click) * np.exp(-32.0 * t_click)).astype(np.float32)
    hat = (np.sin(2.0 * np.pi * 1800.0 * t_click) * np.exp(-55.0 * t_click)).astype(np.float32)

    for beat in range(total_beats):
        bar = beat // 4
        amp = 0.75 if (loud_bars is None or bar in loud_bars) else 0.14
        pos = int(round(beat * beat_sec * sr))
        end = min(len(sig), pos + click_len)
        k = end - pos
        sig[pos:end] += amp * (kick[:k] if beat % 4 in (0, 2) else 0.6 * hat[:k])
        if loud_bars is not None and bar in loud_bars:
            pad_end = min(len(sig), int(round((beat + 1) * beat_sec * sr)))
            t_pad = np.arange(pad_end - pos) / sr
            sig[pos:pad_end] += (0.28 * np.sin(2.0 * np.pi * 220.0 * t_pad)).astype(np.float32)
    return np.clip(sig, -0.95, 0.95)


@pytest.mark.parametrize("target_bpm", [96.0, 120.0, 140.0])
def test_bpm_estimation_within_half_bpm_on_known_tempos(tmp_path, target_bpm):
    wav = write_wav(tmp_path / f"t_{int(target_bpm)}.wav", synth_beat_track(target_bpm, bars=12))
    an = music.analyze_track(wav)
    assert abs(an.bpm - target_bpm) <= 0.5, f"expected {target_bpm}, got {an.bpm}"


def test_chorus_detection_starts_on_bar_boundary_and_stitches_bed(tmp_path):
    loud = set(range(8, 16)) | set(range(20, 28))
    wav = write_wav(tmp_path / "song.wav", synth_beat_track(96.0, bars=28, loud_bars=loud))
    an = music.analyze_track(wav, min_bars=8)
    assert abs(an.bpm - 96.0) <= 0.5
    assert len(an.choruses) >= 2
    first = an.best_chorus
    assert first is not None
    assert first.end_bar - first.start_bar >= 8
    assert first.start == an.bars[first.start_bar].start
    assert first.start_bar in (7, 8, 9, 19, 20, 21)

    spans = [(c.start, c.end) for c in an.choruses[:2]]
    out = music.render_music_bed(wav, spans, target_duration=24.0, out_file=tmp_path / "bed.flac", target_lufs=-14.0)
    assert out.is_file()
    info = probe_media(out)
    assert info["audio"] and abs(info["duration"] - 24.0) < 0.2


def test_instrumental_uses_separation_and_reports_missing_extras(tmp_path, monkeypatch):
    track = tmp_path / "track.wav"
    track.write_bytes(b"")
    stem = tmp_path / "cache" / "track.music.flac"
    stem.parent.mkdir(parents=True)
    stem.write_bytes(b"flac")

    monkeypatch.setattr(separation, "available", lambda: False)
    with pytest.raises(ClippyError) as err:
        music.prepare_instrumental(track, stem.parent)
    assert err.value.key == "error.isolation_extras"

    monkeypatch.setattr(separation, "available", lambda: True)
    monkeypatch.setattr(separation, "separate", lambda p, c, **k: {"vocals": c / "v.flac", "music": stem})
    assert music.prepare_instrumental(track, stem.parent) == stem

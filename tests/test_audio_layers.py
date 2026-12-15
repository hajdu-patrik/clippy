from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from clippy.editing.assets import Asset, AssetIndex, AssetKind
from clippy.editing.operations import EditContext
from clippy.editing.operations.audio import AddMusic, AdjustAudio
from clippy.editing.planner import EditRequest, PromptFormatter
from clippy.editing.render.base import BaseRender
from clippy.editing.render.graph import FilterGraph
from clippy.editing.render.layers import AudioStage, CompileContext
from clippy.editing.timeline import AudioLayer, Cut, TimeRange, Timeline
from clippy.editing.timeref import Clock, TimeResolver
from clippy.tools import ClippyError, decode_audio, ffmpeg_path

SR = 48000


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def sine(freq: float, seconds: float, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(round(seconds * sr))) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def dominant_hz(samples: np.ndarray, sr: int = 16000) -> float:
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def audio_ctx(music_path: Path, duration: float = 4.0) -> EditContext:
    asset = Asset(id="music01", kind=AssetKind.AUDIO, name="track.wav", path=music_path, duration=duration)
    return EditContext(assets=AssetIndex([asset]), resolver=TimeResolver(5.0, []),
                       clock=Clock(((0.0, 5.0),)), source_duration=10.0)


def compile_music(layer: AudioLayer, music_path: Path, clip_len: float = 3.0, music_dur: float = 4.0) -> tuple[FilterGraph, object]:
    asset = Asset(id=layer.asset, kind=AssetKind.AUDIO, name="track.wav", path=music_path, duration=music_dur)
    base = BaseRender(Path("base.mkv"), clip_len, 25.0, "25", [], ((0.0, clip_len),), {})
    tl = Timeline(cut=Cut(source=TimeRange(start=0.0, end=clip_len)), layers=(layer,))
    ctx = CompileContext(FilterGraph(), tl, base, AssetIndex([asset]), music_path.parent)
    speech = ctx.graph.input(base.video).audio
    out = AudioStage().apply(ctx, speech)
    return ctx.graph, out


def test_old_timeline_json_loads_with_legacy_music_defaults_and_identical_graph(tmp_path):
    legacy = json.dumps({
        "version": 1,
        "cut": {"source": {"start": 0.0, "end": 5.0}, "removed": []},
        "layers": [{"id": "music-1", "kind": "audio", "name": "bg.mp3", "asset": "music01",
                    "gain_db": -16.0, "duck": True, "fade_in": 1.0, "fade_out": 2.0}],
    })
    tl = Timeline.from_json(legacy)
    layer = tl.layer("music-1")
    assert isinstance(layer, AudioLayer)
    assert (layer.start_at, layer.duck_threshold, layer.duck_ratio) == (0.0, 0.03, 6.0)
    graph, _ = compile_music(layer, tmp_path / "bg.wav", clip_len=5.0, music_dur=20.0)
    fc = graph.filter_complex()
    assert "atrim=duration=5" in fc and "atrim=start=" not in fc
    assert "sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400:makeup=1" in fc


def test_audio_layer_and_operations_validate_bounds_and_update_fields(tmp_path):
    music = tmp_path / "track.wav"
    music.write_bytes(b"")
    ctx = audio_ctx(music, duration=10.0)
    tl = Timeline(cut=Cut(source=TimeRange(start=0.0, end=5.0)))

    tl2, changes = AddMusic(asset="music01", gain_db=-14.0, start_at=3.5, duck_threshold=0.05, duck_ratio=3.0).apply(tl, ctx)
    layer = tl2.layer("music-1")
    assert len(changes) == 1 and layer is not None
    assert (layer.start_at, layer.duck_threshold, layer.duck_ratio, layer.gain_db) == (3.5, 0.05, 3.0, -14.0)

    tl3, _ = AdjustAudio(layer="music-1", start_at=6.0, duck_ratio=2.5).apply(tl2, ctx)
    updated = tl3.layer("music-1")
    assert (updated.start_at, updated.duck_threshold, updated.duck_ratio, updated.gain_db) == (6.0, 0.05, 2.5, -14.0)

    with pytest.raises(ClippyError) as err:
        AddMusic(asset="music01", start_at=10.0).apply(tl, ctx)
    assert err.value.key == "edit.music_start"

    with pytest.raises(ClippyError) as err2:
        AdjustAudio(layer="music-1", start_at=12.0).apply(tl2, ctx)
    assert err2.value.key == "edit.music_start"

    with pytest.raises(ValidationError):
        AudioLayer(id="music-1", asset="music01", start_at=-0.5)
    with pytest.raises(ValidationError):
        AudioLayer(id="music-1", asset="music01", duck_threshold=0.0)
    with pytest.raises(ValidationError):
        AudioLayer(id="music-1", asset="music01", duck_ratio=0.5)

    req = EditRequest("t", tl2, tuple(ctx.assets.assets.values()))
    state = PromptFormatter().state(req)
    assert "from 3.5 s" in state and "ratio 3" in state and "thr 0.05" in state


def _run_audio_graph(base_audio: Path, music_path: Path, layer: AudioLayer, clip_len: float, music_dur: float,
                     out_wav: Path) -> np.ndarray:
    asset = Asset(id=layer.asset, kind=AssetKind.AUDIO, name=music_path.name, path=music_path, duration=music_dur)
    base = BaseRender(base_audio, clip_len, 25.0, "25", [], ((0.0, clip_len),), {})
    tl = Timeline(cut=Cut(source=TimeRange(start=0.0, end=clip_len)), layers=(layer,))
    ctx = CompileContext(FilterGraph(), tl, base, AssetIndex([asset]), out_wav.parent)
    speech = ctx.graph.input(base_audio).audio
    mixed = AudioStage().apply(ctx, speech)
    ctx.graph.output(mixed)
    cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", *ctx.graph.input_args(),
           "-filter_complex", ctx.graph.filter_complex(), *ctx.graph.map_args(),
           "-t", f"{clip_len:.3f}", "-ar", "16000", "-ac", "1", str(out_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return decode_audio(out_wav, sr=16000)


def test_music_starts_at_requested_second_and_loops_cleanly(tmp_path):
    music = write_wav(tmp_path / "two_tones.wav", np.concatenate([sine(220.0, 2.0), sine(880.0, 2.0)]))
    silent = write_wav(tmp_path / "silence.wav", np.zeros(int(3.0 * SR), np.float32))

    layer_mid = AudioLayer(id="music-1", asset="music01", gain_db=0.0, duck=False, start_at=2.0, fade_in=0.0, fade_out=0.0)
    out_mid = _run_audio_graph(silent, music, layer_mid, clip_len=1.5, music_dur=4.0, out_wav=tmp_path / "mid.wav")
    assert abs(dominant_hz(out_mid[1600:16000]) - 880.0) < 25.0

    layer_wrap = AudioLayer(id="music-1", asset="music01", gain_db=0.0, duck=False, start_at=3.0, fade_in=0.0, fade_out=0.0)
    out_wrap = _run_audio_graph(silent, music, layer_wrap, clip_len=2.5, music_dur=4.0, out_wav=tmp_path / "wrap.wav")
    assert len(out_wrap) >= int(2.4 * 16000)
    assert abs(dominant_hz(out_wrap[1600:12000]) - 880.0) < 25.0
    assert abs(dominant_hz(out_wrap[22000:36000]) - 220.0) < 25.0


def test_gentler_duck_leaves_music_measurably_louder_under_speech(tmp_path):
    speech = write_wav(tmp_path / "speech.wav", sine(300.0, 2.0, amp=0.35))
    music = write_wav(tmp_path / "music.wav", sine(1200.0, 2.0, amp=0.5))

    strong = AudioLayer(id="music-1", asset="music01", gain_db=-6.0, duck=True, duck_threshold=0.03, duck_ratio=6.0,
                        fade_in=0.0, fade_out=0.0)
    gentle = AudioLayer(id="music-1", asset="music01", gain_db=-6.0, duck=True, duck_threshold=0.05, duck_ratio=3.0,
                        fade_in=0.0, fade_out=0.0)
    y_strong = _run_audio_graph(speech, music, strong, clip_len=2.0, music_dur=2.0, out_wav=tmp_path / "strong.wav")
    y_gentle = _run_audio_graph(speech, music, gentle, clip_len=2.0, music_dur=2.0, out_wav=tmp_path / "gentle.wav")

    def energy_at(sig: np.ndarray, freq: float) -> float:
        seg = sig[8000:28000]
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / 16000)
        spec = np.abs(np.fft.rfft(seg))
        return float(spec[np.abs(freqs - freq) < 40.0].max())

    assert energy_at(y_gentle, 1200.0) > energy_at(y_strong, 1200.0) * 1.15

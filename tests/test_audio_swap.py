from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from clippy.editing.assets import Asset, AssetIndex, AssetKind
from clippy.editing.render import base as base_mod
from clippy.editing.render.base import BaseRender, BaseStore
from clippy.editing.render.finishing import FINAL, FinishingRenderer
from clippy.editing.render.planner import TimelineRenderer
from clippy.editing.timeline import (AudioLayer, AudioMaster, Box, Bumper, Camera, CaptionLayer, ColorLayer, Cut,
                                     EffectLayer, Join, RegionLayer, SoundLayer, SpeedRange, TextLayer, TimeRange,
                                     Timeline, VideoLayer)
from clippy.render import Encoder
from clippy.storage import Storage
from clippy.tools import ffmpeg_path


def make_av_file(path: Path, seconds: float = 2.0, freq: float = 440.0, size: str = "180x320") -> Path:
    cmd = [
        ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "flac", "-ar", "48000", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return path


def make_wav(path: Path, seconds: float = 2.0, freq: float = 1100.0) -> Path:
    sr = 48000
    t = np.arange(int(round(seconds * sr))) / sr
    pcm = np.clip(0.45 * np.sin(2.0 * np.pi * freq * t) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def stream_sha256(path: Path, stream: str) -> str:
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-map", f"0:{stream}", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


class FakeProject:
    def __init__(self, storage: Storage, source_video: Path):
        self.storage = storage
        self.scratch_root = storage.data / "work"
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.opts = SimpleNamespace(encoder="x264", tracker="auto", tracker_model="")
        self.video = source_video

    def prepare(self):
        return self

    def audio_source(self, duck: float):
        return None

    def caption_translator(self, target: str | None):
        return None


def test_visual_key_ignores_audio_only_changes_and_detects_visual_changes():
    base = Timeline(cut=Cut(source=TimeRange(start=0.0, end=5.0)),
                    layers=(CaptionLayer(id="captions"), VideoLayer(id="broll-1", asset="vid0001")))
    k = base.visual_key()

    assert base.next_version().visual_key() == k
    assert base.with_layer(AudioLayer(id="music-1", asset="aud0001")).visual_key() == k
    assert base.with_layer(SoundLayer(id="sound-1", sound="click", at=1.0)).visual_key() == k
    assert base.evolve(audio=AudioMaster(mode="natural", speech_gain_db=3.0, source_music_duck_db=6.0)).visual_key() == k
    assert base.replacing(VideoLayer(id="broll-1", asset="vid0001", gain_db=-8.0)).visual_key() == k

    assert base.replacing(CaptionLayer(id="captions", highlight="red")).visual_key() != k
    assert base.with_layer(TextLayer(id="text-1", text="hi")).visual_key() != k
    assert base.with_layer(EffectLayer(id="effect-1", effect="zoom")).visual_key() != k
    assert base.with_layer(ColorLayer(id="color")).visual_key() != k
    assert base.with_layer(RegionLayer(id="region-1", effect="blur", box=Box(x=0.1, y=0.1, w=0.2, h=0.2))).visual_key() != k
    assert base.evolve(format="1:1").visual_key() != k
    assert base.evolve(speed=(SpeedRange(factor=1.5),)).visual_key() != k
    assert base.evolve(intro=Bumper(asset="img0001", duration=2.0)).visual_key() != k
    assert base.evolve(outro=Bumper(asset="img0001", duration=2.0)).visual_key() != k
    assert base.evolve(joins=(Join(clip=2, version=1),)).visual_key() != k
    assert base.evolve(camera=Camera(layout="face")).visual_key() != k
    assert base.evolve(cut=Cut(source=TimeRange(start=1.0, end=5.0))).visual_key() != k
    assert base.replacing(VideoLayer(id="broll-1", asset="vid0001", full=False)).visual_key() != k


def test_audio_only_swap_copies_video_stream_with_identical_checksum(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    source = make_av_file(tmp_path / "src.mkv", seconds=2.0, freq=440.0)
    music = make_wav(tmp_path / "music.wav", seconds=2.0, freq=1100.0)
    tl1 = Timeline(cut=Cut(source=TimeRange(start=0.0, end=2.0)))
    store = BaseStore(storage.chat_base(1))
    store.put(tl1.base_key(), BaseRender(source, 2.0, 25.0, "25", [], ((0.0, 2.0),),
                                         {"audio_mode": "voice", "source_music_duck_db": 0.0}))

    renderer = TimelineRenderer(FakeProject(storage, source), store, FinishingRenderer(Encoder("x264")))
    assets = AssetIndex([Asset(id="music01", kind=AssetKind.AUDIO, name="music.wav", path=music, duration=2.0)])

    v1 = tmp_path / "clip_01_v1.mp4"
    res1 = renderer.render(tl1, assets, v1, FINAL)
    assert v1.is_file() and not res1.info.get("video_copied")

    tl2 = tl1.next_version().with_layer(AudioLayer(id="music-1", asset="music01", gain_db=-8.0, duck=False,
                                                   fade_in=0.0, fade_out=0.0))
    v2 = tmp_path / "clip_01_v2.mp4"
    res2 = renderer.render(tl2, assets, v2, FINAL, previous=(tl1, v1))
    assert res2.info.get("video_copied") is True
    assert v2.is_file() and v2.with_suffix(".jpg").is_file()
    assert stream_sha256(v1, "v:0") == stream_sha256(v2, "v:0")
    assert stream_sha256(v1, "a:0") != stream_sha256(v2, "a:0")


def test_visual_change_and_missing_previous_fall_back_to_full_render(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    source = make_av_file(tmp_path / "src.mkv", seconds=1.5, freq=440.0)
    tl1 = Timeline(cut=Cut(source=TimeRange(start=0.0, end=1.5)))
    store = BaseStore(storage.chat_base(1))
    store.put(tl1.base_key(), BaseRender(source, 1.5, 25.0, "25", [], ((0.0, 1.5),),
                                         {"audio_mode": "voice", "source_music_duck_db": 0.0}))
    renderer = TimelineRenderer(FakeProject(storage, source), store, FinishingRenderer(Encoder("x264")))

    v1 = tmp_path / "v1.mp4"
    renderer.render(tl1, AssetIndex(), v1, FINAL)

    tl_vis = tl1.next_version().with_layer(EffectLayer(id="effect-1", effect="vignette"))
    res_vis = renderer.render(tl_vis, AssetIndex(), tmp_path / "v_vis.mp4", FINAL, previous=(tl1, v1))
    assert not res_vis.info.get("video_copied")

    tl_aud = tl1.next_version().evolve(audio=AudioMaster(speech_gain_db=2.0))
    res_missing = renderer.render(tl_aud, AssetIndex(), tmp_path / "v_miss.mp4", FINAL,
                                  previous=(tl1, tmp_path / "gone.mp4"))
    assert not res_missing.info.get("video_copied")


def test_set_sound_reprocesses_speech_without_rebuilding_base_and_copies_video(tmp_path, monkeypatch):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    source = make_av_file(tmp_path / "src.mkv", seconds=2.0, freq=250.0)
    base_video = make_av_file(tmp_path / "base_in.mkv", seconds=2.0, freq=250.0)
    tl1 = Timeline(cut=Cut(source=TimeRange(start=0.0, end=2.0)), audio=AudioMaster(mode="voice"))
    store = BaseStore(storage.chat_base(1))
    store.put(tl1.base_key(), BaseRender(base_video, 2.0, 25.0, "25", [], ((0.0, 2.0),),
                                         {"audio_mode": "voice", "source_music_duck_db": 0.0}))

    monkeypatch.setattr(base_mod.BaseRenderer, "render", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt base")))
    renderer = TimelineRenderer(FakeProject(storage, source), store, FinishingRenderer(Encoder("x264")))

    v1 = tmp_path / "v1.mp4"
    renderer.render(tl1, AssetIndex(), v1, FINAL)

    tl2 = tl1.next_version().evolve(audio=AudioMaster(mode="natural"))
    v2 = tmp_path / "v2.mp4"
    res2 = renderer.render(tl2, AssetIndex(), v2, FINAL, previous=(tl1, v1))
    assert res2.info.get("video_copied") is True
    assert store.speech_path(tl2.speech_key()).is_file()
    assert stream_sha256(v1, "v:0") == stream_sha256(v2, "v:0")
    assert stream_sha256(v1, "a:0") != stream_sha256(v2, "a:0")

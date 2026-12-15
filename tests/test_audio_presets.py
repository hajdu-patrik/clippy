from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clippy import audio, cli
from clippy.editing.assets import AssetService
from clippy.editing.planner import EditPlanner
from clippy.editing.render.base import BaseRender, BaseStore
from clippy.editing.service import EditService
from clippy.editing.timeline import AudioMaster, Cut, TimeRange, Timeline
from clippy.storage import Storage
from clippy.tools import ffmpeg_path, probe_media
from clippy.web import agent
from clippy.web.clips import ClipLibrary, ClipPresenter
from clippy.web.db import DB
from clippy.web.hub import Hub
from clippy.web.jobs import Runner
from clippy.web.media import MediaStore
from clippy.web.server import create_app

CSRF = {"X-Clippy-Request": "1"}


def make_av_clip(path: Path, seconds: float = 6.5, freq: float = 320.0) -> Path:
    cmd = [
        ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=180x320:rate=25:duration={seconds}",
        "-f", "lavfi", "-i",
        f"aevalsrc=0.06*sin(2*PI*{freq}*t)+0.02*sin(2*PI*{freq * 3}*t):s=48000:d={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return path


def stream_sha256(path: Path, stream: str) -> str:
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-map", f"0:{stream}", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def measure_lufs(path: Path) -> float:
    cmd = [ffmpeg_path(), "-hide_banner", "-nostats", "-i", str(path),
           "-af", "loudnorm=I=-16:TP=-1:LRA=11:print_format=json", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    parsed = audio.parse_loudnorm(proc.stderr)
    assert parsed is not None
    return float(parsed["input_i"])


def test_clean_chain_matches_spec_and_preserves_legacy_chains():
    assert "equalizer=f=6800" in audio.processing_chain("voice")
    assert audio.processing_chain("natural") == "highpass=f=30"

    clean = audio.processing_chain("clean", threshold_db=-32.0, denoise="light")
    for token in ("highpass=f=70", "afftdn=nr=8:nf=-62:tn=1", "equalizer=f=140:t=q:w=0.9:g=2",
                  "equalizer=f=320:t=q:w=1.1:g=-2", "equalizer=f=3400:t=q:w=0.9:g=2",
                  "acompressor=threshold=-32dB:ratio=2.2:attack=12:release=180:knee=6"):
        assert token in clean
    for forbidden in ("rubberband", "asoftclip", "aecho"):
        assert forbidden not in clean
    assert "afftdn" not in audio.processing_chain("clean", denoise="off")
    assert "afftdn=nr=14" in audio.processing_chain("clean", denoise="strong")


def test_adaptive_threshold_and_clean_fixed_gain_limiter():
    quiet = np.full(100, -26.0)
    loud = np.full(100, -10.0)
    assert audio.estimate_threshold_db(quiet) == -32.0
    assert audio.estimate_threshold_db(loud) == -16.0
    assert audio.estimate_threshold_db(np.array([])) == -24.0

    measured = {"input_i": "-26.5", "input_tp": "-8.0", "input_lra": "5.0", "input_thresh": "-36.0", "target_offset": "0.0"}
    graph = audio.final_graph([(0.0, 2.0)], "clean", measured, src="0:a", threshold_db=-32.0, target_i=-16.0)
    assert "volume=10.5dB" in graph
    assert "alimiter=limit=0.79:attack=8:release=120:level=false" in graph
    assert "loudnorm" not in graph

    fallback = audio.final_graph([(0.0, 2.0)], "clean", None, src="0:a")
    assert "volume=0dB" in fallback and "alimiter=limit=0.79" in fallback and "loudnorm" not in fallback


def test_preview_window_picks_speech_dense_span_and_slices_intervals():
    words = [{"word": f"w{i}", "start": 3.0 + i * 0.4, "end": 3.3 + i * 0.4} for i in range(12)]
    s, e = audio.pick_preview_window(words, duration=12.0, length=5.0)
    assert 2.5 <= s <= 3.5 and abs((e - s) - 5.0) < 1e-6
    assert audio.pick_preview_window(words, duration=3.2, length=5.0) == (0.0, 3.2)

    sliced = audio.slice_intervals([(10.0, 12.0), (15.0, 21.0)], 1.0, 6.0)
    assert sliced == [(11.0, 12.0), (15.0, 19.0)]


def test_render_ab_samples_produces_three_equal_loudness_m4a_files(tmp_path):
    src = make_av_clip(tmp_path / "src.mp4", seconds=6.5)
    words = [{"word": f"w{i}", "start": 0.5 + i * 0.5, "end": 0.9 + i * 0.5} for i in range(10)]
    built = audio.render_ab_samples(src, [(0.0, 6.5)], words, 6.5, tmp_path / "previews", "clip_01_v1")
    assert built["duration"] == 5.0
    assert [(s["id"], s["preset"]) for s in built["samples"]] == [("A", "clean"), ("B", "voice"), ("C", "natural")]
    for sample in built["samples"]:
        path = sample["file"]
        assert path.is_file() and path.suffix == ".m4a"
        info = probe_media(path)
        assert info["audio"] and 4.5 <= info["duration"] <= 5.5
        assert abs(measure_lufs(path) - audio.PREVIEW_TARGET_I) < 2.0


def test_agent_validates_audio_preview_and_cli_accepts_clean():
    v = agent.ActionValidator({1, 2}, {"source": "https://example.com/v"}, "test voice on clip 2")
    assert v.validate([{"type": "audio_preview", "clip": 2}]) == [{"type": "audio_preview", "clip": 2}]
    assert v.validate([{"type": "audio_preview", "clip": 9}]) == []

    v_one = agent.ActionValidator({1}, {"source": "https://example.com/v"}, "test voice")
    assert v_one.validate([{"type": "audio_preview"}]) == [{"type": "audio_preview", "clip": 1}]
    assert v_one.notes == []

    assert agent.clean_options({"audio": "clean"})[0] == {"audio": "clean"}
    args = cli.build_parser().parse_args(["video.mp4", "--audio", "clean"])
    assert args.audio == "clean"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["video.mp4", "--audio", "distorted"])


def test_chat_audio_preview_and_apply_preset_end_to_end(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    db = DB(tmp_path / "t.db")
    hub = Hub()
    media = MediaStore(storage)
    presenter, library = ClipPresenter(media, db), ClipLibrary(storage)
    source = make_av_clip(tmp_path / "source.mp4", seconds=6.0)

    class FakeProject:
        def __init__(self, src_url, opts, st, scratch_root):
            self.source, self.opts, self.storage, self.scratch_root = src_url, opts, st, scratch_root
            self.video = source
            self.video_stem = "source"
            self.transcript = {"duration": 6.0}
            self.words = []

        def prepare(self):
            return self

        def audio_source(self, duck: float):
            return None

        def caption_translator(self, target: str | None):
            return None

    class NoLLM:
        def chat_json(self, *a, **k):
            return {"reply": "", "operations": []}

    runner = Runner(
        db, hub, storage, presenter, library, project_factory=FakeProject, start=False,
        edit_service=lambda proj: EditService(db, storage, AssetService(storage), EditPlanner(NoLLM())),
    )
    runner.retry_pause = lambda attempt: 0.0
    app = create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False)
    client = TestClient(app, headers=CSRF)

    cid = client.post("/api/chats").json()["id"]
    db.update_chat(cid, source="https://example.com/v", video_title="Demo")
    tl1 = Timeline(cut=Cut(source=TimeRange(start=0.0, end=6.0)), audio=AudioMaster(mode="voice"))
    clip_mp4 = storage.chat_clips(cid) / "clip_01_v1.mp4"
    clip_jpg = storage.chat_clips(cid) / "clip_01_v1.jpg"
    clip_txt = storage.chat_clips(cid) / "clip_01_v1.txt"
    make_av_clip(clip_mp4, seconds=6.0)
    clip_jpg.write_bytes(b"\xff\xd8\xff\xd9")
    clip_txt.write_text("desc", encoding="utf-8")
    base_in = make_av_clip(tmp_path / "base_in.mkv", seconds=6.0)
    BaseStore(storage.chat_base(cid)).put(tl1.base_key(), BaseRender(
        base_in, 6.0, 25.0, "25", [{"word": "hello", "start": 0.5, "end": 1.0}], ((0.0, 6.0),),
        {"audio_mode": "voice", "source_music_duck_db": 0.0, "dead_air_removed": 0.0},
    ))
    db.add_clip(cid, 1, 1, {"start": 0.0, "end": 6.0, "score": 80, "title": "Demo"}, {},
                {"duration_out": 6.0, "dead_air_removed": 0.0}, str(clip_mp4), str(clip_jpg), str(clip_txt),
                tl1.to_json())
    v1_video_hash = stream_sha256(clip_mp4, "v:0")

    res = client.post(f"/api/chats/{cid}/clips/1/audio-preview")
    assert res.status_code == 200 and res.json()["job"] >= 1
    while runner.pending:
        runner.run_one(runner.pending[0])

    msgs = [m for m in db.list_messages(cid) if m["kind"] == "audio_preview"]
    assert len(msgs) == 1
    preview_msg = msgs[0]
    samples = preview_msg["data"]["samples"]
    assert [s["preset"] for s in samples] == ["clean", "voice", "natural"]
    for s in samples:
        r = client.get(s["url"])
        assert r.status_code == 200 and r.headers["content-type"].startswith("audio/mp4") and len(r.content) > 1000
    assert client.get(f"/media/{cid}/previews/../clips/clip_01_v1.mp4").status_code == 404
    assert client.get(f"/media/{cid}/previews/evil.mp4").status_code == 404

    assert client.post(f"/api/chats/{cid}/clips/1/audio-preset", json={"preset": "clean"},
                       headers={"X-Clippy-Request": ""}).status_code == 403
    assert client.post(f"/api/chats/{cid}/clips/1/audio-preset", json={"preset": "bogus"}).status_code == 422

    picked = client.post(f"/api/chats/{cid}/clips/1/audio-preset",
                         json={"preset": "clean", "message_id": preview_msg["id"]})
    assert picked.status_code == 200
    while runner.pending:
        runner.run_one(runner.pending[0])

    current = db.current_clip(cid, 1)
    assert current["version"] == 2
    assert Timeline.from_json(current["timeline"]).audio.mode == "clean"
    assert stream_sha256(Path(current["mp4"]), "v:0") == v1_video_hash
    assert db.get_message(preview_msg["id"])["data"]["chosen"] == "clean"

    assert client.delete(f"/api/chats/{cid}").status_code == 200
    assert not (storage.data / "chats" / str(cid)).exists()

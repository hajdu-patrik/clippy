"""Web UI, REST API and chat-driven editing tests for Narrated Promo Studio and studio audio preset."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clippy import promo, takes
from clippy.editing.assets import AssetService
from clippy.storage import Storage
from clippy.tools import ClippyError
from clippy.web import agent, promo_web
from clippy.web.clips import ClipLibrary, ClipPresenter
from clippy.web.db import DB
from clippy.web.hub import Hub
from clippy.web.jobs import Runner
from clippy.web.media import MediaStore
from clippy.web.server import create_app

CSRF = {"X-Clippy-Request": "1"}


def _write_tone_wav(path: Path, duration: float, freq: float = 300.0, amp: float = 0.25, sr: int = 48000) -> Path:
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    samples = amp * np.sin(2.0 * math.pi * freq * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def _write_beat_wav(path: Path, duration: float = 6.0, bpm: float = 120.0, sr: int = 48000) -> Path:
    n = int(round(duration * sr))
    buf = np.zeros(n, dtype=np.float64)
    step = 60.0 / bpm
    k = 0
    while k * step < duration:
        i0 = int(round(k * step * sr))
        ln = min(int(0.08 * sr), n - i0)
        if ln > 0:
            x = np.arange(ln) / sr
            buf[i0:i0 + ln] += 0.4 * np.sin(2.0 * math.pi * 110.0 * x) * np.exp(-x * 35.0)
        k += 1
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(buf, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def test_agent_validates_promo_and_studio_audio():
    v = agent.ActionValidator(set(), {"options": {}}, "Build a narrated promo from these recordings", ("abc12345",))
    acts = v.validate([{"type": "promo"}])
    assert acts == [{"type": "promo", "request": "Build a narrated promo from these recordings",
                     "attachments": ["abc12345"]}]
    assert agent.clean_options({"audio": "studio"})[0] == {"audio": "studio"}


def test_resolve_plan_assets_blocks_external_paths(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    assets = AssetService(storage)
    outside = _write_tone_wav(tmp_path / "outside.wav", 1.0)
    raw = {
        "voice": {"takes": [str(outside)]},
        "scenes": [{"id": "s1", "say": "Hello"}],
    }
    with pytest.raises(ClippyError):
        promo_web.resolve_plan_assets(raw, 1, assets, storage)


def test_web_promo_studio_endpoints_chat_edit_and_render(tmp_path, monkeypatch):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    db = DB(tmp_path / "t.db")
    hub = Hub()
    media = MediaStore(storage)
    presenter, library = ClipPresenter(media, db), ClipLibrary(storage)

    class FakePromoLLM:
        backend = "fake"

        def chat_json(self, system: str, prompt: str, **kwargs):
            if "narrated promo director" in system.lower():
                return {"reply": "Updated the promo plan.", "plan": None, "render": True}
            return {"reply": "Building your narrated promo.", "actions": [{"type": "promo"}]}

    runner = Runner(db, hub, storage, presenter, library, start=False)
    runner.retry_pause = lambda attempt: 0.0
    app = create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False,
                     llm_factory=lambda: FakePromoLLM())
    client = TestClient(app, headers=CSRF)

    monkeypatch.setattr(takes, "_default_transcribe",
                        lambda wav, wd, vocab, lang: [{"word": "Hello", "start": 0.1, "end": 0.5},
                                                      {"word": "world!", "start": 0.55, "end": 0.95}])
    monkeypatch.setattr("clippy.web.handlers.create_llm", lambda **kw: FakePromoLLM())

    cid = client.post("/api/chats").json()["id"]
    voice_wav = _write_tone_wav(tmp_path / "voice1.wav", 1.2)
    music_wav = _write_beat_wav(tmp_path / "song.wav", duration=5.0, bpm=120.0)

    up_v = client.put(f"/api/chats/{cid}/assets?name=voice1.wav", content=voice_wav.read_bytes(),
                      headers={**CSRF, "Content-Type": "application/octet-stream"})
    assert up_v.status_code == 200
    v_id = up_v.json()["id"]

    up_m = client.put(f"/api/chats/{cid}/assets?name=song.wav", content=music_wav.read_bytes(),
                      headers={**CSRF, "Content-Type": "application/octet-stream"})
    assert up_m.status_code == 200
    m_id = up_m.json()["id"]

    an = client.post(f"/api/chats/{cid}/promo/analyze-music", json={"asset_id": m_id})
    assert an.status_code == 200
    assert abs(an.json()["bpm"] - 120.0) <= 1.0

    got = client.get(f"/api/chats/{cid}/promo")
    assert got.status_code == 200
    body = got.json()
    assert "studio" in body["presets"]

    plan = body["plan"]
    plan["fps"] = 24
    plan["preset"] = "ultrafast"
    plan["crf"] = 26
    plan["platforms"] = ["youtube"]
    plan["voice"] = {"takes": [f"asset:{v_id}"], "preset": "clean", "target_lufs": -16.0, "max_pause": 0.2,
                     "match_tone": True, "isolate_vocals": False}
    plan["music"] = {"asset": f"asset:{m_id}", "instrumental": False, "start": 0.0, "lufs": -14.0,
                     "duck": {"threshold": 0.05, "ratio": 3.0}, "voice_carve_db": -4.0,
                     "credit": "Song", "fade_out": 0.5, "limiter": 0.78}
    plan["scenes"] = [
        {"id": "hook", "say": "Hello world!", "pad_before": 0.1, "pad_after": 0.1,
         "visual": {"type": "solid"}, "panels": [{"top_lines": ["HELLO"], "bottom_lines": ["WORLD!"]}]},
        {"id": "closing", "say": "", "duration": 0.6, "suppress_captions": True,
         "visual": {"type": "closing_card", "closing": {"headline_lines": ["HELLO"], "url_text": "EXAMPLE.COM",
                                                        "cta_panel": "NOW"}}},
    ]

    saved = client.put(f"/api/chats/{cid}/promo", json={"plan": plan})
    assert saved.status_code == 200
    assert saved.json()["plan"]["scenes"][0]["say"] == "Hello world!"

    chat_res = client.post(f"/api/chats/{cid}/messages",
                           json={"text": "Use studio voice, -15 LUFS music, and render for YouTube"})
    assert chat_res.status_code == 200
    assert any(a["type"] == "promo" for a in chat_res.json()["actions"])

    while runner.pending:
        runner.run_one(runner.pending[0])

    updated_promo = client.get(f"/api/chats/{cid}/promo").json()["plan"]
    assert updated_promo["voice"]["preset"] == "studio"
    assert updated_promo["music"]["lufs"] == -15.0

    clips = db.current_clips(cid)
    assert len(clips) == 1
    assert Path(clips[0]["mp4"]).is_file()

    reports = [m for m in db.list_messages(cid) if m["kind"] == "promo_report"]
    assert len(reports) == 1
    item = reports[0]["data"]["items"][0]
    assert item["platform"] == "youtube" and item["clip"] == 1
    assert item["sheet_url"]
    sheet_resp = client.get(item["sheet_url"])
    assert sheet_resp.status_code == 200 and len(sheet_resp.content) > 1000

    assert promo.PromoPlan.model_validate(
        promo_web.resolve_plan_assets(updated_promo, cid, AssetService(storage), storage).model_dump()
    )


def test_plan_promo_via_chat_ignores_invalid_llm_extra_keys(tmp_path):
    from clippy.editing.assets import Asset, AssetKind
    storage = Storage(data=tmp_path / "data", library=tmp_path / "lib")
    take = Asset(id="take001", kind=AssetKind.AUDIO, name="take1.wav", path=tmp_path / "take1.wav",
                 duration=3.0)

    class BadSchemaLLM:
        backend = "fake"

        def chat_json(self, system, prompt, **kwargs):
            return {"reply": "bad", "plan": {"voice": {"takes": ["asset:take001"]},
                                             "scenes": [{"id": "s1", "say": "Hi", "bogus_key": 123}]}}

    plan, _reply, _render = promo_web.plan_promo_via_chat(
        BadSchemaLLM(), None, {"id": 1, "title": "Promo"}, "studio hang legyen", [take], storage,
    )
    assert plan["voice"]["preset"] == "studio"
    assert "bogus_key" not in plan["scenes"][0]
    assert promo.PromoPlan.model_validate(plan)


def test_capture_chat_webpage_calls_capture_page_with_mark_steps(monkeypatch, tmp_path):
    from clippy import capture
    storage = Storage(data=tmp_path / "data", library=tmp_path / "lib")
    seen = {}

    monkeypatch.setattr(capture, "available", lambda: True)

    def fake_capture_page(url, out_dir, steps=(), **kwargs):
        seen["url"] = url
        seen["steps"] = list(steps)
        seen["kwargs"] = kwargs
        return capture.CaptureManifest(url=url, viewport=(440, 810), device_scale=2.5, fixed_time=None,
                                       version="v1", frames=("frame_00000.png",), targets={"cta": (0.5, 0.8)})

    monkeypatch.setattr(capture, "capture_page", fake_capture_page)
    out = promo_web.capture_chat_webpage(7, "https://example.com/offer", storage, selectors={"cta": "#go"})
    assert out["ref"] == "capture:example.com"
    assert seen["steps"] == [{"do": "mark", "name": "cta", "selector": "#go"}]
    assert out["targets"] == {"cta": (0.5, 0.8)}
    assert out["version"] == "v1"

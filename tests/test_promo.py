from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np

from clippy import cli, modes, promo
from clippy.capture import CaptureManifest
from clippy.storage import Storage
from clippy.tools import probe_media, read_json

SR = 48000


def write_wav(path: Path, seconds: float = 1.6, freq: float = 300.0, amp: float = 0.08) -> Path:
    t = np.arange(int(round(seconds * SR))) / SR
    pcm = np.clip(amp * np.sin(2.0 * np.pi * freq * t) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def make_capture(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    img = np.full((810, 440, 3), (45, 50, 70), dtype=np.uint8)
    cv2.rectangle(img, (110, 500), (330, 560), (0, 220, 255), -1)
    cv2.imwrite(str(folder / "frame_00000.png"), img)
    CaptureManifest(
        url="http://127.0.0.1:3000/promo",
        viewport=(440, 810),
        device_scale=2.5,
        fixed_time="2026-12-20T18:00:00Z",
        version="v1",
        frames=("frame_00000.png",),
        targets={"submit": (0.5, 0.65)},
    ).save(folder / "capture.json")
    return folder


def test_one_plan_renders_three_platform_variants_with_covers_and_post_texts(tmp_path):
    t_hook = write_wav(tmp_path / "hook.wav", seconds=1.2, freq=260.0)
    t_enter = write_wav(tmp_path / "enter.wav", seconds=1.4, freq=320.0)
    t_more_tt = write_wav(tmp_path / "more_tt.wav", seconds=1.2, freq=360.0)
    t_more_ig = write_wav(tmp_path / "more_ig.wav", seconds=1.2, freq=380.0)
    t_more_yt = write_wav(tmp_path / "more_yt.wav", seconds=1.2, freq=400.0)
    cap_dir = make_capture(tmp_path / "cap_enter")

    plan = promo.PromoPlan.model_validate({
        "fps": 25,
        "title": "Spring Launch Promo",
        "description": "Try the app today.",
        "hashtags": ["#promo", "#launch"],
        "platforms": ["tiktok", "instagram", "youtube"],
        "voice": {"takes": [t_hook.name, t_enter.name, t_more_tt.name], "preset": "clean", "target_lufs": -16.0},
        "captions": {"band": "above_device", "max_chars": 16},
        "scenes": [
            {"id": "hook", "say": "What if you got this alert?", "visual": {"type": "solid"},
             "overlay": {"type": "notification", "title": "Alert", "text": "You are in!"}},
            {"id": "enter", "say": "Tap submit and done!",
             "visual": {"type": "device", "capture": cap_dir.name},
             "events": [{"on_word": "submit", "offset": 0.15, "do": "tap", "target": "submit"},
                        {"on_word": "done", "offset": 0.0, "do": "confetti"}],
             "camera": {"target": "submit", "zoom": 1.15}},
            {"id": "more", "say": "Join on Instagram and YouTube too!"},
        ],
        "variants": {
            "instagram": {
                "takes": [t_hook.name, t_enter.name, t_more_ig.name],
                "scenes": {"more": {"say": "Join on TikTok and YouTube too!"}},
            },
            "youtube": {
                "takes": [t_hook.name, t_enter.name, t_more_yt.name],
                "scenes": {"more": {"say": "Join on TikTok and Instagram too!"}},
            },
        },
    })

    varying = promo.required_platform_recordings(plan)
    assert list(varying) == ["more"] and set(varying["more"]) == {"default", "instagram", "youtube"}

    script_map = {
        0: [{"word": "What", "start": 0.1, "end": 0.25}, {"word": "if", "start": 0.28, "end": 0.4},
            {"word": "you", "start": 0.42, "end": 0.55}, {"word": "got", "start": 0.58, "end": 0.72},
            {"word": "this", "start": 0.75, "end": 0.9}, {"word": "alert", "start": 0.92, "end": 1.1}],
        1: [{"word": "Tap", "start": 0.1, "end": 0.35}, {"word": "submit", "start": 0.4, "end": 0.75},
            {"word": "and", "start": 0.8, "end": 0.95}, {"word": "done", "start": 1.0, "end": 1.25}],
    }
    more_words = {
        "tiktok": ["Join", "on", "Instagram", "and", "YouTube", "too"],
        "instagram": ["Join", "on", "TikTok", "and", "YouTube", "too"],
        "youtube": ["Join", "on", "TikTok", "and", "Instagram", "too"],
    }

    def fake_asr(wav: Path, _work: Path, vocab: str, _lang: str | None) -> list[dict]:
        idx = int(wav.stem.split("_")[1])
        if idx in script_map:
            return script_map[idx]
        plat = "instagram" if "TikTok" in vocab and "YouTube" in vocab else "youtube" if "TikTok" in vocab else "tiktok"
        return [{"word": w, "start": 0.1 + i * 0.16, "end": 0.24 + i * 0.16} for i, w in enumerate(more_words[plat])]

    storage = Storage(tmp_path / "data", tmp_path / "lib")
    outputs = promo.render_promo(plan, tmp_path / "out", tmp_path / "work", base_dir=tmp_path, storage=storage,
                                 transcriber=fake_asr)

    assert set(outputs) == {"tiktok", "instagram", "youtube"}
    for plat, out in outputs.items():
        assert out.mp4.is_file() and out.jpg.is_file() and out.txt.is_file() and out.timings.is_file()
        info = probe_media(out.mp4)
        assert info["video"] and info["audio"] and info["duration"] >= 2.5
        timings = read_json(out.timings)
        assert timings["platform"] == plat and len(timings["lines"]) == 3
        post = out.txt.read_text(encoding="utf-8")
        assert f"Platform: {plat}" in post

    assert "Join on TikTok and YouTube too!" in outputs["instagram"].txt.read_text(encoding="utf-8")
    assert "Join on TikTok and Instagram too!" in outputs["youtube"].txt.read_text(encoding="utf-8")


def test_compliance_warnings_flag_music_likeness_giveaway_and_youtube_policy():
    plan = promo.PromoPlan.model_validate({
        "title": "Big Giveaway",
        "platforms": ["tiktok", "youtube"],
        "voice": {"takes": ["a.wav"]},
        "music": {"asset": "song.wav", "credit": ""},
        "scenes": [
            {"id": "hook", "say": "Win a ticket! Subscribe and like to enter the giveaway!",
             "visual": {"type": "still", "asset": "x.png", "third_party_photo": True}},
        ],
    })
    codes = {w["code"] for w in promo.compliance_warnings(plan)}
    assert {"music_license", "music_credit_missing", "third_party_likeness",
            "giveaway_disclosures", "youtube_giveaway_policy"} <= codes

    assert "narrated_promo" in modes.MODES
    args = cli.build_parser().parse_args(["--mode", "narrated_promo", "--plan", "promo.json"])
    assert args.mode == "narrated_promo" and args.plan == "promo.json"

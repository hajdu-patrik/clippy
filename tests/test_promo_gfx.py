"""Tests for rich narrated-promo Pillow/NumPy compositor, beat-synced footage reel, take tone matching and SFX."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from clippy import promo, takes, validation
from clippy.editing.render import promo_gfx as gfx
from clippy.storage import Storage
from clippy.tools import ffmpeg_path, read_json


def _write_tone_wav(path: Path, duration: float, freq: float, amp: float = 0.25, sr: int = 48000) -> Path:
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


def _make_sample_video(path: Path, duration: float = 1.6, size: str = "640x360", color: str = "0x305080") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s={size}:r=30:d={duration}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_panels_captions_wipes_and_closing_card():
    palette = gfx.BrandPalette(progress_bar=True, vignette=True)
    canvas = gfx.PromoCanvas(palette)
    frame = Image.new("RGBA", (gfx.OUT_W, gfx.OUT_H), (40, 60, 90, 255))

    canvas.draw_vignette(frame)
    card = canvas.panel(["HELLO", "WORLD"], 96)
    assert card.width > 100 and card.height > 80
    canvas.place_panel(frame, card, 540, 1180, 0.5, rot=-2.0)
    canvas.draw_step_header(frame, "1", "FOLLOW US", 0.4, 0.4)
    groups = gfx.group_caption_words([
        {"word": "E-MAIL-", "start": 0.1, "end": 0.3},
        {"word": "ADDRESS.", "start": 0.3, "end": 0.6},
        {"word": "DONE!", "start": 0.7, "end": 1.0},
    ], max_chars=16)
    assert groups[0][0]["word"] == "E-MAIL-ADDRESS."
    assert len(groups) == 2
    canvas.draw_caption_pill(frame, groups, 0.4, y=330)
    canvas.draw_confetti(frame, 0.4)
    canvas.draw_stripe_wipe(frame, 0.5)
    canvas.draw_progress_bar(frame, 0.5)

    closing = canvas.draw_closing_card(
        1.0, 42.0,
        headline_lines=["WIN TICKETS"],
        url_text="EXAMPLE.COM",
        cta_panel="UNTIL SUNDAY",
        cta_lines=[],
        legal_lines=["Terms apply."],
    )
    assert closing.size == (gfx.OUT_W, gfx.OUT_H)


def test_studio_preset_and_multi_cut_slice(tmp_path):
    from clippy import audio
    chain = audio.processing_chain("studio")
    assert "lowshelf=f=200:g=3" in chain and "deesser" in chain

    wav = _write_tone_wav(tmp_path / "m.wav", 2.4, 300.0, amp=0.25)

    def fake_asr(w: Path, wd: Path, vocab: str, lang: str | None) -> list[dict]:
        return [
            {"word": "First", "start": 0.1, "end": 0.3},
            {"word": "skip", "start": 0.45, "end": 0.75},
            {"word": "middle", "start": 1.0, "end": 1.3},
            {"word": "last", "start": 1.8, "end": 2.1},
        ]

    line = takes.ScriptLine(
        "s", "First middle last", pad_before=0.05, pad_after=0.05,
        slices=(takes.TakeSlice("m.wav", cuts=((0.40, 0.85, 0.15), (1.40, 1.50, 0.50))),),
    )
    res = takes.assemble_takes([line], [wav], tmp_path / "work", tmp_path / "out.wav", transcriber=fake_asr)
    words = res.lines[0].words
    assert [w["word"] for w in words] == ["First", "middle", "last"]
    assert words[2]["start"] - words[1]["end"] >= 0.45


def test_phone_rig_safari_app_and_camera(tmp_path):
    palette = gfx.BrandPalette()
    canvas = gfx.PromoCanvas(palette)
    rig = gfx.PhoneRig(canvas)

    page_png = tmp_path / "page.png"
    Image.new("RGB", (440, 810), (240, 236, 228)).save(page_png)
    ov_png = tmp_path / "ov0.png"
    Image.new("RGBA", (440, 956), (0, 0, 0, 0)).save(ov_png)

    safari = rig.safari_screen(page_png, url="example.com")
    assert safari.size == (rig.sw, rig.sh)

    inner = np.full((rig.sh, rig.sw, 3), 80, dtype=np.uint8)
    app = rig.app_screen(inner, [ov_png], ("follow", "like"), {"follow": (220.0, 750.0), "like": (390.0, 540.0)},
                         [0.2, 0.6], 0.7, inner_badge=("TOP", "WIN"))
    assert app.size == (rig.sw, rig.sh)

    zoom, (fx, fy), weight = rig.evaluate_camera(1.5, [gfx.CameraWindow(1.0, 3.0, (240.0, 400.0), zoom=1.5)])
    assert 1.0 < zoom <= gfx.MAX_CAMERA_ZOOM + 1e-6
    assert weight > 0.5
    assert abs(fx - 240.0) < 1e-3 and abs(fy - 400.0) < 1e-3

    frame = Image.new("RGBA", (gfx.OUT_W, gfx.OUT_H), (20, 20, 20, 255))
    rig.composite(frame, safari, cam=(zoom, (fx, fy), weight))
    assert np.asarray(frame)[..., :3].std() > 5.0


def test_footage_reel_and_sfx_synthesis(tmp_path):
    vid = _make_sample_video(tmp_path / "clip.mp4", duration=1.5)
    reel = gfx.FootageReel([gfx.FootageClip(vid, 0.0, 0.6, cx=0.5, zoom=1.0, beats=1)], 180, 320, fps=25, bpm=120.0)
    frames = [reel.next_frame() for _ in range(15)]
    assert len(frames) == 15
    assert frames[0].shape == (320, 180, 3)

    sfx_wav = gfx.synthesize_promo_sfx(
        2.5,
        [gfx.SfxCue("notification", 0.2), gfx.SfxCue("whoosh", 0.8), gfx.SfxCue("tap", 1.2),
         gfx.SfxCue("like", 1.5), gfx.SfxCue("success", 1.8)],
        tmp_path / "sfx.wav",
    )
    stats = validation.measure_audio_stats(sfx_wav)
    assert stats.has_audio and stats.clipped_samples == 0 and stats.peak_db > -30.0


def test_takes_tone_matching_and_mid_take_slice_and_silent_closing(tmp_path):
    a = _write_tone_wav(tmp_path / "t1.wav", 1.6, 260.0, amp=0.10)
    b = _write_tone_wav(tmp_path / "t2.wav", 1.6, 820.0, amp=0.35)
    balanced = takes.match_take_tones([takes._read_wav_f32(a), takes._read_wav_f32(b)])
    rms_a = float(np.sqrt(np.mean(balanced[0] ** 2)))
    rms_b = float(np.sqrt(np.mean(balanced[1] ** 2)))
    assert abs(20.0 * math.log10((rms_a + 1e-7) / (rms_b + 1e-7))) < 2.0

    def fake_asr(wav: Path, wd: Path, vocab: str, lang: str | None) -> list[dict]:
        if wav.name == "take_00.wav":
            return [
                {"word": "Press", "start": 0.1, "end": 0.35},
                {"word": "enter", "start": 0.4, "end": 0.70},
                {"word": "now", "start": 0.95, "end": 1.35},
            ]
        return [{"word": "Good", "start": 0.1, "end": 0.4}, {"word": "luck", "start": 0.5, "end": 0.9}]

    lines = [
        takes.ScriptLine("step", "Press enter now", pad_before=0.1, pad_after=0.1,
                         slices=(takes.TakeSlice("t1.wav", cut=(0.75, 0.85), insert_silence=0.60),)),
        takes.ScriptLine("end", "Good luck", pad_before=0.1, pad_after=0.1),
        takes.ScriptLine("closing", "", duration=0.8),
    ]
    res = takes.assemble_takes(lines, [a, b], tmp_path / "work", tmp_path / "out.wav", transcriber=fake_asr)
    assert len(res.lines) == 3
    assert res.lines[2].text == "" and abs((res.lines[2].end - res.lines[2].start) - 0.8) < 0.05
    step_words = res.lines[0].words
    assert step_words[-1]["start"] - step_words[1]["end"] >= 0.45


def test_rich_promo_end_to_end_renders_with_validation(tmp_path):
    t1 = _write_tone_wav(tmp_path / "take1.wav", 1.2, 320.0, amp=0.25)
    t2 = _write_tone_wav(tmp_path / "take2.wav", 1.2, 360.0, amp=0.25)
    bed = _write_tone_wav(tmp_path / "music.wav", 6.0, 220.0, amp=0.20)
    vid = _make_sample_video(tmp_path / "bg.mp4", duration=1.5)
    page_png = tmp_path / "page.png"
    Image.new("RGB", (440, 810), (243, 237, 226)).save(page_png)
    ov_png = tmp_path / "ov0.png"
    Image.new("RGBA", (440, 956), (0, 0, 0, 0)).save(ov_png)

    plan = promo.PromoPlan.model_validate({
        "fps": 24,
        "preset": "ultrafast",
        "crf": 24,
        "title": "Demo Promo",
        "platforms": ["youtube"],
        "validate_output": True,
        "brand_style": {"progress_bar": True, "vignette": True},
        "footage": {
            "bpm": 120.0,
            "outer": [{"asset": str(vid), "start": 0.0, "duration": 0.6, "beats": 1}],
            "inner": [{"asset": str(vid), "start": 0.0, "duration": 0.6, "beats": 1}],
        },
        "voice": {"takes": [str(t1), str(t2)], "preset": "clean", "match_tone": True},
        "music": {"asset": str(bed), "instrumental": False, "start": 0.0, "lufs": -14.0, "credit": "Demo Track"},
        "captions": {"renderer": "pil", "y": 330},
        "cover": {"asset": str(vid), "at": 0.2, "top_lines": ["DEMO"], "bottom_lines": ["PROMO"], "sub_line": "NOW"},
        "scenes": [
            {
                "id": "hook",
                "say": "Watch this demo now!",
                "pad_before": 0.1,
                "pad_after": 0.1,
                "suppress_captions": True,
                "visual": {"type": "footage", "darken": 0.25},
                "overlay": {"type": "notification", "title": "Alert", "text": "You won!", "delay": 0.1},
                "panels": [{"top_lines": ["WATCH"], "bottom_lines": ["THIS DEMO"]}],
            },
            {
                "id": "app",
                "say": "Tap to enter today!",
                "pad_before": 0.1,
                "pad_after": 0.1,
                "wipe_in": True,
                "step_badge": "1",
                "step_headers": [{"label": "FOLLOW", "at": 0.0}],
                "visual": {
                    "type": "app_mockup",
                    "backdrop": "blurred_footage",
                    "overlays": [str(ov_png)],
                    "tap_keys": ["follow"],
                    "tap_positions": {"follow": [220.0, 760.0]},
                    "slide_in_from": "bottom",
                },
                "events": [{"on_word": "Tap", "offset": 0.1, "do": "tap", "target": "follow"}],
            },
            {
                "id": "web",
                "say": "",
                "duration": 0.7,
                "wipe_in": True,
                "step_badge": "2",
                "step_headers": [{"label": "OPEN SITE", "at": 0.0}],
                "visual": {
                    "type": "safari_flow",
                    "backdrop": "blurred_footage",
                    "safari_steps": [{"frames": [str(page_png)], "url": "example.com", "tap_xy": [220.0, 500.0]}],
                },
            },
            {
                "id": "closing",
                "say": "",
                "duration": 0.7,
                "visual": {
                    "type": "closing_card",
                    "closing": {"headline_lines": ["DEMO"], "url_text": "EXAMPLE.COM", "cta_lines": ["JOIN NOW"]},
                },
            },
        ],
    })

    def fake_asr(wav: Path, wd: Path, vocab: str, lang: str | None) -> list[dict]:
        if wav.name == "take_00.wav":
            return [{"word": w, "start": 0.1 + i * 0.2, "end": 0.28 + i * 0.2}
                    for i, w in enumerate(("Watch", "this", "demo", "now!"))]
        return [{"word": w, "start": 0.1 + i * 0.2, "end": 0.28 + i * 0.2}
                for i, w in enumerate(("Tap", "to", "enter", "today!"))]

    out = promo.render_promo(plan, tmp_path / "out", work_root=tmp_path / "work",
                             storage=Storage(tmp_path / "store"), transcriber=fake_asr)
    yt = out["youtube"]
    assert yt.mp4.is_file() and yt.mp4.stat().st_size > 1000
    assert yt.jpg.is_file() and yt.txt.is_file() and yt.timings.is_file()
    meta = read_json(yt.timings)
    assert meta["validation"]["clipped_samples"] == 0
    assert Path(meta["validation"]["contact_sheet"]).is_file()

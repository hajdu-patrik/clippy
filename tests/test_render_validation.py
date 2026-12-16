from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

from clippy import validation
from clippy.tools import ffmpeg_path

SR = 48000


def make_video(path: Path, seconds: float = 2.0, amp: float = 0.2, with_audio: bool = True) -> Path:
    if with_audio:
        cmd = [
            ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=360x640:rate=25:duration={seconds}",
            "-f", "lavfi", "-i", f"aevalsrc={amp}*sin(2*PI*300*t):s=48000:d={seconds}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(path),
        ]
    else:
        cmd = [
            ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=360x640:rate=25:duration={seconds}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return path


def make_wav(path: Path, amp: float, seconds: float = 2.0) -> Path:
    t = np.arange(int(round(seconds * SR))) / SR
    pcm = np.clip(amp * np.sin(2.0 * np.pi * 300.0 * t) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def test_healthy_render_passes_self_check_and_builds_contact_sheet_and_closeup(tmp_path):
    vid = make_video(tmp_path / "good.mp4", seconds=2.0, amp=0.22)
    voice = make_wav(tmp_path / "voice.wav", amp=0.22)
    music = make_wav(tmp_path / "music.wav", amp=0.26)

    sheet = tmp_path / "sheet.jpg"
    check = validation.verify_render(
        vid, expected_duration=2.0, expected_script="Nyomd meg hogy jelentkezem és kész!",
        heard_text="nyomd meg hogy jelentkezem es kesz", voice_track=voice, music_track=music,
        contact_sheet_path=sheet, sheet_frames=8, key_times=(0.5, 1.5),
    )
    assert check.passed, check.issues
    assert check.contact_sheet == sheet and sheet.is_file()
    sheet_img = cv2.imread(str(sheet))
    assert sheet_img is not None and sheet_img.shape[0] >= 480

    closeup = validation.extract_tap_closeup(vid, at=1.0, center_xy=(180.0, 320.0), out_path=tmp_path / "tap.jpg",
                                             crop_size=(160, 160))
    assert closeup.is_file() and cv2.imread(str(closeup)).shape[:2] == (160, 160)


def test_broken_renders_never_pass_validation(tmp_path):
    missing = validation.verify_render(tmp_path / "missing.mp4")
    assert not missing.passed and "missing_output" in missing.issues

    no_audio = make_video(tmp_path / "silent_stream.mp4", seconds=1.5, with_audio=False)
    check_no_audio = validation.verify_render(no_audio, expected_duration=1.5)
    assert not check_no_audio.passed and "missing_audio_stream" in check_no_audio.issues

    clipped = make_video(tmp_path / "clipped.mp4", seconds=1.5, amp=1.0)
    check_clipped = validation.verify_render(clipped, expected_duration=4.0,
                                             expected_script="Completely different spoken script",
                                             heard_text="unrelated garbled words")
    assert not check_clipped.passed
    assert any(i.startswith("duration_mismatch") for i in check_clipped.issues)
    assert any(i.startswith("transcript_mismatch") for i in check_clipped.issues)
    assert any(i.startswith(("audio_peak_high", "audio_clipped", "audio_too_loud")) for i in check_clipped.issues)


def test_track_balance_flags_overpowering_music(tmp_path):
    quiet_voice = validation.measure_audio_stats(make_wav(tmp_path / "v.wav", amp=0.05))
    loud_music = validation.measure_audio_stats(make_wav(tmp_path / "m.wav", amp=0.5))
    issues = validation.check_track_balance(quiet_voice, loud_music)
    assert any(i.startswith("music_too_loud") for i in issues)

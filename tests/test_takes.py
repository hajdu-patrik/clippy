from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from clippy import takes
from clippy.takes import ScriptLine, assemble_takes, map_script_words, merge_tokens, platform_varying_lines
from clippy.tools import ClippyError, probe_media

SR = 48000


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def burst(seconds: float, amp: float = 0.05, freq: float = 280.0, pause: tuple[float, float] | None = None) -> np.ndarray:
    n = int(round(seconds * SR))
    t = np.arange(n) / SR
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    if pause is not None:
        i0, i1 = int(pause[0] * SR), int(pause[1] * SR)
        sig[i0:i1] = 0.0
    return sig


def timed(words: list[str], start: float = 0.1, step: float = 0.25, gap_after: dict[int, float] | None = None) -> list[dict]:
    out, t = [], start
    for i, w in enumerate(words):
        out.append({"word": w, "start": round(t, 3), "end": round(t + step - 0.03, 3)})
        t += step + (gap_after or {}).get(i, 0.0)
    return out


def test_merge_tokens_and_script_backed_words():
    raw = [
        {"word": "Regisztrálj", "start": 0.1, "end": 0.5},
        {"word": "a", "start": 0.52, "end": 0.6},
        {"word": "example", "start": 0.62, "end": 0.9},
        {"word": ".hu", "start": 0.9, "end": 1.1},
        {"word": "-n", "start": 1.1, "end": 1.25},
        {"word": "hozd", "start": 1.3, "end": 1.6},
        {"word": "meg", "start": 1.62, "end": 1.85},
        {"word": "20", "start": 1.9, "end": 2.1},
        {"word": "-", "start": 2.1, "end": 2.15},
        {"word": "27.", "start": 2.15, "end": 2.4},
    ]
    merged = merge_tokens(raw)
    assert [w["word"] for w in merged] == ["Regisztrálj", "a", "example.hu-n", "hozd", "meg", "20-27."]

    mapped = map_script_words("Regisztrálj a example.hu-n, oszd meg 2027.", raw, 2.5)
    assert [w["word"] for w in mapped] == ["Regisztrálj", "a", "example.hu-n,", "oszd", "meg", "2027."]
    assert mapped[2]["start"] == 0.62 and mapped[2]["end"] == 1.25
    assert mapped[3]["start"] == 1.3 and mapped[3]["end"] == 1.6
    assert all(a["start"] <= b["start"] and a["end"] > a["start"] for a, b in zip(mapped, mapped[1:]))


def test_fourteen_mixed_takes_drops_silent_aborted_and_stumbled_and_prefers_later_tie(tmp_path):
    lines = [
        ScriptLine("hook", "Mi lenne, ha ezt az értesítést kapnád?"),
        ScriptLine("step1", "Kövesd az oldalt, és oszd meg a videót!"),
        ScriptLine("step2", "Nyisd meg a example.hu-t, és lépj be!", pad_after=0.85),
        ScriptLine("close", "Nyomd meg, hogy jelentkezem, és kész!"),
    ]

    take_specs = [
        ("t00_silent.wav", np.zeros(int(0.6 * SR), np.float32), []),
        ("t01_hook_aborted.wav", burst(1.2), timed(["Mi", "lenne", "ha"])),
        ("t02_hook_good_early.wav", burst(2.2), timed(["Mi", "lenne", "ha", "ezt", "az", "értesítést", "kapnád"])),
        ("t03_hook_good_late.wav", burst(2.2), timed(["Mi", "lenne", "ha", "ezt", "az", "értesítést", "kapnád"])),
        ("t04_silent_noise.wav", burst(0.8, amp=0.0005), []),
        ("t05_step1_stumble.wav", burst(2.8), timed(["Kövesd", "öö", "várj", "az", "oldalt", "és", "hozd", "meg", "a", "videót"])),
        ("t06_step1_good.wav", burst(2.6, pause=(1.0, 1.9)),
         timed(["Kövesd", "az", "oldalt", "és", "hozd", "meg", "a", "videót"], start=0.1, step=0.22, gap_after={3: 0.95})),
        ("t07_step2_half.wav", burst(1.4), timed(["Nyisd", "meg", "a", "example", ".hu"])),
        ("t08_step2_good.wav", burst(2.5), timed(["Nyisd", "meg", "a", "example", ".hu", "-t", "és", "lépj", "be"])),
        ("t09_noise_only.wav", np.full(int(0.7 * SR), 1e-5, np.float32), []),
        ("t10_close_bad.wav", burst(2.0), timed(["Nyomd", "meg", "hogy", "öö", "jelentkezem"])),
        ("t11_close_early.wav", burst(2.2), timed(["Nyomd", "meg", "hogy", "jelentkezem", "és", "kész"])),
        ("t12_close_late.wav", burst(2.2), timed(["Nyomd", "meg", "hogy", "jelentkezem", "és", "kész"])),
        ("t13_extra_garbage.wav", burst(1.5), timed(["teljesen", "más", "szöveg", "próba"])),
    ]

    paths: list[Path] = []
    transcripts: dict[int, list[dict]] = {}
    for idx, (name, samples, words) in enumerate(take_specs):
        p = write_wav(tmp_path / name, samples)
        paths.append(p)
        transcripts[idx] = words

    called_indices: list[int] = []

    def fake_asr(wav: Path, _work: Path, vocab: str, _lang: str | None) -> list[dict]:
        idx = int(wav.stem.split("_")[1])
        called_indices.append(idx)
        assert "jelentkezem" in vocab
        return transcripts[idx]

    out_wav = tmp_path / "narration.wav"
    res = assemble_takes(lines, paths, tmp_path / "work", out_wav, transcriber=fake_asr)

    assert 0 not in called_indices and 4 not in called_indices and 9 not in called_indices
    assert [ln.take_index for ln in res.lines] == [3, 6, 8, 12]
    assert out_wav.is_file()
    info = probe_media(out_wav)
    assert info["audio"] and abs(info["duration"] - res.duration) < 0.15

    step1 = res.lines[1]
    assert [w["word"] for w in step1.words] == lines[1].text.split()
    gap_after_oldalt = step1.words[4]["start"] - step1.words[3]["end"]
    assert gap_after_oldalt < 0.35

    step2 = res.lines[2]
    assert abs((step2.end - step2.speech_end) - 0.85) < 0.02
    assert any(d["index"] == 0 and d["reason"] == "silent" for d in res.dropped)
    assert any(d["index"] == 1 and d["reason"] == "superseded" for d in res.dropped)


def test_missing_line_raises_and_platform_variants_are_reported(tmp_path):
    silent = write_wav(tmp_path / "s.wav", np.zeros(int(0.5 * SR), np.float32))
    with pytest.raises(ClippyError):
        assemble_takes([ScriptLine("a", "Hello world")], [silent], tmp_path / "w", tmp_path / "o.wav",
                       transcriber=lambda *a: [])

    scenes = [{"id": "hook", "say": "Same"}, {"id": "more", "say": "Play on Instagram and YouTube!"}]
    variants = {
        "instagram": {"scenes": {"more": {"say": "Play on TikTok and YouTube!"}}},
        "youtube": {"scenes": {"more": {"say": "Play on TikTok and Instagram!"}}},
    }
    varying = platform_varying_lines(scenes, variants)
    assert list(varying) == ["more"]
    assert set(varying["more"]) == {"default", "instagram", "youtube"}
    assert takes.measure_take(0, silent, silent).silent is True

"""Sound for short-form: click-free joins, voice EQ and compression, clean natural preset, two-pass -14 LUFS loudness."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .tools import atomic_path, decode_audio, ffmpeg_failed, ffmpeg_path, log

TARGET_I = -14.0
TARGET_TP = -1.0
TARGET_LRA = 11.0
HOP = 0.01
AUDIO_MODES = ("voice", "clean", "studio", "natural")
DENOISE_LEVELS = ("off", "light", "strong")
PREVIEW_PRESETS = ("clean", "voice", "natural")
PREVIEW_SECONDS = 5.0
PREVIEW_TARGET_I = -16.0
CLEAN_LIMIT = 0.79


def envelope_db(samples: np.ndarray, sr: int = 16000, hop: float = HOP) -> np.ndarray:
    """RMS level in dBFS every `hop` seconds."""
    n = int(sr * hop)
    frames = len(samples) // n
    if frames == 0:
        return np.full(1, -90.0)
    rms = np.sqrt(np.mean(samples[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9)


def voice_threshold(env: np.ndarray) -> float:
    """dB level between the noise floor and speech: above it a 10 ms block counts as voiced."""
    floor, speech = float(np.percentile(env, 10)), float(np.percentile(env, 90))
    return floor + 0.35 * max(6.0, speech - floor)


def estimate_threshold_db(env: np.ndarray) -> float:
    """Compressor threshold derived from the 90th-percentile speech level so quiet and loud recordings behave evenly."""
    if len(env) == 0:
        return -24.0
    speech_db = float(np.percentile(env, 90))
    return round(max(-42.0, min(-14.0, speech_db - 6.0)), 1)


def envelope(path: Path, start: float | None = None, duration: float | None = None) -> np.ndarray:
    """Envelope of a file (or a span of it), used for cut points and onsets."""
    return envelope_db(decode_audio(path, start=start, duration=duration))


def segments_graph(intervals: Sequence[tuple[float, float]], src: str = "0:a") -> str:
    """atrim each kept interval with micro-fades, concat them -> [cat]."""
    parts = []
    n = len(intervals)
    for k, (a, b) in enumerate(intervals):
        length = b - a
        fin = 0.015 if k == 0 else 0.006
        fout = 0.08 if k == n - 1 else 0.006
        fout_st = max(0.0, length - fout)
        parts.append(
            f"[{src}]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fin},afade=t=out:st={fout_st:.4f}:d={fout}[s{k}]"
        )
    labels = "".join(f"[s{k}]" for k in range(n))
    parts.append(f"{labels}concat=n={n}:v=0:a=1[cat]")
    return ";".join(parts)


def processing_chain(mode: str, *, threshold_db: float | None = None, denoise: str = "light") -> str:
    if mode == "voice":
        return ("highpass=f=75:poles=2,"
                "equalizer=f=250:t=q:w=1.2:g=-1.5,"
                "equalizer=f=3500:t=q:w=1.0:g=1.5,"
                "equalizer=f=6800:t=q:w=2.0:g=-2.0,"
                "acompressor=threshold=0.09:ratio=2.5:attack=12:release=180:knee=4:makeup=1.6")
    if mode == "clean":
        thr = -24.0 if threshold_db is None else round(max(-42.0, min(-14.0, float(threshold_db))), 1)
        parts = ["highpass=f=70"]
        if denoise == "light":
            parts.append("afftdn=nr=8:nf=-62:tn=1")
        elif denoise == "strong":
            parts.append("afftdn=nr=14:nf=-55:tn=1")
        parts += [
            "equalizer=f=140:t=q:w=0.9:g=2",
            "equalizer=f=320:t=q:w=1.1:g=-2",
            "equalizer=f=3400:t=q:w=0.9:g=2",
            f"acompressor=threshold={thr:g}dB:ratio=2.2:attack=12:release=180:knee=6",
        ]
        return ",".join(parts)
    if mode == "studio":
        return ("lowshelf=f=200:g=3,highpass=f=85,afftdn=nr=10:nf=-60:tn=1,"
                "agate=threshold=0.012:ratio=2:attack=5:release=250,"
                "equalizer=f=120:t=q:w=1.0:g=2.5,equalizer=f=380:t=q:w=1.2:g=-3,"
                "equalizer=f=900:t=q:w=1.4:g=-1,equalizer=f=4500:t=q:w=1.0:g=2.5,"
                "highshelf=f=10000:g=3,deesser=i=0.4:m=0.5:f=0.5,"
                "acompressor=threshold=-28dB:ratio=2.5:attack=8:release=150:knee=6,"
                "acompressor=threshold=-18dB:ratio=3:attack=3:release=80:knee=4")
    return "highpass=f=30"


def measure(video: Path, start: float, span: float, intervals, mode: str, *, threshold_db: float | None = None,
            denoise: str = "light", target_i: float = TARGET_I) -> dict | None:
    """Pass 1 of loudness measurement: measure the processed clip."""
    chain = processing_chain(mode, threshold_db=threshold_db, denoise=denoise)
    graph = (segments_graph(intervals, "0:a") + f";[cat]{chain},"
             f"loudnorm=I={target_i}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json[a]")
    cmd = [ffmpeg_path(), "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{span:.3f}", "-i", str(video),
           "-filter_complex", graph, "-map", "[a]", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return parse_loudnorm(proc.stderr if proc.returncode == 0 else "")


def parse_loudnorm(stderr: str) -> dict | None:
    """The JSON that `loudnorm=print_format=json` prints; None when missing or the signal is (near) silent."""
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.S)
    if not m:
        log("[audio] loudness measurement failed, single-pass normalisation")
        return None
    data = json.loads(m[-1])
    try:
        if float(data["input_i"]) < -70:
            return None
    except (KeyError, ValueError):
        return None
    return data


def loudnorm_options(measured: dict | None, target_i: float = TARGET_I) -> dict:
    """loudnorm settings: a linear second pass when a measurement exists, dynamic single pass otherwise."""
    options = {"I": target_i, "TP": TARGET_TP, "LRA": TARGET_LRA}
    if measured:
        options.update(measured_I=measured["input_i"], measured_TP=measured["input_tp"],
                       measured_LRA=measured["input_lra"], measured_thresh=measured["input_thresh"],
                       offset=measured["target_offset"], linear="true")
    return options


def loudnorm_filter(measured: dict | None, target_i: float = TARGET_I) -> str:
    return ":".join(f"{k}={v}" for k, v in loudnorm_options(measured, target_i=target_i).items())


def final_graph(intervals, mode: str, measured: dict | None, src: str = "1:a", *, threshold_db: float | None = None,
                denoise: str = "light", target_i: float = TARGET_I) -> str:
    chain = processing_chain(mode, threshold_db=threshold_db, denoise=denoise)
    if mode in ("clean", "studio"):
        gain = 0.0
        if measured is not None:
            try:
                gain = round(max(-24.0, min(30.0, target_i - float(measured["input_i"]))), 2)
            except (KeyError, TypeError, ValueError):
                gain = 0.0
        return (segments_graph(intervals, src)
                + f";[cat]{chain},volume={gain:g}dB,"
                  f"alimiter=limit={CLEAN_LIMIT}:attack=8:release=120:level=false,aresample=48000[a]")
    ln = f"loudnorm={loudnorm_filter(measured, target_i=target_i)}"
    return segments_graph(intervals, src) + f";[cat]{chain},{ln},aresample=48000[a]"


def render_speech(audio_src: Path, intervals: Sequence[tuple[float, float]], mode: str, out_file: Path, *,
                  threshold_db: float | None = None, denoise: str = "light", target_i: float = TARGET_I) -> dict | None:
    """Renders only the cut and processed 48 kHz FLAC speech track from source intervals (no video decode)."""
    start = min(a for a, _ in intervals)
    span = max(0.05, max(b for _, b in intervals) - start)
    rel = [(a - start, b - start) for a, b in intervals]
    if mode == "clean" and threshold_db is None:
        threshold_db = estimate_threshold_db(envelope(audio_src, start, span))
    measured = measure(audio_src, start, span, rel, mode, threshold_db=threshold_db, denoise=denoise, target_i=target_i)
    graph = (final_graph(rel, mode, measured, src="0:a", threshold_db=threshold_db, denoise=denoise,
                         target_i=target_i) + ";[a]asetnsamples=n=4096:p=0[aout]")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_file) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{span:.3f}",
               "-i", str(audio_src), "-filter_complex", graph, "-map", "[aout]", "-c:a", "flac", "-ar", "48000",
               "-f", "flac", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("processing the speech", proc.stderr)
    return measured


def pick_preview_window(words: Sequence[dict], duration: float, length: float = PREVIEW_SECONDS) -> tuple[float, float]:
    """Picks a speech-dense window of `length` seconds on the output timeline for A/B/C voice previews."""
    total = max(0.2, float(duration))
    if total <= length:
        return 0.0, round(total, 3)
    if not words:
        return 0.0, round(length, 3)
    best_start, best_speech = 0.0, -1.0
    max_start = max(0.0, total - length)
    for w in words:
        s = min(max(0.0, float(w["start"])), max_start)
        e = s + length
        spoken = sum(max(0.0, min(float(x["end"]), e) - max(float(x["start"]), s)) for x in words)
        if spoken > best_speech + 0.05:
            best_speech, best_start = spoken, s
    return round(best_start, 3), round(best_start + length, 3)


def slice_intervals(intervals: Sequence[tuple[float, float]], win_start: float,
                    win_end: float) -> list[tuple[float, float]]:
    """Maps an output-timeline window [win_start, win_end] back onto the kept source intervals."""
    out: list[tuple[float, float]] = []
    pos = 0.0
    for a, b in intervals:
        seg = max(0.0, b - a)
        lo = max(win_start, pos)
        hi = min(win_end, pos + seg)
        if hi - lo > 0.02:
            out.append((round(a + (lo - pos), 4), round(a + (hi - pos), 4)))
        pos += seg
    return out or list(intervals[:1])


def render_ab_samples(audio_src: Path, intervals: Sequence[tuple[float, float]], words: Sequence[dict],
                      duration: float, out_dir: Path, prefix: str, presets: Sequence[str] = PREVIEW_PRESETS,
                      length: float = PREVIEW_SECONDS, target_i: float = PREVIEW_TARGET_I) -> dict:
    """Renders equal-loudness 5-second A/B/C audio samples into `out_dir` for listening before applying a preset."""
    win_start, win_end = pick_preview_window(words, duration, length)
    sub = slice_intervals(intervals, win_start, win_end)
    start = min(a for a, _ in sub)
    span = max(0.05, max(b for _, b in sub) - start)
    rel = [(a - start, b - start) for a, b in sub]
    threshold_db = estimate_threshold_db(envelope(audio_src, start, span))
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for idx, preset in enumerate(presets):
        label = chr(ord("A") + idx)
        measured = measure(audio_src, start, span, rel, preset, threshold_db=threshold_db, target_i=target_i)
        graph = final_graph(rel, preset, measured, src="0:a", threshold_db=threshold_db, target_i=target_i)
        target = out_dir / f"{prefix}_{preset}.m4a"
        with atomic_path(target) as tmp:
            cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{span:.3f}",
                   "-i", str(audio_src), "-filter_complex", graph, "-map", "[a]", "-c:a", "aac", "-b:a", "192k",
                   "-ar", "48000", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                raise ffmpeg_failed("rendering the audio preview", proc.stderr)
        samples.append({"id": label, "preset": preset, "file": target, "lufs": target_i})
    return {"start": win_start, "duration": round(win_end - win_start, 2), "samples": samples}

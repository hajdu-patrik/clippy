"""Music analysis for narrated promos: onset-based tempo (70-181 BPM), beat phase, bar-aligned chorus detection,
and 20 ms beat-grid stitching with loudness normalisation."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, separation
from .tools import ClippyError, atomic_path, decode_audio, ffmpeg_failed, ffmpeg_path

ANALYSIS_SR = 22050
N_FFT = 1024
HOP = 256
MIN_BPM = 70.0
MAX_BPM = 181.0
BEATS_PER_BAR = 4
MIN_CHORUS_BARS = 8
STITCH_CROSSFADE = 0.020


@dataclass(frozen=True)
class BarEnergy:
    index: int
    start: float
    end: float
    rms_db: float


@dataclass(frozen=True)
class ChorusSpan:
    start_bar: int
    end_bar: int
    start: float
    end: float
    rms_db: float

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 4)


@dataclass(frozen=True)
class TrackAnalysis:
    duration: float
    bpm: float
    beat_offset: float
    bar_seconds: float
    bars: tuple[BarEnergy, ...]
    choruses: tuple[ChorusSpan, ...]

    @property
    def best_chorus(self) -> ChorusSpan | None:
        return self.choruses[0] if self.choruses else None


def onset_envelope(samples: np.ndarray, sr: int = ANALYSIS_SR, n_fft: int = N_FFT,
                   hop: int = HOP) -> tuple[np.ndarray, float]:
    """Half-wave rectified log-magnitude spectral flux envelope and its frame rate in Hz."""
    frame_rate = sr / hop
    if len(samples) < n_fft + hop:
        return np.zeros(1, dtype=np.float32), frame_rate
    n_frames = 1 + (len(samples) - n_fft) // hop
    strides = (samples.strides[0] * hop, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, n_fft), strides=strides)
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1))
    log_mag = np.log1p(10.0 * spec)
    flux = np.maximum(0.0, np.diff(log_mag, axis=0)).sum(axis=1)
    env = np.concatenate([[0.0], flux]).astype(np.float64)
    mean = float(env.mean())
    std = float(env.std()) + 1e-8
    return (env - mean) / std, frame_rate


def estimate_bpm(onset: np.ndarray, frame_rate: float, min_bpm: float = MIN_BPM,
                 max_bpm: float = MAX_BPM) -> tuple[float, float]:
    """Tempo in BPM and downbeat phase offset (seconds) from Fourier comb sum with 0.5 weight on 2x frequency."""
    n = len(onset)
    if n < 8:
        return 120.0, 0.0
    times = np.arange(n, dtype=np.float64) / frame_rate
    grid = np.arange(min_bpm, max_bpm + 0.05, 0.2, dtype=np.float64)
    freqs = grid / 60.0
    ang1 = -2.0 * np.pi * np.outer(freqs, times)
    c1 = np.exp(1j * ang1) @ onset
    c2 = np.exp(2j * ang1) @ onset
    scores = np.abs(c1) + 0.5 * np.abs(c2)
    best_i = int(np.argmax(scores))

    coarse = float(grid[best_i])
    fine = np.arange(max(min_bpm, coarse - 0.5), min(max_bpm, coarse + 0.5) + 0.01, 0.02, dtype=np.float64)
    fine_ang = -2.0 * np.pi * np.outer(fine / 60.0, times)
    f1 = np.exp(1j * fine_ang) @ onset
    f2 = np.exp(2j * fine_ang) @ onset
    fine_scores = np.abs(f1) + 0.5 * np.abs(f2)
    best_f = int(np.argmax(fine_scores))
    bpm = round(float(fine[best_f]), 2)

    beat_sec = 60.0 / bpm
    period = max(1, int(round(beat_sec * frame_rate)))
    pos_onset = np.maximum(0.0, onset)
    folds = np.zeros(period, dtype=np.float64)
    for k in range(period):
        folds[k] = float(pos_onset[k::period].mean())
    offset = round(float(np.argmax(folds)) / frame_rate, 4)
    return bpm, offset


def bar_energies(samples: np.ndarray, sr: int, bpm: float, beat_offset: float,
                 beats_per_bar: int = BEATS_PER_BAR) -> tuple[BarEnergy, ...]:
    bar_sec = beats_per_bar * 60.0 / bpm
    duration = len(samples) / sr
    bars: list[BarEnergy] = []
    idx = 0
    while True:
        s = beat_offset + idx * bar_sec
        e = s + bar_sec
        if e > duration + 1e-4:
            break
        i0, i1 = int(round(s * sr)), min(len(samples), int(round(e * sr)))
        seg = samples[i0:i1]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if len(seg) else 1e-6
        db = round(float(20.0 * np.log10(rms + 1e-9)), 2)
        bars.append(BarEnergy(idx, round(s, 4), round(e, 4), db))
        idx += 1
    return tuple(bars)


def find_choruses(bars: Sequence[BarEnergy], min_bars: int = MIN_CHORUS_BARS, max_sections: int = 3) -> tuple[ChorusSpan, ...]:
    """Finds the loudest non-overlapping bar-aligned chorus spans of at least `min_bars` bars."""
    n = len(bars)
    if n == 0:
        return ()
    win = min(min_bars, n)
    energies = np.array([10.0 ** (b.rms_db / 10.0) for b in bars], dtype=np.float64)
    used = np.zeros(n, dtype=bool)
    found: list[ChorusSpan] = []

    for _ in range(max_sections):
        best_val, best_start = -1.0, -1
        for i in range(0, n - win + 1):
            if used[i:i + win].any():
                continue
            val = float(energies[i:i + win].mean())
            if val > best_val:
                best_val, best_start = val, i
        if best_start < 0:
            break
        if found and best_val < 0.55 * (10.0 ** (found[0].rms_db / 10.0)):
            break
        lo, hi = best_start, best_start + win
        thresh = best_val * 0.85
        while hi < n and not used[hi] and energies[hi] >= thresh:
            hi += 1
        while lo > 0 and not used[lo - 1] and energies[lo - 1] >= thresh:
            lo -= 1
        used[lo:hi] = True
        mean_db = round(float(10.0 * np.log10(energies[lo:hi].mean() + 1e-12)), 2)
        found.append(ChorusSpan(lo, hi, bars[lo].start, bars[hi - 1].end, mean_db))
    return tuple(found)


def analyze_track(path: Path, min_bars: int = MIN_CHORUS_BARS, beats_per_bar: int = BEATS_PER_BAR) -> TrackAnalysis:
    samples = decode_audio(path, sr=ANALYSIS_SR)
    duration = round(len(samples) / ANALYSIS_SR, 4)
    onset, frame_rate = onset_envelope(samples, sr=ANALYSIS_SR)
    bpm, offset = estimate_bpm(onset, frame_rate)
    bar_sec = round(beats_per_bar * 60.0 / bpm, 4)
    bars = bar_energies(samples, ANALYSIS_SR, bpm, offset, beats_per_bar=beats_per_bar)
    choruses = find_choruses(bars, min_bars=min_bars)
    return TrackAnalysis(duration, bpm, offset, bar_sec, bars, choruses)


def prepare_instrumental(path: Path, cache_dir: Path) -> Path:
    """Separates vocals out of a music file via Demucs htdemucs and returns the cached instrumental stem."""
    return separation.instrumental(path, cache_dir)


def render_music_bed(audio_path: Path, spans: Sequence[tuple[float, float]], target_duration: float, out_file: Path, *,
                     crossfade: float = STITCH_CROSSFADE, target_lufs: float = audio.TARGET_I,
                     fade_out: float = 0.0) -> Path:
    """Stitches bar-aligned chorus spans with short crossfades to cover `target_duration`, normalised to `target_lufs`."""
    clean_spans = [(float(a), float(b)) for a, b in spans if float(b) - float(a) > 0.1]
    if not clean_spans:
        raise ClippyError(key="error.plain", error="No valid music spans to stitch.")
    chosen: list[tuple[float, float]] = []
    total = 0.0
    idx = 0
    while total < target_duration + crossfade:
        a, b = clean_spans[idx % len(clean_spans)]
        chosen.append((a, b))
        total += (b - a) - (crossfade if len(chosen) > 1 else 0.0)
        idx += 1
        if idx > 32:
            break

    chains = [f"[0:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS[c{i}]" for i, (a, b) in enumerate(chosen)]
    cur = "[c0]"
    for i in range(1, len(chosen)):
        nxt = f"[m{i}]"
        chains.append(f"{cur}[c{i}]acrossfade=d={crossfade:.4f}:c1=tri:c2=tri{nxt}")
        cur = nxt
    chains.append(f"{cur}atrim=duration={target_duration:.4f},asetpts=PTS-STARTPTS[bed]")
    base_graph = ";".join(chains)

    meas_graph = f"{base_graph};[bed]loudnorm=I={target_lufs}:TP={audio.TARGET_TP}:LRA={audio.TARGET_LRA}:print_format=json[a]"
    m_cmd = [ffmpeg_path(), "-hide_banner", "-nostats", "-i", str(audio_path), "-filter_complex", meas_graph,
             "-map", "[a]", "-f", "null", "-"]
    m_proc = subprocess.run(m_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    measured = audio.parse_loudnorm(m_proc.stderr if m_proc.returncode == 0 else "")

    ln = f"loudnorm={audio.loudnorm_filter(measured, target_i=target_lufs)}"
    fade_f = ""
    if fade_out > 0.05 and target_duration > fade_out + 0.1:
        fade_f = f",afade=t=out:st={max(0.0, target_duration - fade_out):.4f}:d={fade_out:.4f}:curve=qsin"
    fin_graph = f"{base_graph};[bed]{ln}{fade_f},aresample=48000,asetnsamples=n=4096:p=0[out]"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_file) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(audio_path),
               "-filter_complex", fin_graph, "-map", "[out]", "-c:a", "flac", "-ar", "48000", "-f", "flac", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("stitching the music bed", proc.stderr)
    return out_file

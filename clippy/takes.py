"""Multi-take voice assembly: normalise takes, drop silent/aborted ones, pick the best take per script line,
trim pauses with micro-fades, insert intentional silences, and map timings onto the exact script words."""

from __future__ import annotations

import re
import subprocess
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from . import align, audio, transcribe
from .tools import ClippyError, atomic_path, decode_audio, ffmpeg_failed, ffmpeg_path

TAKE_SR = 48000
SILENT_PEAK_DB = -50.0
MAX_PAUSE_SECONDS = 0.20
FADE_SECONDS = 0.010
TIE_MARGIN = 0.025
MIN_MATCH_SCORE = 0.40
EDGE_PAD = 0.04
ATTACH_PREFIX = (".", ",", ";", ":", "!", "?", "…", "-", "–", ")")
ATTACH_SUFFIX = ("(", "-", "–", "/")
TONE_BANDS = ((90.0, 250.0), (250.0, 700.0), (700.0, 2000.0), (2000.0, 4500.0), (4500.0, 9000.0))
TONE_MAX_DB = 4.0
TONE_TARGET_SPEECH_DB = -33.0


@dataclass(frozen=True)
class TakeSlice:
    take: str
    cut: tuple[float, float] | None = None
    insert_silence: float = 0.0
    gap_before: float = 0.0
    cuts: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class ScriptLine:
    id: str
    text: str
    pad_before: float = 0.0
    pad_after: float = 0.0
    duration: float | None = None
    slices: tuple[TakeSlice, ...] = ()


@dataclass(frozen=True)
class TakeMetrics:
    index: int
    path: Path
    wav: Path
    duration: float
    noise_db: float
    speech_db: float
    peak_db: float
    silent: bool
    words: tuple[dict, ...] = ()


@dataclass(frozen=True)
class TakeChoice:
    line: ScriptLine
    take: TakeMetrics
    score: float
    coverage: float
    complete: bool
    words: tuple[dict, ...]


@dataclass(frozen=True)
class AssembledLine:
    id: str
    text: str
    take_index: int
    take_path: Path
    start: float
    end: float
    speech_start: float
    speech_end: float
    words: tuple[dict, ...]


@dataclass(frozen=True)
class AssemblyResult:
    wav: Path
    duration: float
    lines: tuple[AssembledLine, ...]
    words: tuple[dict, ...]
    dropped: tuple[dict, ...]


def _norm_token(word: str) -> str:
    s = unicodedata.normalize("NFKD", (word or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s)


def merge_tokens(words: Sequence[dict]) -> list[dict]:
    """Rejoins ASR tokens split around dots, hyphens or punctuation (e.g. 'site', '.hu', '-n' -> 'site.hu-n')."""
    out: list[dict] = []
    for raw in words:
        text = str(raw.get("word") or "").strip()
        if not text:
            continue
        item = {"word": text, "start": float(raw["start"]), "end": float(raw["end"])}
        if out and (text.startswith(ATTACH_PREFIX) or out[-1]["word"].endswith(ATTACH_SUFFIX)):
            prev = out[-1]
            prev["word"] = prev["word"] + text
            prev["end"] = max(prev["end"], item["end"])
        else:
            out.append(item)
    return out


def normalize_take(src: Path, out_wav: Path) -> Path:
    """Converts one voice take to 48 kHz mono 16-bit PCM WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_wav) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(src),
               "-vn", "-ac", "1", "-ar", str(TAKE_SR), "-c:a", "pcm_s16le", "-f", "wav", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("normalising the voice take", proc.stderr)
    return out_wav


def measure_take(index: int, src: Path, wav: Path) -> TakeMetrics:
    """Measures duration, noise floor, speech level, peak dBFS and detects silent takes below -50 dBFS."""
    samples = decode_audio(wav, sr=16000)
    duration = round(len(samples) / 16000.0, 4)
    if len(samples) == 0:
        return TakeMetrics(index, src, wav, 0.0, -90.0, -90.0, -90.0, True)
    peak = float(np.max(np.abs(samples)))
    peak_db = round(float(20.0 * np.log10(peak + 1e-9)), 2)
    env = audio.envelope_db(samples, sr=16000)
    noise_db = round(float(np.percentile(env, 10)), 2)
    speech_db = round(float(np.percentile(env, 90)), 2)
    return TakeMetrics(index, src, wav, duration, noise_db, speech_db, peak_db, peak_db < SILENT_PEAK_DB)


def script_vocab(lines: Sequence[ScriptLine]) -> str:
    seen: list[str] = []
    used: set[str] = set()
    for line in lines:
        for tok in line.text.split():
            cleaned = tok.strip(".,!?;:\"'()[]„”")
            key = cleaned.lower()
            if len(cleaned) >= 3 and key not in used:
                used.add(key)
                seen.append(cleaned)
    return ", ".join(seen[:80])


def _default_transcribe(wav: Path, work_dir: Path, vocab: str, language: str | None) -> list[dict]:
    tr = transcribe.transcribe(wav, work_dir, language=language, vocab=vocab)
    if align.available():
        tr = align.align(tr, wav, None)
    tr = align.refine_onsets(tr, wav)
    return [w for seg in tr.get("segments", []) for w in seg.get("words", [])]


def score_take_for_line(line: ScriptLine, take: TakeMetrics) -> tuple[float, float, bool]:
    """Scores how completely and cleanly `take` speaks `line` (1.0 = exact complete match)."""
    if take.silent or not take.words:
        return 0.0, 0.0, False
    script_tokens = line.text.split()
    if not script_tokens:
        return 0.0, 0.0, False
    merged = merge_tokens(take.words)
    s_norm = [_norm_token(t) for t in script_tokens]
    t_norm = [_norm_token(w["word"]) for w in merged]
    s_norm = [x for x in s_norm if x]
    t_norm = [x for x in t_norm if x]
    if not s_norm or not t_norm:
        return 0.0, 0.0, False

    sm = SequenceMatcher(None, s_norm, t_norm)
    matched_script = [False] * len(s_norm)
    matched_take = [False] * len(t_norm)
    sim_sum = 0.0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                matched_script[i1 + k] = True
                matched_take[j1 + k] = True
                sim_sum += 1.0
        elif tag == "replace":
            span = min(i2 - i1, j2 - j1)
            for k in range(span):
                sim = SequenceMatcher(None, s_norm[i1 + k], t_norm[j1 + k]).ratio()
                if sim >= 0.55:
                    matched_script[i1 + k] = True
                    matched_take[j1 + k] = True
                    sim_sum += sim

    coverage = sum(matched_script) / len(s_norm)
    accuracy = sim_sum / len(s_norm)
    complete = matched_script[0] and matched_script[-1] and coverage >= 0.75
    extra = max(0, len(t_norm) - sum(matched_take))
    extra_penalty = min(0.35, 0.08 * extra)
    incomplete_penalty = 0.0 if complete else 0.25
    score = max(0.0, accuracy - extra_penalty - incomplete_penalty)
    return round(score, 4), round(coverage, 4), complete


def map_script_words(script_text: str, asr_words: Sequence[dict], fallback_duration: float) -> list[dict]:
    """Always keeps the verbatim words from `script_text`, borrowing timestamps from `asr_words`."""
    script_tokens = script_text.split()
    if not script_tokens:
        return []
    merged = merge_tokens(asr_words)
    if not merged:
        step = max(0.05, fallback_duration / len(script_tokens))
        return [{"word": tok, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
                for i, tok in enumerate(script_tokens)]

    s_norm = [_norm_token(t) for t in script_tokens]
    t_norm = [_norm_token(w["word"]) for w in merged]
    sm = SequenceMatcher(None, s_norm, t_norm)
    times: list[tuple[float, float] | None] = [None] * len(script_tokens)

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = merged[j1 + k]
                times[i1 + k] = (float(w["start"]), float(w["end"]))
        elif tag == "replace":
            t0, t1 = float(merged[j1]["start"]), float(merged[j2 - 1]["end"])
            count = i2 - i1
            span = max(0.04 * count, t1 - t0)
            step = span / count
            for k in range(count):
                times[i1 + k] = (t0 + k * step, t0 + (k + 1) * step)

    for i in range(len(times)):
        if times[i] is not None:
            continue
        prev_end = next((times[p][1] for p in range(i - 1, -1, -1) if times[p] is not None),
                        float(merged[0]["start"]))
        next_idx = next((n for n in range(i + 1, len(times)) if times[n] is not None), None)
        next_start = times[next_idx][0] if next_idx is not None else max(prev_end + 0.15, float(merged[-1]["end"]))
        gap_count = (next_idx - i) if next_idx is not None else (len(times) - i)
        step = max(0.04, (next_start - prev_end) / max(1, gap_count))
        for k in range(gap_count):
            if times[i + k] is None:
                times[i + k] = (prev_end + k * step, prev_end + (k + 1) * step)

    out: list[dict] = []
    for tok, span in zip(script_tokens, times):
        s, e = span or (0.0, 0.1)
        if out and s < out[-1]["start"]:
            s = out[-1]["start"]
        if e <= s:
            e = s + 0.04
        out.append({"word": tok, "start": round(s, 3), "end": round(e, 3)})
    return out


def select_takes(lines: Sequence[ScriptLine], takes: Sequence[TakeMetrics]) -> tuple[list[TakeChoice], list[dict]]:
    """Picks the best complete, clean take for each script line; ties prefer the later take."""
    dropped: list[dict] = []
    usable: list[TakeMetrics] = []
    for take in takes:
        if take.silent:
            dropped.append({"index": take.index, "path": str(take.path), "reason": "silent", "peak_db": take.peak_db})
        elif not take.words:
            dropped.append({"index": take.index, "path": str(take.path), "reason": "no_words"})
        else:
            usable.append(take)

    choices: list[TakeChoice] = []
    used_indices: set[int] = set()
    for line in lines:
        scored = []
        for take in usable:
            score, cov, complete = score_take_for_line(line, take)
            if score >= MIN_MATCH_SCORE:
                scored.append((take, score, cov, complete))
        if not scored:
            raise ClippyError(key="error.plain", error=f"No matching voice take found for line '{line.id}'.")
        best_score = max(item[1] for item in scored)
        contenders = [item for item in scored if best_score - item[1] <= TIE_MARGIN]
        complete_contenders = [item for item in contenders if item[3]] or contenders
        winner, score, cov, complete = max(complete_contenders, key=lambda x: x[0].index)
        used_indices.add(winner.index)
        mapped = tuple(map_script_words(line.text, winner.words, winner.duration))
        choices.append(TakeChoice(line, winner, score, cov, complete, mapped))

    for take in usable:
        if take.index not in used_indices:
            dropped.append({"index": take.index, "path": str(take.path), "reason": "superseded"})
    return choices, dropped


def trim_take_intervals(wav: Path, words: Sequence[dict], duration: float,
                        max_pause: float = MAX_PAUSE_SECONDS) -> tuple[list[tuple[float, float]], list[dict]]:
    """Cuts outer silence and compresses quiet internal pauses down to `max_pause` using relative `voice_threshold`."""
    if not words:
        return [(0.0, max(0.05, duration))], []
    env = audio.envelope(wav)
    thr = audio.voice_threshold(env) if len(env) >= 5 else -50.0
    hop = audio.HOP

    groups: list[list[dict]] = [[dict(words[0])]]
    for w in words[1:]:
        prev = groups[-1][-1]
        gap = float(w["start"]) - float(prev["end"])
        quiet = False
        if gap > max_pause + 0.04:
            i0, i1 = max(0, int(float(prev["end"]) / hop)), min(len(env), int(float(w["start"]) / hop))
            seg = env[i0:i1]
            quiet = len(seg) == 0 or float(np.mean(seg <= thr)) >= 0.7
        if quiet:
            groups.append([dict(w)])
        else:
            groups[-1].append(dict(w))

    intervals: list[tuple[float, float]] = []
    shifted_words: list[dict] = []
    out_t = 0.0
    for idx, grp in enumerate(groups):
        a = max(0.0, float(grp[0]["start"]) - (EDGE_PAD if idx == 0 else max_pause / 2))
        b = min(duration, float(grp[-1]["end"]) + (EDGE_PAD if idx == len(groups) - 1 else max_pause / 2))
        if intervals and a < intervals[-1][1]:
            a = intervals[-1][1]
        if b - a < 0.04:
            b = min(duration, a + 0.04)
        intervals.append((round(a, 4), round(b, 4)))
        for w in grp:
            ws = out_t + max(0.0, float(w["start"]) - a)
            we = out_t + max(0.04, float(w["end"]) - a)
            shifted_words.append({"word": w["word"], "start": round(ws, 3), "end": round(we, 3)})
        out_t += b - a
    return intervals, shifted_words


def _band_profile_db(samples: np.ndarray, sr: int = TAKE_SR) -> np.ndarray:
    if len(samples) < 64:
        return np.zeros(len(TONE_BANDS), dtype=np.float64)
    power = np.abs(np.fft.rfft(samples.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)
    vals = np.array([10.0 * np.log10(float(power[(freqs >= a) & (freqs < b)].sum()) + 1e-9) for a, b in TONE_BANDS])
    return vals - vals.mean()


def match_take_tones(waves: Sequence[np.ndarray], sr: int = TAKE_SR, max_db: float = TONE_MAX_DB,
                     target_speech_db: float = TONE_TARGET_SPEECH_DB) -> list[np.ndarray]:
    """Matches 5-band spectral tilt (clamped to +-`max_db`) and speech RMS across takes so splices sound seamless."""
    if not waves:
        return []
    profiles = [_band_profile_db(w, sr) for w in waves]
    median_profile = np.median(np.stack(profiles, axis=0), axis=0)
    centers = np.array([np.sqrt(a * b) for a, b in TONE_BANDS], dtype=np.float64)
    log_centers = np.log(centers)
    hop = max(1, int(round(0.01 * sr)))
    matched: list[np.ndarray] = []
    for wav, prof in zip(waves, profiles):
        x = wav.astype(np.float32, copy=True)
        if len(x) >= 64:
            gain_db = np.clip(median_profile - prof, -max_db, max_db)
            spec = np.fft.rfft(x)
            freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
            curve = np.interp(np.log(np.maximum(freqs, 20.0)), log_centers, gain_db)
            x = np.fft.irfft(spec * (10.0 ** (curve / 20.0)), len(x)).astype(np.float32)
            n_frames = len(x) // hop
            if n_frames > 4:
                frames = x[:n_frames * hop].reshape(n_frames, hop)
                env_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-7)
                active = env_db[env_db > float(np.percentile(env_db, 90)) - 15.0]
                if len(active) > 0:
                    speech_db = 10.0 * np.log10(float(np.mean(10.0 ** (active / 10.0))) + 1e-12)
                    x *= float(10.0 ** (np.clip(target_speech_db - speech_db, -18.0, 18.0) / 20.0))
        matched.append(np.clip(x, -0.99, 0.99).astype(np.float32))
    return matched


def _read_wav_f32(path: Path) -> np.ndarray:
    import wave
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _write_wav_f32(path: Path, samples: np.ndarray, sr: int = TAKE_SR) -> None:
    import wave
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as tmp:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def _split_intervals_for_cuts(intervals: Sequence[tuple[float, float]],
                              cuts: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Removes each `(c0, c1, insert_silence)` span from `intervals`, tagging the gap after each cut."""
    parts: list[tuple[float, float, float]] = [(a, b, -1.0) for a, b in intervals]
    for c0_raw, c1_raw, sil_raw in sorted(cuts, key=lambda x: x[0]):
        c0, c1, sil = float(c0_raw), float(c1_raw), max(0.0, float(sil_raw))
        next_parts: list[tuple[float, float, float]] = []
        pending = -1.0
        applied = False
        for a, b, gap in parts:
            if not applied and a >= c1 and next_parts:
                pending = sil
                applied = True
            eff_gap = pending if pending >= 0.0 else gap
            pending = -1.0
            if b <= c0 or a >= c1:
                next_parts.append((a, b, eff_gap))
                continue
            applied = True
            if c0 - a > 0.04:
                next_parts.append((a, c0, eff_gap))
            pending = sil
            if b - c1 > 0.04:
                next_parts.append((c1, b, pending))
                pending = -1.0
        parts = next_parts
    return parts


def _render_slice_audio(samples: np.ndarray, words: Sequence[dict], duration: float, *,
                        cut: tuple[float, float] | None = None, insert_silence: float = 0.0,
                        cuts: Sequence[tuple[float, float, float]] = (),
                        max_pause: float = MAX_PAUSE_SECONDS, wav_path: Path | None = None) -> tuple[np.ndarray, list[dict]]:
    """Trims outer/internal silence, applies optional mid-take cuts + inserted silences, and remaps word times."""
    if wav_path is not None:
        raw_intervals, _ = trim_take_intervals(wav_path, words, duration, max_pause=max_pause)
    else:
        raw_intervals = [(0.0, max(0.05, duration))]

    all_cuts: list[tuple[float, float, float]] = list(cuts)
    if cut is not None:
        all_cuts.append((float(cut[0]), float(cut[1]), float(insert_silence)))

    if all_cuts:
        parts = _split_intervals_for_cuts(raw_intervals, all_cuts)
    else:
        parts = [(a, b, -1.0) for a, b in raw_intervals]

    if not parts:
        return np.zeros(0, dtype=np.float32), []

    fade_n = int(round(FADE_SECONDS * TAKE_SR))
    chunks: list[np.ndarray] = []
    mapping: list[tuple[float, float, float]] = []
    cursor = 0.0
    for idx, (a, b, gap_override) in enumerate(parts):
        if idx > 0 and gap_override > 0.002:
            sil = np.zeros(int(round(gap_override * TAKE_SR)), dtype=np.float32)
            chunks.append(sil)
            cursor += len(sil) / TAKE_SR
        i0 = max(0, int(round(a * TAKE_SR)))
        i1 = min(len(samples), int(round(b * TAKE_SR)))
        seg = samples[i0:i1].copy()
        if len(seg) == 0:
            continue
        fn = min(fade_n, len(seg) // 4)
        if fn > 1:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            seg[:fn] *= ramp
            seg[-fn:] *= ramp[::-1]
        mapping.append((a, b, cursor))
        chunks.append(seg)
        cursor += len(seg) / TAKE_SR

    def remap(ts: float) -> float:
        for a, b, off in mapping:
            if ts <= b + 1e-4:
                return off + max(0.0, ts - a)
        return cursor

    remapped: list[dict] = []
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        mid = 0.5 * (ws + we)
        if any(c0 <= mid <= c1 for c0, c1, _ in all_cuts):
            continue
        ns, ne = remap(ws), remap(we)
        if remapped and ns < remapped[-1]["start"]:
            ns = remapped[-1]["start"]
        if ne <= ns:
            ne = ns + 0.04
        remapped.append({"word": w["word"], "start": round(ns, 3), "end": round(ne, 3)})
    audio_out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio_out, remapped


def _find_take(ref: str, takes_list: Sequence[TakeMetrics]) -> TakeMetrics:
    target = Path(ref)
    for t in takes_list:
        if t.path == target or t.path.name == ref or t.path.stem == ref:
            return t
    raise ClippyError(key="error.plain", error=f"Voice take '{ref}' not found in takes list.")


def assemble_takes(lines: Sequence[ScriptLine], take_paths: Sequence[Path], work_dir: Path, out_wav: Path, *,
                   language: str | None = None, max_pause: float = MAX_PAUSE_SECONDS, match_tone: bool = True,
                   transcriber: Callable[[Path, Path, str, str | None], list[dict]] | None = None) -> AssemblyResult:
    """Full multi-take assembly: normalise, filter silent takes, rank per script line, match spectral tilt, trim
    pauses, add intentional silences, and render one 48 kHz mono narration WAV with script-accurate word timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    vocab = script_vocab(lines)
    asr = transcriber or _default_transcribe
    takes: list[TakeMetrics] = []
    for i, src in enumerate(take_paths):
        wav = normalize_take(Path(src), work_dir / f"take_{i:02d}.wav")
        m = measure_take(i, Path(src), wav)
        words = () if m.silent else tuple(asr(wav, work_dir / f"asr_{i:02d}", vocab, language))
        takes.append(TakeMetrics(m.index, m.path, m.wav, m.duration, m.noise_db, m.speech_db, m.peak_db, m.silent, words))

    auto_lines = [ln for ln in lines if ln.text.strip() and not ln.slices]
    auto_choices, dropped = select_takes(auto_lines, takes) if auto_lines else ([], [])
    auto_by_id = {c.line.id: c for c in auto_choices}

    used_take_indices: set[int] = {c.take.index for c in auto_choices}
    for ln in lines:
        for sl in ln.slices:
            used_take_indices.add(_find_take(sl.take, takes).index)
    if not auto_lines:
        dropped = [{"index": t.index, "path": str(t.path), "reason": "silent" if t.silent else "superseded"}
                   for t in takes if t.index not in used_take_indices]

    used_ordered = sorted(used_take_indices)
    raw_waves = {idx: _read_wav_f32(takes[idx].wav) for idx in used_ordered}
    if match_tone and len(used_ordered) >= 2:
        balanced = match_take_tones([raw_waves[idx] for idx in used_ordered])
        take_waves = {idx: wav for idx, wav in zip(used_ordered, balanced)}
    else:
        take_waves = raw_waves

    chunks: list[np.ndarray] = []
    assembled_lines: list[AssembledLine] = []
    all_words: list[dict] = []
    cursor = 0.0

    def push_silence(seconds: float) -> None:
        nonlocal cursor
        if seconds <= 0.002:
            return
        sil = np.zeros(int(round(seconds * TAKE_SR)), dtype=np.float32)
        chunks.append(sil)
        cursor += len(sil) / TAKE_SR

    for line in lines:
        line_start = cursor
        if not line.text.strip() and not line.slices:
            dur = max(0.05, float(line.duration or (line.pad_before + line.pad_after) or 0.5))
            push_silence(dur)
            assembled_lines.append(AssembledLine(
                id=line.id, text="", take_index=-1, take_path=Path(""),
                start=round(line_start, 3), end=round(cursor, 3),
                speech_start=round(line_start, 3), speech_end=round(line_start, 3), words=(),
            ))
            continue

        push_silence(max(0.0, line.pad_before))
        speech_start = cursor
        line_words_raw: list[dict] = []
        primary_take_index = -1
        primary_take_path = Path("")

        if line.slices:
            slice_words_all: list[dict] = []
            slice_rel_cursor = 0.0
            for sl in line.slices:
                tk = _find_take(sl.take, takes)
                if primary_take_index < 0:
                    primary_take_index, primary_take_path = tk.index, tk.path
                if sl.gap_before > 0.002:
                    push_silence(sl.gap_before)
                    slice_rel_cursor += sl.gap_before
                seg_audio, seg_words = _render_slice_audio(
                    take_waves[tk.index], tk.words, tk.duration,
                    cut=sl.cut, insert_silence=sl.insert_silence, cuts=sl.cuts,
                    max_pause=max_pause, wav_path=tk.wav,
                )
                chunks.append(seg_audio)
                for w in seg_words:
                    slice_words_all.append({"word": w["word"], "start": round(slice_rel_cursor + w["start"], 3),
                                            "end": round(slice_rel_cursor + w["end"], 3)})
                seg_dur = len(seg_audio) / TAKE_SR
                slice_rel_cursor += seg_dur
                cursor += seg_dur
            mapped = map_script_words(line.text, slice_words_all, max(0.05, slice_rel_cursor))
            line_words_raw = [{"word": w["word"], "start": round(speech_start + w["start"], 3),
                               "end": round(speech_start + w["end"], 3)} for w in mapped]
        else:
            choice = auto_by_id[line.id]
            primary_take_index, primary_take_path = choice.take.index, choice.take.path
            seg_audio, rel_words = _render_slice_audio(
                take_waves[choice.take.index], choice.words, choice.take.duration,
                max_pause=max_pause, wav_path=choice.take.wav,
            )
            chunks.append(seg_audio)
            line_words_raw = [{"word": w["word"], "start": round(speech_start + w["start"], 3),
                               "end": round(speech_start + w["end"], 3)} for w in rel_words]
            cursor += len(seg_audio) / TAKE_SR

        speech_end = cursor
        all_words.extend(line_words_raw)
        push_silence(max(0.0, line.pad_after))
        assembled_lines.append(AssembledLine(
            id=line.id, text=line.text, take_index=primary_take_index, take_path=primary_take_path,
            start=round(line_start, 3), end=round(cursor, 3),
            speech_start=round(speech_start, 3), speech_end=round(speech_end, 3), words=tuple(line_words_raw),
        ))

    if not chunks:
        raise ClippyError(key="error.plain", error="No audio segments to assemble.")
    full_audio = np.concatenate(chunks)
    _write_wav_f32(out_wav, full_audio, TAKE_SR)
    return AssemblyResult(out_wav, round(len(full_audio) / TAKE_SR, 3), tuple(assembled_lines),
                          tuple(all_words), tuple(dropped))


def platform_varying_lines(scenes: Sequence[dict], variants: dict[str, dict]) -> dict[str, dict[str, str]]:
    """Lists every scene whose spoken line differs across platform variants so each can be recorded separately."""
    base = {str(s["id"]): str(s.get("say") or "") for s in scenes if s.get("id")}
    varying: dict[str, dict[str, str]] = {}
    for platform, override in (variants or {}).items():
        for sid, patch in (override.get("scenes") or {}).items():
            say = patch.get("say") if isinstance(patch, dict) else None
            if say is not None and sid in base and str(say) != base[sid]:
                varying.setdefault(sid, {"default": base[sid]})[platform] = str(say)
    return varying

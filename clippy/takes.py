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


@dataclass(frozen=True)
class ScriptLine:
    id: str
    text: str
    pad_before: float = 0.0
    pad_after: float = 0.0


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


def _fade_segment(src_idx: int, a: float, b: float, out_label: str, fade: float = FADE_SECONDS) -> str:
    length = max(0.02, b - a)
    d = min(fade, length / 3.0)
    fout_st = max(0.0, length - d)
    return (f"[{src_idx}:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={d:.4f},afade=t=out:st={fout_st:.4f}:d={d:.4f}[{out_label}]")


def assemble_takes(lines: Sequence[ScriptLine], take_paths: Sequence[Path], work_dir: Path, out_wav: Path, *,
                   language: str | None = None, max_pause: float = MAX_PAUSE_SECONDS,
                   transcriber: Callable[[Path, Path, str, str | None], list[dict]] | None = None) -> AssemblyResult:
    """Full multi-take assembly: normalise, filter silent takes, rank per script line, trim pauses, add intentional
    silences, and render one 48 kHz mono narration WAV with script-accurate word timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    vocab = script_vocab(lines)
    asr = transcriber or _default_transcribe
    takes: list[TakeMetrics] = []
    for i, src in enumerate(take_paths):
        wav = normalize_take(Path(src), work_dir / f"take_{i:02d}.wav")
        m = measure_take(i, Path(src), wav)
        words = () if m.silent else tuple(asr(wav, work_dir / f"asr_{i:02d}", vocab, language))
        takes.append(TakeMetrics(m.index, m.path, m.wav, m.duration, m.noise_db, m.speech_db, m.peak_db, m.silent, words))

    choices, dropped = select_takes(lines, takes)
    inputs: list[str] = []
    input_count = 0
    chains: list[str] = []
    concat_labels: list[str] = []
    assembled_lines: list[AssembledLine] = []
    all_words: list[dict] = []
    cursor = 0.0
    seg_id = 0

    def add_silence(seconds: float) -> None:
        nonlocal cursor, seg_id, input_count
        if seconds <= 0.005:
            return
        idx = input_count
        input_count += 1
        inputs.extend(["-f", "lavfi", "-t", f"{seconds:.4f}", "-i", f"anullsrc=r={TAKE_SR}:cl=mono"])
        lbl = f"s{seg_id}"
        seg_id += 1
        chains.append(f"[{idx}:a]asetpts=PTS-STARTPTS[{lbl}]")
        concat_labels.append(f"[{lbl}]")
        cursor += seconds

    for choice in choices:
        line_start = cursor
        add_silence(max(0.0, choice.line.pad_before))
        speech_start = cursor
        intervals, rel_words = trim_take_intervals(choice.take.wav, choice.words, choice.take.duration, max_pause=max_pause)
        src_idx = input_count
        input_count += 1
        inputs.extend(["-i", str(choice.take.wav)])
        for a, b in intervals:
            lbl = f"s{seg_id}"
            seg_id += 1
            chains.append(_fade_segment(src_idx, a, b, lbl))
            concat_labels.append(f"[{lbl}]")
        line_words = tuple({"word": w["word"], "start": round(speech_start + w["start"], 3),
                            "end": round(speech_start + w["end"], 3)} for w in rel_words)
        all_words.extend(line_words)
        cursor += sum(b - a for a, b in intervals)
        speech_end = cursor
        add_silence(max(0.0, choice.line.pad_after))
        assembled_lines.append(AssembledLine(
            id=choice.line.id, text=choice.line.text, take_index=choice.take.index, take_path=choice.take.path,
            start=round(line_start, 3), end=round(cursor, 3),
            speech_start=round(speech_start, 3), speech_end=round(speech_end, 3), words=line_words,
        ))

    if not concat_labels:
        raise ClippyError(key="error.plain", error="No audio segments to assemble.")
    graph = ";".join(chains) + f";{''.join(concat_labels)}concat=n={len(concat_labels)}:v=0:a=1[out]"
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_wav) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", *inputs,
               "-filter_complex", graph, "-map", "[out]", "-ac", "1", "-ar", str(TAKE_SR),
               "-c:a", "pcm_s16le", "-f", "wav", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("assembling the voice takes", proc.stderr)
    return AssemblyResult(out_wav, round(cursor, 3), tuple(assembled_lines), tuple(all_words), tuple(dropped))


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

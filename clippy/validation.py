"""Final transcript coherence and boundary validation before rendering: checks that every clip makes standalone
sense, begins where the thought begins, and ends where the thought is genuinely finished, repairing bad cuts."""

from __future__ import annotations

import math
import re
import subprocess
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from . import audio as aud
from .boundaries import COMPLETE_PAUSE, LEAN_BACK, Boundaries, end_time, start_time
from .playbook import adjusted_score
from .tools import atomic_path, decode_audio, ffmpeg_path, log, probe_media

CONTEXT_SENTENCES = 2
MAX_MOVE = 4
OVERLAP_LIMIT = 0.15
MIN_SPEECH_WORDS = 4

VALIDATE_PROMPT = """You are a strict short-form video quality gate ({language}). For each candidate clip you receive
its FULL transcript between BEFORE (what was said right before it) and AFTER (what is said right after it).
Verify whether the clip's transcript makes complete, standalone sense and is NOT cut off mid-sentence or mid-thought:
- "makes_sense": true only when the spoken text is coherent and understandable to a new viewer on its own.
- "complete_start": true only when the clip opens at the real beginning of its topic/story/joke (not mid-sentence,
  not on an unresolved "and/but/he/that/és/szóval" leaning on BEFORE).
- "complete_end": true only when the sentence, argument, story or punchline is genuinely finished (not cut off before
  the payoff, not ending on a setup, unanswered question, or unfinished list continued in AFTER).
- "action":
  - "accept": makes_sense, complete_start and complete_end are all true;
  - "extend_end": the thought finishes 1-{max_move} sentences later in AFTER;
  - "trim_end": the clip already finished cleanly 1-2 sentences earlier and the tail starts a new cut-off thought;
  - "extend_start": the thought began 1-{max_move} sentences earlier in BEFORE;
  - "trim_start": the first 1-2 sentences are filler or the tail of the previous topic;
  - "reject": the clip is garbled, nonsensical, or irreparably cut out of context.
- "sentences": how many sentences to move (1 to {max_move}) when action is extend_* or trim_*.
- "reason": short English explanation.
Return ONLY JSON: {{"clips": [{{"id": <id>, "makes_sense": true, "complete_start": true, "complete_end": true,
"action": "accept", "sentences": 1, "reason": "..."}}]}}"""

VALIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "makes_sense": {"type": "boolean"},
                    "complete_start": {"type": "boolean"},
                    "complete_end": {"type": "boolean"},
                    "action": {
                        "type": "string",
                        "enum": ["accept", "extend_end", "trim_end", "extend_start", "trim_start", "reject"],
                    },
                    "sentences": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "makes_sense", "complete_start", "complete_end", "action"],
            },
        }
    },
    "required": ["clips"],
}


@dataclass(frozen=True)
class TranscriptCheck:
    valid: bool
    complete_start: bool
    complete_end: bool
    coherent: bool
    issues: tuple[str, ...] = ()
    repaired: bool = False


def _span_of(bounds: Boundaries, clip) -> tuple[int, int] | None:
    i0 = bounds.index_at_start(clip.start - 0.01)
    i1 = bounds.index_at_end(clip.end)
    return (i0, i1) if i0 is not None and i1 is not None and i1 >= i0 else None


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return inter / max(1e-6, min(a_end - a_start, b_end - b_start))


def _collides(start: float, end: float, clip, others) -> bool:
    return any(o is not clip and _overlap(start, end, o.start, o.end) >= OVERLAP_LIMIT for o in others)


def _words_text(words: list[dict], lo: int, hi: int) -> str:
    return " ".join(w["word"] for w in words[lo:hi])


def repair_deterministic(clip, words: list[dict], bounds: Boundaries, min_len: float, max_len: float,
                         neighbours=()) -> TranscriptCheck:
    """Repairs structural cut-offs (mid-sentence edges, dangling words, sign-offs, unanswered questions) along
    `bounds` without an LLM call."""
    span = _span_of(bounds, clip)
    if span is None:
        return TranscriptCheck(True, True, True, True)
    i0, i1 = span
    issues = bounds.span_issues(i0, i1)
    if not issues:
        return TranscriptCheck(True, True, True, True)
    orig_i0, orig_i1 = i0, i1
    reach = bounds.reach(max_len)

    if "sign_off_end" in issues:
        trimmed = bounds.without_sign_off(i0, i1, 0.6 * min_len)
        if trimmed != i1:
            i1 = trimmed
            issues = bounds.span_issues(i0, i1)

    if any(k in issues for k in ("start_mid_sentence", "dangling_start")):
        candidate = bounds.sentence_start(i0)
        if "dangling_start" in issues and candidate == i0:
            earlier = [idx for idx in bounds.open_at if idx < i0]
            if earlier and words[i0]["start"] - words[earlier[-1]]["start"] <= LEAN_BACK:
                candidate = earlier[-1]
        if (candidate < i0 and bounds.duration(candidate, i1) <= reach
                and not _collides(start_time(words, candidate), clip.end, clip, neighbours)):
            i0 = candidate
        elif "start_mid_sentence" in issues:
            later = next((idx for idx in bounds.open_at if i0 < idx <= i1
                          and bounds.duration(idx, i1) >= 0.6 * min_len), None)
            if later is not None:
                i0 = later
        issues = bounds.span_issues(i0, i1)

    if any(k in issues for k in ("end_mid_sentence", "hanging_end", "unanswered_question", "unclosed_quote")):
        complete = [j for j in bounds.complete_ends(i0, reach)
                    if not bounds.signs_off(j) and not bounds.asks(j)]
        later = next((j for j in complete if j > i1
                      and not _collides(clip.start, end_time(words, j), clip, neighbours)), None)
        earlier = next((j for j in reversed(complete) if j < i1 and bounds.duration(i0, j) >= 0.6 * min_len), None)
        if later is not None:
            i1 = later
        elif earlier is not None:
            i1 = earlier
        issues = bounds.span_issues(i0, i1)

    repaired = (i0, i1) != (orig_i0, orig_i1)
    if repaired:
        was = (clip.start, clip.end)
        clip.start, clip.end = start_time(words, i0), end_time(words, i1)
        log(f"[validate] repaired cut ({was[0]:.1f}-{was[1]:.1f} s -> {clip.start:.1f}-{clip.end:.1f} s)")

    start_bad = any(k in issues for k in ("start_mid_sentence", "dangling_start"))
    end_bad = any(k in issues for k in ("end_mid_sentence", "hanging_end", "unanswered_question", "sign_off_end",
                                        "unclosed_quote"))
    coherent = "hallucination_loop" not in issues and (i1 - i0 + 1) >= MIN_SPEECH_WORDS
    return TranscriptCheck(valid=not issues and coherent, complete_start=not start_bad, complete_end=not end_bad,
                           coherent=coherent, issues=tuple(issues), repaired=repaired)


def _sentence_slices_before(bounds: Boundaries, i0: int, limit: int = CONTEXT_SENTENCES) -> list[tuple[int, int]]:
    starts = [idx for idx in bounds.open_at if idx < i0][-limit:]
    return list(zip(starts, starts[1:] + [i0]))


def _sentence_slices_after(bounds: Boundaries, i1: int, limit: int = CONTEXT_SENTENCES) -> list[tuple[int, int]]:
    ends = [j for j in bounds.end_at_list if j > i1][:limit]
    prev = i1 + 1
    out: list[tuple[int, int]] = []
    for end in ends:
        if prev <= end:
            out.append((prev, end + 1))
            prev = end + 1
    return out


def _apply_semantic_move(clip, action: str, steps: int, words: list[dict], bounds: Boundaries, min_len: float,
                         max_len: float, neighbours, screen) -> bool:
    span = _span_of(bounds, clip)
    if span is None:
        return False
    i0, i1 = span
    reach = bounds.reach(max_len)
    steps = max(1, min(MAX_MOVE, steps))
    new_i0, new_i1 = i0, i1

    if action == "extend_end":
        later = [j for j in bounds.complete_ends(i0, reach)
                 if j > i1 and not bounds.signs_off(j) and not bounds.asks(j)]
        if later:
            new_i1 = later[min(steps, len(later)) - 1]
    elif action == "trim_end":
        earlier = [j for j in bounds.complete_ends(i0, reach)
                   if j < i1 and bounds.duration(i0, j) >= min_len and not bounds.signs_off(j) and not bounds.asks(j)]
        if earlier:
            new_i1 = earlier[-min(steps, len(earlier))]
    elif action == "extend_start":
        before = [idx for idx in bounds.open_at if idx < i0 and bounds.duration(idx, i1) <= reach]
        if before:
            new_i0 = before[-min(steps, len(before))]
    elif action == "trim_start":
        after = [idx for idx in bounds.open_at if i0 < idx <= i1 and bounds.duration(idx, i1) >= min_len]
        if after:
            new_i0 = after[min(steps, len(after)) - 1]

    if (new_i0, new_i1) == (i0, i1):
        return False
    new_start, new_end = start_time(words, new_i0), end_time(words, new_i1)
    if _collides(new_start, new_end, clip, neighbours):
        log(f"[validate] {action} skipped: would overlap another clip ({clip.start:.1f} s)")
        return False
    if screen is not None and screen.refused(new_start, new_end):
        log(f"[validate] {action} skipped: would include avoided content ({clip.start:.1f} s)")
        return False
    was = (clip.start, clip.end)
    clip.start, clip.end = new_start, new_end
    log(f"[validate] {action} ({was[0]:.1f}-{was[1]:.1f} s -> {clip.start:.1f}-{clip.end:.1f} s)")
    return True


def validate_clips(llm, clips: list, words: list[dict], bounds: Boundaries, min_len: float, max_len: float,
                   language: str, neighbours: list | None = None, screen=None, spares: list | None = None) -> list:
    """Validates every clip's full transcript for sense and complete start/end boundaries, auto-repairing bad cuts
    and swapping out irreparably broken clips when a valid spare exists."""
    if not clips or not words:
        return clips
    peers = neighbours or clips
    spoken_indices: list[int] = []
    for k, clip in enumerate(clips):
        span = _span_of(bounds, clip)
        if span is None:
            continue
        spoken_indices.append(k)
        repair_deterministic(clip, words, bounds, min_len, max_len, peers)

    if llm is None or getattr(llm, "backend", "none") == "none" or not spoken_indices:
        return clips

    blocks: dict[int, str] = {}
    for k in spoken_indices:
        span = _span_of(bounds, clips[k])
        if span is None:
            continue
        i0, i1 = span
        before = " ".join(_words_text(words, a, b) for a, b in _sentence_slices_before(bounds, i0))
        after = " ".join(_words_text(words, a, b) for a, b in _sentence_slices_after(bounds, i1))
        body = _words_text(words, i0, i1 + 1)
        blocks[k] = (f"id={k}\nBEFORE: {before or '(start of video)'}\n"
                     f"CLIP: {body}\nAFTER: {after or '(end of video)'}")
    if not blocks:
        return clips

    try:
        reply = llm.chat_json(VALIDATE_PROMPT.format(language=language, max_move=MAX_MOVE),
                              "\n\n".join(blocks.values()), think=False, schema=VALIDATE_SCHEMA)
    except Exception as exc:
        log(f"[validate] transcript check skipped: {exc}")
        return clips

    verdicts: dict[int, dict] = {}
    for item in reply.get("clips", []) if isinstance(reply, dict) else []:
        try:
            idx = int(item["id"])
            action = str(item.get("action") or "accept")
        except (KeyError, TypeError, ValueError):
            continue
        if idx in blocks:
            verdicts[idx] = {
                "makes_sense": bool(item.get("makes_sense", True)),
                "complete_start": bool(item.get("complete_start", True)),
                "complete_end": bool(item.get("complete_end", True)),
                "action": action,
                "sentences": int(item.get("sentences") or 1),
                "reason": str(item.get("reason") or "").strip(),
            }

    rejected: list[int] = []
    for k, v in verdicts.items():
        clip = clips[k]
        action = v["action"]
        if action in ("extend_end", "trim_end", "extend_start", "trim_start"):
            moved = _apply_semantic_move(clip, action, v["sentences"], words, bounds, min_len, max_len, peers, screen)
            if moved:
                repair_deterministic(clip, words, bounds, min_len, max_len, peers)
        elif action == "reject" or not v["makes_sense"]:
            log(f"[validate] clip at {clip.start:.1f} s flagged: {v['reason'] or 'incomplete transcript'}")
            rejected.append(k)

    available_spares = list(spares or [])
    for k in rejected:
        clip = clips[k]
        replacement = None
        for cand in available_spares[:]:
            available_spares.remove(cand)
            if _collides(cand.start, cand.end, clip, clips):
                continue
            if screen is not None and screen.refused(cand.start, cand.end):
                continue
            chk = repair_deterministic(cand, words, bounds, min_len, max_len, clips)
            if chk.valid and bounds.level[(_span_of(bounds, cand) or (0, 0))[1]] >= COMPLETE_PAUSE:
                replacement = cand
                break
        if replacement is not None:
            log(f"[validate] replaced incomplete clip ({clip.start:.1f} s) with spare ({replacement.start:.1f} s)")
            clips[k] = replacement
        else:
            if "needs_context" not in clip.risks:
                clip.risks = [*clip.risks, "needs_context"]
                clip.score = adjusted_score(clip.score, ["needs_context"])

    return clips


@dataclass(frozen=True)
class AudioStats:
    duration: float
    lufs: float | None
    peak_db: float
    clipped_samples: int
    has_audio: bool


@dataclass(frozen=True)
class TranscriptMatch:
    score: float
    recall: float
    passed: bool


@dataclass(frozen=True)
class RenderCheck:
    passed: bool
    issues: tuple[str, ...]
    audio: AudioStats
    video_duration: float
    transcript: TranscriptMatch | None = None
    contact_sheet: Path | None = None


def _norm_words(text: str) -> list[str]:
    s = unicodedata.normalize("NFKD", (text or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", s)


def measure_audio_stats(path: Path) -> AudioStats:
    """Measures duration, EBU R128 integrated loudness (LUFS), peak dBFS and clipped sample count."""
    info = probe_media(path)
    if not info.get("audio"):
        return AudioStats(0.0, None, -90.0, 0, False)
    raw = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-v", "error", "-i", str(path), "-vn",
         "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True,
    )
    samples = np.frombuffer(raw.stdout, dtype=np.float32) if raw.returncode == 0 else decode_audio(path, sr=48000)
    if len(samples) == 0:
        return AudioStats(0.0, None, -90.0, 0, False)
    ch = max(1, int(info.get("channels") or (2 if len(samples) > int((info.get("duration") or 0) * 60000) else 1)))
    duration = round(len(samples) / (48000.0 * ch), 3)
    abs_s = np.abs(samples)
    peak_db = round(float(20.0 * np.log10(float(np.max(abs_s)) + 1e-9)), 2)
    clipped = int(np.sum(abs_s >= 0.999))
    cmd = [ffmpeg_path(), "-hide_banner", "-nostats", "-i", str(path),
           "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    parsed = aud.parse_loudnorm(proc.stderr if proc.returncode == 0 else "")
    lufs = round(float(parsed["input_i"]), 2) if parsed is not None else None
    if parsed is not None and "input_tp" in parsed:
        try:
            tp = float(parsed["input_tp"])
            if math.isfinite(tp):
                peak_db = round(tp, 2)
        except (TypeError, ValueError):
            pass
    return AudioStats(duration, lufs, peak_db, clipped, True)


def check_track_balance(voice: AudioStats, music: AudioStats, *, min_voice_lead_db: float = -4.0,
                        max_voice_lead_db: float = 10.0) -> list[str]:
    """Checks pre-mix speech-to-music loudness balance per track."""
    issues: list[str] = []
    if not voice.has_audio or voice.lufs is None:
        issues.append("voice_track_silent")
    if not music.has_audio or music.lufs is None:
        issues.append("music_track_silent")
    if voice.lufs is not None and music.lufs is not None:
        lead = voice.lufs - music.lufs
        if lead < min_voice_lead_db:
            issues.append(f"music_too_loud:{lead:.1f}dB")
        elif lead > max_voice_lead_db:
            issues.append(f"music_too_quiet:{lead:.1f}dB")
    return issues


def verify_back_transcript(expected_script: str, heard_text: str, *, min_score: float = 0.72) -> TranscriptMatch:
    """Compares back-transcribed mixed audio against the script (accent- and punctuation-insensitive)."""
    exp = _norm_words(expected_script)
    got = _norm_words(heard_text)
    if not exp:
        return TranscriptMatch(1.0, 1.0, True)
    if not got:
        return TranscriptMatch(0.0, 0.0, False)
    sm = SequenceMatcher(None, exp, got)
    matched = sum(b.size for b in sm.get_matching_blocks())
    recall = round(matched / len(exp), 4)
    score = round(sm.ratio(), 4)
    return TranscriptMatch(score, recall, max(score, recall) >= min_score)


def sample_sheet_times(duration: float, count: int = 40, key_times: Sequence[float] = ()) -> list[float]:
    """Combines key moments with an even spread across `duration`, returning up to `count` sorted timestamps."""
    dur = max(0.05, float(duration))
    picks: list[float] = [round(max(0.0, min(dur - 0.02, float(t))), 3) for t in key_times if 0.0 <= float(t) <= dur]
    remaining = max(0, count - len(picks))
    if remaining > 0:
        for i in range(remaining):
            frac = (i + 0.5) / remaining
            picks.append(round(min(dur - 0.02, max(0.0, frac * dur)), 3))
    unique = sorted({round(t, 2) for t in picks})
    return unique[:count]


def _grab_frame(video: Path, at: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(at)) * 1000.0)
        ok, frame = cap.read()
        return frame if ok and frame is not None else None
    finally:
        cap.release()


def build_contact_sheet(video: Path, times: Sequence[float], out_path: Path, *, cols: int = 8,
                        thumb_size: tuple[int, int] = (270, 480)) -> Path:
    """Renders a labelled grid contact sheet of frames sampled from `video`."""
    tw, th = thumb_size
    frames: list[tuple[float, np.ndarray]] = []
    for t in times:
        frame = _grab_frame(video, t)
        if frame is not None:
            thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (110, 30), (16, 18, 24), -1)
            cv2.putText(thumb, f"{t:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            frames.append((t, thumb))
    if not frames:
        raise ValueError("no frames decoded for contact sheet")
    cols = max(1, min(cols, len(frames)))
    rows = int(math.ceil(len(frames) / cols))
    sheet = np.full((rows * th, cols * tw, 3), (12, 14, 18), dtype=np.uint8)
    for idx, (_, thumb) in enumerate(frames):
        r, c = divmod(idx, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = thumb
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_path) as tmp:
        cv2.imwrite(str(tmp), sheet)
    return out_path


def extract_tap_closeup(video: Path, at: float, center_xy: tuple[float, float], out_path: Path, *,
                        crop_size: tuple[int, int] = (360, 360)) -> Path:
    """Extracts a zoomed close-up crop around `center_xy` at timestamp `at` to verify tap alignment."""
    frame = _grab_frame(video, at)
    if frame is None:
        raise ValueError(f"could not decode frame at {at} s")
    h, w = frame.shape[:2]
    cw, ch = min(w, crop_size[0]), min(h, crop_size[1])
    x0 = max(0, min(w - cw, int(round(center_xy[0] - cw / 2.0))))
    y0 = max(0, min(h - ch, int(round(center_xy[1] - ch / 2.0))))
    crop = frame[y0:y0 + ch, x0:x0 + cw].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_path) as tmp:
        cv2.imwrite(str(tmp), crop)
    return out_path


def verify_render(video: Path, *, expected_duration: float | None = None, duration_tol: float = 0.6,
                  min_lufs: float = -24.0, max_lufs: float = -8.0, max_peak_db: float = -0.3,
                  max_clipped: int = 5, expected_script: str | None = None, heard_text: str | None = None,
                  transcriber: Callable[[Path], str] | None = None, min_transcript_score: float = 0.72,
                  voice_track: Path | None = None, music_track: Path | None = None,
                  contact_sheet_path: Path | None = None, sheet_frames: int = 40,
                  key_times: Sequence[float] = ()) -> RenderCheck:
    """Post-render quality gate: measures video/audio, checks per-track balance, back-transcription and contact sheet."""
    issues: list[str] = []
    if not video.is_file():
        empty = AudioStats(0.0, None, -90.0, 0, False)
        return RenderCheck(False, ("missing_output",), empty, 0.0)

    meta = probe_media(video)
    vid_dur = round(float(meta.get("duration") or 0.0), 3)
    if not meta.get("video"):
        issues.append("missing_video_stream")
    if expected_duration is not None and abs(vid_dur - expected_duration) > duration_tol:
        issues.append(f"duration_mismatch:{vid_dur:.2f}s!={expected_duration:.2f}s")

    stats = measure_audio_stats(video)
    if not stats.has_audio:
        issues.append("missing_audio_stream")
    elif stats.lufs is None or stats.lufs < -50.0:
        issues.append("audio_silent")
    else:
        if stats.lufs < min_lufs:
            issues.append(f"audio_too_quiet:{stats.lufs:.1f}LUFS")
        if stats.lufs > max_lufs:
            issues.append(f"audio_too_loud:{stats.lufs:.1f}LUFS")
        if stats.peak_db > max_peak_db:
            issues.append(f"audio_peak_high:{stats.peak_db:.2f}dBFS")
        if stats.clipped_samples > max_clipped:
            issues.append(f"audio_clipped:{stats.clipped_samples}")

    if voice_track is not None and music_track is not None:
        issues.extend(check_track_balance(measure_audio_stats(voice_track), measure_audio_stats(music_track)))

    tr_match: TranscriptMatch | None = None
    if expected_script:
        text = heard_text if heard_text is not None else (transcriber(video) if transcriber is not None else "")
        tr_match = verify_back_transcript(expected_script, text, min_score=min_transcript_score)
        if not tr_match.passed:
            issues.append(f"transcript_mismatch:{tr_match.score:.2f}")

    sheet_out: Path | None = None
    if contact_sheet_path is not None and meta.get("video") and vid_dur > 0:
        try:
            times = sample_sheet_times(vid_dur, count=sheet_frames, key_times=key_times)
            sheet_out = build_contact_sheet(video, times, contact_sheet_path)
        except Exception:
            issues.append("contact_sheet_failed")

    return RenderCheck(not issues, tuple(issues), stats, vid_dur, tr_match, sheet_out)

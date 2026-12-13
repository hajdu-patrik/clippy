"""Final transcript coherence and boundary validation before rendering: checks that every clip makes standalone
sense, begins where the thought begins, and ends where the thought is genuinely finished, repairing bad cuts."""

from __future__ import annotations

from dataclasses import dataclass

from .boundaries import COMPLETE_PAUSE, LEAN_BACK, Boundaries, end_time, start_time
from .playbook import adjusted_score
from .tools import log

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

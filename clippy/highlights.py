"""Clip selection: the LLM scores sentence-level transcript windows, then re-ranks and polishes."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import claims, content, i18n, packaging, playbook, tournament, validation, vision
from .asking import ask_cached
from .boundaries import Boundaries, ceiling, end_time, start_time
from .llm import LLM, thinks
from .signals import Signals, banter_spans
from .text import ends_sentence, post_clean
from .topics import Topics, find_topics
from .tools import ClippyError, fmt_ts, log, report_span, write_json

LANG_NAMES = i18n.LANGUAGES

SYSTEM_PROMPT = """You are a senior short-form video editor (10+ years) who turns long podcasts, interviews,
news pieces and streams into viral vertical clips for TikTok, YouTube Shorts and Instagram Reels.

Video title: "{title}"
Spoken language: {language}
On-screen text language (hook, title, hashtags): {text_language}

You receive a transcript window, one sentence per line as [start-end] text (seconds).
Find the moments that would make the strongest STANDALONE clips.

{rubric}
- "start" = the start time of the first sentence, "end" = the end time of the last sentence (copy them exactly).
- Clips must not overlap each other. Prefer fewer, excellent clips. Return at most {per_window} clips.
- Spell names exactly as in the title.

{writing}
- "category": one of funny, confession, debate, story, insight, reaction.
- "punchline_at": optional timestamp in seconds of the main punchline, twist or emotional peak inside the clip.
- "reason": one sentence (English is fine) why this works.

Return ONLY JSON: {{"clips": [{{"start": <seconds>, "end": <seconds>, "score": <0-100>, "category": "...",
"punchline_at": <seconds>, "hook": "...", "hook_type": "...", "title": "...", "description": "...",
"hashtags": ["#..."], "risks": [], "reason": "..."}}]}}"""

SIGNALS_RULE = """
Lines ending in ⟪…⟫ are where the sound, the picture, the voice prosody or the audience reacted: loud = a scream,
an explosion or cheering; laughter, applause, cheering, shout, gasp = heard in the sound or laughed in the words;
fast = sudden rapid-fire speech; excited = sharp upward vocal pitch/energy; banter = rapid back-and-forth exchange
between speakers; action = a sudden change on screen; chat xN = N times this stream's usual chat activity.
For comedy and reactions, start before the setup so the punchline or reaction lands with full impact, and end after
the laugh or reaction dies down."""
REPLAYED_RULE = """
replayed = a part this video's YouTube viewers rewatch far more than the rest (Most Replayed): the moment is
somewhere in that stretch, so find the line it turns on and build the clip around it."""
SPEAKERS_RULE = """
Each line starts with its speaker (A, B…), told apart by their voices: a strong moment is often an exchange
between two of them (a question and its answer, a joke and the laugh, a disagreement)."""
PEAK_REASON = "reaction peak"
LESSONS_RULE = ("\n\nHow this creator's posted clips did so far across views, likes, shares, saves, new followers "
                "and 3-second retention (a soft preference: prefer patterns that worked and avoid patterns that "
                "underperformed, while a clearly better moment still wins):\n")
PEAK_LEAD = 0.6
REFINE_BEFORE = 30.0
REFINE_AFTER = 15.0

RERANK_PROMPT = """You are the head editor of a viral clips channel. Your team proposed candidate clips from
the video "{title}" (spoken language: {language}). Compare them AGAINST EACH OTHER and pick the best {n}
for TikTok / Shorts / Reels: strongest first-2-second hook, standalone, complete payoff, emotion, quotability.
Avoid picking two clips that tell the same thing.

Prefer clips without risks (misquote, defamation, needs context, spoilers) unless clearly stronger.

You may improve each chosen clip's "hook" (max {max_words} words, native {text_language}, adds curiosity, honestly
paid off; keep it the same hook type) and "title" (max 70 chars, {text_language}, topic keyword early).

Return ONLY JSON: {{"clips": [{{"id": <id>, "score": <0-100>, "hook": "...", "title": "..."}}]}} best first."""


CLIPS_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"}, "end": {"type": "number"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "category": {"type": "string", "enum": list(playbook.MOMENT_CATEGORIES)},
                    "punchline_at": {"type": "number"},
                    "hook": {"type": "string"}, "hook_type": {"type": "string", "enum": list(playbook.HOOK_KEYS)},
                    "alt_hook": {"type": "string"}, "question": {"type": "string"}, "title": {"type": "string"},
                    "alt_title": {"type": "string"},
                    "description": {"type": "string"}, "topic": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "risks": {"type": "array", "items": {"type": "string", "enum": list(playbook.RISK_KEYS)}},
                    "reason": {"type": "string"},
                },
                "required": ["start", "end", "score", "category", "hook", "hook_type", "title", "description",
                             "hashtags", "risks", "reason"],
            },
        }
    },
    "required": ["clips"],
}
RERANK_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "score": {"type": "integer"}, "hook": {"type": "string"},
                       "title": {"type": "string"}},
        "required": ["id", "score", "hook", "title"]}}},
    "required": ["clips"],
}
POLISH_SCHEMA = {
    "type": "object",
    "properties": {"hooks": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "hook": {"type": "string"}},
        "required": ["id", "hook"]}}},
    "required": ["hooks"],
}


@dataclass
class Clip:
    start: float
    end: float
    score: float
    hook: str = ""
    title: str = ""
    alt_title: str = ""
    hashtags: list[str] = field(default_factory=list)
    reason: str = ""
    hook_type: str = ""
    alt_hook: str = ""
    question: str = ""
    description: str = ""
    topic: str = ""
    risks: list[str] = field(default_factory=list)
    category: str = ""
    hook_formula: str = ""
    punchline_at: float | None = None
    platform_texts: dict[str, str] = field(default_factory=dict)
    quote: str = ""
    yt_tags: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @classmethod
    def from_dict(cls, d: dict) -> "Clip":
        """Rebuild from to_dict() / clips.json (extra keys such as "duration" are ignored)."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 2)
        return d


def sentences(words: list[dict], max_len: float = 20.0) -> list[dict]:
    """Group words into sentences (also split overly long run-ons) -> [{start, end, text}]."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if ends_sentence(w["word"]) or cur[-1]["end"] - cur[0]["start"] > max_len:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [{"start": c[0]["start"], "end": c[-1]["end"], "text": " ".join(x["word"] for x in c)} for c in out]


HOST_QUESTIONS, HOST_ASKS, HOST_RATIO, HOST_SHARE = 10, 0.2, 2.0, 0.7


def respeak(fresh: list[dict], old: list[dict]) -> list[dict]:
    """Sentences of a second transcript given the speaker of the old sentence they overlap most."""
    if not any(s.get("speaker") for s in old):
        return fresh
    out, i = [], 0
    for s in fresh:
        while i + 1 < len(old) and old[i]["end"] <= s["start"]:
            i += 1
        near = [o for o in old[max(0, i - 1):i + 3] if o.get("speaker")]
        best = max(near, key=lambda o: min(o["end"], s["end"]) - max(o["start"], s["start"]), default=None)
        out.append({**s, "speaker": best["speaker"]} if best else s)
    return out


def host_of(sents: list[dict]) -> str:
    """The interviewer among the speakers: the one whose sentences are clearly more often questions than anybody
    else's; "" without speakers or when nobody stands out (a conversation, a panel)."""
    said: dict[str, list[bool]] = {}
    for s in sents:
        if s.get("speaker"):
            said.setdefault(s["speaker"], []).append(s["text"].rstrip().endswith("?"))
    if len(said) < 2:
        return ""
    rates = {who: sum(asked) / len(asked) for who, asked in said.items()}
    host = max(rates, key=rates.get)
    others = max(rate for who, rate in rates.items() if who != host)
    clear = sum(said[host]) >= HOST_QUESTIONS and rates[host] >= max(HOST_ASKS, HOST_RATIO * others)
    return host if clear else ""


def _mostly(who: str, c: Clip, sents: list[dict]) -> bool:
    """Whether `who` speaks at least HOST_SHARE of the speech in a clip."""
    spoken = [(s.get("speaker"), min(c.end, s["end"]) - max(c.start, s["start"])) for s in sents
              if s["start"] < c.end and s["end"] > c.start]
    total = sum(t for _, t in spoken)
    return bool(who) and total > 0 and sum(t for speaker, t in spoken if speaker == who) >= HOST_SHARE * total


def _windows(items: list[dict], window_sec: float, overlap_sec: float, cuts: list[float] = (),
             shift: float = 0.0) -> list[list[dict]]:
    """Overlapping windows of the transcript; a chapter start (`cuts`) in a window's second half ends it there, and the
    next window starts with that chapter, so a topic is read whole. `shift` (0-1) shortens the first window by that
    share, so every border after it falls that much of a window earlier than in the unshifted split."""
    if not items:
        return []
    total = items[-1]["end"]
    out, start = [], items[0]["start"]
    length = window_sec * (1.0 - shift)
    while start < total:
        end = start + length
        cut = max((t for t in cuts if start + length / 2 < t < end), default=None)
        end = cut or end
        win = [s for s in items if s["start"] >= start - 0.01 and s["start"] < end]
        if win:
            out.append(win)
        if end >= total:
            break
        start = end if cut else end - overlap_sec
        length = window_sec
    return out


def _format_window(win: list[dict], signals: Signals | None = None,
                   banter: list[tuple[float, float]] = ()) -> str:
    def line(s: dict) -> str:
        marks = [m for m in ((signals.tags(s["start"], s["end"]) if signals else ""),) if m]
        if any(a <= s["end"] and b >= s["start"] for a, b in banter):
            marks.append("banter")
        tags = ", ".join(marks)
        who = f"{s['speaker']}: " if s.get("speaker") else ""
        return f"[{s['start']:.2f}-{s['end']:.2f}] {who}{s['text']}" + (f"  ⟪{tags}⟫" if tags else "")
    return "\n".join(line(s) for s in win)


def _speaks(c: Clip, words: list[dict]) -> bool:
    return any(c.start - 0.05 <= w["start"] <= c.end for w in words)


def _peak_clips(signals: Signals, covered: list[Clip], min_len: float, max_len: float, duration: float,
                limit: int) -> list[Clip]:
    """Candidates around the strongest reactions that no transcript window proposed: the build-up first, then the
    reaction and a little after it."""
    length = max(min_len, min(max_len, 0.5 * (min_len + max_len)))
    out = []
    for peak in signals.peaks(limit):
        if any(c.start <= peak.time <= c.end for c in covered + out):
            continue
        start = max(0.0, peak.time - PEAK_LEAD * length)
        end = min(duration or peak.time + length, start + length)
        start = max(0.0, min(start, end - length))
        if end - start >= min_len * 0.6:
            out.append(Clip(start, end, round(45 + 45 * peak.strength, 1),
                            reason=f"{PEAK_REASON}: {signals.describe(start, end) or ', '.join(peak.kinds)}"))
    return out


def _snap(clip: Clip, words: list[dict], min_len: float, max_len: float,
          bounds: Boundaries | None = None) -> Clip | None:
    """Start the clip where a sentence starts and end it where the thought is complete (see boundaries), as near
    as possible to the picker's choice; a complete ending is worth a little more than the length limit."""
    if not words:
        return None
    bounds = bounds or Boundaries(words)
    i0 = bounds.start_near(clip.start)
    i1 = None if i0 is None else bounds.end_near(i0, clip.end, min_len, max_len)
    if i1 is None or bounds.duration(i0, i1) < min_len * 0.6:
        return None
    return _place(clip, words, i0, i1)


def _place(clip: Clip, words: list[dict], i0: int, i1: int) -> Clip:
    """Clip times from its first and last word."""
    clip.start, clip.end = start_time(words, i0), end_time(words, i1)
    return clip


def _heard(clip: Clip, words: list[dict]) -> list[tuple[str, float, float]]:
    return [(w["word"], w["start"], w["end"]) for w in words if clip.start - 1.0 <= w["start"] <= clip.end + 1.0]


def _overlap(a: Clip, b: Clip) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    return inter / max(1e-6, min(a.duration, b.duration))


def _heuristic(sents: list[dict], min_len: float, max_len: float, signals: Signals | None = None) -> list[Clip]:
    """No-LLM fallback: favour lively stretches (exclamations, questions, fast speech)."""
    target = (min_len + max_len) / 2
    cands = []
    for i, s in enumerate(sents):
        j, text = i, s["text"]
        while j + 1 < len(sents) and sents[j]["end"] - s["start"] < target:
            j += 1
            text += " " + sents[j]["text"]
        span = sents[j]["end"] - s["start"]
        if span < min_len:
            continue
        words = len(text.split())
        score = 40 + 6 * text.count("!") + 4 * text.count("?") + 8 * (words / span - 2.0)
        if signals:
            score += 8 * len(signals.kinds(s["start"], sents[j]["end"]))
        cands.append(Clip(s["start"], sents[j]["end"], round(min(95, max(5, score)), 1),
                          hook=" ".join(s["text"].split()[:7]), title=s["text"][:70],
                          reason="heuristic: lively speech"))
    return cands


def _clip_text(c: Clip, words: list[dict], limit: int = 700) -> str:
    text = " ".join(w["word"] for w in words if c.start - 0.05 <= w["start"] <= c.end)
    return text[:limit] + ("…" if len(text) > limit else "")


FINALISTS_EXTRA = 2


def _pool(cands: list[Clip], size: int, topics: Topics | None) -> list[Clip]:
    """The candidates that meet in the tournament: the best of each topic first, then the second best of each, and so
    on (the window scores of a long video crowd near the top, and one subject would fill the pool); by score alone
    without topics."""
    ranked = sorted(cands, key=lambda c: c.score, reverse=True)
    seen: dict[float, int] = {}
    place = {}
    for c in ranked:
        topic = topics.main(c.start, c.end) if topics else None
        key = topic.start if topic else 0.0
        place[id(c)] = seen[key] = seen.get(key, -1) + 1
    return sorted(ranked, key=lambda c: place[id(c)])[:size]


def _rerank(llm: LLM, cands: list[Clip], words: list[dict], n: int, title: str, language: str,
            text_language: str, signals: Signals | None = None, lessons: str = "", topics: Topics | None = None,
            cache: PickCache | None = None, video: Path | None = None) -> list[Clip]:
    """The best `n` of the candidates, first. Many candidates meet in a tournament of small groups (see
    tournament), each ranked twice in opposite orders, and the risk penalty lowers the strength it ends with; the
    best few are then read side by side once, which drops a moment that tells what an earlier pick told and may
    improve the hooks and titles. When the groups cannot be ranked the candidates keep their window scores."""
    def reactions(c: Clip) -> str:
        found = signals.describe(c.start, c.end) if signals else ""
        return f" | reactions: {found}" if found else ""

    def facts(c: Clip, visual: str = "") -> str:
        label = topics.label_of(c.start, c.end) if topics else ""
        cat = f" | type: {c.category}" if c.category else ""
        vis = f" | {visual}" if visual else ""
        return (f"{c.duration:.0f}s{cat} | hook{f' ({c.hook_type})' if c.hook_type else ''}: {c.hook}"
                f"{' | topic: ' + label if label else ''}"
                f"{' | risks: ' + ', '.join(c.risks) if c.risks else ''}{reactions(c)}{vis}\n"
                f"{_clip_text(c, words) or '(no speech)'}")

    pool = _pool(cands, max(tournament.MIN_POOL, tournament.POOL_PER_CLIP * n), topics)
    kept = {id(c) for c in pool}
    outside = [c for c in cands if id(c) not in kept]
    finalists = n + FINALISTS_EXTRA
    think = thinks("rerank")
    if len(pool) > finalists and group_compare():
        system = tournament.GROUP_PROMPT.format(title=title.replace('"', "'"), language=language)
        system += LESSONS_RULE + lessons if lessons else ""
        found = tournament.compare(llm, system, [facts(c) for c in pool], [c.start for c in pool],
                                   [c.score / 100 for c in pool], cache, thinks("compare"))
        if found:
            for c, strength in zip(pool, found):
                c.score = playbook.adjusted_score(strength, c.risks)
            pool.sort(key=lambda c: c.score, reverse=True)
    ordered = pool + outside
    shortlist = pool[:finalists]
    seen = (vision.inspect_clips(video, [(c.start, c.end) for c in shortlist], title)
            if video is not None and vision.model() else {})
    lines = [f"id={i} | score so far {c.score:.0f} | {facts(c, seen[i].mark() if i in seen else '')}"
             for i, c in enumerate(shortlist)]
    try:
        prompt = RERANK_PROMPT.format(title=title.replace('"', "'"), language=language, text_language=text_language,
                                      n=n, max_words=playbook.HOOK_MAX_WORDS) + (LESSONS_RULE + lessons if lessons else "")
        reply = llm.chat_json(prompt, "\n\n".join(lines), think=think, schema=RERANK_SCHEMA)
    except ClippyError as exc:
        log(f"[hook] re-ranking skipped: {exc}")
        return ordered
    picked: list[Clip] = []
    for item in reply.get("clips", []) if isinstance(reply, dict) else []:
        try:
            c = shortlist[int(item["id"])]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        if c in picked:
            continue
        if "score" in item:
            c.score = playbook.adjusted_score(float(item["score"]), c.risks)
        c.hook = playbook.tidy_hook(str(item.get("hook") or c.hook))
        c.title = str(item.get("title") or c.title).strip()
        picked.append(c)
    if not picked:
        return ordered
    return picked + [c for c in ordered if c not in picked]


ENDINGS_PROMPT = """You choose where short video clips END ({language}). For each clip you get the text around its end
with letters in brackets right after the words where the clip could end, and after "NEXT:" what is said after the
last of them. The letters carry no order.
The right end is where the clip's thought is complete: the punchline, the conclusion, the answer, the end of the
story, rant or argument, with the reaction that belongs to it (a laugh, "no way", the answer to a question the clip
asked). A bad end stops while the same topic still goes on (a set-up, a list that goes on, a promise or a question
that the next sentences answer), stops on a host's question, adds the first words of a new topic, or is a sign-off
(thanks, "follow me", "that's it", goodbye). When several ends are complete, take the one that holds the whole payoff
and its reaction but nothing of the next topic. The length does not matter here: never end a topic early to keep a
clip short.
For each clip answer "best": the letter of the end where the thought is complete (an empty string when none is),
and "ok": the other letters that would also be a complete end (none when only one is).
Return ONLY JSON: {{"clips": [{{"id": <id>, "best": "<letter>", "ok": ["<letter>"]}}]}}"""

STARTS_PROMPT = """You check where short video clips START. For each clip you get the sentences said right BEFORE
it, numbered backwards from the clip ([-1] is the one just before it), then its first sentences after "CLIP:"
({language}).
A good start opens the clip's topic: a new viewer knows what is being talked about. A bad start drops into the
middle of a story, a rant, an argument or an answer whose beginning is in the sentences before, or it opens on
filler or on the end of the previous topic.
For each clip answer:
- "ok": the clip starts where its topic starts;
- "extend" with "sentences" 1 to {max_steps}: the topic starts that many sentences earlier ([-1] = 1);
- "trim" with "sentences" 1 or 2: the clip's first sentence(s) are filler or still the previous topic.
Return ONLY JSON: {{"clips": [{{"id": <id>, "verdict": "ok" | "extend" | "trim", "sentences": 1}}]}}"""
MAX_STEPS, CHECK_ROUNDS, HEAD_WORDS = 4, 2, 40
OVERLAP = 0.15

EDGES_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"},
                                         "verdict": {"type": "string", "enum": ["ok", "extend", "trim"]},
                                         "sentences": {"type": "integer"}},
        "required": ["id", "verdict"]}}},
    "required": ["clips"],
}
ENDINGS_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "best": {"type": "string"},
                                         "ok": {"type": "array", "items": {"type": "string"}}},
        "required": ["id", "best", "ok"]}}},
    "required": ["clips"],
}
TAIL_WORDS, NEXT_WORDS = 45, 40
LETTERS = "CAB"


def _words_text(words: list[dict]) -> str:
    return " ".join(w["word"] for w in words)


def _ask_windows(llm: LLM, system: str, wins: list[list[dict]], cache: PickCache | None,
                 signals: Signals | None = None, span: tuple[float, float] = (0.0, 0.8),
                 banter: list[tuple[float, float]] = ()) -> tuple[list[Clip], bool]:
    """Every window's candidates in window order, and whether all of them came from the cache. The windows the cache
    does not hold are asked `llm.parallel` at a time, under one hold of the GPU for all of them."""
    texts = ["TRANSCRIPT:\n" + _format_window(win, signals, banter) for win in wins]
    replies, cached = ask_cached(
        llm, system, texts, cache, thinks("windows"), CLIPS_SCHEMA, span,
        note=lambda n: f"window {n + 1}/{len(wins)}  ({fmt_ts(wins[n][0]['start'])}-{fmt_ts(wins[n][-1]['end'])})")
    raw = []
    for reply in replies:
        for c in reply.get("clips", []) if isinstance(reply, dict) else []:
            clip = parse_clip(c)
            if clip and clip.end > clip.start:
                raw.append(clip)
    return raw, cached


SAME_MOMENT, AGREE_BONUS = 0.5, 5.0
WINDOW_SPLITS, SPLIT_MIN_WINDOWS = 1, 2


def _merge_passes(first: list[Clip], second: list[Clip]) -> list[Clip]:
    """The candidates of two window splits as one list: a moment both found (an overlap of at least half of the
    shorter one) is one candidate, with the better-scored one's span and texts, the mean of the two scores and a few
    points for the agreement; the others stay as they are."""
    pairs = sorted(((_overlap(a, b), i, j) for i, a in enumerate(first) for j, b in enumerate(second)), reverse=True)
    used_a, used_b, merged = set(), set(), []
    for share, i, j in pairs:
        if share < SAME_MOMENT:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j)
        best = max(first[i], second[j], key=lambda c: c.score)
        best.score = round(min(100.0, (first[i].score + second[j].score) / 2 + AGREE_BONUS), 1)
        merged.append(best)
    return merged + [c for i, c in enumerate(first) if i not in used_a] + [c for j, c in enumerate(second)
                                                                          if j not in used_b]


def _read_windows(llm: LLM, system: str, sents: list[dict], cache: PickCache | None, signals: Signals | None,
                  window_sec: float, overlap_sec: float, cuts: list[float], splits: int,
                  span: tuple[float, float], banter: list[tuple[float, float]] = ()) -> tuple[list[Clip], bool]:
    """The window pass, once per split: the second split's borders lie half a window away from the first's, so a
    moment the first one cuts in two sits whole in the other one, and what both find counts for more. A transcript
    of one window is read once."""
    splits = splits if len(_windows(sents, window_sec, overlap_sec, cuts)) >= SPLIT_MIN_WINDOWS else 1
    found, cached = [], True
    for k in range(splits):
        wins = _windows(sents, window_sec, overlap_sec, cuts, shift=k / splits)
        lo, hi = span[0] + (span[1] - span[0]) * k / splits, span[0] + (span[1] - span[0]) * (k + 1) / splits
        clips, hit = _ask_windows(llm, system, wins, cache, signals, (lo, hi), banter)
        found.append(clips)
        cached = cached and hit
    merged = found[0]
    for later in found[1:]:
        merged = _merge_passes(merged, later)
    return merged, cached


def _fresh(raw: list[Clip], words: list[dict], min_len: float, max_len: float, exclude,
           bounds: Boundaries | None = None, screen: content.Screen | None = None,
           topics: Topics | None = None) -> list[Clip]:
    """Candidates snapped to whole thoughts and kept inside one topic, best first, overlapping neither each other nor
    existing clips. One that `screen` refuses goes first, so it never pushes out a good one it overlaps."""
    bounds = bounds or Boundaries(words)

    def place(c: Clip) -> Clip | None:
        clip = _snap(Clip(**asdict(c)), words, min_len, max_len, bounds)
        if clip is not None and topics:
            clip = topics.confine(clip, bounds, min_len, max_len)
        return clip or (Clip(**asdict(c)) if c.reason.startswith(PEAK_REASON) else None)

    snapped = [c for c in map(place, raw) if c]
    if screen is not None:
        snapped = [c for c in snapped if not screen.refused(c.start, c.end)]
    snapped.sort(key=lambda c: c.score, reverse=True)
    unique: list[Clip] = []
    for c in snapped:
        if all(_overlap(c, o) < OVERLAP for o in unique) and all(_overlap(c, o) < OVERLAP for o in exclude):
            unique.append(c)
    return unique


@dataclass(frozen=True)
class EdgeVerdict:
    """One clip's answer from the start check: move the start ("extend" outward, "trim" inward) by whole sentences."""

    clip: int
    move: str
    sentences: int = 1


def _clip_span(bounds: Boundaries, c: Clip) -> tuple[int, int] | None:
    """First and last word of a clip, or None when no word falls inside it."""
    i0, i1 = bounds.index_at_start(c.start - 0.01), bounds.index_at_end(c.end)
    return (i0, i1) if i0 is not None and i1 is not None and i1 >= i0 else None


def _edge_verdicts(llm: LLM, prompt: str, lines: dict[int, str], what: str) -> list[EdgeVerdict]:
    """Asks an edge check about the clips described in `lines` (by clip index) and keeps only the well-formed moves;
    a broken or missing answer changes nothing."""
    if not lines:
        return []
    try:
        reply = llm.chat_json(prompt, "\n\n".join(lines.values()), think=False, schema=EDGES_SCHEMA)
    except Exception as exc:
        log(f"[hook] {what} check skipped: {exc}")
        return []
    verdicts = []
    for item in reply.get("clips", []) if isinstance(reply, dict) else []:
        try:
            k, move = int(item["id"]), str(item["verdict"])
            sentences = int(item.get("sentences") or 1)
        except (KeyError, ValueError, TypeError):
            continue
        if k in lines and move in ("extend", "trim"):
            verdicts.append(EdgeVerdict(k, move, max(1, min(MAX_STEPS, sentences))))
    return verdicts


TOUCH = 1.0


def _touches(a: Clip, b: Clip) -> bool:
    return a.start < b.end + TOUCH and b.start < a.end + TOUCH


def join_touching(clips: list[Clip], max_len: float, last=lambda clip: False, strict: bool = False) -> list[Clip]:
    """Two picked clips that overlap or run straight into each other hold one thought cut in two: one clip of both
    when that still fits the length (with the stronger one's texts), else only the stronger one. A clip that comes
    `last` (the host's question next to the guest's answer) is the weaker one whatever its score."""
    kept = sorted(clips, key=lambda c: c.start)
    k = 0
    while k + 1 < len(kept):
        a, b = kept[k], kept[k + 1]
        if b.start >= a.end + TOUCH:
            k += 1
            continue
        strong, weak = (a, b) if (not last(a), a.score) >= (not last(b), b.score) else (b, a)
        if max(a.end, b.end) - a.start <= ceiling(max_len, strict):
            strong.start, strong.end = a.start, max(a.end, b.end)
            log(f"[hook] one thought in two clips: joined ({strong.start:.1f} s -> {strong.end:.1f} s)")
        else:
            log(f"[hook] one thought in two clips: kept the stronger ({strong.start:.1f} s)")
        kept.remove(weak)
    order = {id(c): n for n, c in enumerate(clips)}
    return sorted(kept, key=lambda c: order[id(c)])


def _collides(moved: Clip, clip: Clip, others: list[Clip]) -> bool:
    return any(o is not clip and _overlap(moved, o) >= OVERLAP for o in others)


def _check_starts(llm: LLM, clips: list[Clip], words: list[dict], bounds: Boundaries, min_len: float,
                  max_len: float, language: str, neighbours: list[Clip] | None = None) -> None:
    """Each clip starts where its topic starts: a start may move back over whole sentences when the story or rant
    began before it (as long as the clip stays within the length limit and off the other clips), or forward over
    filler, never into the middle of a sentence."""
    spans, lines = {}, {}
    for k, c in enumerate(clips):
        span = _clip_span(bounds, c)
        if span is None:
            continue
        i0 = span[0]
        before = [i for i in bounds.open_at if i < i0][-MAX_STEPS:]
        spans[k] = (*span, before)
        units = [f"[{n - len(before)}] {_words_text(words[s:e])}"
                 for n, (s, e) in enumerate(zip(before, before[1:] + [i0]))]
        lines[k] = (f"id={k}\nBEFORE:\n" + ("\n".join(units) or "(the video starts here)") +
                    f"\nCLIP: {_words_text(words[i0:i0 + HEAD_WORDS])}")
    prompt = STARTS_PROMPT.format(language=language, max_steps=MAX_STEPS)
    for v in _edge_verdicts(llm, prompt, lines, "start"):
        clip, (i0, i1, before) = clips[v.clip], spans[v.clip]
        if v.move == "extend":
            fits = [i for i in before[-v.sentences:] if bounds.duration(i, i1) <= bounds.reach(max_len)]
            target = fits[0] if fits else None
        else:
            later = [i for i in bounds.open_at if i0 < i <= i1 and bounds.duration(i, i1) >= min_len]
            steps = min(v.sentences, 2)
            target = later[steps - 1] if len(later) >= steps else None
        if target is None or target == i0:
            continue
        if v.move == "extend" and _collides(Clip(start_time(words, target), clip.end, clip.score), clip, neighbours or clips):
            log(f"[hook] start kept: moving it back would run into another clip ({clip.start:.1f} s)")
            continue
        was = clip.start
        _place(clip, words, target, i1)
        log(f"[hook] start fixed: {v.move} ({was:.1f} s -> {clip.start:.1f} s)")


def _marked(words: list[dict], first: int, marks: dict[int, str], last: int) -> str:
    """Words `first`..`last` as text with " [X]" after each word that is a candidate end (`marks`: word -> letter)."""
    return " ".join(w["word"] + (f" [{marks[i]}]" if i in marks else "")
                    for i, w in enumerate(words[first:last + 1], first))


def _asked_ends(llm: LLM, words: list[dict], options: dict[int, list[int]], first: dict[int, int], language: str,
                swapped: bool) -> dict[int, tuple[int | None, set[int]]]:
    """One ending-choice call for every clip in `options` (clip index: candidate end words in time order), numbering
    the letters C, A, B (the order is no hint: a model leans on the first or the "A") or, swapped, the same letters
    the other way round. Per clip the word picked as the right end (None: none, or an unknown
    letter) and every word the answer accepts; a broken or missing answer leaves the clip out."""
    if not options:
        return {}
    marks = {k: {j: (LETTERS[:len(found)][::-1] if swapped else LETTERS)[n] for n, j in enumerate(found)}
             for k, found in options.items()}
    lines = {k: (f"id={k}\n{_marked(words, first[k], marks[k], found[-1])}\nNEXT: "
                 f"{_words_text(words[found[-1] + 1:found[-1] + 1 + NEXT_WORDS]) or '(the video ends)'}")
             for k, found in options.items()}
    try:
        reply = llm.chat_json(ENDINGS_PROMPT.format(language=language), "\n\n".join(lines.values()), think=False,
                              schema=ENDINGS_SCHEMA)
    except Exception as exc:
        log(f"[hook] ending check skipped: {exc}")
        return {}
    asked = {}
    for item in reply.get("clips", []) if isinstance(reply, dict) else []:
        try:
            k, best = int(item["id"]), str(item["best"]).strip().upper()[:1]
            accepted = {str(n).strip().upper()[:1] for n in item.get("ok") or ()} | {best}
        except (KeyError, ValueError, TypeError):
            continue
        if k in lines:
            word = {n: j for j, n in marks[k].items()}
            asked[k] = (word.get(best), {word[n] for n in accepted if n in word})
    return asked


def _turn_ends(sents: list[dict]) -> list[float]:
    """The times where one speaker's sentence is followed by another voice."""
    return [a["end"] for a, b in zip(sents, sents[1:])
            if a.get("speaker") and b.get("speaker") and a["speaker"] != b["speaker"]]


def _check_endings(llm: LLM, clips: list[Clip], words: list[dict], bounds: Boundaries, min_len: float,
                   max_len: float, language: str, neighbours: list[Clip] | None = None,
                   floors: dict[int, float] | None = None, turns: list[float] = ()) -> list[Clip]:
    """The picker's last word on each ending, a choice and not a yes or no: up to three complete ends (the present
    one, the next sentence end, the end of the speaker's turn or the next long pause, the one before) are put to
    the model twice with the numbers swapped. Both runs choosing the same end moves it there; when they differ, the
    end both accept stays or is taken (never a question), else the clip keeps its end. An end on a question gives
    way to the next candidate that is not one: its answer follows. A sign-off line at the end goes first, without
    the model. `floors` (by id of the clip) are ends an earlier round already found part of the moment: a later round
    may go on from there, never back. Returns the clips whose end moved later, which may still need more."""
    spans, options = {}, {}
    for k, c in enumerate(clips):
        if not (span := _clip_span(bounds, c)):
            continue
        i0, i1 = span
        trimmed = bounds.without_sign_off(i0, i1, 0.6 * min_len)
        if trimmed != i1 and end_time(words, trimmed) >= (floors or {}).get(id(c), 0.0) - 0.01:
            was = c.end
            _place(c, words, i0, trimmed)
            log(f"[hook] end fixed: sign-off cut ({was:.1f} s -> {c.end:.1f} s)")
            i1 = trimmed
        spans[k] = (i0, i1)
        found = bounds.end_candidates(i0, i1, min_len, max_len, turns)
        if len(found) > 1:
            options[k] = found
    first = {k: max(spans[k][0], found[0] - TAIL_WORDS // 2) for k, found in options.items()}
    runs = [_asked_ends(llm, words, options, first, language, swapped) for swapped in (False, True)]
    extended: list[Clip] = []
    for k in options:
        if k not in runs[0] or k not in runs[1]:
            continue
        (best_a, ok_a), (best_b, ok_b) = runs[0][k], runs[1][k]
        i0, i1 = spans[k]
        shared = {j for j in ok_a & ok_b if not bounds.asks(j)}
        if best_a is not None and best_a == best_b:
            target = best_a
        elif shared:
            target = i1 if i1 in shared else min(shared, key=lambda j: abs(j - i1))
        else:
            target = i1
        if bounds.asks(target):
            target = next((j for j in options[k] if j > target and not bounds.asks(j)), target)
        clip = clips[k]
        if target == i1 or bounds.duration(i0, target) < 0.6 * min_len:
            continue
        if target < i1 and end_time(words, target) < (floors or {}).get(id(clip), 0.0) - 0.01:
            log(f"[hook] end kept: an earlier check found the moment goes on to {clip.end:.1f} s")
            continue
        if target > i1 and _collides(Clip(clip.start, end_time(words, target), clip.score), clip, neighbours or clips):
            log(f"[hook] end kept: extending would run into another clip ({clip.end:.1f} s)")
            continue
        was = clip.end
        _place(clip, words, i0, target)
        log(f"[hook] end chosen: {'later' if target > i1 else 'earlier'} ({was:.1f} s -> {clip.end:.1f} s)")
        if target > i1:
            extended.append(clip)
    return extended


def _leave_out(screen: content.Screen, llm: LLM, clips: list[Clip], language: str) -> list[Clip]:
    """The clips without an unwanted topic, as the LLM judges them by everything that is said in them."""
    found = screen.unwanted(llm, {k: (c.start, c.end) for k, c in enumerate(clips)}, language)
    for k, topics in found.items():
        log(f"[hook] left out ({', '.join(topics)}): {fmt_ts(clips[k].start)}-{fmt_ts(clips[k].end)}")
    return [c for k, c in enumerate(clips) if k not in found]


def _undo_unwanted(screen: content.Screen, llm: LLM, clips: list[Clip], checked: dict[int, tuple[float, float]],
                   language: str) -> None:
    """A clip whose moved start or end took in something unwanted goes back to the span that was checked."""
    moved = {k: c for k, c in enumerate(clips) if checked.get(id(c), (c.start, c.end)) != (c.start, c.end)}
    bad = {k for k, c in moved.items() if screen.refused(c.start, c.end)}
    bad |= set(screen.unwanted(llm, {k: (c.start, c.end) for k, c in moved.items() if k not in bad}, language))
    for k in sorted(bad):
        clips[k].start, clips[k].end = checked[id(clips[k])]
        log(f"[hook] edges moved back: the longer clip had something unwanted ({fmt_ts(clips[k].start)})")


TEXTS_PROMPT = """You are a native {text_language} social media editor. Write the post texts of short clips cut
from the video "{title}". Each clip comes with what is said in it. For every clip:
{title_rule}
{alt_title_rule}
{description_rule}
{question_rule}
{topic_rule}
Write them in {text_language}, specific to that clip's own moment (never the video's title again).
{language_rule}
A clip with little or no speech comes with its REACTIONS (a loud moment, laughter, action on screen, a chat burst and
what the chat wrote): write from those and the video title what happens in it.
{dash_rule}
Return ONLY JSON: {{"clips": [{{"id": <id>, "title": "...", "alt_title": "...", "description": "...", "question": "...",
"topic": "..."}}]}}"""

TEXTS_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "title": {"type": "string"},
                                         "alt_title": {"type": "string"},
                                         "description": {"type": "string"}, "question": {"type": "string"},
                                         "topic": {"type": "string"}},
        "required": ["id", "title", "alt_title", "description", "question", "topic"]}}},
    "required": ["clips"],
}


def write_texts(llm: LLM, clips: list[Clip], words: list[dict], title: str, text_language: str,
                signals: Signals | None = None, check: bool = True, lessons: str = "") -> int:
    """New title and description for clips that already exist (made before these texts, or to try other ones), or
    for moments picked by their reactions, checked against what the clips say (`check`; the picker checks every
    clip's texts once at the end instead). Returns how many clips got new texts."""
    def about(c: Clip) -> str:
        found = signals.describe(c.start, c.end) if signals else ""
        return (_clip_text(c, words) or "(no speech)") + (f"\nREACTIONS: {found}" if found else "")

    changed = 0
    if lessons or any(_speaks(c, words) for c in clips):
        changed = packaging.package_clips(llm, clips, words, title, text_language, signals, lessons)
    if not changed:
        lines = [f"id={i} | {c.duration:.0f}s\n{about(c)}" for i, c in enumerate(clips)]
        prompt = TEXTS_PROMPT.format(text_language=text_language, title=title.replace('"', "'"),
                                     title_rule=playbook.TITLE_RULE, description_rule=playbook.DESCRIPTION_RULE,
                                     dash_rule=playbook.DASH_RULE, question_rule=playbook.QUESTION_RULE,
                                     topic_rule=playbook.TOPIC_RULE, alt_title_rule=playbook.ALT_TITLE_RULE,
                                     language_rule=playbook.HUNGARIAN_RULE if text_language == "Hungarian" else "")
        reply = llm.chat_json(prompt, "\n\n".join(lines), think=thinks("rerank"), schema=TEXTS_SCHEMA)
        for item in reply.get("clips", []) if isinstance(reply, dict) else []:
            try:
                c = clips[int(item["id"])]
                new_title, new_description = post_clean(str(item["title"]))[:100], post_clean(str(item["description"]))
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if new_title:
                c.title, c.description = new_title, new_description[:300]
                c.question = post_clean(str(item.get("question") or c.question))[:160]
                c.topic = post_clean(str(item.get("topic") or c.topic))[:40]
                c.alt_title = post_clean(str(item.get("alt_title") or c.alt_title))[:100]
                changed += 1
    one_topic(clips)
    if check and changed:
        claims.check_claims(
            llm, clips, words, title, text_language,
            rewriter=lambda speech, flagged: packaging.rewrite_flagged(llm, speech, title, text_language, flagged),
        )
    if text_language == "Hungarian" and changed:
        proofread(llm, clips, text_language)
    return changed


def one_topic(clips: list[Clip]) -> None:
    """Every clip of a video follows for the same subject: the shortest one the model named (the video's subject
    rather than one clip's detail, e.g. "GTA 6" over "GTA 6 character design")."""
    topics = [c.topic for c in clips if c.topic]
    if topics:
        common = min(topics, key=lambda t: (len(t.split()), len(t)))
        for c in clips:
            c.topic = common


def text_language_name(code: str | None, spoken: str | None) -> str:
    return LANG_NAMES.get(code or "", LANG_NAMES.get(spoken or "", spoken or "English"))


PROOFREAD_PROMPT = """You are a native Hungarian copy editor for a Hungarian creator's short videos. Proofread every
text: fix spelling, accents (ő, ű), grammar, agreement and punctuation, and rewrite anything that sounds translated
from English into natural spoken Hungarian. Keep the meaning, the names and the length (never longer); no emojis.
Titles in sentence case. Hungarian quotation marks („…”). No em or en dashes.
Return ONLY JSON: {"texts": [{"id": <id>, "text": "..."}]} with every id, unchanged texts included."""
PROOFREAD_SCHEMA = {
    "type": "object",
    "properties": {"texts": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["id", "text"]}}},
    "required": ["texts"],
}
PROOFREAD_FIELDS = ("title", "alt_title", "description", "question", "hook", "alt_hook")


def proofread(llm: LLM, clips: list[Clip], language: str) -> int:
    """One pass of a native editor over every Hungarian text of the clips; returns how many texts changed."""
    texts = [(c, f) for c in clips for f in PROOFREAD_FIELDS if getattr(c, f)]
    if not texts:
        return 0
    user = "\n".join(f"id={i} ({field}): {getattr(c, field)}" for i, (c, field) in enumerate(texts))
    try:
        reply = llm.chat_json(PROOFREAD_PROMPT, user, think=False, schema=PROOFREAD_SCHEMA)
    except Exception as exc:
        log(f"[hook] proofreading skipped: {exc}")
        return 0
    changed = 0
    for item in reply.get("texts", []) if isinstance(reply, dict) else []:
        try:
            c, field = texts[int(item["id"])]
            new = post_clean(str(item["text"]), language)
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        old = getattr(c, field)
        if new and new != old and len(new) <= int(1.3 * len(old)) + 10:
            setattr(c, field, new)
            changed += 1
    if changed:
        log(f"[hook] Hungarian proofreading: {changed} text(s) improved")
    return changed


POLISH_PROMPT = """You are a copy editor for viral short-form video hooks in {language}.
Rewrite each hook to at most {max_words} words (ideally 4-6), keeping its exact meaning and names.
Punchy, natural, grammatical {language}, creates curiosity, no clickbait lies, no emojis, no hashtags,
no "Name:" prefix.
Return ONLY JSON: {{"hooks": [{{"id": <id>, "hook": "..."}}]}}"""


def _polish_hooks(llm: LLM, clips: list[Clip], language: str, max_words: int = playbook.HOOK_MAX_WORDS,
                  max_chars: int = 46) -> None:
    """LLMs ignore length limits; overlays longer than ~7 words are not read in 3 seconds. Tighten them."""
    texts = [(c, attr) for c in clips for attr in ("hook", "alt_hook") if getattr(c, attr)]
    long_ones = [(i, c, attr) for i, (c, attr) in enumerate(texts)
                 if len(getattr(c, attr).split()) > max_words or len(getattr(c, attr)) > max_chars]
    if not long_ones:
        return
    user = "\n".join(f'id={i}: "{getattr(c, attr)}"' for i, c, attr in long_ones)
    try:
        reply = llm.chat_json(POLISH_PROMPT.format(language=language, max_words=max_words), user, schema=POLISH_SCHEMA)
    except ClippyError as exc:
        log(f"[hook] shortening skipped: {exc}")
        return
    for item in reply.get("hooks", []) if isinstance(reply, dict) else []:
        try:
            i, hook = int(item["id"]), post_clean(str(item["hook"]))
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= i < len(texts) and hook and len(hook.split()) <= max_words + 2:
            c, attr = texts[i]
            log(f"[hook] shortened: {getattr(c, attr)!r} -> {hook!r}")
            setattr(c, attr, hook)


def parse_clip(c: dict) -> Clip | None:
    """One clip from the LLM's JSON; unknown hook types and risks are dropped, risks lower the score."""
    try:
        risks = playbook.known_risks(c.get("risks") if isinstance(c.get("risks"), list) else ())
        punch_raw = c.get("punchline_at")
        punchline_at = float(punch_raw) if isinstance(punch_raw, (int, float)) else None
        if punchline_at is not None and not (float(c["start"]) <= punchline_at <= float(c["end"])):
            punchline_at = None
        clip = Clip(
            start=float(c["start"]), end=float(c["end"]),
            score=playbook.adjusted_score(float(c.get("score", 50)), risks),
            hook=playbook.tidy_hook(str(c.get("hook", ""))), title=str(c.get("title", "")).strip(),
            alt_title=str(c.get("alt_title", "")).strip()[:100],
            hashtags=[str(h) for h in c.get("hashtags", [])][:5], reason=str(c.get("reason", "")).strip(),
            hook_type=playbook.known_hook_type(c.get("hook_type")),
            alt_hook=playbook.tidy_hook(str(c.get("alt_hook", ""))),
            question=str(c.get("question", "")).strip(), risks=risks,
            description=str(c.get("description", "")).strip()[:300], topic=str(c.get("topic", "")).strip()[:40],
            category=playbook.known_category(c.get("category")),
            hook_formula=str(c.get("hook_formula", "")).strip().lower(),
            punchline_at=punchline_at,
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if clip.alt_hook.casefold() == clip.hook.casefold():
        clip.alt_hook = ""
    if not clip.alt_title or clip.alt_title.casefold() == clip.title.casefold():
        clip.alt_title = clip.alt_hook if clip.alt_hook.casefold() != clip.title.casefold() else ""
    return clip


@dataclass(frozen=True)
class PickCache:
    """The picker's answer for one question (a transcript window, a stretch of topics, a group of candidates), kept
    per video (data/cache/picks/<video>.<key>.json). The same text, prompt and model give the same answer, so "more
    clips" reads instead of asking the LLM again; a new model, prompt, wish or transcript is a new key."""

    folder: Path
    stem: str

    def _path(self, llm: LLM, system: str, text: str, think: bool) -> Path:
        mode = "" if think else "\nno reasoning"
        key = hashlib.sha256(f"{llm.describe()}{mode}\n{system}\n{text}".encode("utf-8")).hexdigest()[:24]
        return self.folder / f"{self.stem}.{key}.json"

    def get(self, llm: LLM, system: str, text: str, think: bool) -> dict | None:
        """The window's earlier reply, or None."""
        try:
            reply = json.loads(self._path(llm, system, text, think).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return reply if isinstance(reply, dict) else None

    def put(self, llm: LLM, system: str, text: str, think: bool, reply) -> None:
        """Only an answer that holds something is kept: an empty list is more often a failure than a verdict."""
        if isinstance(reply, dict) and any(isinstance(v, list) and v for v in reply.values()):
            write_json(self._path(llm, system, text, think), reply)


def _avoiding(exclude) -> str:
    spans = ", ".join(f"{fmt_ts(c.start)}-{fmt_ts(c.end)}" for c in exclude)
    return (f"\n\nThese moments are already clips; pick DIFFERENT moments that do not overlap them: {spans}"
            if spans else "")


def pick_setting(name: str, default: str) -> str:
    return os.environ.get(f"CLIPPY_PICK_{name}", "").strip().lower() or default


def window_splits() -> int:
    """How many window splits the picker reads (CLIPPY_PICK_SPLITS, 1 to 3, default 1): each further split shifts the
    windows' borders, and the candidates the splits find together count for more."""
    try:
        return max(1, min(3, int(pick_setting("SPLITS", str(WINDOW_SPLITS)))))
    except ValueError:
        return WINDOW_SPLITS


def _on(value: str) -> bool:
    return value not in ("0", "off", "no", "false")


def topic_borders() -> bool:
    """Whether the picker finds topic borders and keeps clips inside one topic (CLIPPY_PICK_TOPICS=on; off by default:
    measured on five podcasts it found no more of the creator's own picks and made picking slower)."""
    return _on(pick_setting("TOPICS", "off"))


def group_compare() -> bool:
    """Whether the candidates meet in the tournament of small groups before the final list (CLIPPY_PICK_COMPARE=on;
    off by default for the same reason: steadier in one test, but no better picks and about a minute more)."""
    return _on(pick_setting("COMPARE", "off"))


def find_highlights(transcript: dict, llm: LLM, max_clips: int = 5, min_len: float = 20,
                    max_len: float = 60, window_sec: float = 480, overlap_sec: float = 60,
                    title: str = "", exclude: list[Clip] | tuple = (), instructions: str = "",
                    text_language: str | None = None, cache: PickCache | None = None,
                    signals: Signals | None = None, lessons: str = "", speakers=None,
                    chapters: list[dict] = (), avoid: tuple[str, ...] = (), splits: int | None = None,
                    borders: bool | None = None, refine=None, smart_llm: LLM | None = None,
                    video: Path | None = None, on_polish=None, strict_len: bool = False) -> list[Clip]:
    """`exclude`: clips that already exist (new picks must not overlap them).
    `instructions`: free-text wishes from the user ("the funniest parts", "only the parts about music"…).
    `cache`: earlier window answers for this video; when they no longer hold enough new moments, the windows are
    asked again, told which moments are taken.
    `signals`: the video's reactions (sound, picture, chat); they mark lines for the picker and add candidates.
    `lessons`: how the creator's posted clips did; they weigh in when the candidates are compared, not in the windows,
    so a new lesson keeps the cached window answers.
    `chapters`: the video's own chapters (start_time); the transcript windows break where they start.
    `avoid`: topics no clip may contain (content.AVOIDABLE), on top of those `instructions` says to leave out.
    `splits`: how many window splits are read and merged (default `window_splits()`); `borders`: whether topic borders
    are found and kept (default `topic_borders()`).
    `strict_len`: `max_len` is a ceiling the user stated: no clip passes it (else one may run a little past it to finish
    its thought).
    `refine`: called with the stretches around the chosen clips once they are chosen, it may return better words
    (a second, more careful transcript of them); their starts, ends and texts are then settled on those."""
    words = [w for s in transcript["segments"] for w in s["words"]]
    signals = signals if signals is not None and signals.peaks(1) else None
    if not words and signals is None:
        raise ClippyError(key="error.empty_transcript")
    sents = sentences(words)
    turns = speakers(sents) if speakers else []
    if len(set(t for t in turns if t)) >= 2:
        sents = [{**s, "speaker": t} for s, t in zip(sents, turns)]
    banter = banter_spans(sents)
    smart = smart_llm or llm
    language = LANG_NAMES.get(transcript.get("language") or "", transcript.get("language") or "the transcript's")
    text_language = LANG_NAMES.get(text_language or "", language)

    avoid = content.wanted(avoid, instructions)
    screen = content.Screen(words, avoid)
    if avoid:
        log(f"[hook] leaving out: {', '.join(avoid)}")
    per_window = max(2, min(5, max_clips))
    raw: list[Clip] = []
    topics = Topics()
    if llm.backend == "none":
        raw = _heuristic(sents, min_len, max_len, signals)
    else:
        system = SYSTEM_PROMPT.format(rubric=playbook.selection_rules(int(min_len), int(max_len)),
                                      writing=playbook.writing_rules(text_language), per_window=per_window,
                                      title=title.replace('"', "'"), language=language, text_language=text_language)
        if any(s.get("speaker") for s in sents):
            system += "\n" + SPEAKERS_RULE
        if signals is not None or banter:
            system += "\n" + SIGNALS_RULE + (REPLAYED_RULE if signals is not None and signals.has("replayed") else "")
        if instructions.strip():
            system += ("\n\nThe channel owner's specific wishes for THIS selection (follow them, they override "
                       f"the generic preferences above):\n{instructions.strip()}")
        system += content.rule(avoid)
        cuts = [float(c["start_time"]) for c in chapters]
        splits = window_splits() if splits is None else max(1, splits)
        if topic_borders() if borders is None else borders:
            topics = find_topics(llm, sents, title, language, cache, span=(0.0, 0.1))
        span = (0.1, 0.8) if topics else (0.0, 0.8)
        raw, cached = _read_windows(llm, system, sents, cache, signals, window_sec, overlap_sec, cuts, splits, span,
                                    banter)
        if exclude and cached and len(_fresh(raw, words, min_len, max_len, exclude, screen=screen,
                                             topics=topics)) < max_clips:
            log("[hook] the earlier picks are used up: asking for new moments")
            raw += _read_windows(llm, system + _avoiding(exclude), sents, cache, signals, window_sec, overlap_sec, cuts,
                                 splits, span, banter)[0]
    if signals is not None:
        duration = float(transcript.get("duration") or signals.length * signals.hop)
        peaks = _peak_clips(signals, raw, min_len, max_len, duration, 3 * max_clips)
        if peaks:
            log(f"[hook] {len(peaks)} more candidates from reactions (sound, picture, chat)")
        raw += peaks

    bounds = Boundaries(words, strict_len)
    unique = _fresh(raw, words, min_len, max_len, exclude, bounds, screen, topics)
    if llm.backend != "none":
        unique = _leave_out(screen, llm, unique, language)

    if llm.backend != "none" and len(unique) > max_clips:
        log(f"[hook] globally re-ranking {len(unique)} candidates…")
        with report_span(0.8, 0.9):
            unique = _rerank(smart, unique, words, max_clips, title, language, text_language, signals, lessons, topics,
                             cache, video=video)

    host = host_of(sents)

    def last(c: Clip) -> bool:
        return c.duration < min_len or _mostly(host, c, sents)

    unique.sort(key=last)
    chosen = unique[:max_clips]
    better = refine([(c.start - REFINE_BEFORE, c.end + max(REFINE_AFTER, max_len - c.duration))
                     for c in chosen]) if refine is not None and chosen else None
    if better:
        words, sents = better, respeak(sentences(better), sents)
        bounds, screen = Boundaries(words, strict_len), content.Screen(words, avoid)
        for c in chosen:
            if not c.reason.startswith(PEAK_REASON):
                _snap(c, words, min_len, max_len, bounds)
    def settle(group: list[Clip], neighbours: list[Clip]) -> None:
        checked = {id(c): (c.start, c.end) for c in group}
        spoken = [c for c in group if _speaks(c, words)]
        if llm.backend != "none" and spoken:
            _check_starts(llm, spoken, words, bounds, min_len, max_len, language, neighbours)
            again, floors, turns = spoken, {}, _turn_ends(sents)
            for _ in range(CHECK_ROUNDS):
                again = _check_endings(llm, again, words, bounds, min_len, max_len, language, neighbours, floors,
                                       turns) if again else []
                floors |= {id(c): c.end for c in again}
            _undo_unwanted(screen, llm, spoken, checked, language)

    settle(chosen, chosen)
    chosen = join_touching(chosen, max_len, last, strict_len)
    spare = unique[max_clips:]
    while len(chosen) < max_clips and spare:
        fill = []
        for c in spare[:]:
            if len(chosen) + len(fill) >= max_clips:
                break
            spare.remove(c)
            if better and not c.reason.startswith(PEAK_REASON) and _snap(c, words, min_len, max_len, bounds) is None:
                continue
            if not any(_touches(c, o) for o in chosen + fill):
                fill.append(c)
        if not fill:
            break
        log(f"[hook] {len(fill)} more clip(s) to make up for joined ones")
        settle(fill, chosen + fill)
        chosen = join_touching(chosen + fill, max_len, last, strict_len)
    if better:
        again = refine([(c.start, c.end) for c in chosen])
        if again and again is not words:
            old, words = words, again
            bounds, screen = Boundaries(words, strict_len), content.Screen(words, avoid)
            for c in chosen:
                if not c.reason.startswith(PEAK_REASON) and _heard(c, old) != _heard(c, words):
                    _snap(c, words, min_len, max_len, bounds)
    chosen = validation.validate_clips(smart, chosen, words, bounds, min_len, max_len, language, chosen, screen, spare)
    if on_polish is not None and chosen:
        words = on_polish(smart, chosen, words)
    untitled = [c for c in chosen if not c.description]
    if llm.backend != "none" and untitled:
        try:
            write_texts(smart, untitled, words, title, text_language, signals, check=False)
        except ClippyError as exc:
            log(f"[hook] texts of the reaction clips skipped: {exc}")
    for c in untitled:
        c.title = c.title or title[:70]
    if smart.backend != "none" and chosen:
        packaging.package_clips(smart, chosen, words, title, text_language, signals, lessons)
    for c in chosen:
        for name in (*PROOFREAD_FIELDS, "topic"):
            if screen.rough(getattr(c, name)):
                setattr(c, name, "")
        c.title = c.title or ("" if screen.rough(title) else title[:70])
        c.hashtags = [tag for tag in c.hashtags if not screen.rough(tag.lstrip("#"))]
        c.hook, c.title, c.alt_title, c.alt_hook, c.question, c.description, c.topic = (
            post_clean(x, text_language) for x in (c.hook, c.title, c.alt_title, c.alt_hook, c.question, c.description,
                                                   c.topic))
    one_topic(chosen)
    if smart.backend != "none":
        with report_span(0.9, 1.0):
            _polish_hooks(smart, chosen, text_language)
            claims.check_claims(
                smart, chosen, words, title, text_language, language,
                lambda text: not screen.rough(text),
                rewriter=lambda speech, flagged: packaging.rewrite_flagged(
                    smart, speech, title, text_language, flagged),
            )
            if text_language == "Hungarian" and chosen:
                proofread(smart, chosen, text_language)
    log(f"[hook] {len(raw)} candidates -> {len(chosen)} clips selected")
    return chosen

"""Topic borders of a transcript. The LLM reads the numbered sentences in overlapping windows and says where a new
topic starts; each window answers only for its own part (the middle of its overlaps are the junctions), so the answers
need no matching. Topics shorter than a minute join a neighbour and those over eight minutes are cut at their
longest pause. A clip may not cross a border: `Topics.confine` keeps the side that holds most of it and snaps it to
a sentence start and a complete ending again, and the topic's short label goes to the compare prompts as context."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass

from .asking import ask_cached
from .boundaries import COMPLETE_PAUSE, OPEN_PAUSE, Boundaries, end_time, start_time
from .tools import ClippyError, fmt_ts, log

WINDOW_SEC, OVERLAP_SEC = 840.0, 120.0
MIN_TOPIC, MAX_TOPIC = 60.0, 480.0
MIN_VIDEO = 300.0
LINE_CHARS = 150
SLIVER = 1.0
SHORT_SHARE = 0.6
SPLIT_REACH = 0.15

TOPICS_PROMPT = """You split the transcript of the video "{title}" (spoken language: {language}) into topics.
You get numbered sentences, one per line as [number] mm:ss text.
A new topic starts where the subject, the story, the question or the argument being talked about changes. A next
sentence on the same subject, an example, a joke, a quote or a side remark inside it is NOT a new topic. In an
interview a new topic starts at the question that brings it up, and follow-up questions about the same subject stay
in it. A topic usually lasts 2 to 5 minutes and never less than a minute, so mark a border only where the subject
really turns.
List every topic of these sentences in order. The first topic is the one already running at the first line: its
"first" is that line's number. For each topic give the number of its first sentence and a label of 2 to 6 words in
{language} that says what it is about.
Return ONLY JSON: {{"topics": [{{"first": <number>, "label": "..."}}]}}"""
TOPICS_SCHEMA = {
    "type": "object",
    "properties": {"topics": {"type": "array", "items": {
        "type": "object", "properties": {"first": {"type": "integer"}, "label": {"type": "string"}},
        "required": ["first", "label"]}}},
    "required": ["topics"],
}


@dataclass(frozen=True)
class Topic:
    start: float
    end: float
    label: str


def _line(i: int, s: dict) -> str:
    return f"[{i}] {fmt_ts(s['start'])} {s['text'][:LINE_CHARS]}"


def _windows(sents: list[dict]) -> list[tuple[int, int, int, int]]:
    """(first sentence, end, own first, own end) of every window: a window answers for the part between the middles
    of its overlaps, so each sentence has one window to say whether a topic starts at it."""
    starts = [s["start"] for s in sents]
    out, i0, own = [], 0, 0
    while True:
        end_t = starts[i0] + WINDOW_SEC
        last = starts[-1] < end_t
        i1 = len(sents) if last else bisect_left(starts, end_t)
        own_end = len(sents) if last else bisect_left(starts, end_t - OVERLAP_SEC / 2)
        out.append((i0, i1, own, own_end))
        if last:
            return out
        i0, own = max(i0 + 1, bisect_left(starts, end_t - OVERLAP_SEC)), own_end


def _marks(replies: list[dict | None], wins: list[tuple[int, int, int, int]]) -> list[list]:
    """[sentence, label] of every topic start, from each window's answer inside its own part."""
    marks: list[list] = []
    for reply, (i0, i1, own, own_end) in zip(replies, wins):
        found = {}
        for item in reply.get("topics", []) if isinstance(reply, dict) else []:
            try:
                first, label = int(item["first"]), str(item.get("label") or "").strip()[:60]
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
            if i0 <= first < i1:
                found.setdefault(first, label)
        if i0 == 0 and 0 not in found:
            found[0] = ""
        marks += [[first, label] for first, label in sorted(found.items()) if own <= first < own_end]
    return marks


def _merge_short(marks: list[list], end: float) -> list[list]:
    """The shortest topic under MIN_TOPIC joins its shorter neighbour (and takes the longer one's label), again until
    none is left."""
    marks = [m[:] for m in marks]
    while len(marks) > 1:
        lens = [(marks[k + 1][0] if k + 1 < len(marks) else end) - marks[k][0] for k in range(len(marks))]
        k = min(range(len(marks)), key=lens.__getitem__)
        if lens[k] >= MIN_TOPIC:
            break
        j = min((j for j in (k - 1, k + 1) if 0 <= j < len(marks)), key=lens.__getitem__)
        label = marks[j][1] if lens[j] >= lens[k] and marks[j][1] else marks[k][1] or marks[j][1]
        lo, hi = min(j, k), max(j, k)
        marks[lo][1] = label
        del marks[hi]
    return marks


def _split_long(marks: list[list], end: float, sents: list[dict]) -> list[list]:
    """A topic over MAX_TOPIC is cut into equal parts, each cut at the longest pause near its place."""
    starts = [s["start"] for s in sents]
    out = []
    for k, (start, label) in enumerate(marks):
        stop = marks[k + 1][0] if k + 1 < len(marks) else end
        out.append([start, label])
        parts = math.ceil((stop - start) / MAX_TOPIC)
        for p in range(1, parts):
            target, reach = start + p * (stop - start) / parts, SPLIT_REACH * MAX_TOPIC
            near = [i for i in range(bisect_left(starts, target - reach), bisect_left(starts, target + reach))
                    if i > 0 and out[-1][0] < starts[i] < stop]
            if near:
                i = max(near, key=lambda i: (starts[i] - sents[i - 1]["end"], -abs(starts[i] - target)))
                out.append([starts[i], label])
    return out


class Topics:
    """The topics of one video, in order, covering it from its first sentence to its last."""

    def __init__(self, items: list[Topic] = ()):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def parts(self, start: float, end: float) -> list[tuple[Topic, float]]:
        """The topics a span runs through, with the seconds it spends in each."""
        out = [(t, min(end, t.end) - max(start, t.start)) for t in self.items]
        return [(t, seconds) for t, seconds in out if seconds > 0]

    def main(self, start: float, end: float) -> Topic | None:
        """The topic that holds most of the span."""
        parts = self.parts(start, end)
        return max(parts, key=lambda p: p[1])[0] if parts else None

    def label_of(self, start: float, end: float) -> str:
        topic = self.main(start, end)
        return topic.label if topic else ""

    def crosses(self, start: float, end: float) -> bool:
        """Whether more than a sliver of the span lies outside the topic that holds most of it."""
        parts = self.parts(start, end)
        return bool(parts) and sum(s for _, s in parts) - max(s for _, s in parts) > SLIVER

    def confine(self, clip, bounds: Boundaries, min_len: float, max_len: float):
        """The clip kept inside one topic: the side that holds most of it, else the next largest, each started at a
        sentence start and ended on a complete thought again, grown back to the minimum length inside the topic where
        it can; None when no side holds a clip."""
        if not self.crosses(clip.start, clip.end):
            return clip
        for topic, _ in sorted(self.parts(clip.start, clip.end), key=lambda p: -p[1]):
            fitted = self._fit(clip, topic, bounds, min_len, max_len)
            if fitted is not None:
                return fitted
        return None

    @staticmethod
    def _fit(clip, topic: Topic, bounds: Boundaries, min_len: float, max_len: float):
        words = bounds.words
        lo, hi = bounds.index_at_start(topic.start - 0.05), bounds.index_at_end(topic.end)
        if lo is None or hi is None or hi <= lo:
            return None

        def opening(i: int | None) -> int | None:
            if i is not None and i >= lo:
                return i
            k = bisect_left(bounds.open_at, lo)
            return bounds.open_at[k] if k < len(bounds.open_at) else None

        i0 = opening(bounds.start_near(max(clip.start, topic.start)))
        if i0 is None or i0 >= hi:
            return None
        i1 = bounds.end_near(i0, min(clip.end, topic.end), min_len, max_len)
        if i1 is None:
            return None
        if i1 > hi:
            i1 = next((j for floor in (COMPLETE_PAUSE, OPEN_PAUSE) for j in range(hi, i0, -1)
                       if bounds.level[j] >= floor and bounds.duration(i0, j) >= SHORT_SHARE * min_len), None)
            if i1 is None:
                return None
        if bounds.duration(i0, i1) < min_len:
            earlier = opening(bounds.start_near(max(topic.start, words[i1]["end"] - min_len)))
            if earlier is not None and earlier < i0:
                i0 = earlier
        if bounds.duration(i0, i1) < min_len:
            later = bounds.end_near(i0, words[i0]["start"] + min_len, min_len, max_len)
            if later is not None and i1 < later <= hi:
                i1 = later
        if bounds.duration(i0, i1) < SHORT_SHARE * min_len:
            return None
        clip.start, clip.end = start_time(words, i0), end_time(words, i1)
        return clip


def find_topics(llm, sents: list[dict], title: str, language: str, cache=None,
                span: tuple[float, float] = (0.0, 1.0)) -> Topics:
    """The topics of a transcript, asked in windows of about 14 minutes (answers come from the cache when the transcript
    and the prompt are the same). A video under five minutes has none, and when the model fails there are none: the
    picker works without borders then."""
    if len(sents) < 2 or sents[-1]["end"] - sents[0]["start"] < MIN_VIDEO:
        return Topics()
    wins = _windows(sents)
    system = TOPICS_PROMPT.format(title=title.replace('"', "'"), language=language)
    texts = ["SENTENCES:\n" + "\n".join(_line(i, sents[i]) for i in range(i0, i1)) for i0, i1, _, _ in wins]
    try:
        replies, _ = ask_cached(
            llm, system, texts, cache, False, TOPICS_SCHEMA, span, tolerant=True,
            note=lambda n: f"topics {n + 1}/{len(wins)}  ({fmt_ts(sents[wins[n][0]]['start'])}-"
                           f"{fmt_ts(sents[wins[n][1] - 1]['end'])})")
    except ClippyError as exc:
        log(f"[hook] topic borders skipped: {exc}")
        return Topics()
    if not any(replies):
        log("[hook] topic borders skipped: no window was answered")
        return Topics()
    end = sents[-1]["end"]
    marks = _marks(replies, wins)
    marks = [[sents[i]["start"] if i else sents[0]["start"], label] for i, label in marks]
    marks = _split_long(_merge_short(marks, end), end, sents)
    items = [Topic(m[0], marks[k + 1][0] if k + 1 < len(marks) else end, m[1]) for k, m in enumerate(marks)]
    log(f"[hook] {len(items)} topics: " + ", ".join(f"{fmt_ts(t.start)} {t.label}" for t in items))
    return Topics(items)

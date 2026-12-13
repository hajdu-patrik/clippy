"""The transcript as closed context blocks: runs of sentences that make sense together (an anecdote, a question and its
answer, an argument), found by rules first: a long pause, a speaker change or the size of a block ends one, a
connector or an unfinished sentence keeps two together. A model may then name each block's topic, tone and arc; its
reply is checked against a schema and dropped whole when it does not fit, so the rule-based labels always stand."""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import Field, ValidationError, model_validator

from .asking import ask_cached
from .boundaries import COMPLETE_PAUSE, COMPLETE_SENTENCE, NONE, OPEN_PAUSE, OPEN_SENTENCE, Boundaries, end_time, start_time
from .editing.timeline import Frozen
from .highlights import sentences as split_sentences
from .playbook import CONNECTORS
from .signals import LAUGH
from .text import fold
from .tools import ClippyError, log

BLOCK_PAUSE = 1.5
CARRY_GAP = 3.0
MAX_BLOCK = 75.0
CLOSED_AT = 0.7
END_ISSUES = frozenset({"end_mid_sentence", "hanging_end", "unanswered_question", "sign_off_end", "unclosed_quote"})
START_ISSUES = frozenset({"start_mid_sentence", "dangling_start"})
CLOSEDNESS = {COMPLETE_SENTENCE: 1.0, COMPLETE_PAUSE: 0.8, OPEN_SENTENCE: 0.35, OPEN_PAUSE: 0.25, NONE: 0.0}
END_ISSUE_COST, DEPENDENT_COST, START_ISSUE_COST, OPEN_COST, SHORT_COST = 0.3, 0.5, 0.25, 0.3, 0.2
SHORT_WORDS = 8
STORY_SENTENCES = 4
BATCH = 12
LEANING = frozenset(fold(c) for c in CONNECTORS)
BLOCK_CHARS = 1500
TONES = ("neutral", "funny", "serious", "emotional", "tense", "excited", "reflective")
ARC_KINDS = ("none", "claim", "qa", "story", "joke", "list")

BLOCKS_PROMPT = """You label closed blocks of a spoken transcript ({language}). Each block is a stretch that makes
sense on its own, given with its id and its time span in seconds. For every block give:
- "topic": what it is about, two to six words.
- "tone": one of {tones}.
- "arc": how it unfolds. "kind" is one of {arcs} ("qa" a question and its answer, "story" an anecdote, "joke" a setup
  and a punchline, "list" parallel points, "claim" one point and its reason, "none" nothing of these);
  "setup_end" the second (inside the block) where the setup ends, "punchline_at" the second where the payoff
  starts; null for either when the block has none.
Return ONLY JSON: {{"blocks": [{{"id": <id>, "topic": "...", "tone": "neutral", "arc": {{"kind": "none",
"setup_end": null, "punchline_at": null}}}}]}}"""

BLOCKS_SCHEMA = {
    "type": "object",
    "properties": {"blocks": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"}, "topic": {"type": "string"}, "tone": {"type": "string", "enum": list(TONES)},
            "arc": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": list(ARC_KINDS)},
                "setup_end": {"type": ["number", "null"]}, "punchline_at": {"type": ["number", "null"]}},
                "required": ["kind"]}},
        "required": ["id", "topic", "tone", "arc"]}}},
    "required": ["blocks"],
}


class Arc(Frozen):
    kind: Literal[ARC_KINDS] = "none"
    setup_end: float | None = Field(None, ge=0)
    punchline_at: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "Arc":
        if self.setup_end is not None and self.punchline_at is not None and self.punchline_at < self.setup_end:
            raise ValueError("the punchline comes after the setup")
        return self


class ContextBlock(Frozen):
    id: int = Field(ge=0)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    word_first: int = Field(ge=0)
    word_last: int = Field(ge=0)
    sentences: tuple[int, int]
    topic: str = ""
    tone: Literal[TONES] = "neutral"
    closed: bool
    closedness: float = Field(ge=0, le=1)
    depends_on_previous: bool = False
    arc: Arc = Arc()
    standalone: float = Field(ge=0, le=1)
    issues: tuple[str, ...] = ()
    speakers: tuple[str, ...] = ()
    source: Literal["rule", "llm"] = "rule"

    @model_validator(mode="after")
    def _ordered(self) -> "ContextBlock":
        if self.end <= self.start or self.word_last < self.word_first or self.sentences[1] < self.sentences[0]:
            raise ValueError("a block runs forward")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class BlockLabel(Frozen):
    id: int = Field(ge=0)
    topic: str = Field(min_length=1, max_length=80)
    tone: Literal[TONES]
    arc: Arc


class BlockReply(Frozen):
    blocks: tuple[BlockLabel, ...] = Field(min_length=1)


def _turn(kind: str, setup: dict, punch: dict) -> Arc:
    """The arc between two sentences. In real speech the next sentence may start before the last one has ended
    (people talk over each other), so the punchline never lands before the end of the setup."""
    setup_end = round(setup["end"], 3)
    return Arc(kind=kind, setup_end=setup_end, punchline_at=max(setup_end, round(punch["start"], 3)))


def _arc(sents: Sequence[dict], first: int, last: int) -> Arc:
    """A guess at how the block unfolds from its shape: a question that is answered, a story of several sentences, or
    one point."""
    count = last - first + 1
    if sents[first]["text"].rstrip().endswith("?") and count >= 2:
        return _turn("qa", sents[first], sents[first + 1])
    if count >= STORY_SENTENCES:
        return _turn("story", sents[last - 1], sents[last])
    return Arc(kind="claim" if count <= 2 else "none")


def _block(n: int, group: list[tuple[int, int, int]], words: Sequence[dict], sents: Sequence[dict], bounds: Boundaries,
           leans: bool, extra: tuple[str, ...]) -> ContextBlock:
    (k0, i0, _), (k1, _, i1) = group[0], group[-1]
    issues = [*bounds.span_issues(i0, i1), *extra]
    closedness = CLOSEDNESS[bounds.level[i1]] - END_ISSUE_COST * sum(x in END_ISSUES for x in issues)
    closedness = round(min(1.0, max(0.0, closedness)), 3)
    standalone = 1.0 - (DEPENDENT_COST if leans else 0.0) - (START_ISSUE_COST if START_ISSUES & set(issues) else 0.0)
    standalone -= OPEN_COST * (1.0 - closedness) + (SHORT_COST if i1 - i0 + 1 < SHORT_WORDS else 0.0)
    text = " ".join(w["word"] for w in words[i0:i1 + 1])
    return ContextBlock(
        id=n, start=start_time(words, i0), end=max(end_time(words, i1), start_time(words, i0) + 0.01),
        word_first=i0, word_last=i1, sentences=(k0, k1), tone="funny" if LAUGH.search(text) else "neutral",
        closed=closedness >= CLOSED_AT, closedness=closedness, depends_on_previous=leans,
        arc=_arc(sents, k0, k1), standalone=round(min(1.0, max(0.0, standalone)), 3), issues=tuple(dict.fromkeys(issues)),
        speakers=tuple(sorted({x["speaker"] for x in sents[k0:k1 + 1] if x.get("speaker")})))


def build_blocks(words: Sequence[dict], sents: Sequence[dict] | None = None,
                 bounds: Boundaries | None = None) -> list[ContextBlock]:
    """The closed blocks of a transcript in time order. `sents` are the transcript's sentences (start, end, text and
    maybe the speaker); they are made from the words when not given."""
    if not words:
        return []
    sents = list(sents) if sents is not None else split_sentences(list(words))
    bounds = bounds or Boundaries(words)
    kept = []
    for k, s in enumerate(sents):
        i0, i1 = bounds.index_at_start(s["start"] - 0.005), bounds.index_at_end(s["end"])
        if i0 is not None and i1 is not None and i1 >= i0:
            kept.append((k, i0, i1))
    if not kept:
        return []
    groups: list[list[tuple[int, int, int]]] = [[kept[0]]]
    leaning: list[bool] = [False]
    extras: list[tuple[str, ...]] = [()]
    for prev, cur in zip(kept, kept[1:]):
        gap = words[cur[1]]["start"] - words[prev[2]]["end"]
        carried = bounds.level[prev[2]] in (OPEN_SENTENCE, OPEN_PAUSE)
        connector = fold(words[cur[1]]["word"]).strip(".,;:!?\"'") in LEANING
        who_prev, who_cur = sents[prev[0]].get("speaker"), sents[cur[0]].get("speaker")
        turn = bool(who_prev and who_cur and who_prev != who_cur) and not sents[prev[0]]["text"].rstrip().endswith("?")
        glue = (gap < BLOCK_PAUSE and not turn) or (carried and gap < CARRY_GAP)
        length = words[cur[2]]["end"] - words[groups[-1][0][1]]["start"]
        long = glue and length > MAX_BLOCK
        if glue and not long:
            groups[-1].append(cur)
            continue
        groups.append([cur])
        leaning.append(connector or carried)
        extras.append(("split_long",) if long else ())
    return [_block(n, g, words, sents, bounds, leaning[n], extras[n]) for n, g in enumerate(groups)]


def _text(batch: Sequence[ContextBlock], words: Sequence[dict]) -> str:
    lines = []
    for b in batch:
        body = " ".join(w["word"] for w in words[b.word_first:b.word_last + 1])[:BLOCK_CHARS]
        lines.append(f"id={b.id} [{b.start:.2f}-{b.end:.2f}]\n{body}")
    return "BLOCKS:\n" + "\n\n".join(lines)


def _checked(reply, batch: Sequence[ContextBlock]) -> dict[int, BlockLabel] | None:
    """The labels of a reply, or None when the reply does not fit the schema, names a block that was not asked about
    or twice, or puts the setup or the punchline outside its block."""
    try:
        parsed = BlockReply.model_validate(reply)
    except ValidationError:
        return None
    by_id = {b.id: b for b in batch}
    labels = {x.id: x for x in parsed.blocks}
    if len(labels) != len(parsed.blocks) or not set(labels) <= set(by_id):
        return None
    for label in labels.values():
        block = by_id[label.id]
        times = [t for t in (label.arc.setup_end, label.arc.punchline_at) if t is not None]
        if any(not block.start - 0.5 <= t <= block.end + 0.5 for t in times):
            return None
    return labels


def label_blocks(llm, blocks: Sequence[ContextBlock], words: Sequence[dict], language: str, cache=None,
                 span: tuple[float, float] = (0.0, 1.0)) -> list[ContextBlock]:
    """The blocks with a topic, tone and arc from the model where its reply fits the schema; a reply that does not,
    a model that fails and a missing model leave the rule-based labels as they are."""
    if llm is None or getattr(llm, "backend", "none") == "none" or not blocks:
        return list(blocks)
    batches = [list(blocks[i:i + BATCH]) for i in range(0, len(blocks), BATCH)]
    system = BLOCKS_PROMPT.format(language=language, tones=", ".join(TONES), arcs=", ".join(ARC_KINDS))
    try:
        replies, _ = ask_cached(llm, system, [_text(b, words) for b in batches], cache, False, BLOCKS_SCHEMA, span,
                                tolerant=True,
                                note=lambda n: f"labelling blocks {n + 1}/{len(batches)}")
    except ClippyError as exc:
        log(f"[hook] block labels skipped: {exc}")
        return list(blocks)
    labels: dict[int, BlockLabel] = {}
    for batch, reply in zip(batches, replies):
        found = _checked(reply, batch) if reply is not None else None
        if found is None:
            log("[hook] a block labelling reply did not fit the schema and was dropped")
            continue
        labels.update(found)
    return [b.evolve(topic=labels[b.id].topic, tone=labels[b.id].tone, arc=labels[b.id].arc, source="llm")
            if b.id in labels else b for b in blocks]

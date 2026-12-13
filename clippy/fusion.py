"""The picker's candidates judged by what is said and how it sounds: each clip is joined by time to the context blocks
it covers and the acoustic labels of those blocks, and gets a semantic score (does it stand alone, is it closed, does
its setup reach its payoff), an acoustic score (energy, a reaction at the end, a dramatic pause, no dead air) and the
LLM's own score, fused by fixed weights. A quality gate then says which candidates are good enough, and the dramatic
order lays montage elements out as an opener, a build, a peak and a closer. The weights and thresholds are first
guesses, not measured."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from pydantic import Field, model_validator

from .acoustics import REACTION_KINDS, Acoustics, AcousticLabel
from .audio import HOP
from .blocks import ContextBlock, build_blocks
from .editing.timeline import Frozen
from .highlights import sentences as split_sentences
from .playbook import adjusted_score
from .signals import Signals, loudness_db
from .tools import ClippyError, log

WEIGHTS = {"semantic": 0.4, "acoustic": 0.25, "llm": 0.35}
THRESHOLD = 0.5
SEMANTIC_FLOOR = 0.35
RISK_STEP = 0.05
COVER_SHARE = 0.5
TOPIC_PAUSE = 5.0
VOICE_PAUSE = 3.0
SIDE_MIN = 3.0
BREAK_MERGE = 5.0
SPAN_COST = 0.4
SPAN_CAP = 2
QUICK = (15.0, 25.0)
STORY = (40.0, 55.0)
NEUTRAL = 0.5
BLOCK_WEIGHTS = {"standalone": 0.5, "closedness": 0.3, "arc": 0.2}
ARC_TERMS = {"payoff": 1.0, "claim": 0.6, "none": 0.45, "setup_only": 0.1, "payoff_only": 0.4}
REACTION_BONUS, DRAMATIC_BONUS, DEAD_COST, DEAD_CAP, NOISY_COST = 0.15, 0.1, 0.1, 0.3, 0.1
ENDING_SHARE = 0.3
PEAK_INTENSITY = 0.6
OPENER_STANDALONE = 0.8
SLOTS = ("opener", "build", "peak", "closer")


class Gate(Frozen):
    passed: bool
    threshold: float = Field(ge=0, le=1)
    failed: tuple[str, ...] = ()


class FusedCandidate(Frozen):
    id: int = Field(ge=0)
    block_ids: tuple[int, ...] = ()
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    role: Literal["standalone", "montage_element"] = "standalone"
    length_class: Literal["quick", "story", "custom"]
    semantic: float = Field(ge=0, le=1)
    acoustic: float = Field(ge=0, le=1)
    fused: float = Field(ge=0, le=1)
    llm_score: float = Field(ge=0, le=1)
    risks: tuple[str, ...] = ()
    arc_slot: Literal[SLOTS]
    gate: Gate
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _ordered(self) -> "FusedCandidate":
        if self.end <= self.start:
            raise ValueError("a candidate runs forward")
        return self


class GateReport(Frozen):
    passed: bool
    threshold: float
    best: float
    passing: tuple[int, ...] = ()


def length_class(duration: float) -> str:
    if QUICK[0] <= duration <= QUICK[1]:
        return "quick"
    return "story" if STORY[0] <= duration <= STORY[1] else "custom"


def _overlap(block: ContextBlock, start: float, end: float) -> float:
    return max(0.0, min(block.end, end) - max(block.start, start))


def _covered(blocks: Sequence[ContextBlock], start: float, end: float) -> list[tuple[ContextBlock, float]]:
    found = []
    for b in blocks:
        inside = _overlap(b, start, end)
        if inside > 0 and inside >= COVER_SHARE * min(b.duration, end - start):
            found.append((b, inside))
    return found


def _gaps(words: Sequence[dict], blocks: Sequence[ContextBlock], chapters: Sequence[dict]) -> list[tuple[float, float]]:
    """(end of what comes before, start of what comes after) of every place a clip could jump topics: a long pause
    (between the words, or between the blocks when there are no words), a change to other voices only, a chapter start."""
    items = [(x["end"], y["start"]) for x, y in zip(words, words[1:])] if words else [
        (a.end, b.start) for a, b in zip(blocks, blocks[1:])]
    found = [(a, b) for a, b in items if b - a >= TOPIC_PAUSE]
    for a, b in zip(blocks, blocks[1:]):
        if a.speakers and b.speakers and not set(a.speakers) & set(b.speakers) and b.start - a.end >= VOICE_PAUSE:
            found.append((a.end, b.start))
    found += [(float(c["start_time"]),) * 2 for c in chapters if isinstance(c, dict)
              and isinstance(c.get("start_time"), (int, float)) and c["start_time"] > 0]
    return sorted(found)


def _breaks(gaps: Sequence[tuple[float, float]], start: float, end: float) -> list[float]:
    """The times inside the clip where it jumps topics: a gap with at least SIDE_MIN seconds of the clip on both sides;
    gaps closer than BREAK_MERGE seconds are one."""
    kept: list[tuple[float, float]] = []
    for before, after in gaps:
        if before - start >= SIDE_MIN and end - after >= SIDE_MIN and (not kept or before >= kept[-1][1] + BREAK_MERGE):
            kept.append((before, after))
    return [(a + b) / 2 for a, b in kept]


def _arc_term(block: ContextBlock, start: float, end: float) -> tuple[float, str | None]:
    """How well the clip carries the block's arc: setup and payoff both inside, a payoff cut off, or a payoff
    without its setup; the third value names the risk when there is one."""
    arc = block.arc
    if arc.kind == "none" or arc.punchline_at is None:
        return ARC_TERMS["claim" if arc.kind == "claim" else "none"], None
    if arc.punchline_at > end:
        return ARC_TERMS["setup_only"], "cut_before_payoff"
    if arc.setup_end is not None and start > arc.setup_end + 0.5:
        return ARC_TERMS["payoff_only"], "needs_context"
    return ARC_TERMS["payoff"], None


def _semantic(covered: list[tuple[ContextBlock, float]], start: float, end: float) -> tuple[float, list[str], list[str]]:
    if not covered:
        return NEUTRAL, ["no_block"], []
    total = sum(w for _, w in covered)
    score, reasons, risks = 0.0, [], []
    for block, w in covered:
        term, risk = _arc_term(block, start, end)
        score += w / total * (BLOCK_WEIGHTS["standalone"] * block.standalone + BLOCK_WEIGHTS["closedness"] * block.closedness
                              + BLOCK_WEIGHTS["arc"] * term)
        if term == ARC_TERMS["payoff"]:
            reasons.append("arc_payoff")
        if risk:
            risks.append(risk)
    if any(block.tone == "funny" for block, _ in covered):
        reasons.append("funny_tone")
    first, last = covered[0][0], covered[-1][0]
    if first.depends_on_previous:
        risks.append("needs_context")
    if last.closed:
        reasons.append("closed_end")
    else:
        risks.append("open_end")
    return round(min(1.0, max(0.0, score)), 3), reasons, risks


def _acoustic(labels: list[tuple[AcousticLabel, float]], start: float, end: float) -> tuple[float, list[str], bool]:
    """The acoustic score and its reasons, and whether the clip ends on a reaction (laughter, applause, a shout)."""
    if not labels:
        return NEUTRAL, [], False
    total = sum(w for _, w in labels)
    level = sum(w / total * label.intensity for label, w in labels)
    reasons: list[str] = []
    window = start + (1.0 - ENDING_SHARE) * (end - start)
    peaks = [p for label, _ in labels for p in label.peaks if start <= p.t <= end + 1.0]
    lands = any(p.kind in REACTION_KINDS and p.t >= window for p in peaks)
    silences = [s for label, _ in labels for s in label.silences if s.start >= start and s.end <= end]
    dead = sum(s.kind == "dead" for s in silences)
    adjust = (REACTION_BONUS if lands else 0.0) + (DRAMATIC_BONUS if any(s.kind == "dramatic" for s in silences) else 0.0)
    adjust -= min(DEAD_CAP, DEAD_COST * dead) + (NOISY_COST if any(label.noisy for label, _ in labels) else 0.0)
    reasons += ["reaction_lands"] if lands else []
    reasons += ["dramatic_pause"] if any(s.kind == "dramatic" for s in silences) else []
    reasons += ["dead_air"] if dead else []
    reasons += ["noisy"] if any(label.noisy for label, _ in labels) else []
    if level >= PEAK_INTENSITY:
        reasons.append("high_energy")
    return round(min(1.0, max(0.0, level + adjust)), 3), reasons, lands


def _slot(intensity: float, lands: bool, standalone: float) -> str:
    if intensity >= PEAK_INTENSITY:
        return "peak"
    if lands:
        return "closer"
    return "opener" if standalone >= OPENER_STANDALONE else "build"


def fuse(clips: Sequence, blocks: Sequence[ContextBlock], acoustics: Acoustics | None = None,
         role: str = "standalone", threshold: float = THRESHOLD, words: Sequence[dict] = (),
         chapters: Sequence[dict] = ()) -> list[FusedCandidate]:
    """One candidate per clip, in the clips' order (the id is the clip's position). A clip that jumps topics inside
    (a long pause, other voices, a chapter start) loses semantic score per jump and carries the risk `spans_topics`."""
    labels: dict[int, AcousticLabel] = {}
    gaps = _gaps(words, blocks, chapters)
    out = []
    for n, clip in enumerate(clips):
        covered = _covered(blocks, clip.start, clip.end)
        semantic, reasons, risks = _semantic(covered, clip.start, clip.end)
        jumps = _breaks(gaps, clip.start, clip.end)
        if jumps:
            semantic = round(max(0.0, semantic - SPAN_COST * min(len(jumps), SPAN_CAP)), 3)
            risks.append("spans_topics")
        found: list[tuple[AcousticLabel, float]] = []
        if acoustics is not None:
            for block, w in covered:
                labels.setdefault(block.id, acoustics.label(block.id, block.start, block.end))
                found.append((labels[block.id], w))
        acoustic, heard, lands = _acoustic(found, clip.start, clip.end)
        intensity = sum(w * label.intensity for label, w in found) / sum(w for _, w in found) if found else 0.0
        standalone = min((b.standalone for b, _ in covered), default=0.0)
        llm = round(min(1.0, adjusted_score(float(clip.score), clip.risks) / 100.0), 3)
        extra = [r for r in dict.fromkeys(risks) if r not in clip.risks]
        base = WEIGHTS["semantic"] * semantic + WEIGHTS["acoustic"] * acoustic + WEIGHTS["llm"] * llm
        fused = round(min(1.0, max(0.0, base - RISK_STEP * len(extra))), 3)
        all_risks = [*clip.risks, *extra]
        failed = [name for name, bad in (("fused_below_threshold", fused < threshold),
                                         ("semantic_below_floor", semantic < SEMANTIC_FLOOR),
                                         ("open_end", "open_end" in risks),
                                         ("needs_context", role == "standalone" and "needs_context" in all_risks),
                                         ("spans_topics", role == "standalone" and "spans_topics" in all_risks))
                  if bad]
        out.append(FusedCandidate(
            id=n, block_ids=tuple(b.id for b, _ in covered), start=clip.start, end=clip.end, role=role,
            length_class=length_class(clip.end - clip.start), semantic=semantic, acoustic=acoustic, fused=fused,
            llm_score=llm, risks=tuple(dict.fromkeys(all_risks)), arc_slot=_slot(intensity, lands, standalone),
            gate=Gate(passed=not failed, threshold=threshold, failed=tuple(failed)),
            reasons=tuple(dict.fromkeys([*reasons, *heard]))))
    return out


def gate(candidates: Sequence[FusedCandidate], threshold: float = THRESHOLD) -> GateReport:
    """Whether any candidate passes its gate; the report names the best fused score and who passes."""
    passing = tuple(c.id for c in candidates if c.gate.passed)
    return GateReport(passed=bool(passing), threshold=threshold, best=max((c.fused for c in candidates), default=0.0),
                      passing=passing)


def dramatic_order(candidates: Sequence[FusedCandidate]) -> list[FusedCandidate]:
    """Montage elements laid out as a story: the best opener first (else the strongest), the best closer last (else the
    second strongest), and between them the rest rising in strength with the peaks after the builds."""
    pool = list(candidates)
    if len(pool) < 3:
        return sorted(pool, key=lambda c: (-c.fused, c.start))

    def best(items: list[FusedCandidate]) -> FusedCandidate:
        return max(items, key=lambda c: (c.fused, -c.start))

    first = best([c for c in pool if c.arc_slot == "opener"] or pool)
    rest = [c for c in pool if c.id != first.id]
    last = best([c for c in rest if c.arc_slot == "closer"] or rest)
    middle = sorted((c for c in rest if c.id != last.id), key=lambda c: (c.arc_slot == "peak", c.fused, c.start))
    return [first, *middle, last]


def candidates(clips: list, words: Sequence[dict], voice: Path | None, reactions: Signals | None,
               role: str = "standalone", turns: Sequence[str] = (), chapters: Sequence[dict] = ()) -> list[FusedCandidate]:
    """The clips as fused candidates, judged by what is said and, when the voice can be read, how it sounds; none when
    there is no transcript. `turns` are the speakers of the transcript's sentences and `chapters` the video's own."""
    if not words or not clips:
        return []
    env = loudness_db(voice, HOP) if voice is not None else np.zeros(0)
    sound = Acoustics(env, HOP, 0.0, reactions, words) if len(env) else None
    sents = split_sentences(list(words))
    spoken = [{**s, "speaker": t} for s, t in zip(sents, turns)] if len(turns) == len(sents) else sents
    return fuse(clips, build_blocks(words, spoken), sound, role, words=words, chapters=chapters)


def screen(clips: list, words: Sequence[dict], voice: Path | None, reactions: Signals | None,
           turns: Sequence[str] = (), chapters: Sequence[dict] = ()) -> list:
    """The clips that pass the quality gate, in their order; raises when none does."""
    if not words or not clips:
        return clips
    found = candidates(clips, words, voice, reactions, turns=turns, chapters=chapters)
    report = gate(found)
    if not report.passed:
        reasons = tuple(sorted({r for f in found for r in f.gate.failed}))
        raise ClippyError(key="error.quality_gate", best=f"{report.best:.2f}", threshold=f"{report.threshold:.2f}",
                          reasons=reasons)
    for c, f in zip(clips, found):
        verdict = "passes" if f.gate.passed else "dropped: " + ", ".join(f.gate.failed)
        log(f"[hook] quality gate: clip at {c.start:.1f} s scores {f.fused:.2f} (said {f.semantic:.2f}, sound "
            f"{f.acoustic:.2f}, picker {f.llm_score:.2f}; {', '.join(f.reasons) or 'no remarks'}): {verdict}")
    kept = [c for c, f in zip(clips, found) if f.gate.passed]
    log(f"[hook] quality gate: {len(kept)} of {len(clips)} clips pass ({report.threshold:.2f} needed)")
    return kept

"""The modes of a generate job: what is looked for and how the result is put together. `podcast_clip` is today's path
unchanged and the default; `funny_montage` looks for funny moments of the quick length class, keeps the ones that
sound like a peak and lays them out as a story; `custom_edit` selects nothing and hands the source, or a span of it,
to the edit planner with the user's prompt. The preferences are first guesses, not measured."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import fusion
from .highlights import Clip
from .tools import ClippyError

DEFAULT = "podcast_clip"
FUNNY_WISH = ("The funniest moments, each a complete joke with the laugh or reaction after it. Different jokes, "
              "nothing mean.")
POOL = 2
MAX_POOL = 12
PREFER = {"funny_tone": 0.15, "reaction_lands": 0.1, "high_energy": 0.05}
PEAK_BONUS, QUICK_BONUS = 0.1, 0.1
MIN_SPAN = 1.0
MAX_SPAN = 900.0


@dataclass(frozen=True)
class Brief:
    n: int | None
    exclude: Sequence[Clip]
    instructions: str
    lessons: str
    prompt: str = ""
    span: tuple[float, float] | None = None


@dataclass
class Found:
    clips: list[Clip]
    candidates: tuple[fusion.FusedCandidate, ...] = field(default_factory=tuple)


def preference(c: fusion.FusedCandidate) -> float:
    """How much a candidate suits a funny montage: its fused score, a bonus for a funny block, a reaction at the end,
    energy, a peak and the quick length class."""
    bonus = sum(v for reason, v in PREFER.items() if reason in c.reasons)
    return c.fused + bonus + (PEAK_BONUS if c.arc_slot == "peak" else 0.0) + (QUICK_BONUS if c.length_class == "quick" else 0.0)


def story(rows: list[dict], candidates: Sequence[fusion.FusedCandidate], first: int) -> list[dict] | None:
    """The new rows of a montage laid out as a story, from the candidates judged for the clips that made them; None
    when nothing was judged."""
    by_number = {r["number"]: r for r in rows}
    alive = [c for c in candidates if first + c.id in by_number]
    return [by_number[first + c.id] for c in fusion.dramatic_order(alive)] or None


def bad_span() -> ClippyError:
    return ClippyError(key="error.span_invalid", min=int(MIN_SPAN), max=int(MAX_SPAN))


class Mode:
    name = ""
    options: dict = {}
    montage = False

    def check(self, payload: dict) -> None:
        """Refuses a request this mode cannot carry out, before any work."""

    def find(self, proj, brief: Brief) -> Found:
        raise NotImplementedError

    def order(self, rows: list[dict], found: Found, first: int) -> list[dict] | None:
        """The clips of a montage in the order they play; None leaves it to the default order."""
        return None

    def follow_up(self, payload: dict) -> dict | None:
        """An edit to queue on the clips this mode made."""
        return None


class PodcastClip(Mode):
    name = "podcast_clip"

    def find(self, proj, brief: Brief) -> Found:
        return Found(proj.select(n=brief.n, exclude=list(brief.exclude), instructions=brief.instructions,
                                 lessons=brief.lessons))


class FunnyMontage(Mode):
    name = "funny_montage"
    options = {"min_len": fusion.QUICK[0], "max_len": fusion.QUICK[1], "audio": "natural", "tighten": False,
               "hook": False, "punch": False}
    montage = True

    def find(self, proj, brief: Brief) -> Found:
        n = brief.n or proj.opts.n
        wish = "\n".join(x for x in (FUNNY_WISH, brief.instructions) if x)
        clips = proj.select(n=min(MAX_POOL, n * POOL), exclude=list(brief.exclude), instructions=wish,
                            lessons=brief.lessons)
        judged = proj.fuse(clips, "montage_element")
        if len(judged) != len(clips):
            return Found(clips[:n])
        ranked = sorted(judged, key=lambda c: (-preference(c), c.start))[:n]
        return Found([clips[c.id] for c in ranked], tuple(c.evolve(id=k) for k, c in enumerate(ranked)))

    def order(self, rows: list[dict], found: Found, first: int) -> list[dict] | None:
        return story(rows, found.candidates, first)


class CustomEdit(Mode):
    name = "custom_edit"

    def check(self, payload: dict) -> None:
        if not str(payload.get("prompt") or "").strip():
            raise ClippyError(key="error.mode_prompt", mode=self.name)
        span_of(payload.get("span"))

    def find(self, proj, brief: Brief) -> Found:
        duration = float((proj.transcript or {}).get("duration") or proj.source_duration or 0.0)
        start, end = brief.span or (0.0, duration)
        end = min(end, duration) if duration else end
        if brief.span is None and end - start > MAX_SPAN:
            raise ClippyError(key="error.span_needed", limit=int(MAX_SPAN))
        if end - start < MIN_SPAN or end - start > MAX_SPAN:
            raise bad_span()
        return Found([Clip(start, end, 50.0, title=proj.title[:70], reason="the span to edit")])

    def follow_up(self, payload: dict) -> dict | None:
        return {"request": str(payload.get("prompt") or "").strip(), "attachments": list(payload.get("attachments") or [])}


class NarratedPromo(Mode):
    name = "narrated_promo"

    def check(self, payload: dict) -> None:
        if not payload.get("plan"):
            raise ClippyError(key="error.mode_prompt", mode=self.name)

    def find(self, proj, brief: Brief) -> Found:
        raise ClippyError(key="error.mode_prompt", mode=self.name)


MODES: dict[str, Mode] = {m.name: m for m in (PodcastClip(), FunnyMontage(), CustomEdit(), NarratedPromo())}


def span_of(raw) -> tuple[float, float] | None:
    """A span as given in a request, [start, end] in seconds of the source; None when there is none."""
    if raw in (None, [], ()):
        return None
    try:
        start, end = (float(x) for x in raw)
    except (TypeError, ValueError):
        raise bad_span() from None
    if not 0 <= start < end or end - start < MIN_SPAN or end - start > MAX_SPAN:
        raise bad_span()
    return start, end


def get(name: str | None) -> Mode:
    mode = MODES.get(name or DEFAULT)
    if mode is None:
        raise ClippyError(key="error.unknown_mode", mode=str(name)[:40], known=", ".join(MODES))
    return mode


def checked(payload: dict) -> Mode:
    """The mode a request names, after it has agreed to the request; refuses what cannot be done."""
    mode = get(payload.get("mode"))
    mode.check(payload)
    return mode


def brief_of(payload: dict, exclude: Sequence[Clip], lessons: str) -> Brief:
    return Brief(payload.get("n"), exclude, payload.get("instructions") or "", lessons,
                 str(payload.get("prompt") or "").strip(), span_of(payload.get("span")))


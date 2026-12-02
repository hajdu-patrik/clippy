"""A steadier way to compare many candidate clips than one long list. The candidates meet in small groups: every group
is shown to the LLM twice, in opposite orders (a model prefers what it reads first or last), and the answers (each a
ranking of the group) become pairwise wins. Two rounds of groups, the second mixing candidates of the first round's
groups, connect all of them; a Bradley-Terry fit then turns the wins into one strength per candidate. The window
score of each candidate is only a light prior (one imaginary game against an average rival), so a candidate the
model never compared still has a place."""

from __future__ import annotations

import math
import string

import numpy as np

from .asking import ask_cached
from .tools import log

GROUP, POOL_PER_CLIP, MIN_POOL = 4, 6, 12
PRIOR_GAMES = 1.0
ITERATIONS, TOLERANCE = 500, 1e-9
LABELS = string.ascii_uppercase[:GROUP]

GROUP_PROMPT = """You are the head editor of a viral clips channel. Below are a few candidate clips from the video
"{title}" (spoken language: {language}), labelled A, B, C…. RANK them for TikTok / Shorts / Reels, best first:
strongest first-2-second hook, standalone, complete payoff, emotion, quotability. A clip that begins or ends in the
middle of a thought, or that needs earlier context, ranks below one that does not.
Judge each clip on its own words, not on its place in the list. Prefer clips without risks (misquote, defamation,
needs context, spoilers) unless another is clearly stronger. The topic of each clip is given for context only.
Return ONLY JSON with every label: {{"ranking": ["B", "A", ...]}} best first."""
GROUP_SCHEMA = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "string", "enum": list(LABELS)}}},
    "required": ["ranking"],
}


def schedule(n: int, size: int = GROUP) -> list[list[int]]:
    """Groups of 3-4 over n candidates (best first by their window score): the first round takes them in blocks, the
    second deals them out one by one, so every second-round group holds one candidate of each first-round group."""
    count = max(1, math.ceil(n / size))
    blocks = [list(range(k * n // count, (k + 1) * n // count)) for k in range(count)]
    if count == 1:
        return blocks
    return blocks + [[i for i in range(n) if i % count == k] for k in range(count)]


def strengths(n: int, rankings: list[list[int]], priors: list[float]) -> list[float]:
    """Bradley-Terry strengths (0-100: the chance of beating an average rival) from rankings, each a list of
    candidates best first, by the MM iteration of Hunter (2004); `priors` (0-1) weigh in as PRIOR_GAMES games each
    against an imaginary rival of strength 1, which also keeps a candidate that never won finite."""
    games = np.zeros((n, n))
    for ranking in rankings:
        for a, winner in enumerate(ranking):
            for loser in ranking[a + 1:]:
                games[winner, loser] += 1.0
    pairs = games + games.T
    wins = games.sum(axis=1) + PRIOR_GAMES * np.clip(np.asarray(priors, dtype=float), 0.02, 0.98)
    p = np.ones(n)
    for _ in range(ITERATIONS):
        total = p[:, None] + p[None, :]
        denom = (pairs / total).sum(axis=1) + PRIOR_GAMES / (p + 1.0)
        fresh = wins / denom
        done = float(np.max(np.abs(fresh - p))) < TOLERANCE
        p = fresh
        if done:
            break
    return [round(float(100.0 * x / (1.0 + x)), 2) for x in p]


def _ranking(reply, size: int) -> list[int] | None:
    """The positions of a group, best first, from a reply; a position the answer leaves out comes last."""
    order: list[int] = []
    for label in reply.get("ranking", []) if isinstance(reply, dict) else []:
        k = LABELS.find(str(label).strip().upper()[:1]) if label else -1
        if 0 <= k < size and k not in order:
            order.append(k)
    return order + [k for k in range(size) if k not in order] if len(order) >= 2 else None


def compare(llm, system: str, items: list[str], keys: list[float], priors: list[float], cache, think: bool,
            span: tuple[float, float] = (0.0, 1.0)) -> list[float] | None:
    """A strength (0-100) for every item, from groups ranked twice in opposite orders (`keys` sort a group forward
    for the first question); None when no group could be ranked. A group the model fails on is only left out."""
    asks: list[list[int]] = []
    for group in schedule(len(items)):
        forward = sorted(group, key=keys.__getitem__)
        asks += [forward, forward[::-1]]
    texts = ["\n\n".join(f"{LABELS[k]})\n{items[i]}" for k, i in enumerate(order)) for order in asks]
    replies, _ = ask_cached(llm, system, texts, cache, think, GROUP_SCHEMA, span, tolerant=True,
                            note=lambda n: f"comparing group {n + 1}/{len(asks)}")
    rankings = []
    for order, reply in zip(asks, replies):
        ranking = _ranking(reply, len(order))
        if ranking:
            rankings.append([order[k] for k in ranking])
    if not rankings:
        log("[hook] no group could be compared")
        return None
    return strengths(len(items), rankings, priors)

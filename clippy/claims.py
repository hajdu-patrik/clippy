"""Post texts must not claim more than the clip says. A title, a description, a hook or a question is written to be
clicked, and a language model embellishes: it turns a "yes" into a "no", gives a line to the wrong person, adds two
separate events into one number, invents a record or a last time. After the texts are written the model reads each
clip's own words again and has to quote, word for word, what supports every factual claim of every text; a claim
whose quote is missing or is not in the clip counts as unsupported, and that text is rewritten from the supported
content only (or, without a usable rewrite, left out)."""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from typing import Callable, Sequence

from . import playbook
from .text import fold, post_clean
from .tools import log

FIELDS = ("title", "alt_title", "description", "hook", "alt_hook", "question")
OPTIONAL = ("alt_title", "description", "hook", "alt_hook", "question")
BATCH = 3
SPEECH_CHARS = 3500
MIN_WORDS = 12
MIN_QUOTE = 2
QUOTE_SHARE = 0.8
QUESTION_ECHO = 0.8
UNPROVEN_RISK = "misquote"
TITLE_CHARS, DESCRIPTION_CHARS = 100, 300

CLAIMS_PROMPT = """You are the fact checker of a {text_language} creator's short video posts. Each clip comes with
everything that is said in it ({language}; speech recognition may misspell names) after "SPEECH:", then its post
texts, each with its field name. The video is titled "{title}".
For every text list each factual claim it makes: something that could be false (what a person said, felt, did or
owns, who said it, numbers and sizes, times and places, first / last / never / only / record, what happened to
whom), and for each claim copy, word for word, the words of the speech (or of the video title) that support it. A
question to the viewer, a topic, a name or an invitation is not a claim: leave it out of the list. Check especially:
- a statement turned round (the speaker says he does, the text says he does not);
- a line or an act given to the wrong person (a speaker is named only when the speech or the video title says who
  is speaking);
- numbers or sizes made bigger or added together (two separate events told as one, "at once");
- invented superlatives and history: "first", "last", "never", "rare", "record", "in the history of";
- an occasion named wrongly (a memorial, a rehearsal or a birthday called a last concert).
Only the speech counts, never what is likely or what you know about the people. A claim is "supported" only when the
quote you copied says it. Opinions and teasers that state nothing factual have no claims. Do not list a claim twice.
For every text with a claim that is not supported write "fixed": the same text in {text_language}, changed as little
as possible (drop or correct only the unsupported part, keep the wording of the rest), with the same job (a title
people want to click, a hook of at most {hook_words} words, a question of at most {question_words} words that asks
the viewer about their own view), no emojis, no dashes, no new facts, title at most 70 characters, description one
or two short sentences. Leave "fixed" empty when every claim is supported.
Return ONLY JSON with every clip id and every text it was given: {{"clips": [{{"id": <id>, "texts": [{{"field":
"title", "claims": [{{"claim": "...", "factual": true, "quote": "...", "supported": true}}], "fixed": ""}}]}}]}}"""
CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "texts": {"type": "array", "items": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": list(FIELDS)},
                           "claims": {"type": "array", "items": {
                               "type": "object",
                               "properties": {"claim": {"type": "string"}, "factual": {"type": "boolean"},
                                              "quote": {"type": "string"}, "supported": {"type": "boolean"}},
                               "required": ["claim", "factual", "quote", "supported"]}},
                           "fixed": {"type": "string"}},
            "required": ["field", "claims", "fixed"]}}},
        "required": ["id", "texts"]}}},
    "required": ["clips"],
}


def _tokens(text: str) -> list[str]:
    return [t for t in (re.sub(r"[^a-z0-9]", "", fold(w)) for w in text.split()) if t]


def quoted(quote: str, source: Sequence[str]) -> bool:
    """Whether a quote is in the source word for word, give or take a misspelled word (names come out of speech
    recognition differently every time): at least 80% of its words, and two, in order within a stretch of the
    source as long as the quote."""
    words = _tokens(quote)
    if len(words) < MIN_QUOTE:
        return False
    need = max(MIN_QUOTE, math.ceil(QUOTE_SHARE * len(words)))
    return any(sum(b.size for b in SequenceMatcher(None, list(source[k:k + len(words) + 1]), words,
                                                   autojunk=False).get_matching_blocks()) >= need
               for k in range(max(1, len(source) - len(words) + 1)))


def _fits(field: str, text: str, old: str) -> bool:
    """A rewrite keeps the limits of its field (a longer text than the limit only stays as long as the old one)."""
    if field in ("hook", "alt_hook"):
        return len(text.split()) <= playbook.HOOK_MAX_WORDS
    if field == "question":
        return len(text.split()) <= playbook.QUESTION_MAX_WORDS
    if field == "description":
        return len(text) <= DESCRIPTION_CHARS
    return len(text) <= max(70, min(TITLE_CHARS, len(old)))


def _usable(field: str, new: str, old: str, source: str, accept: Callable[[str], bool]) -> bool:
    """A rewrite is taken when it is new, within its limits, adds no number the clip does not hold and passes the
    caller's own test (rough words)."""
    numbers = set(re.findall(r"\d+", new)) - set(re.findall(r"\d+", source))
    return bool(new) and new != old and _fits(field, new, old) and not numbers and accept(new)


def check_claims(llm, clips: Sequence, words: Sequence[dict], title: str, text_language: str, language: str = "",
                 accept: Callable[[str], bool] = lambda text: True, rewriter=None) -> int:
    """Checks the post texts of clips (objects with the text fields and start / end) against what is said in them.
    Rewrites what is not supported (using `rewriter` first for punchier clickbait when provided, else the checker's
    own fix) and marks it to check when no usable rewrite comes. Clips with hardly any speech are left alone."""
    todo = {}
    for k, c in enumerate(clips):
        speech = " ".join(w["word"].strip() for w in words if c.start - 0.05 <= w["start"] <= c.end)[:SPEECH_CHARS]
        if len(speech.split()) >= MIN_WORDS and any(getattr(c, f) for f in FIELDS):
            todo[k] = speech
    if not todo:
        return 0
    prompt = CLAIMS_PROMPT.format(text_language=text_language, language=language or "the video's language",
                                  title=title.replace('"', "'"), hook_words=playbook.HOOK_MAX_WORDS,
                                  question_words=playbook.QUESTION_MAX_WORDS)
    changed, ids = 0, list(todo)
    for n in range(0, len(ids), BATCH):
        part = ids[n:n + BATCH]
        user = "\n\n".join(f"id={k}\nSPEECH: {todo[k]}\nTEXTS:\n" + "\n".join(
            f"{f}: {getattr(clips[k], f)}" for f in FIELDS if getattr(clips[k], f)) for k in part)
        try:
            reply = llm.chat_json(prompt, user, think=True, schema=CLAIMS_SCHEMA)
        except Exception as exc:
            log(f"[hook] claim check skipped: {type(exc).__name__}")
            continue
        for item in reply.get("clips", []) if isinstance(reply, dict) else []:
            try:
                k, texts = int(item["id"]), item["texts"]
            except (KeyError, ValueError, TypeError):
                continue
            if k in part and isinstance(texts, list):
                changed += _apply(clips[k], texts, todo[k], title, text_language, accept, rewriter)
    if changed:
        log(f"[hook] claim check: {changed} text(s) rewritten or left out")
    return changed


def _restates(text: str, claim: str) -> bool:
    """Whether a "claim" is only a question repeated (a question states nothing)."""
    return text.rstrip().endswith("?") and SequenceMatcher(None, fold(text), fold(claim)).ratio() >= QUESTION_ECHO


def _apply(clip, texts: list, speech: str, title: str, text_language: str, accept: Callable[[str], bool],
           rewriter=None) -> int:
    source = _tokens(f"{speech} {title}")
    flagged: list[tuple[str, str, str, str]] = []
    for entry in texts:
        try:
            field, claims, fixed = str(entry["field"]), entry["claims"], str(entry.get("fixed") or "")
        except (KeyError, TypeError):
            continue
        old = getattr(clip, field, "") if field in FIELDS else ""
        if not old:
            continue
        unproven = [c for c in claims if isinstance(c, dict) and c.get("factual") is not False
                    and not _restates(old, str(c.get("claim", "")))
                    and not (c.get("supported") is True and quoted(str(c.get("quote", "")), source))]
        if unproven:
            flagged.append((field, old, str(unproven[0].get("claim", "")), fixed))
    if not flagged:
        return 0
    creative = rewriter(speech, [(f, old, issue) for f, old, issue, _ in flagged]) if rewriter is not None else {}
    changed = 0
    for field, old, issue, fixed in flagged:
        picked = ""
        for candidate in (creative.get(field, ""), post_clean(fixed, text_language)):
            if candidate and _usable(field, candidate, old, f"{speech} {title}", accept):
                picked = candidate
                break
        if picked:
            log(f"[hook] claim not supported ({field}): {old!r} -> {picked!r} ({issue!r})")
            setattr(clip, field, picked)
            changed += 1
        else:
            if UNPROVEN_RISK not in clip.risks:
                clip.risks.append(UNPROVEN_RISK)
            log(f"[hook] claim not supported ({field}): {old!r} kept, marked to check ({issue!r})")
    return changed

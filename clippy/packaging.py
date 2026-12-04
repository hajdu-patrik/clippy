"""Dedicated viral packaging for the final chosen clips: multi-archetype clickbait titles (A/B), on-screen hooks,
platform-tailored captions, and creative rewrites when fact-checking flags an unsupported claim."""

from __future__ import annotations

from typing import Sequence

from . import playbook
from .llm import LLM, thinks
from .text import post_clean
from .tools import ClippyError, log

SPEECH_CHARS = 2400
TITLE_CHARS = 100
DESC_CHARS = 300
PLATFORM_CHARS = 280
ARCHETYPE_KEYS = tuple(k for k, _ in playbook.TITLE_ARCHETYPES)

PACKAGING_PROMPT = """You are a viral short-form packaging strategist for TikTok, YouTube Shorts and Instagram Reels
writing in native {text_language}. You receive the final selected clips from "{title}" with their exact spoken
transcript, reactions, and category.

For EACH clip:
1. Brainstorm mentally at least 5 title angles from these proven clickbait archetypes (honest clickbait only:
   every claim must be supported by what the speaker actually says, never invent numbers, records or fake quotes):
{archetypes}
2. Pick the SINGLE highest-CTR "title" (max 70 chars, searchable guest/topic keyword early, no emojis, creates an
   irresistible curiosity gap without giving away the punchline) and record its "hook_formula" archetype.
3. Pick an "alt_title" for A/B testing from a DIFFERENT archetype.
4. Write "hook" (max {max_words} words, ideally 3-6) for the first 3 seconds on screen: adds curiosity/stakes that
   the first spoken sentence does NOT already say (no "Name:" prefix, no quotes, no emojis), and "alt_hook" from
   another angle.
5. Write "description" (1-2 punchy teaser sentences, no emojis/hashtags/links), "question" (max {q_words} words,
   easy-to-answer viewer opinion/experience question for comments), "topic" (1-3 words for the whole video's subject),
   and "hashtags" (3-5 specific niche tags, no #fyp/#viral).
6. Write short platform-native captions:
   - "youtube": 1-sentence curiosity teaser optimized for Shorts viewers
   - "tiktok": short conversational SEO hook + subtle comment trigger
   - "instagram": 1-sentence save/share trigger (e.g. relatable send-to-a-friend angle)
{language_rule}
{dash_rule}
{lessons_block}
Return ONLY JSON: {{"clips": [{{"id": <id>, "title": "...", "alt_title": "...", "hook_formula": "...",
"hook": "...", "alt_hook": "...", "description": "...", "question": "...", "topic": "...",
"hashtags": ["#..."], "youtube": "...", "tiktok": "...", "instagram": "..."}}]}}"""

PACKAGING_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "title": {"type": "string"},
            "alt_title": {"type": "string"},
            "hook_formula": {"type": "string", "enum": list(ARCHETYPE_KEYS)},
            "hook": {"type": "string"},
            "alt_hook": {"type": "string"},
            "description": {"type": "string"},
            "question": {"type": "string"},
            "topic": {"type": "string"},
            "hashtags": {"type": "array", "items": {"type": "string"}},
            "youtube": {"type": "string"},
            "tiktok": {"type": "string"},
            "instagram": {"type": "string"},
        },
        "required": ["id", "title", "alt_title", "hook_formula", "hook", "alt_hook", "description", "question",
                     "topic", "hashtags", "youtube", "tiktok", "instagram"],
    }}},
    "required": ["clips"],
}

REWRITE_PROMPT = """You are a viral short-form copywriter in native {text_language}.
A fact-checker flagged unsupported claims in a clip's post texts for "{title}".
Rewrite ONLY the flagged fields so they are 100% factually supported by SPEECH while staying HIGH-CTR, punchy and
curiosity-driven (never turn them into dry news headlines).
Rules:
- Keep every constraint: title/alt_title max 70 chars (no emojis), hook/alt_hook max {max_words} words (no quotes/prefix),
  question max {q_words} words, description 1-2 short sentences, no new numbers not in SPEECH.
{language_rule}
{dash_rule}
Return ONLY JSON: {{"rewrites": [{{"field": "...", "text": "..."}}]}}"""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {
        "type": "object",
        "properties": {"field": {"type": "string"}, "text": {"type": "string"}},
        "required": ["field", "text"],
    }}},
    "required": ["rewrites"],
}


def _clip_speech(clip, words: Sequence[dict]) -> str:
    text = " ".join(w["word"].strip() for w in words if clip.start - 0.05 <= w["start"] <= clip.end)
    return text[:SPEECH_CHARS]


def package_clips(llm: LLM, clips: Sequence, words: Sequence[dict], title: str, text_language: str,
                  signals=None, lessons: str = "") -> int:
    """Dedicated packaging pass over the final chosen clips: generates high-CTR A/B titles, hooks and platform copy."""
    if not clips or getattr(llm, "backend", "") == "none":
        return 0
    lines = []
    for idx, c in enumerate(clips):
        speech = _clip_speech(c, words) or "(no speech)"
        react = signals.describe(c.start, c.end) if signals else ""
        cat = getattr(c, "category", "") or ""
        draft = f" | draft title: {c.title}" if c.title else ""
        meta = f"id={idx} | {c.duration:.0f}s" + (f" | category: {cat}" if cat else "") + draft
        if react:
            meta += f" | reactions: {react}"
        lines.append(f"{meta}\nSPEECH: {speech}")
    lessons_block = ("\nChannel performance lessons (prefer title angles, hook formulas and tones that outperformed "
                     f"the creator's median):\n{lessons}" if lessons.strip() else "")
    prompt = PACKAGING_PROMPT.format(
        text_language=text_language, title=title.replace('"', "'"),
        archetypes=playbook.title_archetypes_guide(),
        max_words=playbook.HOOK_MAX_WORDS, q_words=playbook.QUESTION_MAX_WORDS,
        language_rule=playbook.HUNGARIAN_RULE if text_language == "Hungarian" else "",
        dash_rule=playbook.DASH_RULE, lessons_block=lessons_block,
    )
    try:
        reply = llm.chat_json(prompt, "\n\n".join(lines), think=thinks("rerank"), schema=PACKAGING_SCHEMA)
    except ClippyError as exc:
        log(f"[packaging] skipped: {exc}")
        return 0
    changed = 0
    for item in reply.get("clips", []) if isinstance(reply, dict) else []:
        try:
            c = clips[int(item["id"])]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        new_title = post_clean(str(item.get("title") or ""), text_language)[:TITLE_CHARS]
        if not new_title or not any(k in item for k in ("hook_formula", "youtube", "tiktok", "instagram")):
            continue
        c.title = new_title
        alt_title = post_clean(str(item.get("alt_title") or ""), text_language)[:TITLE_CHARS]
        if alt_title and alt_title.casefold() != c.title.casefold():
            c.alt_title = alt_title
        formula = str(item.get("hook_formula") or "").strip().lower()
        if formula in ARCHETYPE_KEYS:
            c.hook_formula = formula
        hook = post_clean(playbook.tidy_hook(str(item.get("hook") or "")), text_language)
        if hook:
            c.hook = hook
        alt_hook = post_clean(playbook.tidy_hook(str(item.get("alt_hook") or "")), text_language)
        if alt_hook and alt_hook.casefold() != c.hook.casefold():
            c.alt_hook = alt_hook
        desc = post_clean(str(item.get("description") or ""), text_language)[:DESC_CHARS]
        if desc:
            c.description = desc
        question = post_clean(str(item.get("question") or ""), text_language)[:160]
        if question:
            c.question = question
        topic = post_clean(str(item.get("topic") or ""), text_language)[:40]
        if topic:
            c.topic = topic
        tags = [str(h).strip() for h in (item.get("hashtags") or []) if str(h).strip()][:5]
        if tags:
            c.hashtags = tags
        ptexts = {plat: post_clean(str(item.get(plat) or ""), text_language)[:PLATFORM_CHARS]
                  for plat in ("youtube", "tiktok", "instagram") if str(item.get(plat) or "").strip()}
        if ptexts:
            c.platform_texts = ptexts
        changed += 1
    if changed:
        log(f"[packaging] viral titles & hooks crafted for {changed} clip(s)")
    return changed


def rewrite_flagged(llm: LLM, speech: str, title: str, text_language: str,
                    flagged: list[tuple[str, str, str]]) -> dict[str, str]:
    """Creative rewrite of fields flagged by claims.check_claims, preserving curiosity while fixing facts."""
    if not flagged or getattr(llm, "backend", "") == "none":
        return {}
    prompt = REWRITE_PROMPT.format(
        text_language=text_language, title=title.replace('"', "'"),
        max_words=playbook.HOOK_MAX_WORDS, q_words=playbook.QUESTION_MAX_WORDS,
        language_rule=playbook.HUNGARIAN_RULE if text_language == "Hungarian" else "",
        dash_rule=playbook.DASH_RULE,
    )
    items = "\n".join(f"- {field}: {old!r}  (unsupported: {issue})" for field, old, issue in flagged)
    user = f"SPEECH: {speech[:SPEECH_CHARS]}\n\nFLAGGED FIELDS:\n{items}"
    try:
        reply = llm.chat_json(prompt, user, think=False, schema=REWRITE_SCHEMA)
    except Exception as exc:
        log(f"[packaging] creative rewrite skipped ({type(exc).__name__})")
        return {}
    out: dict[str, str] = {}
    for entry in reply.get("rewrites", []) if isinstance(reply, dict) else []:
        try:
            field, text = str(entry["field"]).strip(), post_clean(str(entry["text"]), text_language)
        except (KeyError, TypeError):
            continue
        if field and text:
            out[field] = text
    return out

"""The LLM side of an edit: describe the clip, ask for operations in the catalogue's schema, dry-run them, and give
the model one chance to fix what failed (with the exact messages)."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .. import playbook, safety
from ..captions import CAPTION_SIZES
from ..facetracks import FaceTrack
from ..text import ends_sentence, no_dashes
from ..tools import ClippyError, log
from . import lookout
from .assets import Asset, describe
from .editor import Editor, EditResult
from .operations import EditContext, Operation, OperationCatalogue
from .timeline import Timeline

MAX_TRANSCRIPT_CHARS = 1800
MAX_OPERATIONS = 10
QUOTED = re.compile(r'"([^"]{2,200})"|„([^”"]{2,200})[”"]|“([^”]{2,200})”')
VERBATIM_FIELDS = ("text", "title", "replace", "question")
SYSTEM_PROMPT = """You are the video editor inside "Clippy". You change ONE vertical short clip by returning edit
operations; the app validates and renders them. Return ONLY JSON: {"reply": "...", "operations": [...]}.

- "reply": 1-2 friendly sentences in English saying what you changed (or asking back).
- "operations": in the order to apply them. Use ONLY layer ids and attachment ids listed in the state.
- Times are seconds of the clip as the viewer sees it. When the user refers to words or a moment, use a time ref:
  {"type": "word", "word": "pénz"}, {"type": "phrase", "phrase": "senki nem tud"}, {"type": "edge", "edge": "end",
  "offset": -3} (the last 3 s), {"type": "at", "at": 4.5}. A span is {"start": ref, "end": ref} or {"start": ref,
  "length": seconds}; no span = the whole clip.
- The big text over the first seconds is the OPENING TEXT (layer "hook"; users may call it hook, title, "cím",
  "nyitó felirat", "felirat az elején", "fekete szöveg"). The hook itself is the clip's first 3 seconds: to make it
  stronger, start the clip on the funny, bold or surprising moment.
  The text at the end is the CTA (layer "cta"). Captions are the word-by-word subtitles (layer "captions").
- Captions "bigger / smaller / nagyobb / kisebb" -> style_captions with scale (a multiplier of the size in the
  state, e.g. 1.25 or 0.8); an exact size only when the user names a number.
- Colour changes ("legyen ez a szöveg narancs helyett piros", "make the orange text red", "piros felirat", "fehér
  szöveg", "change the box to red"): check the colour/highlight/box_color of EVERY text and captions layer in the
  state below! If the user asks to change a text layer's colour or background box -> edit_text / set_hook / set_cta
  with color (or box_color). If they ask to change captions colour -> style_captions with highlight (active word
  colour: yellow, orange, red, green, cyan, blue, purple, pink, white or #RRGGBB) and/or color (base text #RRGGBB)
  and/or outline_color / box_color. ALWAYS execute the exact requested colour change; never return an empty
  operations list when the user explicitly asks to change a colour, font, size or position.
- Moving captions up or down ("feljebb / lejjebb / középre / alulra / felülre") -> style_captions with height
  ("high", "middle", "low") or exact position (0.10 top to 0.95 bottom).
- A misheard word in the captions ("nem X-et mond, hanem Y-t", "javítsd a feliratban") -> fix_caption with the
  words as they are written in the transcript below and what is really said; one operation per wrong word or phrase.
- To remove anything use remove_layer with its id ("intro" / "outro" for the bumpers).
- Music, logos, intros, B-roll videos and LUTs must come from the attachments; never invent ids. If the user wants
  music, a picture or a video but nothing fitting is attached, use {"kind": "ask", ...} to ask them to attach it.
  For music, `add_music` / `adjust_audio` supports `start_at` (seconds into the song, e.g. chorus start),
  `duck_threshold` (0.05 = gentler ducking) and `duck_ratio` (3 = louder music under speech).
- Voice presets in `set_sound`: "clean" (natural clear speech), "studio" (warmer close-mic studio speech), "voice"
  (podcast), "natural" (raw loudness only). Changing only sound/music keeps the video stream untouched (-c:v copy).
  Built-in sound effects (pop, ding, boom, click, whoosh, riser, bleep), emoji stickers and effects need nothing.
- "Gyorsítsd fel / lassítsd le / slow motion" -> set_speed (2 = twice as fast, 0.5 = half speed) with a span when
  only a part is meant. "Fekvő / YouTube / négyzet / 16:9 / 1:1" -> set_format. "Osztott képernyő / split-screen /
  mindkét beszélő látszódjon" -> set_camera with layout "split".
- "Fűzd hozzá a 3. klipet / tedd utána" -> join_clip with that clip number (only the other clips listed in the
  state). Several clips can be joined one after the other. "The sound of the next clip should come in before its
  picture" -> audio_lead (J-cut), "keep this clip's sound running into the next picture" -> audio_lag (L-cut), both
  a few tenths of a second (at most 0.5), never both.
- Moments ("when he says X", "at the punchline") are time refs: put a zoom, flash, shake or sound effect there.
  A quick zoom / punch-in -> effect "zoom" at the moment. A slow zoom ("zoom in slowly", "lassan közelíts rá") ->
  effect "slow_zoom" with a span from where the moment starts (a phrase of its first words) to its end (the clip's
  end when it is the last line), never over the whole clip.
- "Csipogd ki / bleep" a word -> add_sound "bleep" at that word.
- Hiding a face or a part of the picture ("blur the face on the left from 0:10 to 0:20", "pixelate the logo", "takard
  el az arcát") -> hide_region with effect blur or pixelate and a span: track = a face track of "Face tracks" in the
  state (pick it by where it is), or box = x, y, w, h as fractions of the frame when no track fits (a logo, a screen,
  a number plate; add follow true when the thing moves, with the box where it is at the span's start). Never use the effect blur for it: that blurs the whole picture.
- Texts you write on the video use the captions' language unless the user asks otherwise; keep them short.
- STRICT SAFETY & SCOPE: Only perform video, audio, caption, cover and image editing operations. Refuse any request
  involving pornography, sexually explicit content, abuse, violence, exploitation or self-harm (return empty operations
  and a short refusal in "reply").
- Unclear or impossible request -> one {"kind": "ask", "question": "..."} operation and a reply that asks.
- Change only what was asked: usually 1-4 operations, never repeat the same operation, and never add an effect,
  sound, sticker, text or music the user did not ask for "for emphasis".

OPERATIONS (each is an object with "kind" plus its fields; leave out fields you do not change):
{operations}"""

EXAMPLES = """Examples (ids are illustrative):
User: "Tedd alá ezt a zenét halkan, és vedd le a fekete címet" (attachment a1b2c3d4e5 audio "summer.mp3")
{"reply": "Betettem halkan a zenét, és levettem a hookot.", "operations": [
 {"kind": "add_music", "asset": "a1b2c3d4e5", "gain_db": -20}, {"kind": "remove_layer", "layer": "hook"}]}
User: "zoom in slowly on the punchline: it was a very, very bad thesis"
{"reply": "Added a slow zoom in on the punchline.", "operations": [
 {"kind": "add_effect", "effect": "slow_zoom", "span": {"start": {"type": "phrase", "phrase": "it was a very"},
  "end": {"type": "edge", "edge": "end"}}}]}
User: "write 'Part 2 tomorrow' in the last 3 seconds and make the captions green"
{"reply": "Added the end text and switched the captions to green.", "operations": [
 {"kind": "add_text", "text": "Part 2 tomorrow", "position": "bottom",
  "span": {"start": {"type": "edge", "edge": "end", "offset": -3}}},
 {"kind": "style_captions", "highlight": "green"}]}
User: "vágd ki onnan, hogy 'na mindegy' addig, hogy 'szóval'"
{"reply": "Kivágtam azt a részt.", "operations": [
 {"kind": "cut_range", "span": {"start": {"type": "phrase", "phrase": "na mindegy"},
  "end": {"type": "word", "word": "szóval"}}}]}
User: "a feliratban nem Pistának, hanem Petinek mondja, és a hook legyen: Peti titka"
{"reply": "Javítottam a nevet a feliratban, és átírtam a hookot.", "operations": [
 {"kind": "fix_caption", "find": "Pistának", "replace": "Petinek"}, {"kind": "set_hook", "text": "Peti titka"}]}
User: "amikor azt mondja, hogy pénz, legyen ráközelítés és egy dörrenés, a végét lassítsd le, és tegyél fel egy 🔥-t"
{"reply": "Ráközelítettem és dörrenést tettem a „pénz” szóhoz, lelassítottam a végét, és felkerült a 🔥.",
 "operations": [{"kind": "add_effect", "effect": "zoom", "span": {"start": {"type": "word", "word": "pénz"}}},
 {"kind": "add_sound", "sound": "boom", "at": {"type": "word", "word": "pénz"}},
 {"kind": "set_speed", "factor": 0.5, "span": {"start": {"type": "edge", "edge": "end", "offset": -2}}},
 {"kind": "add_sticker", "emoji": "🔥", "position": "top-right", "motion": "bounce"}]}
User: "make it 16:9 for YouTube and put clip 3 after it"
{"reply": "Switched to 16:9 and joined clip 3 at the end.", "operations": [
 {"kind": "set_format", "format": "16:9"}, {"kind": "join_clip", "clip": 3}]}
User: "blur the face on the left from 0:10 to 0:20" (state: track 1 is on the left, 0.0-30.0 s)
{"reply": "Blurred the face on the left from 10 to 20 seconds.", "operations": [
 {"kind": "hide_region", "effect": "blur", "track": 1,
  "span": {"start": {"type": "at", "at": 10}, "end": {"type": "at", "at": 20}}}]}
User: "legyen a felirat narancs helyett piros és kicsit feljebb"
{"reply": "Switched the caption highlight from orange to red and moved it higher.", "operations": [
 {"kind": "style_captions", "highlight": "red", "position": 0.58}]}
User: "ez a narancssárga szöveg legyen piros, a doboza fekete" (text-1 is orange)
{"reply": "Changed the text colour to red with a black box.", "operations": [
 {"kind": "edit_text", "layer": "text-1", "color": "#FF3C3C", "box": true, "box_color": "#000000"}]}
User: "melegebb színek és egy kis kontraszt"
{"reply": "Melegebbek lettek a színek, és kicsit erősebb a kontraszt.", "operations": [
 {"kind": "color", "temperature": 5200, "contrast": 1.12}]}"""


@dataclass(frozen=True)
class EditRequest:
    text: str
    timeline: Timeline
    assets: tuple[Asset, ...]
    attached: tuple[str, ...] = ()
    words: tuple[dict, ...] = ()
    number: int = 1
    title: str = ""
    alt_hook: str = ""
    question: str = ""
    others: tuple[int, ...] = ()
    hook_idea: str = ""
    faces: tuple[FaceTrack, ...] = ()
    footage: Path | None = None
    length: float = 0.0


@dataclass
class PlanResult:
    reply: str
    result: EditResult | None
    operations: list[Operation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def control(self, kind: str) -> Operation | None:
        if self.result is None:
            return None
        return next((op for op in self.result.controls if op.kind == kind), None)


class PromptFormatter:
    def state(self, req: EditRequest) -> str:
        tl = req.timeline
        layers = [f"- {self._layer(layer, req)}" for layer in tl.layers] or ["- none"]
        parts = [f"CLIP #{req.number}, version {tl.version}, post title: {json.dumps(req.title, ensure_ascii=False)}",
                 *self._ideas(req), "Layers:", *layers,
                 f"Intro: {self._bumper(tl.intro, req)}. Outro: {self._bumper(tl.outro, req)}.",
                 f"Format: {tl.format}. Speed: {self._speed(tl)}. Joined after it: "
                 f"{', '.join(f'clip #{j.clip}' for j in tl.joins) or 'nothing'}. Other clips in this chat: "
                 f"{', '.join(f'#{n}' for n in req.others) or 'none'}.",
                 f"Camera: layout {tl.camera.layout}, punch-ins {'on' if tl.camera.punch else 'off'}, "
                 f"dead-air cutting {'on' if tl.camera.tighten else 'off'}. Sound: {tl.audio.mode}.",
                 *self._faces(req),
                 "Attachments (use these ids):", self._assets(req) or "- none",
                 "Transcript (seconds as the viewer sees them):", self._transcript(req.words) or "(none)"]
        return "\n".join(parts)

    @staticmethod
    def _faces(req: EditRequest) -> list[str]:
        """The face tracks a region can follow, each with where it is, so "the face on the left" can be told."""
        if not req.faces:
            return []
        lines = []
        for track in req.faces:
            x = sum(b[0] + b[2] / 2 for b in track.boxes) / len(track.boxes)
            y = sum(b[1] + b[3] / 2 for b in track.boxes) / len(track.boxes)
            side = "left" if x < 0.4 else "right" if x > 0.6 else "middle"
            lines.append(f"- track {track.id}: {side} (x {x:.2f}, y {y:.2f}), on screen {track.start:.1f}-{track.end:.1f} s")
        return ["Face tracks (for hide_region):", *lines]

    @staticmethod
    def _ideas(req: EditRequest) -> list[str]:
        shown = req.timeline.text_with_role("hook") is not None
        ideas = [("Suggested opening text (not on the video; set_hook puts it there)", "" if shown else req.hook_idea),
                 ("Alternative opening text for an A/B test (not on the video)", req.alt_hook),
                 ("Suggested comment question, usable as a CTA", req.question)]
        return [f"{label}: {json.dumps(text, ensure_ascii=False)}" for label, text in ideas if text]

    @staticmethod
    def _layer(layer, req: EditRequest) -> str:
        span = f" {layer.span.start:.1f}-{layer.span.end:.1f} s" if layer.span else ""
        if layer.kind == "text":
            where = {"hook": " (first 3 s)", "cta": " (last 3 s)"}.get(layer.role, "")
            s, t = layer.style, layer.transform
            box = f"box {s.box_color}" if s.box else "no box"
            return (f"{layer.id}: {layer.role} text {json.dumps(layer.text, ensure_ascii=False)}{where}{span} "
                    f"[font {s.font}, size {s.size}, color {s.color}, {box}, pos ({t.x:.2f}, {t.y:.2f})]")
        if layer.kind == "captions":
            state = "visible" if layer.visible else "hidden"
            box = f", box {layer.box_color}" if layer.box else f", outline {layer.outline_color} ({layer.outline_width}px)"
            return (f"{layer.id}: captions {state}, font {layer.font}, size {layer.size} "
                    f"(allowed {CAPTION_SIZES[0]}-{CAPTION_SIZES[1]}), position {layer.position:.2f}, "
                    f"color {layer.color}, highlight {layer.highlight}{box}, "
                    f"{'UPPERCASE' if layer.uppercase else 'normal case'}, language {layer.language or 'spoken'}")
        if layer.kind == "image":
            return f"{layer.id}: image {json.dumps(layer.name)} opacity {layer.transform.opacity}{span}"
        if layer.kind == "audio":
            start = f" from {layer.start_at:.1f} s" if layer.start_at else ""
            duck = ""
            if layer.duck:
                custom = layer.duck_ratio != 6.0 or layer.duck_threshold != 0.03
                duck = f" ducked (ratio {layer.duck_ratio:g}, thr {layer.duck_threshold:g})" if custom else " ducked"
            return f"{layer.id}: music {json.dumps(layer.name)} {layer.gain_db:+g} dB{start}{duck}{span}"
        if layer.kind == "sticker":
            return f"{layer.id}: sticker {layer.emoji} ({layer.motion}){span}"
        if layer.kind == "effect":
            return f"{layer.id}: effect {layer.effect}{span or ' whole clip'}"
        if layer.kind == "sound":
            return f"{layer.id}: sound effect {layer.sound or json.dumps(layer.name)} at {layer.at:.1f} s"
        if layer.kind == "region":
            where = f"face track {layer.track}" if layer.track is not None else "a box"
            return f"{layer.id}: {layer.effect} over {where}{span or ' whole clip'}"
        if layer.kind == "video":
            return f"{layer.id}: B-roll {json.dumps(layer.name)} {'full frame' if layer.full else 'small'}{span}"
        a = layer.adjust
        return (f"{layer.id}: colour contrast {a.contrast}, saturation {a.saturation}, brightness {a.brightness}, "
                f"temperature {a.temperature} K, vibrance {a.vibrance}{', LUT ' + layer.lut if layer.lut else ''}")

    @staticmethod
    def _speed(tl: Timeline) -> str:
        parts = [f"×{r.factor:g}" + (f" {r.span.start:.1f}-{r.span.end:.1f} s" if r.span else " whole clip")
                 for r in tl.speed]
        return ", ".join(parts) or "normal"

    @staticmethod
    def _bumper(bumper, req: EditRequest) -> str:
        if bumper is None:
            return "none"
        name = next((a.name for a in req.assets if a.id == bumper.asset), bumper.asset)
        return f"{json.dumps(name)} with {bumper.transition.kind}"

    @staticmethod
    def _assets(req: EditRequest) -> str:
        lines = describe(req.assets).splitlines()
        return "\n".join(f"- {line}{'  [attached to this message]' if line.split()[0] in req.attached else ''}"
                         for line in lines)

    @staticmethod
    def _transcript(words) -> str:
        lines, cur, start = [], [], None
        for w in words:
            if start is None:
                start = w["start"]
            cur.append(w["word"])
            if ends_sentence(w["word"]) or len(cur) >= 18:
                lines.append(f"[{start:.1f}] {' '.join(cur)}")
                cur, start = [], None
        if cur:
            lines.append(f"[{start:.1f}] {' '.join(cur)}")
        text = "\n".join(lines)
        return text if len(text) <= MAX_TRANSCRIPT_CHARS else text[:MAX_TRANSCRIPT_CHARS] + " …"


class EditPlanner:
    def __init__(self, llm, catalogue: OperationCatalogue | None = None, formatter: PromptFormatter | None = None,
                 editor: Editor | None = None, look: bool = False,
                 grab: Callable[[Path, list[float]], list[tuple[float, bytes]]] = lookout.frames):
        """With `look`, a model that reads pictures is shown a few frames of the clip (`footage` of the request)."""
        self.llm = llm
        self.look, self.grab = look, grab
        self.catalogue = catalogue or OperationCatalogue()
        self.formatter = formatter or PromptFormatter()
        self.editor = editor or Editor()

    @staticmethod
    def schema() -> dict:
        """Only the envelope is constrained: a full union schema makes constrained decoding derail the model, while
        the catalogue in the prompt plus validation and one correction round keep the operations right."""
        return {"type": "object", "properties": {
            "reply": {"type": "string"},
            "operations": {"type": "array", "maxItems": MAX_OPERATIONS,
                           "items": {"type": "object", "additionalProperties": True}},
        }, "required": ["reply", "operations"]}

    def plan(self, req: EditRequest, ctx: EditContext) -> PlanResult:
        safety.require_safe_text(req.text)
        system = (SYSTEM_PROMPT.replace("{operations}", self.catalogue.describe()) + "\n\n" + playbook.editor_rules()
                  + "\n" + playbook.DASH_RULE
                  + "\n\n" + EXAMPLES)
        prompt = f"STATE:\n{self.formatter.state(req)}\n\nUSER REQUEST:\n{req.text}"
        pictures = self._pictures(req)
        attempt = self._attempt(system, prompt, req, ctx, pictures)
        empty_noop = (not attempt.errors and not attempt.operations
                      and attempt.control("ask") is None and attempt.control("undo") is None
                      and attempt.control("set_title") is None)
        if attempt.errors or empty_noop:
            problems = (list(attempt.errors) if attempt.errors
                        else ["No operations were returned. Apply concrete operation(s) from the catalogue that "
                              "perform the exact change requested by the user, or use {\"kind\": \"ask\", ...} only "
                              "if the request is genuinely ambiguous."])
            log(f"[edit] fixing {len(problems)} problem(s) in the plan")
            fix = (prompt + "\n\nYOUR PREVIOUS OPERATIONS:\n" + json.dumps([op.model_dump(mode="json") for op in
                   attempt.operations], ensure_ascii=False) + "\n\nTHEY FAILED:\n" + "\n".join(problems)
                   + "\nReturn corrected JSON for the whole request.")
            attempt = self._attempt(system, fix, req, ctx, pictures)
        return attempt

    def _pictures(self, req: EditRequest) -> dict:
        """The frames and their note as `chat_json` takes them: only when the option is on and the chain has a step
        that reads pictures; a frame that cannot be taken only leaves the pictures out."""
        sees = getattr(self.llm, "sees", None)
        if not self.look or req.footage is None or not callable(sees) or not sees():
            return {}
        try:
            taken = self.grab(req.footage, lookout.times(req.length))
        except (OSError, subprocess.SubprocessError) as exc:
            log(f"[edit] no pictures for the planner ({type(exc).__name__})")
            return {}
        if not taken:
            return {}
        log(f"[edit] showing the planner {len(taken)} frames")
        return {"images": [image for _, image in taken], "images_note": lookout.note([t for t, _ in taken])}

    def _attempt(self, system: str, prompt: str, req: EditRequest, ctx: EditContext,
                 pictures: dict | None = None) -> PlanResult:
        log("[edit] planning the edit")
        try:
            reply = self.llm.chat_json(system, prompt, think=False, schema=self.schema(), **(pictures or {}))
        except ClippyError as exc:
            return PlanResult(reply="", result=None, errors=[str(exc)])
        reply = reply if isinstance(reply, dict) else {}
        items = verbatim(written(unique(reply.get("operations"))[:MAX_OPERATIONS]), req.text)
        ops, errors = self.catalogue.parse(items)
        result = self.editor.run(req.timeline, ops, ctx) if ops else None
        if result is not None:
            errors += [issue.for_model() for issue in result.issues]
        return PlanResult(reply=str(reply.get("reply") or "").strip(), result=result, operations=ops, errors=errors)


def written(items: list) -> list:
    """Texts the model writes for the video or the post have no long dashes (see text.no_dashes); quotes the user
    gave are restored letter for letter afterwards by `verbatim`."""
    return [{**item, **{k: no_dashes(item[k]) for k in ("text", "title") if isinstance(item.get(k), str)}}
            if isinstance(item, dict) else item for item in items]


def unique(items) -> list:
    """Drops repeated operations (constrained decoding sometimes loops on one)."""
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def verbatim(items: list, request: str) -> list:
    """Texts the user quoted go on the video letter for letter: a small model copying a quote sometimes changes a
    letter or two ("lebánult" for "lebénult"), so a near copy of a quote is replaced by the quote itself."""
    quotes = [next(g for g in m.groups() if g) for m in QUOTED.finditer(request)]
    if not quotes:
        return items
    out = []
    for item in items:
        if isinstance(item, dict):
            item = dict(item)
            for key in VERBATIM_FIELDS:
                value = item.get(key)
                if isinstance(value, str) and value not in quotes:
                    best = max(quotes, key=lambda q: SequenceMatcher(None, q.lower(), value.lower()).ratio())
                    if SequenceMatcher(None, best.lower(), value.lower()).ratio() >= 0.85:
                        item[key] = best
        out.append(item)
    return out

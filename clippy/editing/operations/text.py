"""Text on the video: free text layers, the hook, the call to action and the captions' look."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from ...captions import caption_size, normalize_hex, normalize_highlight
from ...tools import ClippyError
from ..changes import Change
from ..timeline import HEX_COLOR, TEXT_ANIMATIONS, CaptionLayer, TextLayer, TextStyle, Timeline, WordFix
from ..timeref import Span, fold
from . import Applied, EditContext, Operation, operation
from .placement import CAPTION_HEIGHTS, Position, place

TEXT_WIDTH = 0.85
HOOK_STYLE = TextStyle(size=82)


class TextLook(Operation):
    """Optional style fields shared by the text operations; unset fields keep the current look. color and box_color
    accept #RRGGBB hex or colour names (red, orange, yellow, white, black, piros, narancs...). animation: none, fade,
    pop, slide, typewriter."""

    kind: str
    font: str | None = Field(None, max_length=40)
    size: int | None = Field(None, ge=16, le=220)
    color: str | None = Field(None, pattern=HEX_COLOR)
    box: bool | None = None
    box_color: str | None = Field(None, pattern=HEX_COLOR)
    uppercase: bool | None = None
    animation: Literal[TEXT_ANIMATIONS] | None = None

    @field_validator("color", "box_color", mode="before")
    @classmethod
    def _clean_color(cls, value):
        if value is None:
            return None
        norm = normalize_hex(str(value))
        return norm if norm is not None else value

    def styled(self, style: TextStyle) -> TextStyle:
        changes = {k: getattr(self, k) for k in ("font", "size", "color", "box", "box_color", "uppercase", "animation")
                   if getattr(self, k) is not None}
        return style.evolve(**changes)


def text_layer(timeline: Timeline, layer_id: str) -> TextLayer:
    layer = timeline.layer(layer_id)
    if layer is None or layer.kind != "text":
        raise ClippyError(key="edit.no_layer", layer=layer_id)
    return layer


@operation
class AddText(TextLook):
    kind: Literal["add_text"] = "add_text"
    text: str = Field(min_length=1, max_length=200)
    position: Position = "top"
    span: Span | None = None

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        layer = TextLayer(id=ctx.new_id(timeline, "text"), text=self.text, style=self.styled(TextStyle()),
                          transform=place(self.position, TEXT_WIDTH), span=ctx.span(self.span))
        return timeline.with_layer(layer), [Change.added("text", text=self.text)]


@operation
class EditText(TextLook):
    kind: Literal["edit_text"] = "edit_text"
    layer: str
    text: str | None = Field(None, min_length=1, max_length=200)
    position: Position | None = None
    span: Span | None = None

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        old = text_layer(timeline, self.layer)
        update = {"style": self.styled(old.style)}
        if self.text is not None:
            update["text"] = self.text
        if self.position is not None:
            update["transform"] = place(self.position, old.transform.width, old.transform.opacity)
        if self.span is not None:
            update["span"] = ctx.span(self.span)
        new = old.evolve(**update)
        subject, params = ctx.describe(new)
        return timeline.replacing(new), [Change.changed(subject, **params)]


class RoleText(TextLook):
    """The hook and the CTA are text layers with a role: the renderer times them (first / last seconds). Without
    text it only moves or restyles the existing one."""

    kind: str
    text: str | None = Field(None, min_length=1, max_length=120)
    position: Position | None = None
    role: ClassVar[str] = "hook"
    default_position: ClassVar[str] = "top"

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        old = timeline.text_with_role(self.role)
        if old is None:
            if self.text is None:
                raise ClippyError(key="edit.no_layer", layer=self.role)
            base = HOOK_STYLE if self.role == "hook" else TextStyle()
            layer = TextLayer(id=self.role, role=self.role, text=self.text, style=self.styled(base),
                              transform=place(self.position or self.default_position, TEXT_WIDTH))
            return timeline.with_layer(layer), [Change.added(self.role, text=self.text)]
        update = {"text": self.text or old.text, "style": self.styled(old.style)}
        if self.position is not None:
            update["transform"] = place(self.position, old.transform.width, old.transform.opacity)
        new = old.evolve(**update)
        return timeline.replacing(new), [Change.changed(self.role, text=new.text)]


@operation
class SetHook(RoleText):
    kind: Literal["set_hook"] = "set_hook"
    role: ClassVar[str] = "hook"


@operation
class SetCta(RoleText):
    kind: Literal["set_cta"] = "set_cta"
    role: ClassVar[str] = "cta"
    default_position: ClassVar[str] = "bottom"


@operation
class StyleCaptions(Operation):
    """size is the exact size, only for a number the user names; for bigger or smaller use scale, a multiplier of the
    current size (1.25 = bigger, 0.8 = smaller), never both. highlight is the active word colour (preset name or
    #RRGGBB), color is the base text colour (#RRGGBB or name), position is vertical height 0.1..0.95 from top."""

    kind: Literal["style_captions"] = "style_captions"
    visible: bool | None = None
    font: str | None = Field(None, max_length=40)
    size: int | None = Field(None, ge=24, le=160)
    scale: float | None = Field(None, ge=0.5, le=2.0)
    highlight: str | None = None
    color: str | None = Field(None, pattern=HEX_COLOR)
    outline_color: str | None = Field(None, pattern=HEX_COLOR)
    outline_width: int | None = Field(None, ge=0, le=20)
    box: bool | None = None
    box_color: str | None = Field(None, pattern=HEX_COLOR)
    speaker_colors: bool | None = None
    uppercase: bool | None = None
    height: Literal["high", "middle", "low"] | None = None
    position: float | None = Field(None, ge=0.1, le=0.95)
    language: Literal["hu", "en", "spoken"] | None = None

    @field_validator("highlight", mode="before")
    @classmethod
    def _clean_highlight(cls, value):
        if value is None:
            return None
        norm = normalize_highlight(str(value))
        if norm is None:
            raise ValueError(f"invalid highlight colour: {value!r}")
        return norm

    @field_validator("color", "outline_color", "box_color", mode="before")
    @classmethod
    def _clean_cap_color(cls, value):
        if value is None:
            return None
        norm = normalize_hex(str(value))
        return norm if norm is not None else value

    @model_validator(mode="after")
    def _one_size(self):
        if self.size is not None and self.scale is not None:
            raise ValueError("give either size or scale, not both")
        return self

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        old = next(iter(timeline.layers_of("captions")), None)
        update = {k: getattr(self, k)
                  for k in ("visible", "font", "size", "highlight", "color", "outline_color", "outline_width",
                            "box", "box_color", "speaker_colors", "uppercase", "position")
                  if getattr(self, k) is not None}
        if self.scale is not None:
            update["size"] = caption_size((old or CaptionLayer(id="captions")).size * self.scale)
        if self.language is not None:
            update["language"] = None if self.language == "spoken" else self.language
        if self.height is not None and self.position is None:
            update["position"] = CAPTION_HEIGHTS[self.height]
        if old is None:
            layer = CaptionLayer(id="captions", **update)
            return timeline.with_layer(layer), [Change.added("captions")]
        action = Change.removed if update.get("visible") is False else Change.changed
        return timeline.replacing(old.evolve(**update)), [action("captions")]


@operation
class FixCaption(Operation):
    """Correct a misheard word or phrase in the captions (find = as it is written now, replace = what is said)."""

    kind: Literal["fix_caption"] = "fix_caption"
    find: str = Field(min_length=1, max_length=120)
    replace: str = Field(min_length=1, max_length=120)

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        target = " ".join(t for t in (fold(x) for x in self.find.split()) if t)
        heard = " ".join(fold(w["word"]) for w in ctx.resolver.words)
        if not target or f" {target} " not in f" {heard} ":
            raise ClippyError(key="edit.no_word", word=self.find)
        old = next(iter(timeline.layers_of("captions")), None) or CaptionLayer(id="captions")
        fixes = tuple(f for f in old.fixes if " ".join(fold(x) for x in f.find.split()) != target)
        new = old.evolve(fixes=(*fixes, WordFix(find=self.find, replace=self.replace)))
        change = Change.changed("caption_word", find=self.find, replace=self.replace)
        return (timeline.replacing(new) if timeline.layer(old.id) else timeline.with_layer(new)), [change]

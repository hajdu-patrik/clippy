"""Pictures on the video and its colours: image / logo overlays, colour adjustments, LUTs."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..assets import AssetKind
from ..changes import Change
from ...tools import ClippyError
from ..timeline import REGION_EFFECTS, Box, ColorAdjust, ColorLayer, ImageLayer, RegionLayer, Timeline
from ..timeref import Span
from . import Applied, EditContext, Operation, operation
from .placement import Position, place

COLOR_ID = "color"
MAX_TRACK_GAP = 1.0


@operation
class AddOverlay(Operation):
    kind: Literal["add_overlay"] = "add_overlay"
    asset: str
    position: Position = "top-right"
    width: float = Field(0.25, gt=0.02, le=1)
    opacity: float = Field(1.0, ge=0.05, le=1)
    span: Span | None = None

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        asset = ctx.assets.require(self.asset, AssetKind.IMAGE)
        layer = ImageLayer(id=ctx.new_id(timeline, "image"), name=asset.name, asset=asset.id,
                           transform=place(self.position, self.width, self.opacity), span=ctx.span(self.span))
        return timeline.with_layer(layer), [Change.added("overlay", name=asset.name)]


def color_layer(timeline: Timeline) -> ColorLayer:
    return timeline.layer(COLOR_ID) or ColorLayer(id=COLOR_ID)


def with_color(timeline: Timeline, layer: ColorLayer) -> Timeline:
    return timeline.replacing(layer) if timeline.layer(COLOR_ID) else timeline.with_layer(layer)


@operation
class Color(Operation):
    """Absolute values; unset fields keep the current setting (neutral: brightness 0, contrast 1, 6500 K…)."""

    kind: Literal["color"] = "color"
    brightness: float | None = Field(None, ge=-1, le=1)
    contrast: float | None = Field(None, ge=0, le=3)
    saturation: float | None = Field(None, ge=0, le=3)
    gamma: float | None = Field(None, ge=0.1, le=4)
    temperature: int | None = Field(None, ge=1000, le=40000)
    vibrance: float | None = Field(None, ge=-2, le=2)

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        layer = color_layer(timeline)
        changes = {k: getattr(self, k) for k in ColorAdjust.model_fields if getattr(self, k) is not None}
        layer = layer.evolve(adjust=layer.adjust.evolve(**changes))
        return with_color(timeline, layer), [Change.changed("color")]


@operation
class ApplyLut(Operation):
    kind: Literal["apply_lut"] = "apply_lut"
    asset: str
    strength: float = Field(1.0, ge=0, le=1)

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        asset = ctx.assets.require(self.asset, AssetKind.LUT)
        layer = color_layer(timeline).evolve(lut=asset.id, strength=self.strength)
        return with_color(timeline, layer), [Change.added("lut", name=asset.name)]


@operation
class HideRegion(Operation):
    """Hides a part of the picture over a span: effect blur or pixelate. The part is a fixed box (x, y, w, h as
    fractions of the frame from its top-left corner) or a face track from the state, which the box follows; give
    exactly one of them. A box that covers something other than a face (a logo, a number plate) can follow it as it
    moves: follow true, with the box where the thing is at the span's start. No span = the whole clip."""

    kind: Literal["hide_region"] = "hide_region"
    effect: Literal[REGION_EFFECTS] = "blur"
    box: Box | None = None
    track: int | None = Field(None, ge=0)
    follow: bool = False
    span: Span | None = None
    strength: float = Field(0.6, ge=0.05, le=1)

    def apply(self, timeline: Timeline, ctx: EditContext) -> Applied:
        if (self.box is None) == (self.track is None):
            raise ClippyError(key="edit.one_region")
        if self.follow and (self.box is None or timeline.format == "16:9"):
            raise ClippyError(key="edit.follow_box")
        out = ctx.span(self.span)
        if self.track is not None:
            self._check_track(timeline, ctx, out)
        layer = RegionLayer(id=ctx.new_id(timeline, "region"), effect=self.effect, box=self.box, track=self.track,
                            base=timeline.base_key() if self.track is not None else None, follow=self.follow,
                            strength=self.strength, span=out)
        return timeline.with_layer(layer), [Change.added(f"region_{self.effect}")]

    def _check_track(self, timeline: Timeline, ctx: EditContext, out) -> None:
        track = ctx.tracks.get(self.track)
        if track is None:
            raise ClippyError(key="edit.no_track", track=self.track,
                              known=", ".join(map(str, sorted(ctx.tracks))) or "none")
        if timeline.format == "16:9":
            raise ClippyError(key="edit.track_format")
        start, end = (out.start, out.end) if out else (0.0, ctx.resolver.duration)
        if not track.seen_in(start, end):
            raise ClippyError(key="edit.track_absent", track=track.id, start=round(track.start, 1),
                              end=round(track.end, 1))
        if track.gap_within(start, end) > MAX_TRACK_GAP:
            raise ClippyError(key="edit.track_gap", track=track.id, gap=MAX_TRACK_GAP)

"""Renders a timeline version: the base only when its key is new, then the finishing pass for the chosen profile."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from ... import audio
from ...render import Encoder, fonts_dir_for, prepare_fonts
from ...concurrency import RENDER
from ...tools import log, move_atomic, report_span
from ..assets import AssetIndex
from ..timeline import Timeline
from .base import BaseRender, BaseRenderer, BaseStore
from .finishing import FINAL, FinishingRenderer, RenderProfile


@dataclass(frozen=True)
class TimelineRender:
    video: Path
    base: BaseRender
    info: dict


class TimelineRenderer:
    def __init__(self, project, store: BaseStore, finisher: FinishingRenderer | None = None):
        self.project, self.store = project, store
        opts = getattr(project, "opts", None)
        encoder = getattr(opts, "encoder", "auto")
        tracker = (getattr(opts, "tracker", "auto"), getattr(opts, "tracker_model", ""))
        self.finisher = finisher or FinishingRenderer(Encoder.choose(encoder), tracker)

    def base(self, timeline: Timeline) -> tuple[BaseRender, bool]:
        key = timeline.base_key()
        cached = self.store.get(key)
        if cached is not None:
            log("[render] base: cached")
            return cached, True
        work = self.project.storage.scratch(self.project.scratch_root)
        try:
            return self.store.put(key, BaseRenderer(self.project).render(timeline, work)), False
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def speech(self, timeline: Timeline, base: BaseRender) -> Path | None:
        """Separate processed speech track when audio mode or source ducking differs from what is baked into base."""
        same_mode = base.info.get("audio_mode", "voice") == timeline.audio.mode
        same_duck = float(base.info.get("source_music_duck_db") or 0.0) == timeline.audio.source_music_duck_db
        if (same_mode and same_duck) or not base.intervals:
            return None
        target = self.store.speech_path(timeline.speech_key())
        if target.is_file():
            log("[render] speech: cached")
            return target
        p = self.project.prepare()
        audio_src = p.audio_source(timeline.audio.source_music_duck_db) or p.video
        audio.render_speech(audio_src, base.intervals, timeline.audio.mode, target)
        return target

    def render(self, timeline: Timeline, assets: AssetIndex, out_file: Path, profile: RenderProfile = FINAL,
               caption_language: str | None = None, joined: dict[int, Path] | None = None,
               previous: tuple[Timeline, Path] | None = None) -> TimelineRender:
        with report_span(0.0, 0.85):
            base, _ = self.base(timeline)
        video_copy = None
        if previous is not None and profile == FINAL:
            prev_timeline, prev_video = previous
            if prev_video.is_file() and prev_timeline.visual_key() == timeline.visual_key():
                video_copy = prev_video
                log("[render] picture unchanged: copying video stream")
        speech_file = self.speech(timeline, base)
        work = self.project.storage.scratch(self.project.scratch_root)
        try:
            fonts_dir = "fonts"
            translate = None
            source = None
            if video_copy is None:
                fonts = prepare_fonts(self.project.storage.cache("fonts"))
                fonts_dir = fonts_dir_for(work, fonts)
                translate = self.project.caption_translator(caption_language)
                source = self.project.prepare().video if timeline.format == "16:9" else None
            draft = work / out_file.name
            with report_span(0.85, 1.0), RENDER.hold():
                info = self.finisher.render(timeline, base, assets, work, fonts_dir, draft, profile, translate,
                                            source=source, joined=joined, video_copy=video_copy,
                                            speech_file=speech_file)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            if draft.with_suffix(".jpg").is_file():
                move_atomic(draft.with_suffix(".jpg"), out_file.with_suffix(".jpg"))
            move_atomic(draft, out_file)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return TimelineRender(out_file, base, {**base.info, **info})


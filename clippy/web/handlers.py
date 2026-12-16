"""What each kind of job does: every kind is a JobHandler that gets a JobContext (the chat, its clips and the ways
to render, store and show a clip version) and returns the text of its finished card."""

from __future__ import annotations

import time
import traceback
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from .. import audio, covers, modes, promo, recovery
from ..concurrency import RENDER, GuardedLLM
from ..editing.assets import AssetService
from ..editing.operations.audio import SetSound
from ..editing.operations.text import EditText, StyleCaptions
from ..editing.render.base import BaseRender, BaseStore
from ..editing.render.planner import TimelineRenderer
from ..editing.repository import TimelineRepository
from ..facetracks import FaceTrack
from ..highlights import Clip, text_language_name, write_texts
from ..i18n import t
from ..llm import create_llm, create_smart_llm
from ..pipeline import Options, Project, post_text
from ..publish import PostText, Upload, unconfirmed
from ..publish.registry import LABELS, POSTING
from ..render import prepare_fonts
from ..settings import Settings
from ..tools import ClippyError, SharedProgress, atomic_write_text, log, read_json, report_span
from . import cover_retry, montage, promo_web, results, schedule
from .agent import RENDER_KEYS
from .clips import caption_of, slim_info
from .kit import StyleKit
from .progress import CLIP_STAGES
from .texts import NEW_TITLE, PLACEHOLDER_TITLE, english, tx

if TYPE_CHECKING:
    from .jobs import Runner

AUTO_POST_MIN = 65
GAMING = "20"


def job_text(kind: str, payload: dict) -> dict:
    clips = payload.get("clips")
    if kind == "undo" and isinstance(clips, list):
        return tx("job.undo", clip=clips[0])
    if kind == "style" and isinstance(clips, list):
        return tx("job.style", clip=clips[0])
    if kind == "edit" and isinstance(clips, list):
        return tx("job.edit", clip=clips[0]) if len(clips) == 1 else tx("job.edit_many", count=len(clips))
    return tx(f"job.{kind}", n=payload.get("n"), clip=payload.get("clip"),
              count=len(clips) if isinstance(clips, list) else None)


@dataclass(frozen=True)
class Job:
    id: int
    chat_id: int
    kind: str
    payload: dict
    card: int = field(default=0, compare=False)

    @property
    def label_t(self) -> dict:
        return job_text(self.kind, self.payload)

    @property
    def label(self) -> str:
        return english(self.label_t)


def short_error(exc: Exception) -> str:
    if isinstance(exc, ClippyError) and exc.key:
        return english(tx(exc.key, **exc.params))
    if isinstance(exc, ClippyError):
        return str(exc)[:160]
    return english(tx("error.internal", kind=type(exc).__name__))


def expected_clips(payload: dict) -> int:
    clips = payload.get("clips")
    if isinstance(clips, list):
        return len(clips)
    return int(payload.get("n") or 1)


class JobContext:
    def __init__(self, runner: Runner, job: Job):
        self.runner, self.job, self.db = runner, job, runner.db
        self._gallery: dict | None = None

    @property
    def chat(self) -> dict:
        chat = self.db.get_chat(self.job.chat_id)
        if chat is None:
            raise ClippyError(key="error.chat_deleted")
        return chat

    def options(self, extra: dict | None = None) -> Options:
        """The chat's settings, the job's own, then what earlier failed attempts changed (see recovery)."""
        return Options.from_dict({**(self.chat.get("options") or {}), **(extra or {}),
                                  **(self.job.payload.get("fixes") or {})})

    def note(self, key: str, **params) -> None:
        self.say(t(key, **params), data={"t": tx(key, **params)})

    def project(self, source: str, opts: Options) -> Project:
        return self.runner.project_for(self.job.chat_id, source, opts)

    def current_clips(self) -> list[dict]:
        return self.db.current_clips(self.job.chat_id)

    def render(self, proj: Project, clip: Clip, number: int, version: int, overrides: dict) -> dict:
        """The files of a new version; nothing is stored until `store`, the commit point."""
        return proj.render(clip, self.runner.storage.chat_clips(self.job.chat_id), f"clip_{number:02d}_v{version}",
                           overrides, keep_base=True)

    def keep_base(self, row: dict, info: dict) -> None:
        """The editor's base made in the same pass as a new clip goes into the base cache, so the clip's first edit
        skips the base render. Kept only when the editor's timeline asks for exactly these frames."""
        base = info.get("base") or {}
        if not base.get("video"):
            return
        video = Path(base["video"])
        try:
            timeline = TimelineRepository(self.db).of(row, self.chat.get("options") or {})
            cut, camera, sound = timeline.cut, timeline.camera, timeline.audio
            same = (not cut.removed and (cut.source.start, cut.source.end) == (row["clip"]["start"], row["clip"]["end"])
                    and (camera.layout, camera.punch, camera.tighten) == (base["layout"], base["punch"], base["tighten"])
                    and (sound.mode, sound.source_music_duck_db) == (base["audio"], float(base["duck"] or 0.0)))
            if same and video.is_file():
                slim = {k: v for k, v in info.items() if k not in ("base", "mp4", "jpg", "txt")}
                slim.update(audio_mode=sound.mode, source_music_duck_db=sound.source_music_duck_db)
                BaseStore(self.runner.storage.chat_base(self.job.chat_id)).put(timeline.base_key(), BaseRender(
                    video, float(info["duration_out"]), base["fps"], base["rate"], base["words"],
                    tuple(tuple(i) for i in base["intervals"]), {**slim, "hook": ""},
                    tuple(FaceTrack.from_dict(t) for t in base.get("tracks", ()))))
        finally:
            video.unlink(missing_ok=True)

    def store(self, number: int, version: int, clip: dict, overrides: dict, info: dict, mp4: str, jpg: str, txt: str,
              timeline: str | None = None) -> dict:
        """Saves a clip version, copies it to the library and shows it in the chat."""
        row = self.db.add_clip(self.job.chat_id, number, version, clip, overrides, slim_info(info), mp4, jpg, txt,
                               timeline)
        self.runner.library.publish(self.chat, row)
        self._show(row)
        return row

    def remember(self) -> None:
        progress = self.runner.progress.get(self.job.id)
        if progress is not None:
            progress.save()

    def show(self, row: dict) -> None:
        self.runner.hub.publish(self.job.chat_id, {"type": "clip",
                                                   "clip": self.runner.presenter.present(row, current=True)})

    def say(self, content: str, kind: str = "text", data: dict | None = None) -> None:
        msg = self.db.add_message(self.job.chat_id, "assistant", content, kind=kind, data=data)
        self.runner.hub.publish(self.job.chat_id, {"type": "message", "message": msg})

    def _show(self, row: dict) -> None:
        chat_id = self.job.chat_id
        if self._gallery is None:
            self._gallery = self.db.add_message(chat_id, "assistant", "", kind="clips", data={"clip_ids": [row["id"]]})
        else:
            ids = self._gallery["data"]["clip_ids"] + [row["id"]]
            self._gallery = self.db.update_message(self._gallery["id"], data={"clip_ids": ids})
        self.runner.hub.publish(chat_id, {"type": "clip", "clip": self.runner.presenter.present(row, current=True)})
        self.runner.hub.publish(chat_id, {"type": "message", "message": self._gallery})


def render_options(opts: dict) -> dict:
    return {k: v for k, v in opts.items() if k in RENDER_KEYS}


class JobHandler(ABC):
    kind = ""
    stages: tuple[str, ...] = ("render",)

    @abstractmethod
    def run(self, ctx: JobContext) -> dict: ...

    @staticmethod
    def apply_kit(ctx: JobContext, proj: Project, first: int) -> int:
        """The style kit's logo and outro on the clips this job made (once, a retry skips what has it)."""
        ops = StyleKit(ctx.runner.storage).operations(ctx.job.chat_id)
        done = ctx.job.payload.setdefault("kit", [])
        rows = [c for c in ctx.current_clips() if c["number"] >= first and c["number"] not in done]
        if not ops or not rows:
            return 0
        applied = 0
        for i, row in enumerate(rows, 1):
            log(f"[render] style kit {i}/{len(rows)}  #{row['number']}")
            try:
                outcome = ctx.runner.edit_service(proj).apply(proj, ctx.chat, row, ops, t("kit.applied"))
            except ClippyError as exc:
                ctx.note("note.kit_failed", clip=row["number"], error=short_error(exc))
                continue
            applied += EditJob.report(ctx, row, outcome)
            done.append(row["number"])
            ctx.remember()
        return applied

    @staticmethod
    def render_new(ctx: JobContext, proj: Project, clips: list[Clip], overrides: dict) -> int:
        """Clips render side by side (as many as there are render slots) but are stored in order, one by one, each
        all or nothing; the numbers are reserved up front, which is safe because a chat runs one job at a time."""
        first, total = ctx.db.next_number(ctx.job.chat_id), len(clips)
        for clip in clips[RENDER.slots:]:
            proj.prefetch(clip)

        def one(k: int, clip: Clip) -> dict:
            log(f"[render] {k + 1}/{total}  #{first + k}")
            return ctx.render(proj, clip, first + k, 1, overrides)

        def keep(k: int, info: dict) -> None:
            row = ctx.store(first + k, 1, clips[k].to_dict(), overrides, info, info["mp4"], info["jpg"], info["txt"])
            ctx.keep_base(row, info)

        shared = SharedProgress(total)
        failed: list[tuple[int, Exception]] = []
        stored = 0
        with ThreadPoolExecutor(max_workers=min(RENDER.slots, total), thread_name_prefix="clippy-render") as pool:
            tasks = [pool.submit(shared.wrap(k, one), k, clip) for k, clip in enumerate(clips)]
            try:
                for k, task in enumerate(tasks):
                    try:
                        info = task.result()
                    except ClippyError as exc:
                        if exc.key == "error.chat_deleted":
                            raise
                        failed.append((k, exc))
                        continue
                    except Exception as exc:
                        failed.append((k, exc))
                        continue
                    keep(k, info)
                    stored += 1
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise
        lost: list[tuple[int, Exception]] = []
        for k, exc in failed:
            fix = recovery.diagnose(exc, proj.opts.to_dict())
            if fix is not None:
                log(f"[retry] clip #{first + k} failed ({type(exc).__name__}); once more: {fix.reason}")
                proj.opts = proj.opts.merged(fix.options)
                try:
                    keep(k, one(k, clips[k]))
                    stored += 1
                    continue
                except Exception as again:
                    exc = again
            lost.append((k, exc))
            if not isinstance(exc, ClippyError):
                log("".join(traceback.format_exception(exc)).rstrip())
        if lost and not stored:
            raise lost[0][1]
        for k, exc in lost:
            ctx.note("note.clip_failed", clip=first + k, error=short_error(exc))
        return stored


class GenerateJob(JobHandler):
    kind = "generate"
    stages = CLIP_STAGES

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        mode = modes.checked(p)
        same_video = chat.get("source") == p["url"]
        chat_opts = {**StyleKit(ctx.runner.storage).render_options(), **(chat.get("options") or {}), **mode.options,
                     **p.get("options", {})}
        ctx.db.update_chat(chat["id"], source=p["url"], options=chat_opts)
        proj = ctx.project(p["url"], ctx.options())
        proj.on_stem = lambda stem, src: (ctx.runner.note_stem(chat["id"], stem),
                                          ctx.db.register_chat_source(chat["id"], stem, src))
        proj.prepare()
        if proj.video_stem:
            ctx.runner.note_stem(chat["id"], proj.video_stem)
            ctx.db.register_chat_source(chat["id"], proj.video_stem, p["url"])
        if getattr(proj, "is_stream", False) and chat_opts.get("layout", "auto") == "auto":
            log("stream: facecam on top, game below")
            chat_opts["layout"] = "stream"
            ctx.db.update_chat(chat["id"], options=chat_opts)
        title = p.get("title") or proj.title
        updates = {"video_title": title, "video_id": proj.video_stem}
        if chat["title"] in (NEW_TITLE, "", PLACEHOLDER_TITLE) or chat["title"].startswith("http"):
            updates["title"] = title[:80]
        ctx.runner.hub.publish(chat["id"], {"type": "chat", "chat": ctx.db.update_chat(chat["id"], **updates)})
        existing = [Clip.from_dict(c["clip"]) for c in ctx.current_clips()] if same_video else []
        found = mode.find(proj, modes.brief_of(p, existing, results.unified_lessons(ctx.db, ctx.runner.storage)))
        first = ctx.db.next_number(chat["id"])
        n = self.render_new(ctx, proj, found.clips, render_options(chat_opts))
        self.apply_kit(ctx, proj, first)
        if p.get("autopost") and not p.get("planned"):
            numbers = [c["number"] for c in ctx.current_clips() if c["number"] >= first]
            p["planned"] = True
            ctx.remember()
            planned = schedule.plan_in_slots(ctx.db, ctx.runner, chat["id"], numbers, p["autopost"])
            for row in ctx.current_clips():
                if row["number"] in numbers:
                    ctx.show(row)
            if planned:
                return tx("done.generate_planned", n=n, title=proj.title, count=len(planned))
        if p.get("post") and not p.get("posted"):
            p["posted"] = True
            ctx.remember()
            self.post_new(ctx, first, p["post"])
        if (p.get("montage") or mode.montage) and not p.get("montage_done"):
            story = found.candidates or self.judged(proj, found.clips, chat_opts)
            self.build_montage(ctx, proj, first, lambda rows: mode.order(rows, found, first) or modes.story(rows, story, first))
            p["montage_done"] = True
            ctx.remember()
        follow = p.get("then_edit") or mode.follow_up(p)
        if follow and not p.get("edit_queued"):
            numbers = [c["number"] for c in ctx.current_clips() if c["number"] >= first]
            if numbers:
                p["edit_card"] = ctx.runner.submit(chat["id"], "edit", {"type": "edit", "clips": numbers, **follow}).card
            p["edit_queued"] = True
            ctx.remember()
            if numbers:
                return tx("done.generate_then_edit", n=n, title=title)
        return tx("done.generate", n=n, title=title)

    @staticmethod
    def judged(proj: Project, clips: list[Clip], opts: dict) -> tuple:
        """The clips judged as montage elements when the job asked for the story order; nothing otherwise, and
        nothing when the judging does not cover every clip."""
        if not opts.get("dramatic_order"):
            return ()
        found = proj.fuse(clips, "montage_element")
        return tuple(found) if len(found) == len(clips) else ()

    @staticmethod
    def build_montage(ctx, proj: Project, first: int, arrange=None) -> None:
        """The new moments joined into one clip, as a new version of the one that opens it."""
        planned = montage.joins([c for c in ctx.current_clips() if c["number"] >= first], arrange)
        if planned is None:
            return
        row, ops = planned
        log(f"[render] montage of {len(ops) + 1} moments on #{row['number']}")
        try:
            outcome = ctx.runner.edit_service(proj).apply(proj, ctx.chat, row, ops, t("montage.made", n=len(ops) + 1))
        except ClippyError as exc:
            ctx.note("note.montage_failed", error=short_error(exc))
            return
        EditJob.report(ctx, row, outcome)

    @staticmethod
    def post_new(ctx, first: int, post: dict) -> None:
        """A daily pick's clip goes out at its time; past that time, right away. A weak pick (a test stream, a clip
        with nothing to show) is left for the user instead of going out by itself."""
        options = {"youtube": {"privacy": "public", "category": GAMING}}
        for row in ctx.current_clips():
            if row["number"] < first:
                continue
            score = float((row.get("clip") or {}).get("score") or 0)
            if score < AUTO_POST_MIN:
                ctx.note("daily.not_posted", clip=row["number"], score=round(score), min=AUTO_POST_MIN)
                continue
            if float(post["at"]) > time.time() + schedule.MIN_AHEAD:
                schedule.post_at(ctx.db, ctx.runner, ctx.job.chat_id, row["number"], post["platforms"], options,
                                 float(post["at"]))
            else:
                ctx.runner.submit(ctx.job.chat_id, "publish", {"clip": row["number"], "platforms": post["platforms"],
                                                              "options": options})


class MoreJob(JobHandler):
    kind = "more"
    stages = ("select", "render")

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        if not chat.get("source"):
            raise ClippyError(key="error.no_video")
        opts = ctx.options(p.get("options"))
        proj = ctx.project(chat["source"], opts)
        existing = [Clip.from_dict(c["clip"]) for c in ctx.current_clips()]
        clips = proj.select(n=p.get("n", 3), exclude=existing, instructions=p.get("instructions") or "", opts=opts,
                            lessons=results.unified_lessons(ctx.db, ctx.runner.storage))
        first = ctx.db.next_number(chat["id"])
        n = self.render_new(ctx, proj, clips, render_options({**(chat.get("options") or {}), **p.get("options", {})}))
        self.apply_kit(ctx, proj, first)
        if p.get("montage") and not p.get("montage_done"):
            story = GenerateJob.judged(proj, clips, {**(chat.get("options") or {}), **p.get("options", {})})
            GenerateJob.build_montage(ctx, proj, first, lambda rows: modes.story(rows, story, first))
            p["montage_done"] = True
            ctx.remember()
        return tx("done.more", n=n)


class EditJob(JobHandler):
    """Any change to existing clips: the edit service plans it with the LLM and renders the new versions."""

    kind = "edit"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        if not chat.get("source"):
            raise ClippyError(key="error.no_video")
        rows = {c["number"]: c for c in ctx.current_clips()}
        done = p.setdefault("done", [])
        numbers = list(dict.fromkeys(n for n in p["clips"] if n in rows and n not in done))
        if not numbers and not done:
            raise ClippyError(key="error.no_clip", clip=", ".join(map(str, p["clips"])))
        proj = ctx.project(chat["source"], ctx.options(p.get("options"))).prepare()
        attached = tuple(p.get("attachments") or ())

        def one(i: int, number: int):
            log(f"[edit] clip #{number} ({i + 1}/{len(numbers)})")
            return ctx.runner.edit_service(proj).edit(proj, chat, rows[number], p["request"], attached)

        edited, shared, failed = len(done), SharedProgress(max(1, len(numbers))), []
        with ThreadPoolExecutor(max_workers=max(1, min(RENDER.slots, len(numbers))),
                                thread_name_prefix="clippy-edit") as pool:
            tasks = [pool.submit(shared.wrap(i, one), i, number) for i, number in enumerate(numbers)]
            try:
                for number, task in zip(numbers, tasks):
                    try:
                        outcome = task.result()
                    except ClippyError as exc:
                        if exc.key == "error.chat_deleted":
                            raise
                        failed.append((number, exc))
                        continue
                    except Exception as exc:
                        failed.append((number, exc))
                        continue
                    edited += self.report(ctx, rows[number], outcome)
                    done.append(number)
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise
        if failed and len(failed) == len(numbers):
            raise failed[0][1]
        for number, exc in failed:
            ctx.note("note.edit_failed", clip=number, error=short_error(exc))
        if not edited:
            return tx("done.nothing")
        return tx("done.edit", clip=numbers[0]) if len(numbers) == 1 else tx("done.edit_many", count=edited)

    @staticmethod
    def report(ctx: JobContext, row: dict, outcome) -> int:
        if outcome.question:
            ctx.say(outcome.reply or outcome.question)
            return 0
        if outcome.notice or outcome.errors:
            key, params = (outcome.notice, {}) if outcome.notice else ("edit.failed", {"detail": outcome.errors[0]})
            ctx.say(t(key, **params), data={"t": tx(key, **params), "reply": outcome.reply})
            return 0
        if outcome.version is None:
            if outcome.reply:
                ctx.say(outcome.reply)
            return 0
        v = outcome.version
        stored = ctx.store(row["number"], row["version"] + 1, v.clip, row.get("overrides") or {}, v.info, v.mp4, v.jpg,
                           v.txt, v.timeline)
        ctx.say(outcome.reply, kind="changes", data={"number": row["number"], "version": stored["version"],
                                                     "changes": [c.model_dump() for c in outcome.changes]})
        for notice in v.info.get("notices") or ():
            ctx.note(notice["key"], **notice["params"])
        return 1


class TextsJob(JobHandler):
    """New titles and descriptions for existing clips: the LLM writes them from what is said in each clip; the post
    text file and the library copy follow, the video stays as it is."""

    kind = "texts"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        if not chat.get("source"):
            raise ClippyError(key="error.no_video")
        rows = [c for c in ctx.current_clips() if c["number"] in set(p.get("clips") or [])]
        if not rows:
            raise ClippyError(key="error.no_clip", clip=", ".join(map(str, p.get("clips") or [])))
        proj = ctx.project(chat["source"], ctx.options()).prepare()
        clips = [Clip.from_dict(row["clip"]) for row in rows]
        log(f"[edit] writing titles and descriptions for {len(clips)} clip(s)")
        language = text_language_name(ctx.options().captions, proj.spoken_language)
        base_llm = create_llm(proj.opts.llm, proj.opts.model, ctx.runner.storage)
        smart_raw = (create_smart_llm(base_llm, ctx.runner.storage)
                     if proj.opts.llm is None and proj.opts.model is None else base_llm)
        llm = GuardedLLM(smart_raw)
        changed = write_texts(llm, clips, proj.words, proj.title, language,
                              lessons=results.unified_lessons(ctx.db, ctx.runner.storage))
        links = Settings(ctx.runner.storage).profile_links()
        for row, clip in zip(rows, clips):
            data = {**row["clip"], "title": clip.title, "description": clip.description, "question": clip.question,
                    "topic": clip.topic, "alt_title": clip.alt_title, "hook": clip.hook, "alt_hook": clip.alt_hook,
                    "hook_formula": clip.hook_formula, "platform_texts": clip.platform_texts}
            stored = ctx.db.update_clip_texts(row["id"], data)
            if stored.get("jpg"):
                covers.make(Path(stored["jpg"]), clip.title, clip.alt_title,
                            prepare_fonts(ctx.runner.storage.cache("fonts")))
            if stored.get("txt"):
                atomic_write_text(Path(stored["txt"]), post_text(clip, chat["source"], stored["info"] or {}, links))
            ctx.runner.library.publish(chat, stored)
            ctx.runner.hub.publish(chat["id"], {"type": "clip",
                                                "clip": ctx.runner.presenter.present(stored, current=True)})
        return tx("done.texts", count=changed)


class UndoJob(JobHandler):
    """The previous version of a clip comes back as a new version, without the LLM and without rendering."""

    kind = "undo"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        chat, number = ctx.chat, ctx.job.payload["clips"][0]
        if not chat.get("source"):
            raise ClippyError(key="error.no_video")
        row = ctx.db.current_clip(chat["id"], number)
        if row is None:
            raise ClippyError(key="error.no_clip", clip=number)
        proj = ctx.project(chat["source"], ctx.options())
        outcome = ctx.runner.edit_service(proj).undo(chat["id"], number)
        return tx("done.undo", clip=number) if EditJob.report(ctx, row, outcome) else tx("done.nothing")


def post_of(row: dict, variant: str = "a", platform: str = "") -> PostText:
    """What goes up with the video: the clip's title (the B title for variant "b") and the caption part of its post
    text (not the notes), swapping in the platform-native teaser when one was crafted."""
    clip = Clip.from_dict(row["clip"])
    txt = Path(row["txt"]) if row.get("txt") else None
    caption = caption_of(txt.read_text(encoding="utf-8")) if txt and txt.is_file() else ""
    plat_lead = (clip.platform_texts or {}).get(platform) if platform else ""
    if plat_lead and caption and clip.description and caption.startswith(clip.description):
        caption = plat_lead + caption[len(clip.description):]
    elif plat_lead and not caption:
        caption = plat_lead
    title = clip.alt_title if variant == "b" and clip.alt_title else clip.title
    return PostText(title, caption or clip.description or clip.title, tuple(clip.hashtags))


def problem_of(exc: Exception) -> dict:
    if isinstance(exc, ClippyError):
        return tx(exc.key, **exc.params) if exc.key else tx("error.plain", error=str(exc))
    return tx("error.internal", kind=type(exc).__name__)


REPEAT = 600.0


class PublishJob(JobHandler):
    """Posts one clip to the chosen platforms one after the other. One platform failing does not stop the others,
    and a platform that has the clip already is never posted to again by a retry or a restart (payload "done"), nor
    one that may have it (payload "sending": set right before the step that puts the post up)."""

    kind = "publish"
    stages = ("publish",)

    def run(self, ctx: JobContext) -> dict:
        p, number = ctx.job.payload, int(ctx.job.payload.get("clip") or 0)
        row = ctx.db.current_clip(ctx.job.chat_id, number)
        if row is None or not row.get("mp4") or not Path(row["mp4"]).is_file():
            raise ClippyError(key="error.no_clip", clip=number)
        platforms = [x for x in dict.fromkeys(p.get("platforms") or []) if x in POSTING]
        if not platforms:
            raise ClippyError(key="error.no_platform")
        upload = Upload(Path(row["mp4"]), float((row.get("info") or {}).get("duration_out") or 0.0))
        variant = str((p.get("options") or {}).get("variant") or "a").lower()
        accounts = ctx.runner.accounts
        done, failed = p.setdefault("done", {}), p.setdefault("failed", {})
        network = []
        interrupted = p.get("sending") or ""
        if interrupted in platforms and interrupted not in done and interrupted not in failed:
            self.fail(ctx, row, interrupted, unconfirmed(LABELS[interrupted]))
            ctx.show(row)
        for i, name in enumerate(platforms):
            if name in done or name in failed:
                continue
            if ctx.db.posted_since(row["id"], name, time.time() - REPEAT):
                failed[name] = tx("error.already_posted", platform=LABELS[name], minutes=int(REPEAT // 60))
                ctx.remember()
                continue
            log(f"[publish] {LABELS[name]}")
            with report_span(i / len(platforms), (i + 1) / len(platforms)):
                try:
                    plat_opts = dict((p.get("options") or {}).get(name) or {})
                    if variant == "b":
                        plat_opts["variant"] = "b"
                    result = accounts.platform(name).publish(
                        accounts.http, accounts.tokens(name), replace(upload, commit=partial(self.mark, ctx, name)),
                        post_of(row, variant, name), plat_opts)
                except Exception as exc:
                    error = self.error_of(exc, name, p.get("sending") == name)
                    if error.key == "error.platform_network":
                        ctx.db.add_post(row, name, "failed", problem=problem_of(error))
                        network.append(LABELS[name])
                    else:
                        self.fail(ctx, row, name, error)
                else:
                    if result.cover_pending:
                        log(f"[publish] {LABELS[name]} cover: trying again later")
                    at = ((p.get("options") or {}).get(name) or {}).get("publish_at")
                    ctx.db.add_post(row, name, result.state, result.url, result.remote_id,
                                    cover_due=cover_retry.first_try(time.time()) if result.cover_pending else 0.0,
                                    publish_at=float(at or 0.0) if result.state == "scheduled" else 0.0,
                                    variant=variant)
                    done[name] = result.state
                    p.pop("sending", None)
                ctx.remember()
            ctx.show(row)
        if network:
            raise ClippyError(key="error.platform_network", platform=", ".join(network))
        if failed and not done:
            first = next(iter(failed.values()))
            raise ClippyError(key=first["key"], **first["params"])
        names = ", ".join(LABELS[n] for n in platforms if n in done)
        if failed:
            return tx("done.publish_some", clip=number, ok=names, failed=", ".join(LABELS[n] for n in failed))
        return tx("done.publish", clip=number, platforms=names)

    @staticmethod
    def mark(ctx: JobContext, name: str) -> None:
        ctx.job.payload["sending"] = name
        ctx.remember()

    @staticmethod
    def error_of(exc: Exception, name: str, sent: bool) -> ClippyError:
        """What went wrong, as a readable error. After the step that puts the post up, anything but the platform's
        own answer leaves it unconfirmed; before it, a lost connection may be tried again."""
        key = exc.key if isinstance(exc, ClippyError) else None
        if key == "error.chat_deleted" or not (sent or isinstance(exc, (ClippyError, OSError))):
            raise exc
        if sent and (not isinstance(exc, ClippyError) or key == "error.platform_network"):
            return unconfirmed(LABELS[name])
        return exc if isinstance(exc, ClippyError) else ClippyError(key="error.platform_network", platform=LABELS[name])

    @staticmethod
    def fail(ctx: JobContext, row: dict, name: str, error: ClippyError) -> None:
        """This platform is not tried again: the post failed, or only a look at the platform can tell."""
        state = "unconfirmed" if error.key == "error.post_unconfirmed" else "failed"
        ctx.db.add_post(row, name, state, problem=problem_of(error))
        payload = ctx.job.payload
        payload["failed"][name] = problem_of(error)
        payload.pop("sending", None)
        ctx.remember()


class StyleJob(JobHandler):
    """Appearance-only restyling on a finished clip (captions and text layers): no LLM, reuses cached base."""

    kind = "style"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        if not chat.get("source"):
            raise ClippyError(key="error.no_video")
        number = int((p.get("clips") or [0])[0])
        row = ctx.db.current_clip(chat["id"], number)
        if row is None:
            raise ClippyError(key="error.no_clip", clip=number)
        ops = []
        cap = p.get("captions")
        if isinstance(cap, dict) and cap:
            ops.append(StyleCaptions.model_validate(cap))
        for item in p.get("texts") or ():
            if isinstance(item, dict) and item.get("layer"):
                ops.append(EditText.model_validate(item))
        if not ops:
            return tx("done.nothing")
        proj = ctx.project(chat["source"], ctx.options()).prepare()
        outcome = ctx.runner.edit_service(proj).apply(proj, chat, row, ops, t("style.applied"))
        return tx("done.style", clip=number) if EditJob.report(ctx, row, outcome) else tx("done.nothing")


class AudioPreviewJob(JobHandler):
    """Renders 5-second A/B/C audio preset samples for a clip and posts an interactive preview card in chat."""

    kind = "audio_preview"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        number = int(p.get("clip") or 0)
        row = ctx.db.current_clip(chat["id"], number)
        if row is None:
            raise ClippyError(key="error.no_clip", clip=number)
        if chat.get("source"):
            proj = ctx.project(chat["source"], ctx.options()).prepare()
            tl = TimelineRepository(ctx.db).of(row, chat.get("options") or {})
            store = BaseStore(ctx.runner.storage.chat_base(chat["id"]))
            base, _ = TimelineRenderer(proj, store).base(tl)
            audio_src = proj.audio_source(tl.audio.source_music_duck_db) or proj.video
            intervals = base.intervals if audio_src is not None and base.intervals else ((0.0, base.duration),)
            src = audio_src if audio_src is not None and base.intervals else base.video
            words, dur = base.words, base.duration
        else:
            mp4 = Path(row.get("mp4") or "")
            if not mp4.is_file():
                raise ClippyError(key="error.no_video")
            dur = float((row.get("info") or {}).get("duration_out") or 10.0)
            src, intervals, words = mp4, ((0.0, dur),), []
        presets = tuple(x for x in (p.get("presets") or audio.PREVIEW_PRESETS) if x in audio.AUDIO_MODES) or audio.PREVIEW_PRESETS
        prefix = f"clip_{number:02d}_v{row['version']}_{uuid.uuid4().hex[:8]}"
        out_dir = ctx.runner.storage.chat_previews(chat["id"])
        built = audio.render_ab_samples(src, intervals, words, dur, out_dir, prefix, presets=presets)
        samples = [{"id": s["id"], "preset": s["preset"], "lufs": s["lufs"],
                    "url": ctx.runner.presenter.media.preview_url_for(chat["id"], s["file"])}
                   for s in built["samples"]]
        data = {"clip": number, "version": row["version"], "start": built["start"], "duration": built["duration"],
                "chosen": None, "samples": samples}
        ctx.say(t("audio.preview_ready", clip=number, seconds=built["duration"]), kind="audio_preview", data=data)
        return tx("done.audio_preview", clip=number)


class AudioPresetJob(JobHandler):
    """Applies a chosen voice preset to a clip via SetSound (video stream-copied when picture is unchanged)."""

    kind = "audio_preset"
    stages = ("edit",)

    def run(self, ctx: JobContext) -> dict:
        p, chat = ctx.job.payload, ctx.chat
        number = int(p.get("clip") or 0)
        row = ctx.db.current_clip(chat["id"], number)
        if row is None:
            raise ClippyError(key="error.no_clip", clip=number)
        preset = str(p.get("preset") or "")
        if preset not in audio.AUDIO_MODES:
            raise ClippyError(key="error.plain", error=f"Unknown audio preset: {preset}")
        if chat.get("source"):
            proj = ctx.project(chat["source"], ctx.options()).prepare()
            outcome = ctx.runner.edit_service(proj).apply(proj, chat, row, [SetSound(mode=preset)],
                                                          t("audio.applied", preset=preset))
            applied = EditJob.report(ctx, row, outcome)
        else:
            applied = self._swap_standalone_audio(ctx, row, preset)
        msg_id = p.get("message_id")
        if applied and msg_id:
            msg = ctx.db.get_message(int(msg_id))
            if msg is not None and msg["chat_id"] == chat["id"] and msg["kind"] == "audio_preview":
                updated = ctx.db.update_message(msg["id"], data={**(msg.get("data") or {}), "chosen": preset})
                if updated is not None:
                    ctx.runner.hub.publish(chat["id"], {"type": "message", "message": updated})
        return tx("done.audio_preset", clip=number, preset=preset) if applied else tx("done.nothing")

    @staticmethod
    def _swap_standalone_audio(ctx: JobContext, row: dict, preset: str) -> bool:
        """Applies an audio preset to a source-less clip (such as a narrated promo) via -c:v copy."""
        import shutil
        import subprocess
        from ..tools import ffmpeg_failed, ffmpeg_path
        src_mp4 = Path(row.get("mp4") or "")
        if not src_mp4.is_file():
            raise ClippyError(key="error.no_video")
        chat_id = ctx.chat["id"]
        number = int(row["number"])
        next_ver = int(row["version"]) + 1
        clips_dir = ctx.runner.storage.chat_clips(chat_id)
        stem = f"clip_{number:02d}_v{next_ver}"
        mp4_dest = clips_dir / f"{stem}.mp4"
        jpg_dest = clips_dir / f"{stem}.jpg"
        txt_dest = clips_dir / f"{stem}.txt"
        chain = audio.processing_chain(preset)
        af = f"{chain},loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.79:attack=2:release=80:level=false"
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-i", str(src_mp4), "-map", "0:v:0", "-map", "0:a:0",
               "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
               "-movflags", "+faststart", str(mp4_dest)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed(f"audio preset swap ({preset})", proc.stderr)
        if row.get("jpg") and Path(row["jpg"]).is_file():
            shutil.copy2(row["jpg"], jpg_dest)
        if row.get("txt") and Path(row["txt"]).is_file():
            shutil.copy2(row["txt"], txt_dest)
        opts = dict(ctx.chat.get("options") or {})
        if isinstance(opts.get("promo_plan"), dict):
            plan_copy = dict(opts["promo_plan"])
            voice = dict(plan_copy.get("voice") or {})
            voice["preset"] = preset
            plan_copy["voice"] = voice
            opts["promo_plan"] = plan_copy
            ctx.runner.hub.publish(chat_id, {"type": "chat", "chat": ctx.db.update_chat(chat_id, options=opts)})
        ctx.store(number, next_ver, dict(row.get("clip") or {}),
                  {**(row.get("options") or {}), "audio": preset},
                  dict(row.get("info") or {}), str(mp4_dest), str(jpg_dest), str(txt_dest))
        ctx.say(t("audio.applied", preset=preset))
        return True


class PromoJob(JobHandler):
    """Creates, updates via chat or renders a narrated promo plan and saves each platform output as a clip."""

    kind = "promo"
    stages = ("transcribe", "render")

    def run(self, ctx: JobContext) -> dict:
        import shutil
        p, chat = ctx.job.payload, ctx.chat
        chat_id = chat["id"]
        assets = AssetService(ctx.runner.storage)
        chat_assets = assets.list(chat_id)
        opts = dict(chat.get("options") or {})
        raw_plan = p.get("plan") if isinstance(p.get("plan"), dict) else opts.get("promo_plan")

        should_render = bool(p.get("render", True))
        if p.get("request"):
            llm = GuardedLLM(create_llm(storage=ctx.runner.storage))
            raw_plan, reply, should_render = promo_web.plan_promo_via_chat(
                llm, raw_plan, chat, str(p["request"]), chat_assets, ctx.runner.storage,
                tuple(p.get("attachments") or ()),
            )
            if reply:
                ctx.say(reply)

        if not isinstance(raw_plan, dict) or not raw_plan.get("scenes"):
            raw_plan = promo_web.default_plan(chat, chat_assets, ctx.runner.storage)

        if p.get("platforms"):
            raw_plan = {**raw_plan, "platforms": list(p["platforms"])}

        resolved = promo_web.resolve_plan_assets(raw_plan, chat_id, assets, ctx.runner.storage) if should_render else None
        if resolved is None:
            try:
                promo.PromoPlan.model_validate(raw_plan)
            except Exception as exc:
                raise ClippyError(key="error.plain", error=f"Invalid promo plan: {exc}") from exc

        opts["promo_plan"] = raw_plan
        title = str(raw_plan.get("title") or chat.get("title") or "Promo")[:80]
        updates: dict = {"options": opts}
        if chat["title"] in (NEW_TITLE, "", PLACEHOLDER_TITLE):
            updates["title"] = title
        ctx.runner.hub.publish(chat_id, {"type": "chat", "chat": ctx.db.update_chat(chat_id, **updates)})

        if not should_render:
            return tx("done.promo_saved")

        staging = ctx.runner.storage.scratch()
        clips_dir = ctx.runner.storage.chat_clips(chat_id)
        try:
            outputs = promo.render_promo(resolved, staging, storage=ctx.runner.storage)
            report_items: list[dict] = []
            warnings_out: list[dict] = []
            for platform, item in outputs.items():
                number = ctx.db.next_number(chat_id)
                stem = f"clip_{number:02d}_v1"
                mp4_dest = clips_dir / f"{stem}.mp4"
                jpg_dest = clips_dir / f"{stem}.jpg"
                txt_dest = clips_dir / f"{stem}.txt"
                shutil.move(str(item.mp4), str(mp4_dest))
                if item.jpg.is_file():
                    shutil.move(str(item.jpg), str(jpg_dest))
                if item.txt.is_file():
                    shutil.move(str(item.txt), str(txt_dest))
                timings = read_json(item.timings) if item.timings.is_file() else {}
                val = timings.get("validation") or {}
                sheet_url = None
                sheet_src = Path(val["contact_sheet"]) if val.get("contact_sheet") else (staging / f"promo_{platform}_sheet.jpg")
                if sheet_src.is_file():
                    sheet_dest = clips_dir / f"{stem}_sheet.jpg"
                    shutil.move(str(sheet_src), str(sheet_dest))
                    sheet_url = ctx.runner.presenter.media.url_for(chat_id, str(sheet_dest))
                clip_meta = {
                    "start": 0.0,
                    "end": round(item.duration, 2),
                    "score": 95,
                    "title": f"{resolved.title} ({platform.title()})",
                    "description": resolved.description,
                    "hashtags": list(resolved.hashtags),
                    "hook": resolved.scenes[0].say if resolved.scenes else "",
                }
                info = {"duration_out": round(item.duration, 2), "format": "9:16",
                        "promo_platform": platform, "validation": val}
                ctx.store(number, 1, clip_meta, {"mode": "narrated_promo", "platform": platform},
                          info, str(mp4_dest), str(jpg_dest), str(txt_dest))
                report_items.append({
                    "platform": platform,
                    "clip": number,
                    "duration": round(item.duration, 2),
                    "bpm": timings.get("bpm"),
                    "validation": val,
                    "sheet_url": sheet_url,
                })
                warnings_out = list(item.warnings)
            ctx.say(
                t("promo.report_ready", count=len(report_items)),
                kind="promo_report",
                data={"title": resolved.title, "items": report_items, "warnings": warnings_out},
            )
            return tx("done.promo", count=len(report_items))
        finally:
            shutil.rmtree(staging, ignore_errors=True)


HANDLERS: dict[str, JobHandler] = {h.kind: h for h in (GenerateJob(), MoreJob(), EditJob(), StyleJob(), UndoJob(),
                                                       TextsJob(), AudioPreviewJob(), AudioPresetJob(), PromoJob(),
                                                       PublishJob())}

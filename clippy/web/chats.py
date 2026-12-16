"""Chat use cases: create, rename, view, delete (with every file of the chat), and handle a user message."""

from __future__ import annotations

from pathlib import Path
import subprocess
import time
from typing import Callable

from ..captions import CAPTION_POSITIONS, CAPTION_SIZES, highlight_hex
from ..concurrency import SOURCE
from .. import feedback, i18n, safety, streamers
from ..download import require_public_url
from ..editing.assets import Asset, AssetKind, AssetService
from ..editing.render.base import BaseStore
from ..editing.repository import TimelineRepository
from ..editing.timeline import CaptionLayer
from ..editing.timeref import corrected
from ..llm import LLM
from ..publish.registry import LABELS, POSTING
from ..publish.stats import post_of_link
from ..storage import Storage
from ..tools import ClippyError, atomic_path, ffmpeg_path
from . import agent, promo_web
from . import results, schedule
from .clips import ClipLibrary, ClipPresenter
from .hub import Hub
from .jobs import Runner
from .kit import StyleKit
from .texts import NEW_TITLE, PLACEHOLDER_TITLE
from .daily import DEFAULT_AT, daily_settings
from .watch import generate_payload, watch_settings

class NotFound(LookupError):
    pass


class ChatService:
    def __init__(self, db, hub: Hub, runner: Runner, storage: Storage, presenter: ClipPresenter,
                 library: ClipLibrary, llm_factory: Callable[[], LLM], assets: AssetService | None = None):
        self.watcher = None
        self.db, self.hub, self.runner, self.storage = db, hub, runner, storage
        self.presenter, self.library, self.llm_factory = presenter, library, llm_factory
        self.assets = assets or AssetService(storage)

    def get(self, chat_id: int) -> dict:
        chat = self.db.get_chat(chat_id)
        if chat is None:
            raise NotFound(chat_id)
        return chat

    def create(self) -> dict:
        chat = self.db.create_chat(NEW_TITLE)
        self.hub.publish(chat["id"], {"type": "chat", "chat": chat})
        return chat

    def rename(self, chat_id: int, title: str) -> dict:
        self.get(chat_id)
        chat = self.db.update_chat(chat_id, title=title.strip()[:120] or NEW_TITLE)
        self.hub.publish(chat_id, {"type": "chat", "chat": chat})
        return chat

    def storage_info(self, chat_id: int) -> dict:
        self.get(chat_id)
        stems = set(self.db.chat_sources(chat_id)) | self.runner.project_stems(chat_id)
        exclusive, shared = [], []
        other_active = self.runner.sources_in_use()
        for stem in sorted(stems):
            others = self.db._one(
                "SELECT 1 AS used FROM chats WHERE video_id = ? AND id != ? "
                "UNION ALL SELECT 1 AS used FROM chat_sources WHERE video_stem = ? AND chat_id != ? LIMIT 1",
                (stem, chat_id, stem, chat_id))
            if others is not None or (stem in other_active and not self.runner.is_running(chat_id)):
                shared.append(stem)
            else:
                exclusive.append(stem)
        usage = self.storage.chat_storage_usage(chat_id, exclusive, shared, self.library.chat_bytes(chat_id))
        return {**usage, "running_job": self.runner.is_running(chat_id)}

    def delete(self, chat_id: int) -> dict:
        """The chat, its versions, scratch files, library copies, and exclusive source caches go; only anonymous post
        stats stay (results.kept). Locked files are queued for deferred retry rather than aborting cleanup."""
        self.get(chat_id)
        self.runner.mark_deleting(chat_id)
        try:
            usage = self.storage_info(chat_id)
            stems = set(self.db.chat_sources(chat_id)) | self.runner.project_stems(chat_id)
            self.db.delete_chat(chat_id, results.kept(self.db, chat_id))
            self.hub.publish(chat_id, {"type": "chat_deleted"})
            stems |= self.runner.forget(chat_id)
            failed = []
            _, lib_failed = self.library.remove_chat_safe(chat_id)
            failed.extend(lib_failed)
            if not self.runner.is_running(chat_id):
                failed.extend(self.storage.purge_chat_safe(chat_id))
            for stem in sorted(stems):
                with SOURCE.hold_all((stem, f"video:{stem}", f"audio:{stem}")):
                    if not self.db.video_in_use(stem) and stem not in self.runner.sources_in_use():
                        _, src_failed = self.storage.purge_source_safe(stem)
                        failed.extend(src_failed)
            for path in failed:
                self.db.queue_pending_delete(path)
            return {"ok": True, "freed_bytes": usage["total_freed_bytes"], "deferred": len(failed)}
        finally:
            self.runner.unmark_deleting(chat_id)

    def view(self, chat_id: int) -> dict:
        chat = self.get(chat_id)
        messages = self.db.list_messages(chat_id)
        current = {c["id"] for c in self.db.current_clips(chat_id)}
        clips = {}
        for clip_id in {i for m in messages if m["kind"] == "clips" for i in m["data"].get("clip_ids", [])}:
            row = self.db.get_clip(clip_id)
            if row:
                clips[clip_id] = self.presenter.present(row, current=row["id"] in current)
        return {"chat": chat, "messages": messages, "clips": clips, "status": self.runner.status()}

    @staticmethod
    def present_asset(chat_id: int, asset: Asset) -> dict:
        return {"id": asset.id, "kind": asset.kind.value, "name": asset.name, "duration": asset.duration,
                "width": asset.width, "height": asset.height, "url": f"/media/{int(chat_id)}/assets/{asset.id}"}

    def upload(self, chat_id: int, name: str, stream) -> dict:
        if self.runner.is_deleting(chat_id):
            raise NotFound(chat_id)
        self.get(chat_id)
        safety.require_safe_text(name)
        asset = self.assets.add(chat_id, name, stream)
        if self.runner.is_deleting(chat_id) or self.db.get_chat(chat_id) is None:
            self.storage.purge_chat_safe(chat_id)
            raise NotFound(chat_id)
        return self.present_asset(chat_id, asset)

    def list_assets(self, chat_id: int) -> list[dict]:
        self.get(chat_id)
        return [self.present_asset(chat_id, a) for a in self.assets.list(chat_id)]

    def remove_asset(self, chat_id: int, asset_id: str) -> bool:
        self.get(chat_id)
        return self.assets.remove(chat_id, asset_id)

    def asset_file(self, chat_id: int, asset_id: str):
        self.get(chat_id)
        asset = self.assets.index(chat_id).find(asset_id)
        return asset.path if asset is not None and asset.path.is_file() else None

    def timeline(self, chat_id: int, number: int) -> dict:
        chat = self.get(chat_id)
        row = self.db.current_clip(chat_id, number)
        if row is None:
            raise NotFound(number)
        return TimelineRepository(self.db).of(row, chat.get("options") or {}).model_dump(mode="json")

    def appearance(self, chat_id: int, number: int) -> dict:
        """Current visual styling (captions + text layers), timed words, and clean preview URL for a finished clip."""
        chat = self.get(chat_id)
        row = self.db.current_clip(chat_id, number)
        if row is None:
            raise NotFound(number)
        tl = TimelineRepository(self.db).of(row, chat.get("options") or {})
        cap = next(iter(tl.layers_of("captions")), None) or CaptionLayer(id="captions", visible=False)
        base = BaseStore(self.storage.chat_base(chat_id)).get(tl.base_key())
        words = corrected(base.words, cap.fixes) if base is not None else []
        preview_url = (f"/media/{int(chat_id)}/base/{int(number)}?k={tl.base_key()}"
                       if base is not None and base.video.is_file() else None)
        kit = StyleKit(self.storage).present()
        texts = [{
            "id": l.id, "role": l.role, "text": l.text,
            "font": l.style.font, "size": l.style.size, "color": l.style.color,
            "box": l.style.box, "box_color": l.style.box_color,
            "uppercase": l.style.uppercase, "animation": l.style.animation,
            "x": l.transform.x, "y": l.transform.y,
        } for l in tl.layers_of("text")]
        return {
            "number": row["number"], "version": row["version"],
            "frame": list(tl.size), "format": tl.format,
            "duration": float((row.get("info") or {}).get("duration_out") or (base.duration if base else 0.0)),
            "mp4": self.presenter.media.url_for(chat_id, row.get("mp4")),
            "jpg": self.presenter.media.url_for(chat_id, row.get("jpg")),
            "preview_url": preview_url,
            "words": [{"word": w["word"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3),
                       **({"speaker": w["speaker"]} if w.get("speaker") else {})} for w in words],
            "captions": {
                "visible": cap.visible, "font": cap.font, "size": cap.size,
                "highlight": cap.highlight, "highlight_hex": highlight_hex(cap.highlight),
                "color": cap.color, "outline_color": cap.outline_color, "outline_width": cap.outline_width,
                "box": cap.box, "box_color": cap.box_color, "speaker_colors": cap.speaker_colors,
                "uppercase": cap.uppercase, "position": cap.position,
            },
            "texts": texts,
            "fonts": kit["fonts"], "highlights": kit["highlights"], "colors": kit["colors"],
            "limits": {"caption_size": list(CAPTION_SIZES), "caption_position": list(CAPTION_POSITIONS)},
        }

    def apply_appearance(self, chat_id: int, number: int, captions: dict | None, texts: list[dict] | None) -> dict:
        self.get(chat_id)
        if self.db.current_clip(chat_id, number) is None:
            raise NotFound(number)
        job = self.runner.submit(chat_id, "style", {"clips": [number], "captions": captions or {},
                                                    "texts": texts or []})
        return {"job": job.id}

    def get_promo(self, chat_id: int) -> dict:
        chat = self.get(chat_id)
        assets = self.assets.list(chat_id)
        saved = (chat.get("options") or {}).get("promo_plan")
        plan = saved if isinstance(saved, dict) and saved.get("scenes") else promo_web.default_plan(chat, assets, self.storage)
        from .. import audio as aud, capture as cap
        return {
            "plan": plan,
            "assets": [self.present_asset(chat_id, a) for a in assets],
            "captures": promo_web.list_chat_captures(chat_id, self.storage),
            "presets": list(aud.AUDIO_MODES),
            "capture_available": cap.available(),
        }

    def save_promo(self, chat_id: int, plan: dict) -> dict:
        chat = self.get(chat_id)
        safety.require_safe_promo_plan(plan)
        opts = {**(chat.get("options") or {}), "promo_plan": plan}
        self.db.update_chat(chat_id, options=opts)
        return self.get_promo(chat_id)

    def render_promo(self, chat_id: int, plan: dict | None = None, platforms: list[str] | None = None) -> dict:
        chat = self.get(chat_id)
        if plan is not None:
            self.save_promo(chat_id, plan)
        elif (chat.get("options") or {}).get("promo_plan"):
            safety.require_safe_promo_plan(chat["options"]["promo_plan"])
        payload: dict = {"render": True}
        if plan is not None:
            payload["plan"] = plan
        if platforms:
            payload["platforms"] = list(platforms)
        job = self.runner.submit(chat_id, "promo", payload)
        return {"job": job.id}

    def analyze_promo_music(self, chat_id: int, asset_id: str) -> dict:
        self.get(chat_id)
        return promo_web.analyze_chat_music(chat_id, asset_id, self.assets)

    def capture_promo_page(self, chat_id: int, url: str, name: str = "", fixed_time: str | None = None,
                           selectors: dict[str, str] | None = None, allow_local: bool = False) -> dict:
        self.get(chat_id)
        return promo_web.capture_chat_webpage(chat_id, url, self.storage, name=name, fixed_time=fixed_time,
                                              selectors=selectors, allow_local=allow_local)

    def audio_preview(self, chat_id: int, number: int) -> dict:
        self.get(chat_id)
        if self.db.current_clip(chat_id, number) is None:
            raise NotFound(number)
        job = self.runner.submit(chat_id, "audio_preview", {"clip": number})
        return {"job": job.id}

    def apply_audio_preset(self, chat_id: int, number: int, preset: str, message_id: int | None = None) -> dict:
        self.get(chat_id)
        if self.db.current_clip(chat_id, number) is None:
            raise NotFound(number)
        payload = {"clip": number, "preset": preset}
        if message_id is not None:
            payload["message_id"] = int(message_id)
        job = self.runner.submit(chat_id, "audio_preset", payload)
        return {"job": job.id}

    def base_preview_file(self, chat_id: int, number: int) -> Path | None:
        """Fast stream-copied MP4 preview of the clip's caption-free base video, served via MediaStore."""
        chat = self.get(chat_id)
        row = self.db.current_clip(chat_id, number)
        if row is None:
            return None
        tl = TimelineRepository(self.db).of(row, chat.get("options") or {})
        key = tl.base_key()
        existing = self.presenter.media.resolve_base(chat_id, key)
        if existing is not None:
            return existing
        base = BaseStore(self.storage.chat_base(chat_id)).get(key)
        if base is None or not base.video.is_file():
            return None
        target = self.storage.chat_base(chat_id) / f"{key}.preview.mp4"
        try:
            with atomic_path(target) as tmp:
                subprocess.run(
                    [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(base.video),
                     "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)],
                    check=True, capture_output=True, timeout=30)
        except Exception:
            return None
        return self.presenter.media.resolve_base(chat_id, key)

    def update_post_stats(self, chat_id: int, number: int, post_id: int, patch: dict) -> dict:
        """Saves creator-entered metrics (views, likes, comments, shares, saves, new followers) on a clip's post."""
        self.get(chat_id)
        post = self.db.get_post(chat_id, number, post_id)
        if post is None:
            raise NotFound(post_id)
        stats = dict(post.get("stats") or {})
        for k in ("views", "likes", "comments", "shares", "saved", "subscribers"):
            if patch.get(k) is not None:
                stats[k] = max(0, int(patch[k]))
        for k in ("watched", "hold"):
            if patch.get(k) is not None:
                stats[k] = round(max(0.0, min(1.5, float(patch[k]))), 3)
        self.db.set_post_stats(post_id, stats, time.time())
        try:
            feedback.save_playbook(self.storage, results.lessons(results.insights(self.db)))
        except OSError:
            pass
        self._show_clip(chat_id, number)
        self.hub.publish(None, {"type": "results"})
        row = self.db.current_clip(chat_id, number)
        return self.presenter.present(row, current=True) if row else {"ok": True}

    def undo(self, chat_id: int, number: int) -> dict:
        self.get(chat_id)
        if self.db.current_clip(chat_id, number) is None:
            raise NotFound(number)
        job = self.runner.submit(chat_id, "undo", {"clips": [number]})
        return {"job": job.id}

    def publish(self, chat_id: int, number: int, platforms: list[str], options: dict, at: float | None = None) -> dict:
        """Now (a posting job) or at `at` (a planned post the watch loop starts on time)."""
        self.get(chat_id)
        row = self.db.current_clip(chat_id, number)
        if row is None:
            raise NotFound(number)
        if at is not None:
            out = schedule.post_at(self.db, self.runner, chat_id, number, platforms, options, at)
            self.hub.publish(chat_id, {"type": "clip", "clip": self.presenter.present(row, current=True)})
            return out
        job = self.runner.submit(chat_id, "publish", {"clip": number, "platforms": platforms, "options": options})
        return {"job": job.id}

    def link_post(self, chat_id: int, number: int, url: str) -> dict:
        """Ties a post the creator made by hand to the clip by its link, so its numbers are read back like any post."""
        self.get(chat_id)
        row = self.db.current_clip(chat_id, number)
        if row is None:
            raise NotFound(number)
        platform, remote_id, clean = post_of_link(url)
        known = self.db.linked_post(platform, clean, remote_id)
        if known is not None:
            raise ClippyError(key="error.post_linked", n=known["number"])
        self.db.add_post(row, platform, "linked", clean, remote_id)
        self._show_clip(chat_id, number)
        return self.presenter.present(row, current=True)

    def unlink_post(self, chat_id: int, number: int, post_id: int) -> bool:
        self.get(chat_id)
        gone = self.db.unlink_post(chat_id, number, post_id)
        if gone:
            self._show_clip(chat_id, number)
        return gone

    def cancel_scheduled(self, item_id: int) -> bool:
        item = self.db.get_scheduled(item_id)
        if item is None or not self.db.set_scheduled_state(item_id, "cancelled"):
            return False
        self._show_clip(item["chat_id"], item["number"])
        return True

    def reschedule_scheduled(self, item_id: int, at: float) -> dict | None:
        item = schedule.replan(self.db, item_id, at)
        if item is not None:
            self._show_clip(item["chat_id"], item["number"])
        return None if item is None else schedule.present(item)

    def _show_clip(self, chat_id: int, number: int) -> None:
        row = self.db.current_clip(chat_id, number)
        if row is not None:
            self.hub.publish(chat_id, {"type": "clip", "clip": self.presenter.present(row, current=True)})

    def post_message(self, chat_id: int, text: str, attachments: tuple[str, ...] = ()) -> dict:
        chat = self.get(chat_id)
        history = self.db.list_messages(chat_id)
        index = self.assets.index(chat_id)
        attached = [self.present_asset(chat_id, a) for a in (index.find(i) for i in dict.fromkeys(attachments)) if a]
        user_msg = self._say(chat_id, "user", text, data={"attachments": attached} if attached else None)
        if chat["title"] == NEW_TITLE:
            chat = self.db.update_chat(chat_id, title=PLACEHOLDER_TITLE if agent.URL_RE.search(text) else text[:60])
            self.hub.publish(chat_id, {"type": "chat", "chat": chat})
        url_verdict = safety.check_urls_in_text(text)
        text_verdict = safety.check_text(text) if url_verdict.allowed else url_verdict
        if not text_verdict.allowed:
            assistant = self._say(chat_id, "assistant", i18n.t(text_verdict.reason_key),
                                  data={"actions": [], "t": {"key": text_verdict.reason_key, "params": {}}})
            return {"user": user_msg, "assistant": assistant, "actions": []}
        has_media = bool(attached)
        has_context = bool(chat.get("source") or (chat.get("options") or {}).get("promo_plan")
                           or self.db.current_clips(chat_id))
        scope_verdict = safety.check_scope(text, has_media=has_media, has_url=bool(agent.URL_RE.search(text)),
                                           has_active_context=has_context)
        if not scope_verdict.allowed:
            assistant = self._say(chat_id, "assistant", i18n.t(scope_verdict.reason_key),
                                  data={"actions": [], "t": {"key": scope_verdict.reason_key, "params": {}}})
            return {"user": user_msg, "assistant": assistant, "actions": []}
        project = self.runner.projects.get(chat_id)
        excerpt = project.transcript_text if project is not None and project.transcript is not None else None
        self.hub.publish(chat_id, {"type": "thinking", "on": True})
        try:
            learned = results.unified_lessons(self.db, self.runner.storage,
                                              ("hook", "length", "kind", "category", "formula", "hour"))
            result = agent.run_agent(self.llm_factory(), chat, self.db.current_clips(chat_id), history, text, excerpt,
                                     tuple(attached), learned)
        finally:
            self.hub.publish(chat_id, {"type": "thinking", "on": False})
        if self.runner.is_deleting(chat_id) or self.db.get_chat(chat_id) is None:
            raise NotFound(chat_id)
        notes = list(result["notes"])
        actions, jobs = [], []
        for action in result["actions"]:
            try:
                jobs.extend(self._execute(chat, action))
                actions.append(action)
            except ClippyError as exc:
                notes.append(i18n.t(exc.key, **exc.params) if exc.key else str(exc))
        prefix = i18n.t("note.prefix")
        picked = [i18n.t("reply.latest_found", **a["picked"]) for a in actions
                  if a["type"] == "latest_stream"]
        reply = ("\n\n".join([result["reply"], *picked])
                 + (f"\n\n_{prefix}: " + "; ".join(notes) + "_" if notes else ""))
        assistant = self._say(chat_id, "assistant", reply, data={"actions": actions})
        for kind, action in jobs:
            self.runner.submit(chat_id, kind, action)
        return {"user": user_msg, "assistant": assistant, "actions": actions}

    def _say(self, chat_id: int, role: str, text: str, data: dict | None = None) -> dict:
        msg = self.db.add_message(chat_id, role, text, data=data)
        self.hub.publish(chat_id, {"type": "message", "message": msg})
        return msg

    def _execute(self, chat: dict, action: dict) -> list[tuple[str, dict]]:
        """Instant actions run now; background jobs are validated and returned, to be queued after the reply."""
        kind = action["type"]
        if kind == "delete":
            self.db.mark_deleted(chat["id"], action["clip"])
            self.library.unpublish(chat, action["clip"])
            self.hub.publish(chat["id"], {"type": "deleted", "number": action["clip"]})
            return []
        if kind == "generate" and action.get("asset"):
            self._attached_source(chat["id"], action)
        elif kind == "generate":
            require_public_url(action["url"])
        if kind == "publish":
            return self._publish_jobs(action)
        if kind == "latest_stream":
            return [("generate", self._latest_stream_job(chat, action))]
        if kind == "watch":
            self.watcher.add(action["url"], watch_settings(action["n"], action["preset"]))
            return []
        if kind == "daily":
            current = next((d["settings"] for d in self.db.list_daily() if d["game"] == action["game"]), {})
            self.watcher.daily.add(action["game"], daily_settings(action["n"], current.get("at") or DEFAULT_AT,
                                                                  current.get("times") or "",
                                                                  current.get("platforms") or ()))
            return []
        return [(kind, action)]

    def _attached_source(self, chat_id: int, action: dict) -> None:
        """A video or still image the user attached to this chat becomes the source: its file in the chat's own folder,
        found here by its id, so no message or model reply can point a job at any other file."""
        asset = self.assets.index(chat_id).find(action.pop("asset"))
        if asset is None or asset.kind not in (AssetKind.VIDEO, AssetKind.IMAGE) or not asset.path.is_file():
            raise ClippyError(key="note.no_link")
        action["url"], action["title"] = str(asset.path), Path(asset.name).stem[:80]

    def _latest_stream_job(self, chat: dict, action: dict) -> dict:
        """The streamer's newest finished stream, clipped with the gameplay preset; `action` keeps what was picked."""
        found = streamers.latest_stream(streamers.Streamer(action["streamer"], (), **action["handles"]))
        require_public_url(found.url)
        action["picked"] = {"streamer": found.streamer, "platform": found.label, "title": found.title,
                            "date": found.date, "url": found.url}
        chat = self.db.update_chat(chat["id"], title=(found.title or found.streamer)[:80])
        self.hub.publish(chat["id"], {"type": "chat", "chat": chat})
        return generate_payload(found.url, watch_settings(action["n"], "gameplay"))

    def _publish_jobs(self, action: dict) -> list[tuple[str, dict]]:
        status = self.runner.accounts.status()
        connected = [p for p in POSTING if status[p]["connected"]]
        platforms = [p for p in action["platforms"] if p in connected] if action["platforms"] else connected
        if not platforms:
            missing = action["platforms"][0] if action["platforms"] else "youtube"
            raise ClippyError(key="error.account_missing", platform=LABELS[missing])
        action["platforms"] = platforms
        return [("publish", {"clip": n, "platforms": platforms, "options": action["options"]}) for n in action["clips"]]

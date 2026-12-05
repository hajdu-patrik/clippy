"""Chat use cases: create, rename, view, delete (with every file of the chat), and handle a user message."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..concurrency import SOURCE
from .. import i18n, streamers
from ..download import require_public_url
from ..editing.assets import Asset, AssetKind, AssetService
from ..editing.repository import TimelineRepository
from ..llm import LLM
from ..publish.registry import LABELS, POSTING
from ..publish.stats import post_of_link
from ..storage import Storage
from ..tools import ClippyError
from . import agent
from . import results, schedule
from .clips import ClipLibrary, ClipPresenter
from .hub import Hub
from .jobs import Runner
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
        """A video the user attached to this chat becomes the source: its file in the chat's own folder, found here by
        its id, so no message or model reply can point a job at any other file."""
        asset = self.assets.index(chat_id).find(action.pop("asset"))
        if asset is None or asset.kind != AssetKind.VIDEO or not asset.path.is_file():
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

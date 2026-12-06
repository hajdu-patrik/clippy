"""Watched channels and planned posts. One background loop checks the watched channels for new videos (each one
becomes a chat that makes clips with the watch's settings) and starts the posts whose time has come."""

from __future__ import annotations

from pathlib import Path
import threading
import time
import traceback

from ..download import latest_uploads, require_public_url, sweep_partials
from ..tools import ClippyError, log
from . import cover_retry, profiles, results, schedule
from .texts import NEW_TITLE, english, tx
from .presets import PRESETS, WATCH_PRESETS

TICK = 30.0
MEASURE_EVERY = 600.0
BASE_SWEEP_EVERY = 3600.0
BASE_MAX_AGE = 7 * 86400.0
EVERY_MINUTES = (15, 30, 60, 180, 360, 1440)
DEFAULT_EVERY = 60
LIST_LIMIT = 10
NEW_PER_CHECK = 3
SEEN_KEEP = 300
LATE = LATE_GAP = 3600.0
PRESET_KEYS = tuple(p.key for p in WATCH_PRESETS)


def watch_settings(n: int = 0, preset: str = "", instructions: str = "", every: int = DEFAULT_EVERY,
                   platforms=(), youtube_privacy: str = "public", tiktok_mode: str = "draft", slots="") -> dict:
    """A watch's clip and posting settings, checked: automatic posting needs both platforms and daily slots."""
    chosen, options = schedule.post_settings(platforms, youtube_privacy, tiktok_mode)
    times = schedule.clean_slots(slots)
    if bool(chosen) != bool(times):
        raise ClippyError(key="error.autopost_incomplete")
    return {"n": max(0, min(12, int(n or 0))), "preset": preset if preset in PRESET_KEYS else "",
            "instructions": str(instructions or "").strip()[:400],
            "every": every if every in EVERY_MINUTES else DEFAULT_EVERY,
            "platforms": chosen, "options": options, "slots": times}


def generate_payload(url: str, settings: dict) -> dict:
    """The same job a ready-made prompt starts: the preset's settings and picking rules, then the watch's own wishes."""
    preset = next((p for p in PRESETS if p.key == settings.get("preset")), None)
    options = {k: v for k, v in (preset.options if preset else {}).items() if k != "n"}
    n = settings.get("n") or (preset.options["n"] if preset else 5)
    rules = "\n".join(x for x in ((preset.instructions if preset else ""), settings.get("instructions") or "") if x)
    payload = {"url": url, "n": n, "instructions": rules, "options": options}
    if settings.get("platforms") and settings.get("slots"):
        payload["autopost"] = {k: settings[k] for k in ("platforms", "options", "slots")}
    return payload


def present_watch(w: dict) -> dict:
    problem = w.get("problem") or {}
    return {"id": w["id"], "url": w["url"], "title": w["title"], "settings": w["settings"], "enabled": bool(w["enabled"]),
            "checked": w["checked"], **({"error_t": problem} if problem.get("key") else {})}


class Watcher:
    def __init__(self, db, runner, hub, lister=None, clock=time.time):
        self.db, self.runner, self.hub, self.clock = db, runner, hub, clock
        self.lister = lister or (lambda url, limit: latest_uploads(url, limit))
        self._lock = threading.Lock()
        self._measured = self._swept = 0.0
        self._profiling = False
        self.daily = None

    def start(self) -> None:
        threading.Thread(target=self._loop, name="clippy-watch", daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:
                traceback.print_exc()
            time.sleep(TICK)

    def tick(self) -> None:
        with self._lock:
            self.post_due()
            now = self.clock()
            self.sweep_pending_deletes()
            cover_retry.retry(self.db, self.runner.accounts, now)
            if now - self._measured >= MEASURE_EVERY:
                self._measured = now
                self.measure()
                self.read_profiles()
            if now - self._swept >= BASE_SWEEP_EVERY:
                self._swept = now
                self.sweep_bases(now)
            for w in self.db.list_watches():
                every = 60 * int((w.get("settings") or {}).get("every") or DEFAULT_EVERY)
                if w["enabled"] and now - float(w["checked"] or 0) >= every:
                    self.check(w)
        if self.daily is not None:
            self.daily.tick()

    def post_due(self) -> int:
        """Planned posts whose time has come start as posting jobs; a clip deleted since then is dropped. Of the posts
        more than an hour late (the computer was off), one starts now and the others follow an hour apart."""
        started = late = 0
        now = self.clock()
        for item in self.db.due_posts(now):
            alive = self.db.current_clip(item["chat_id"], item["number"]) is not None
            if alive and now - item["due"] > LATE:
                late += 1
                if late > 1:
                    self.db.reschedule(item["id"], now + (late - 1) * LATE_GAP)
                    self.refresh_clip(item["chat_id"], item["number"])
                    continue
            if not self.db.set_scheduled_state(item["id"], "started" if alive else "dropped"):
                continue
            if alive:
                self.runner.submit(item["chat_id"], "publish", {"clip": item["number"], "platforms": item["platforms"],
                                                                "options": item["settings"]})
                started += 1
            self.refresh_clip(item["chat_id"], item["number"])
        return started

    def sweep_pending_deletes(self) -> int:
        gone = 0
        for row in self.db.list_pending_deletes():
            target = Path(row["path"])
            if self.runner.storage.safe_remove(target, retries=1):
                self.db.drop_pending_delete(row["path"])
                gone += 1
            else:
                self.db.bump_pending_delete(row["path"])
        return gone

    def sweep_bases(self, now: float) -> int:
        """Frees the disk: editor bases unused for a week, stale partial downloads, orphan scratch dirs, and DB pages."""
        idle = [c["id"] for c in self.db.list_chats() if not self.runner.is_running(c["id"])]
        gone = self.runner.storage.drop_old_bases(idle, now, BASE_MAX_AGE)
        sweep_partials(self.runner.storage.cache("downloads"), now)
        active_chats = self.db.all_chat_ids() | self.runner.active_chat_ids()
        active_stems = self.db.all_used_stems() | self.runner.sources_in_use()
        self.runner.storage.gc(active_chats, active_stems, protect_golden=True, include_cache=False, now=now)
        try:
            self.db.maintenance()
        except Exception:
            pass
        if gone:
            log(f"[cleanup] editor bases of {gone} chat(s) unused for a week removed")
        return gone

    def measure(self) -> int:
        """Reads how the recent posts are doing; the open windows refresh their cards when something changed."""
        done = results.refresh(self.db, self.runner.accounts, self.clock())
        if done:
            self.hub.publish(None, {"type": "results"})
        return done

    def read_profiles(self) -> None:
        """Reads the saved profiles every six hours, on a thread of their own so posting never waits for it."""
        now = self.clock()
        if self._profiling or not profiles.due(self.runner.storage, now):
            return
        self._profiling = True
        threading.Thread(target=self._read_profiles, args=(now,), name="clippy-profiles", daemon=True).start()

    def _read_profiles(self, now: float) -> None:
        try:
            profiles.sync_profiles(self.runner.storage, self.runner.accounts, now=now)
            self.hub.publish(None, {"type": "results"})
        except Exception:
            traceback.print_exc()
        finally:
            self._profiling = False

    def refresh_clip(self, chat_id: int, number: int) -> None:
        row = self.db.current_clip(chat_id, number)
        if row is not None:
            self.hub.publish(chat_id, {"type": "clip", "clip": self.runner.presenter.present(row, current=True)})

    def check(self, w: dict) -> int:
        """New videos of one watched channel: the newest few become chats, the rest are only noted as seen."""
        try:
            name, uploads = self.lister(w["url"], LIST_LIMIT)
        except ClippyError as exc:
            self.db.update_watch(w["id"], checked=self.clock(), problem=tx(exc.key or "error.plain", **exc.params))
            self.changed()
            return 0
        except Exception as exc:
            log(f"[watch] {w['url']}: {type(exc).__name__}: {exc}")
            self.db.update_watch(w["id"], checked=self.clock(), problem=tx("error.watch_unreachable"))
            self.changed()
            return 0
        seen = list(w.get("seen") or [])
        new = [u for u in uploads if u.vid not in seen]
        for upload in reversed(new[:NEW_PER_CHECK]):
            self.start_chat({**w, "title": w["title"] or name}, upload)
        self.db.update_watch(w["id"], seen=([u.vid for u in new] + seen)[:SEEN_KEEP], checked=self.clock(),
                             problem={}, **({"title": name} if name and not w["title"] else {}))
        if new:
            log(f"[watch] {w['title'] or name}: {len(new)} new video(s)")
        self.changed()
        return min(len(new), NEW_PER_CHECK)

    def add(self, url: str, settings: dict, latest: bool = False) -> dict:
        """A new watch. Videos already on the channel are not clipped, only those that come later (and, when asked,
        the newest one now)."""
        url = require_public_url(url)
        name, uploads = self.lister(url, LIST_LIMIT)
        w = self.db.add_watch(url, name, settings, [u.vid for u in uploads], self.clock())
        if latest and uploads:
            self.start_chat(w, uploads[0])
        self.changed()
        return w

    def start_chat(self, w: dict, upload) -> dict | None:
        try:
            require_public_url(upload.url)
        except ClippyError:
            return None
        chat = self.db.create_chat((upload.title or NEW_TITLE)[:80])
        note = tx("watch.new_video", channel=w["title"] or w["url"], title=upload.title or upload.url)
        self.db.add_message(chat["id"], "assistant", english(note), data={"t": note})
        self.hub.publish(chat["id"], {"type": "chat", "chat": self.db.get_chat(chat["id"])})
        self.runner.submit(chat["id"], "generate", generate_payload(upload.url, w.get("settings") or {}))
        return chat

    def changed(self) -> None:
        self.hub.publish(None, {"type": "watches"})

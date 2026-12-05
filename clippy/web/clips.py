"""Rendered clips: their JSON for the browser, and their finished copies in the video library."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..covers import b_cover
from ..highlights import Clip
from ..pipeline import post_text
from ..storage import Storage
from ..tools import atomic_path, atomic_write_text, slugify
from . import schedule
from .media import MediaStore

INFO_KEYS = ("duration_out", "dead_air_removed", "jump_cuts", "shots", "layout_frames", "encoder", "source",
             "loudness_in", "restores")


def slim_info(info: dict) -> dict:
    return {k: info.get(k) for k in INFO_KEYS}


def caption_of(text: str) -> str:
    """The part of a post text that goes up with the video: what stands before the notes."""
    return text.split("\n---\n", 1)[0].strip()


def present_post(post: dict) -> dict:
    problem = post.get("problem") or {}
    return {"id": post["id"], "platform": post["platform"], "state": post["state"], "url": post["url"],
            "created": post["created"],
            **({"error_t": problem} if problem.get("key") else {}),
            **({"stats": post["stats"]} if post.get("stats") else {})}


class ClipPresenter:
    def __init__(self, media: MediaStore, db=None):
        self.media, self.db = media, db

    def present(self, row: dict, current: bool | None = None) -> dict:
        txt = Path(row["txt"]) if row.get("txt") else None
        second = b_cover(Path(row["jpg"])) if row.get("jpg") else None
        out = {
            "id": row["id"], "number": row["number"], "version": row["version"], "deleted": bool(row["deleted"]),
            "clip": row["clip"], "overrides": row["overrides"], "info": row["info"],
            "mp4": self.media.url_for(row["chat_id"], row.get("mp4")),
            "jpg": self.media.url_for(row["chat_id"], row.get("jpg")),
            "jpg_b": self.media.url_for(row["chat_id"], str(second)) if second and second.is_file() else None,
            "txt": txt.read_text(encoding="utf-8") if txt and txt.is_file() else "",
            "posts": [present_post(p) for p in self.db.latest_posts(row["chat_id"], row["number"])] if self.db else [],
            "scheduled": [schedule.present(s) for s in self.db.planned(row["chat_id"], row["number"])] if self.db else [],
        }
        if current is not None:
            out["current"] = current
        return out


def rewrite_post_texts(db, library: "ClipLibrary", links: list[str]) -> int:
    """Every current clip's post text again (after the profile links changed), with its library copy."""
    done = 0
    for chat in db.list_chats():
        for row in db.current_clips(chat["id"]):
            if not row.get("txt") or not Path(row["txt"]).is_file():
                continue
            atomic_write_text(Path(row["txt"]), post_text(Clip.from_dict(row["clip"]), chat.get("source") or "",
                                                          row.get("info") or {}, links))
            library.publish(chat, row)
            done += 1
    return done


class ClipLibrary:
    """The latest version of every web clip, copied to <library>/<video title>/chat<id>_clip_<nn>_<title>.*"""

    def __init__(self, storage: Storage):
        self.storage = storage

    @staticmethod
    def _prefix(chat_id: int, number: int) -> str:
        return f"chat{int(chat_id)}_clip_{int(number):02d}_"

    def _folder(self, chat: dict) -> Path:
        return self.storage.library_dir(chat.get("video_title") or chat.get("title") or "Clippy")

    def publish(self, chat: dict, row: dict) -> Path:
        folder = self._folder(chat)
        self._remove(folder, chat["id"], row["number"])
        stem = self._prefix(chat["id"], row["number"]) + slugify(row["clip"].get("title") or "clip", 40)
        for key in ("mp4", "jpg", "txt"):
            src = Path(row[key]) if row.get(key) else None
            if src and src.is_file():
                with atomic_path(folder / f"{stem}{src.suffix}") as tmp:
                    shutil.copy2(src, tmp)
        second = b_cover(Path(row["jpg"])) if row.get("jpg") else None
        if second is not None and second.is_file():
            with atomic_path(folder / f"{stem}.b.jpg") as tmp:
                shutil.copy2(second, tmp)
        return folder / f"{stem}.mp4"

    def unpublish(self, chat: dict, number: int) -> None:
        self._remove(self._folder(chat), chat["id"], number)

    def _remove(self, folder: Path, chat_id: int, number: int) -> None:
        prefix = self._prefix(chat_id, number)
        for pat in (prefix + "*", "." + prefix + "*"):
            for old in folder.glob(pat):
                self.storage.safe_remove(old)

    def _chat_files(self, chat_id: int) -> list[Path]:
        if not self.storage.library.is_dir():
            return []
        found: list[Path] = []
        seen: set[Path] = set()
        for pat in (f"*/chat{int(chat_id)}_clip_*", f"*/.chat{int(chat_id)}_clip_*"):
            for entry in self.storage.library.glob(pat):
                if entry not in seen:
                    seen.add(entry)
                    found.append(entry)
        return found

    def chat_bytes(self, chat_id: int) -> int:
        total = 0
        for item in self._chat_files(chat_id):
            try:
                total += item.stat().st_size
            except OSError:
                pass
        return total

    def remove_chat_safe(self, chat_id: int) -> tuple[list[Path], list[Path]]:
        """Every library file a chat made, including hidden atomic parts; never raises on Windows lock errors."""
        removed: list[Path] = []
        failed: list[Path] = []
        for old in self._chat_files(chat_id):
            if self.storage.safe_remove(old):
                removed.append(old)
            else:
                failed.append(old)
        for folder in {p.parent for p in removed}:
            try:
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            except OSError:
                pass
        return removed, failed

    def remove_chat(self, chat_id: int) -> list[Path]:
        """Every library file a chat made, in any folder (its video title may have changed since); a folder left
        empty goes too. Files the command line made, or other chats, stay."""
        removed, _ = self.remove_chat_safe(chat_id)
        return removed

"""Which files the browser may load: only a chat's own rendered clips (mp4), covers (jpg) and audio previews (m4a)."""

from __future__ import annotations

import re
from pathlib import Path

from ..storage import Storage

MEDIA_NAME = re.compile(r"^[\w.-]{1,160}\.(mp4|jpg)$")
PREVIEW_NAME = re.compile(r"^[\w.-]{1,120}\.m4a$")
BASE_KEY = re.compile(r"^[0-9a-f]{16}$")


class MediaStore:
    def __init__(self, storage: Storage):
        self.storage = storage

    def url_for(self, chat_id: int, path: str | None) -> str | None:
        if not path:
            return None
        file = Path(path)
        if file.parent.resolve() != self.storage.chat_clips(chat_id).resolve() or not MEDIA_NAME.match(file.name):
            return None
        return f"/media/{int(chat_id)}/{file.name}"

    def resolve(self, chat_id: int, name: str) -> Path | None:
        if not MEDIA_NAME.match(name):
            return None
        folder = self.storage.chat_clips(chat_id).resolve()
        target = (folder / name).resolve()
        if target.parent != folder or not target.is_file():
            return None
        return target

    def preview_url_for(self, chat_id: int, path: Path | str | None) -> str | None:
        if not path:
            return None
        file = Path(path)
        if file.parent.resolve() != self.storage.chat_previews(chat_id).resolve() or not PREVIEW_NAME.match(file.name):
            return None
        return f"/media/{int(chat_id)}/previews/{file.name}"

    def resolve_preview(self, chat_id: int, name: str) -> Path | None:
        if not PREVIEW_NAME.match(name):
            return None
        folder = self.storage.chat_previews(chat_id).resolve()
        target = (folder / name).resolve()
        if target.parent != folder or not target.is_file():
            return None
        return target

    def resolve_base(self, chat_id: int, key: str) -> Path | None:
        """Resolves a chat's cached caption-free preview video strictly inside its base directory."""
        if not BASE_KEY.fullmatch(key or ""):
            return None
        folder = self.storage.chat_base(chat_id).resolve()
        target = (folder / f"{key}.preview.mp4").resolve()
        if target.parent != folder or not target.is_file():
            return None
        return target

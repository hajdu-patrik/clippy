"""Where files live: data/cache (shared), data/chats/<id> (per chat), data/work, data/eval, and the library."""

from __future__ import annotations

import gc
import glob
import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from .tools import ROOT, safe_name

DATA = ROOT / "data"
MODELS = ROOT / "models"
DEFAULT_LIBRARY = Path.home() / "Videos" / "Clippy"
CACHE_KINDS = ("downloads", "audio", "transcripts", "picks", "signals", "analysis")
GOLDEN_KINDS = ("transcripts", "signals")
TEMP_MAX_AGE = 2 * 3600.0
WORK_MAX_AGE = 3600.0
REMOVE_DELAYS = (0.05, 0.15, 0.35, 0.75)


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _cache_stem_of(kind: str, name: str) -> str:
    if kind == "downloads" and name.startswith(".part-"):
        rest = name[len(".part-"):]
        parts = rest.rsplit("-", 1)
        head = parts[0] if len(parts) == 2 else rest
        return head[:-5] if head.endswith("-chat") else head
    trimmed = name[1:] if name.startswith(".") else name
    return trimmed.split(".", 1)[0]


class Storage:
    def __init__(self, data: Path | str = DATA, library: Path | str | None = None):
        self.data = Path(data).resolve()
        self.library = Path(library or os.environ.get("CLIPPY_LIBRARY") or DEFAULT_LIBRARY).resolve()

    def _dir(self, *parts: str | int) -> Path:
        path = self.data.joinpath(*map(str, parts))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cache(self, kind: str) -> Path:
        return self._dir("cache", kind)

    @property
    def web(self) -> Path:
        return self._dir("web")

    @property
    def settings_file(self) -> Path:
        return self.web / "settings.json"

    @property
    def llm_file(self) -> Path:
        return self.web / "llm.json"

    @property
    def accounts_file(self) -> Path:
        return self.web / "accounts.json"

    @property
    def apps_file(self) -> Path:
        return self.web / "apps.json"

    @property
    def outside_results(self) -> Path:
        return self._dir("results") / "outside.json"

    @property
    def channel_playbook(self) -> Path:
        return self._dir("results") / "playbook.json"

    @property
    def glossary_file(self) -> Path:
        return self.web / "glossary.json"

    @property
    def golden_file(self) -> Path:
        return self._dir("eval") / "golden.json"

    def eval_report(self, stamp: str) -> Path:
        return self._dir("eval", "reports") / f"{safe_name(stamp)}.json"

    def chat_clips(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "clips")

    def chat_assets(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "assets")

    def chat_base(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "base")

    def chat_previews(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "previews")

    def chat_captures(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "captures")

    def drop_old_bases(self, chat_ids, now: float, max_age: float) -> int:
        """Editor base renders of chats left alone for `max_age`: removed (the next edit renders its base again)."""
        gone = 0
        for chat_id in chat_ids:
            folder = self.data / "chats" / str(int(chat_id)) / "base"
            files = [f for f in folder.iterdir() if f.is_file()] if folder.is_dir() else []
            if files and now - max(f.stat().st_mtime for f in files) > max_age:
                shutil.rmtree(folder, ignore_errors=True)
                gone += not folder.exists()
        return gone

    def chat_work(self, chat_id: int) -> Path:
        return self._dir("chats", int(chat_id), "work")

    def scratch(self, root: Path | None = None) -> Path:
        path = (root or self._dir("work")) / uuid.uuid4().hex[:12]
        path.mkdir(parents=True)
        return path

    def project(self, title: str) -> Path:
        return self._dir("projects", safe_name(title))

    def library_dir(self, title: str) -> Path:
        path = self.library / safe_name(title)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def trash(self) -> Path:
        return self._dir("trash")

    @property
    def llm_health_file(self) -> Path:
        return self.web / "llm_health.json"

    def safe_remove(self, path: Path, retries: int = len(REMOVE_DELAYS)) -> bool:
        """Removes a file or directory with short backoff for transient Windows locks; returns True when gone."""
        path = Path(path)
        if not path.exists() and not path.is_symlink():
            return True
        target = path
        if path.is_dir() and not path.is_symlink() and self.data in path.resolve().parents:
            staged = self.trash / f"{path.name}-{uuid.uuid4().hex[:8]}"
            try:
                os.replace(path, staged)
                target = staged
            except OSError:
                target = path
        for attempt in range(retries + 1):
            try:
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
            except OSError:
                if not target.exists():
                    return True
                if attempt < retries:
                    gc.collect()
                    time.sleep(REMOVE_DELAYS[min(attempt, len(REMOVE_DELAYS) - 1)])
            else:
                return True
        return not target.exists()

    def purge_chat_safe(self, chat_id: int) -> list[Path]:
        folder = self.data / "chats" / str(int(chat_id))
        if not folder.exists():
            return []
        return [] if self.safe_remove(folder) else [folder]

    def purge_chat(self, chat_id: int) -> None:
        self.purge_chat_safe(chat_id)

    def _source_entries(self, video_stem: str) -> list[Path]:
        esc = glob.escape(video_stem)
        found: list[Path] = []
        seen: set[Path] = set()
        for kind in CACHE_KINDS:
            folder = self.data / "cache" / kind
            if not folder.is_dir():
                continue
            patterns = [f"{esc}.*", f".{esc}.*"]
            if kind == "downloads":
                patterns.append(f".part-{esc}-*")
            for pat in patterns:
                for entry in folder.glob(pat):
                    if entry not in seen:
                        seen.add(entry)
                        found.append(entry)
        return found

    def purge_source_safe(self, video_stem: str) -> tuple[list[Path], list[Path]]:
        removed: list[Path] = []
        failed: list[Path] = []
        for entry in self._source_entries(video_stem):
            if self.safe_remove(entry):
                removed.append(entry)
            else:
                failed.append(entry)
        return removed, failed

    def purge_source(self, video_stem: str) -> list[Path]:
        removed, _ = self.purge_source_safe(video_stem)
        return removed

    def protected_golden_stems(self) -> set[str]:
        path = self.data / "eval" / "golden.json"
        if not path.is_file():
            return set()
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        stems = set()
        for video in doc.get("videos") or []:
            if not isinstance(video, dict):
                continue
            for key in ("id", "transcript", "signals", "speakers"):
                val = str(video.get(key) or "").strip()
                if val:
                    stems.add(val.split(".", 1)[0])
        return stems

    def cli_project_stems(self) -> set[str]:
        root = self.data / "projects"
        if not root.is_dir():
            return set()
        stems = set()
        for clips_file in root.glob("*/clips.json"):
            try:
                doc = json.loads(clips_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            src = str(doc.get("video") or doc.get("source") or "").strip()
            if src:
                stems.add(Path(src).stem)
            vid = str(doc.get("video_id") or "").strip()
            if vid:
                stems.add(vid)
        return stems

    def source_bytes(self, video_stem: str) -> int:
        return sum(dir_bytes(p) for p in self._source_entries(video_stem))

    def chat_storage_usage(self, chat_id: int, exclusive_stems: list[str] | set[str],
                           shared_stems: list[str] | set[str], library_bytes: int = 0) -> dict:
        chat_bytes = dir_bytes(self.data / "chats" / str(int(chat_id)))
        exclusive_bytes = sum(self.source_bytes(s) for s in set(exclusive_stems))
        shared_bytes = sum(self.source_bytes(s) for s in set(shared_stems))
        return {
            "chat_bytes": chat_bytes,
            "library_bytes": library_bytes,
            "exclusive_cache_bytes": exclusive_bytes,
            "shared_cache_bytes": shared_bytes,
            "total_freed_bytes": chat_bytes + library_bytes + exclusive_bytes,
        }

    def storage_summary(self, active_chat_ids: set[int], active_stems: set[str],
                        protect_golden: bool = True) -> dict:
        chats_bytes = dir_bytes(self.data / "chats")
        cache_bytes = dir_bytes(self.data / "cache")
        library_bytes = dir_bytes(self.library)
        golden = self.protected_golden_stems() if protect_golden else set()
        orphan_bytes = 0
        orphan_count = 0
        chats_root = self.data / "chats"
        if chats_root.is_dir():
            for child in chats_root.iterdir():
                if child.is_dir() and child.name.isdigit() and int(child.name) not in active_chat_ids:
                    orphan_bytes += dir_bytes(child)
                    orphan_count += 1
        for folder in (self.data / "trash", self.data / "work"):
            if folder.is_dir():
                for child in folder.iterdir():
                    orphan_bytes += dir_bytes(child)
                    orphan_count += 1
        for kind in CACHE_KINDS:
            folder = self.data / "cache" / kind
            if not folder.is_dir():
                continue
            for entry in folder.iterdir():
                stem = _cache_stem_of(kind, entry.name)
                if stem in active_stems:
                    continue
                if kind in GOLDEN_KINDS and stem in golden:
                    continue
                orphan_bytes += dir_bytes(entry)
                orphan_count += 1
        return {
            "chats_bytes": chats_bytes,
            "cache_bytes": cache_bytes,
            "library_bytes": library_bytes,
            "orphan_bytes": orphan_bytes,
            "orphan_count": orphan_count,
        }

    def gc(self, active_chat_ids: set[int], active_stems: set[str], protect_golden: bool = True,
           include_cache: bool = True, sweep_temp: bool = True, now: float | None = None) -> dict:
        """Removes orphaned chat dirs, scratch dirs, trash, temp dirs and unused cache files."""
        now = now or time.time()
        golden = self.protected_golden_stems() if protect_golden else set()
        freed, removed, failed = 0, 0, []

        def drop(target: Path) -> None:
            nonlocal freed, removed
            size = dir_bytes(target)
            if self.safe_remove(target):
                freed += size
                removed += 1
            else:
                failed.append(str(target))

        chats_root = self.data / "chats"
        if chats_root.is_dir():
            for child in list(chats_root.iterdir()):
                if child.is_dir() and child.name.isdigit() and int(child.name) not in active_chat_ids:
                    drop(child)
        trash_root = self.data / "trash"
        if trash_root.is_dir():
            for child in list(trash_root.iterdir()):
                drop(child)
        work_root = self.data / "work"
        if work_root.is_dir():
            for child in list(work_root.iterdir()):
                try:
                    age = now - child.stat().st_mtime
                except OSError:
                    continue
                if age >= WORK_MAX_AGE or not active_chat_ids:
                    drop(child)
        if self.library.is_dir():
            for pattern in ("*/chat*_clip_*", "*/.chat*_clip_*"):
                for item in list(self.library.glob(pattern)):
                    head = item.name.lstrip(".")
                    prefix = head.split("_", 1)[0]
                    if prefix.startswith("chat") and prefix[4:].isdigit() and int(prefix[4:]) not in active_chat_ids:
                        parent = item.parent
                        drop(item)
                        try:
                            if parent.is_dir() and not any(parent.iterdir()):
                                parent.rmdir()
                        except OSError:
                            pass
        if include_cache:
            for kind in CACHE_KINDS:
                folder = self.data / "cache" / kind
                if not folder.is_dir():
                    continue
                for entry in list(folder.iterdir()):
                    stem = _cache_stem_of(kind, entry.name)
                    if stem in active_stems:
                        continue
                    if kind in GOLDEN_KINDS and stem in golden:
                        continue
                    drop(entry)
        if sweep_temp:
            tmp_root = Path(tempfile.gettempdir())
            for entry in tmp_root.glob("clippy-*"):
                try:
                    if now - entry.stat().st_mtime >= TEMP_MAX_AGE:
                        drop(entry)
                except OSError:
                    continue
        return {"freed_bytes": freed, "removed": removed, "failed": failed}

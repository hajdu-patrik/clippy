"""The creator's own public profiles (YouTube, TikTok, Instagram): the saved list with what the last read found, and
the read that puts how the clips there do into the outside results store the picker learns from. YouTube and TikTok
are read from their public pages; Instagram only through the connected Instagram account."""

from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlsplit

from .. import feedback
from ..download import _listing_options, _session, _site_errors, _started
from ..publish.stats import instagram_reels, instagram_username
from ..storage import Storage
from ..tools import ClippyError, log, read_json, write_json

MAX_PROFILES = 6
LIMIT = 30
FULL_READS = 8
EVERY = 6 * 3600
READ_TIMEOUT = 20
HOSTS = {"youtube": {"youtube.com"}, "tiktok": {"tiktok.com"}, "instagram": {"instagram.com"}}
HANDLES = {"youtube": re.compile(r"[a-z0-9._-]{3,30}"), "tiktok": re.compile(r"[a-z0-9._]{2,24}"),
           "instagram": re.compile(r"[a-z0-9._]{1,30}")}
ADDRESS = {"youtube": "https://www.youtube.com/@{}", "tiktok": "https://www.tiktok.com/@{}",
           "instagram": "https://www.instagram.com/{}"}
NOT_HANDLES = {"p", "reel", "reels", "tv", "stories", "explore", "accounts", "direct", "about", "legal", "web",
               "developer", "challenge", "directory"}
YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{11}")
TIKTOK_ID = re.compile(r"\d{5,25}")
UNREACHABLE = {"key": "profile.unreachable", "params": {}}

_STATE = threading.Lock()
_SYNC = threading.Lock()


def parse(raw) -> tuple[str, str, str]:
    """(platform, handle, canonical link) of a profile link; only the profile page of the three platforms on https
    is taken, everything else is refused."""
    bad = ClippyError(key="error.bad_profile")
    parts = urlsplit(str(raw or "").strip())
    try:
        port = parts.port
    except ValueError:
        raise bad from None
    host = (parts.hostname or "").removeprefix("www.").removeprefix("m.")
    platform = next((name for name, hosts in HOSTS.items() if host in hosts), "")
    if parts.scheme != "https" or parts.username or parts.password or port not in (None, 443) or not platform:
        raise bad
    segments = parts.path.lower().removeprefix("/").removesuffix("/").split("/")
    if platform == "instagram":
        handle = segments[0] if len(segments) == 1 and segments[0] not in NOT_HANDLES else ""
    elif platform == "tiktok":
        handle = segments[0][1:] if len(segments) == 1 and segments[0].startswith("@") else ""
    else:
        ok = segments[0].startswith("@") and (len(segments) == 1 or segments[1:] == ["shorts"])
        handle = segments[0][1:] if ok else ""
    if not HANDLES[platform].fullmatch(handle):
        raise bad
    return platform, handle, ADDRESS[platform].format(handle)


def load(storage: Storage) -> list[dict]:
    path = storage.web / "profiles.json"
    try:
        data = read_json(path) if path.is_file() else []
    except (OSError, ValueError):
        data = []
    out = []
    for entry in data if isinstance(data, list) else []:
        try:
            if isinstance(entry, dict) and parse(entry.get("url"))[2] == entry["url"]:
                out.append(entry)
        except ClippyError:
            continue
    return out[:MAX_PROFILES]


def _save(storage: Storage, entries: list[dict]) -> None:
    write_json(storage.web / "profiles.json", entries)


def present(entry: dict) -> dict:
    platform, handle, url = parse(entry["url"])
    return {"url": url, "platform": platform, "handle": handle, "read_at": entry.get("read_at"),
            "clips": int(entry.get("clips") or 0), "problem": entry.get("problem")}


def listing(storage: Storage) -> list[dict]:
    return [present(e) for e in load(storage)]


def replace(storage: Storage, raw: list) -> list[dict]:
    """Saves the whole list of profile links, checked; a profile that stays keeps what its last read found."""
    if len(raw) > MAX_PROFILES:
        raise ClippyError(key="error.too_many_profiles", max=MAX_PROFILES)
    urls = [parse(x)[2] for x in raw]
    if len(set(urls)) != len(urls):
        raise ClippyError(key="error.profile_twice")
    with _STATE:
        known = {e["url"]: e for e in load(storage)}
        _save(storage, [known.get(url) or {"url": url} for url in urls])
    return listing(storage)


def _update(storage: Storage, url: str, **fields) -> None:
    with _STATE:
        entries = load(storage)
        for entry in entries:
            if entry["url"] == url:
                entry.update(fields)
        _save(storage, entries)


def due(storage: Storage, now: float, every: float = EVERY) -> bool:
    return any(now - float(e.get("tried") or 0) >= every for e in load(storage))


def _entries(url: str) -> list[dict]:
    opts = {**_listing_options(LIMIT), "skip_download": True, "socket_timeout": READ_TIMEOUT, "retries": 2,
            "extractor_retries": 1}
    with _site_errors(url), _session(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return [e for e in (info or {}).get("entries") or [] if isinstance(e, dict)]


def _detail(url: str) -> dict:
    opts = {**_listing_options(1), "extract_flat": False, "noplaylist": True, "skip_download": True,
            "socket_timeout": READ_TIMEOUT, "retries": 2, "extractor_retries": 1}
    with _site_errors(url), _session(opts) as ydl:
        return ydl.extract_info(url, download=False) or {}


def read_youtube(handle: str, known: set[str]) -> list[dict]:
    """The profile's Shorts: the views of all of them from the list, and for each one not in the store yet (a few per
    read, newest first) its publish time, length, likes and comments from the video's own page."""
    out, fresh = [], 0
    for entry in _entries(f"https://www.youtube.com/@{handle}/shorts"):
        vid = str(entry.get("id") or "")
        if not YOUTUBE_ID.fullmatch(vid):
            continue
        item = {"id": vid, "url": f"https://www.youtube.com/shorts/{vid}", "title": str(entry.get("title") or ""),
                "views": int(entry.get("view_count") or 0), "created": None, "seconds": None, "likes": None,
                "comments": None}
        if vid not in known:
            if fresh >= FULL_READS:
                continue
            fresh += 1
            try:
                info = _detail(item["url"])
            except ClippyError:
                continue
            item.update(created=_started(info), seconds=info.get("duration"), likes=info.get("like_count"),
                        comments=info.get("comment_count"), views=int(info.get("view_count") or item["views"]))
        out.append(item)
    return out


def read_tiktok(handle: str) -> list[dict]:
    out = []
    for entry in _entries(f"https://www.tiktok.com/@{handle}"):
        vid = str(entry.get("id") or "")
        if TIKTOK_ID.fullmatch(vid):
            out.append({"id": vid, "url": str(entry.get("url") or f"https://www.tiktok.com/@{handle}/video/{vid}"),
                        "title": str(entry.get("title") or ""), "created": _started(entry),
                        "seconds": entry.get("duration"), "views": int(entry.get("view_count") or 0),
                        "likes": int(entry.get("like_count") or 0), "comments": int(entry.get("comment_count") or 0)})
    return out


def read_instagram(accounts, handle: str) -> list[dict]:
    """Instagram is read through the connected account only; it can tell nothing of another profile."""
    try:
        tokens = accounts.tokens("instagram")
    except ClippyError as exc:
        if exc.key == "error.account_missing":
            raise ClippyError(key="profile.needs_instagram") from None
        raise
    try:
        own = instagram_username(accounts.http, tokens)
    except ClippyError:
        own = ""
    if own and own.lower() != handle:
        raise ClippyError(key="profile.instagram_other", name=own)
    return instagram_reels(accounts.http, tokens)


def sync_profiles(storage: Storage, accounts, readers: dict | None = None, now: float | None = None) -> int:
    """Reads every saved profile into the outside store and returns the snapshots added. A profile that fails says
    why on itself and never stops the others."""
    now = time.time() if now is None else now
    readers = readers or {"youtube": read_youtube, "tiktok": lambda handle, known: read_tiktok(handle),
                          "instagram": lambda handle, known: read_instagram(accounts, handle)}
    added = 0
    with _SYNC:
        for entry in load(storage):
            platform, handle, url = parse(entry["url"])
            known = {pid.partition(":")[2] for pid, p in feedback.load(storage)["posts"].items()
                     if p["platform"] == platform}
            try:
                items = readers[platform](handle, known)
                if not items:
                    raise ClippyError(key="profile.empty")
                data = feedback.load(storage)
                added += feedback.add_profile_posts(data, platform, handle, items, now)
                write_json(feedback.store_path(storage), data)
                outcome = {"read_at": now, "clips": len(items), "problem": None}
            except ClippyError as exc:
                outcome = {"problem": {"key": exc.key, "params": {k: str(v) for k, v in exc.params.items()}}
                           if exc.key else UNREACHABLE}
            except Exception as exc:
                log(f"[results] profile {platform}:{handle} not read: {type(exc).__name__}: {exc}")
                outcome = {"problem": UNREACHABLE}
            _update(storage, url, tried=now, **outcome)
    return added


def sync_all(storage: Storage, accounts, readers: dict | None = None, now: float | None = None) -> dict:
    """The connected YouTube channel (skipped quietly when YouTube is not connected), then every saved profile."""
    channel, added = None, 0
    try:
        added += feedback.sync_youtube_channel(storage, accounts.http, accounts.tokens("youtube"))
    except ClippyError as exc:
        if exc.key != "error.account_missing":
            channel = {"key": exc.key, "params": {k: str(v) for k, v in exc.params.items()}, "message": str(exc)}
    added += sync_profiles(storage, accounts, readers, now)
    return {"synced": added, "channel": channel, "profiles": listing(storage)}

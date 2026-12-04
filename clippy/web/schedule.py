"""Planned posts: a clip goes out at a set time, or into the next free daily slot of a watched channel, at a random
minute of that slot's window on each platform. A platform that schedules by itself (YouTube) gets the clip at once
with its time on it, so it goes out even while this computer is off; the others wait in Clippy's own plan."""

from __future__ import annotations

import math
import random
import re
import time
from datetime import datetime, timedelta

from ..publish.registry import POSTING, SELF_SCHEDULING
from ..tools import ClippyError

SLOT = re.compile(r"^([01]?\d|2[0-3])[:.]([0-5]\d)$")
MAX_SLOTS = 8
LEAD = 300.0
DAYS_AHEAD = 60
MIN_AHEAD = 60.0
OWN_LEAD = 600.0
GAP = 30
JITTER = 45


def parse_slots(text) -> list[str]:
    """Times of day like "18:00, 21:30" (also 18.00) as HH:MM, in the order given, each once, at most 8."""
    parts = text if isinstance(text, list) else re.split(r"[,;\s]+", str(text or ""))
    out: list[str] = []
    for part in (str(p).strip() for p in parts):
        if not part:
            continue
        found = SLOT.match(part)
        if not found:
            raise ClippyError(key="error.bad_slot", slot=part[:12])
        slot = f"{int(found.group(1)):02d}:{found.group(2)}"
        if slot not in out:
            out.append(slot)
    if len(out) > MAX_SLOTS:
        raise ClippyError(key="error.too_many_slots", max=MAX_SLOTS)
    return out


def clean_slots(text) -> list[str]:
    """Daily posting times, sorted."""
    return sorted(parse_slots(text))


def windows(slots: list[str]) -> list[tuple[int, int, int]]:
    """(slot, earliest, latest) minute of the day of each daily slot, in order: a post lands nearer its own slot than
    any other, GAP minutes or more from the neighbouring slots' posts, never before the first or after the last slot
    of the day; a lone slot may move JITTER minutes either way."""
    marks = sorted({int(s[:2]) * 60 + int(s[3:]) for s in clean_slots(slots)})
    if len(marks) == 1:
        return [(marks[0], max(0, marks[0] - JITTER), min(1439, marks[0] + JITTER))]
    last = len(marks) - 1
    return [(mark, mark if i == 0 else min(mark, (marks[i - 1] + mark) // 2 + GAP // 2),
             mark if i == last else max(mark, (mark + marks[i + 1]) // 2 - GAP // 2)) for i, mark in enumerate(marks)]


def _free(slots: list[str], taken: set[float], now: float):
    """(slot, earliest, latest) times of the coming daily slots that hold no post yet; a slot holds the posts from
    just after the previous slot's window to the end of its own."""
    start = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    marks = windows(slots)
    for day in range(DAYS_AHEAD):
        date = start + timedelta(days=day)
        stamp = {m: date.replace(hour=m // 60, minute=m % 60).timestamp() for row in marks for m in row}
        owned = stamp[marks[0][1]]
        for mark, lo, hi in marks:
            if not any(owned <= t <= stamp[hi] for t in taken):
                yield stamp[mark], stamp[lo], stamp[hi]
            owned = stamp[hi] + 60


def next_slots(slots: list[str], count: int, taken: set[float], now: float) -> list[float]:
    """The next `count` free slot times (this computer's local time), at least five minutes from now."""
    out: list[float] = []
    if not slots or count < 1:
        return out
    for mark, _, _ in _free(slots, taken, now):
        if mark >= now + LEAD:
            out.append(mark)
            taken.add(mark)
            if len(out) == count:
                break
    return out


def free_windows(slots: list[str], count: int, taken: set[float], now: float) -> list[tuple[float, float]]:
    """The next `count` free slots as (earliest, latest) whole-minute post times, at least five minutes from now."""
    out: list[tuple[float, float]] = []
    if not slots or count < 1:
        return out
    soonest = math.ceil((now + LEAD) / 60) * 60.0
    for mark, lo, hi in _free(slots, taken, now):
        if hi >= soonest:
            out.append((max(lo, soonest), hi))
            taken.add(mark)
            if len(out) == count:
                break
    return out


def post_settings(platforms, youtube_privacy: str = "public", tiktok_mode: str = "draft") -> tuple[list[str], dict]:
    chosen = [p for p in dict.fromkeys(platforms or []) if p in POSTING]
    return chosen, {"youtube": {"privacy": youtube_privacy}, "tiktok": {"mode": tiktok_mode}}


def plan(db, chat_id: int, number: int, platforms: list[str], options: dict, due: float,
         now: float | None = None) -> dict:
    if due < (now or time.time()) + MIN_AHEAD:
        raise ClippyError(key="error.schedule_past")
    return db.add_scheduled(chat_id, number, platforms, options, due)


def replan(db, item_id: int, due: float, now: float | None = None) -> dict | None:
    """A new time for a post waiting in Clippy's plan; None when it is not planned (any more)."""
    if due < (now or time.time()) + MIN_AHEAD:
        raise ClippyError(key="error.schedule_past")
    return db.get_scheduled(item_id) if db.reschedule(item_id, due) else None


def waiting_uploads(jobs) -> list[tuple]:
    """(job, platform, time) of timed uploads that are still on their way to the platform."""
    return [(job, name, at) for job in jobs for name in job.payload.get("platforms") or []
            if name not in (job.payload.get("done") or {}) and name not in (job.payload.get("failed") or {})
            and (at := ((job.payload.get("options") or {}).get(name) or {}).get("publish_at"))]


def taken_times(db, now: float, jobs=()) -> set[float]:
    """The slot times that already hold a post: planned here, timed on a platform that keeps them, or on the way
    there."""
    dues = ([item["due"] for item in db.planned()] + [at for _, _, at in waiting_uploads(jobs)]
            + [p["publish_at"] for p in db.timed_posts(now) if p["publish_at"]])
    return {float(int(due // 60) * 60) for due in dues}


def post_at(db, runner, chat_id: int, number: int, platforms: list[str], options: dict, at: float,
            now: float | None = None) -> dict:
    """One clip at a set time on each platform: uploaded now with its time where the platform keeps it, planned here
    for the rest, and for every platform when the time is too near for an upload to be done before it. Returns the
    started job's and the planned item's ids."""
    now = now or time.time()
    if at < now + MIN_AHEAD:
        raise ClippyError(key="error.schedule_past")
    own = [p for p in platforms if p in SELF_SCHEDULING and at >= now + OWN_LEAD]
    rest = [p for p in platforms if p not in own]
    out = {}
    if own:
        timed = {**options, **{p: {**(options.get(p) or {}), "publish_at": at} for p in own}}
        out["job"] = runner.submit(chat_id, "publish", {"clip": number, "platforms": own, "options": timed}).id
    if rest:
        out["scheduled"] = plan(db, chat_id, number, rest, options, at, now)["id"]
    return out


def plan_in_slots(db, runner, chat_id: int, numbers: list[int], autopost: dict, now: float | None = None,
                  rng: random.Random | None = None) -> list[dict]:
    """New clips of a watched channel: one per free slot, the best (lowest number) first, each platform at its own
    random minute of the slot's window, so no platform sees the same time every day and each keeps the clips' order;
    a platform that schedules by itself gets its clip at once."""
    now = now or time.time()
    rng = rng or random.SystemRandom()
    platforms, options = autopost["platforms"], autopost.get("options") or {}
    free = free_windows(autopost.get("slots") or [], len(numbers), taken_times(db, now, runner.jobs_of("publish")), now)
    out = []
    for number, (lo, hi) in zip(sorted(numbers), free):
        times = {p: rng.randint(int(lo // 60), int(hi // 60)) * 60.0 for p in platforms}
        for platform, at in times.items():
            post_at(db, runner, chat_id, number, [platform], options, at, now)
        out.append({"number": number, "times": times})
    return out


def present(item: dict) -> dict:
    return {"id": item["id"], "due": item["due"], "platforms": item["platforms"]}

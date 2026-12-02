"""Results of clips posted outside Clippy. A creator who posts by hand, or with their own scripts, can keep two logs:
the clips (a `klip.json` per clip folder, or one JSON list of clips) with the source link, start, end and texts, and
the posts with their public numbers (a JSON list of posts, one snapshot each). `clippy results import` reads both,
never writes them, keeps every snapshot it saw (the post log only holds the latest), and turns them into the lessons
the picker compares candidates with and into labelled good moments for `clippy eval`."""

from __future__ import annotations

import difflib
import math
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .storage import Storage
from .tools import log, read_json, write_json

FORMAT = 1
MATCH = 0.8
COMPARE_CHARS = 150
MIN_CHARS = 30
TITLE_CHARS = 90
RIPE = 2 * 86400
AT = 2 * 86400
NEAR = 0.5 * 86400
SHRINK = 4
MIN_CLIPS = 4
MIN_PLATFORM = 3
BETTER, WORSE = 1.3, 1 / 1.3
SHOW_BEST, SHOW_WORST = 4, 3
GOOD_GRADE, DEFAULT_GRADE = 3, 2


def store_path(storage: Storage) -> Path:
    return storage.outside_results


def load(storage: Storage) -> dict:
    path = store_path(storage)
    try:
        data = read_json(path) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    if data.get("format") != FORMAT:
        data = {"format": FORMAT, "sources": {}, "clips": {}, "posts": {}}
    return data


def _norm(text) -> str:
    text = re.sub(r"#\S+", " ", str(text or "")).lower()
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def video_id(url: str) -> str:
    """The YouTube video id of a link (watch?v=, youtu.be/, shorts/), else the link's last path part."""
    parsed = urlparse(str(url or ""))
    if "v" in parse_qs(parsed.query):
        return parse_qs(parsed.query)["v"][0]
    return Path(parsed.path).name


def _clip(entry: dict, where: str) -> dict | None:
    source = entry.get("source") if isinstance(entry.get("source"), dict) else {}
    url = source.get("url") or entry.get("forras") or entry.get("url") or ""
    if not url:
        return None
    start, end = entry.get("start"), entry.get("end")
    seconds = entry.get("seconds") or ((end - start) if start is not None and end is not None else None)
    return {"video": video_id(url), "url": url, "where": where,
            "start": None if start is None else round(float(start), 2),
            "end": None if end is None else round(float(end), 2),
            "seconds": None if seconds is None else round(float(seconds), 1),
            "artist": str(entry.get("artist") or entry.get("eloado") or ""),
            "date": str(entry.get("datum") or entry.get("date") or _date_of(where)),
            "title": str(entry.get("ytTitle") or entry.get("title") or ""),
            "texts": [str(entry.get(k) or "") for k in ("caption", "ytTitle", "title") if entry.get(k)]}


def _date_of(where: str) -> str:
    found = re.search(r"\d{4}-\d{2}-\d{2}", where)
    return found.group(0) if found else ""


def _names(text: str) -> set[str]:
    """The acts of a credit such as "A × B" or "A x B feat. C", normalised."""
    return {n for n in (_norm(part) for part in re.split(r"\s+(?:×|x|&|és|feat\.?|ft\.?)\s+|,", str(text or ""))) if n}


def read_clips(path: Path) -> list[dict]:
    """Every clip of a folder of `klip.json` files, or of one JSON list of clips."""
    out = []
    if path.is_dir():
        for f in sorted(path.rglob("klip.json")):
            try:
                found = _clip(read_json(f), f.relative_to(path).as_posix())
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if found:
                out.append(found)
    else:
        for i, entry in enumerate(read_json(path)):
            found = _clip(entry, f"{path.name}#{i}") if isinstance(entry, dict) else None
            if found:
                out.append(found)
    return out


def clip_key(clip: dict) -> str:
    if clip["start"] is not None:
        return f"{clip['video']}@{clip['start']:.1f}"
    return f"{clip['video']}#{_norm(clip['title'])[:40]}"


def _measured(post: dict) -> float:
    when = post.get("mert") or post.get("measured")
    if isinstance(when, (int, float)):
        return float(when)
    try:
        return datetime.fromisoformat(str(when)).timestamp()
    except ValueError:
        return time.time()


def _similar(a: str, b: str) -> float:
    """How alike two texts are over their common length: a log may keep only the start of a caption."""
    a, b = _norm(a), _norm(b)
    size = min(len(a), len(b), COMPARE_CHARS)
    if size < MIN_CHARS:
        return 0.0
    return difflib.SequenceMatcher(None, a[:size], b[:size]).ratio()


def text_of(post: dict) -> str:
    return str(post.get("szoveg") or post.get("text") or "").strip()


def match(post: dict, clips: dict[str, dict]) -> str | None:
    """The clip a post shows: the one whose caption or title the post's text matches clearly; failing that, the only
    clip of that day with one of the post's acts (an old log line may have no texts)."""
    text = text_of(post)
    best = max(((max((_similar(text, t) for t in c["texts"]), default=0.0), key) for key, c in clips.items()),
               default=(0.0, None))
    if best[0] >= MATCH:
        return best[1]
    acts = set().union(*(_names(a) for a in post.get("eloado") or [])) if post.get("eloado") else set()
    day = datetime.fromtimestamp(float(post.get("ts") or 0)).strftime("%Y-%m-%d") if post.get("ts") else ""
    same = [key for key, c in clips.items() if c.get("date") == day and acts & _names(c["artist"])]
    return same[0] if len(same) == 1 else None


def import_logs(storage: Storage, clips_paths: list[Path], posts_path: Path) -> dict:
    """Reads the logs into the store; every new snapshot is kept, a known one is not added twice."""
    data = load(storage)
    for clips_path in clips_paths:
        for clip in read_clips(clips_path):
            data["clips"][clip_key(clip)] = clip
    posts = read_json(posts_path)
    matched, unmatched, snapshots = 0, 0, 0
    for post in posts if isinstance(posts, list) else []:
        if not isinstance(post, dict) or not post.get("id") or post.get("podcast") is False:
            continue
        key = data["posts"].get(post["id"], {}).get("clip") or match(post, data["clips"])
        if key is None:
            unmatched += 1
            continue
        matched += 1
        clip = data["clips"].get(key)
        if clip is not None and (not clip["title"] or post.get("platform") == "youtube" and not clip["texts"]):
            clip["title"] = str(text_of(post).splitlines()[0] if text_of(post) else "")[:TITLE_CHARS]
        entry = data["posts"].setdefault(post["id"], {"platform": str(post.get("platform") or ""),
                                                      "created": float(post.get("ts") or 0), "clip": key,
                                                      "snapshots": []})
        snap = [_measured(post), int(post.get("nezes") or post.get("views") or 0),
                int(post.get("like") or post.get("likes") or 0), int(post.get("komment") or post.get("comments") or 0)]
        if not any(abs(s[0] - snap[0]) < 60 for s in entry["snapshots"]):
            entry["snapshots"].append(snap)
            entry["snapshots"].sort()
            snapshots += 1
    data["sources"] = {"clips": [str(c) for c in clips_paths], "posts": str(posts_path),
                       "seen": _stamps(*clips_paths, posts_path)}
    write_json(store_path(storage), data)
    return {"clips": len(data["clips"]), "matched": matched, "unmatched": unmatched, "snapshots": snapshots,
            "posts": len(data["posts"])}


def _stamps(*paths: Path) -> list[int]:
    out = []
    for p in paths:
        files = [p] if p.is_file() else list(p.rglob("klip.json")) if p.is_dir() else []
        out.append(max((f.stat().st_mtime_ns for f in files), default=0))
    return out


def refresh(storage: Storage) -> bool:
    """Imports the remembered logs again when either changed; quiet and cheap when nothing did."""
    sources = load(storage).get("sources") or {}
    if not sources.get("clips") or not sources.get("posts"):
        return False
    clips_paths = [Path(c) for c in sources["clips"]]
    posts_path = Path(sources["posts"])
    clips_paths = [c for c in clips_paths if c.exists()]
    if not clips_paths or not posts_path.is_file() or _stamps(*clips_paths, posts_path) == sources.get("seen"):
        return False
    try:
        import_logs(storage, clips_paths, posts_path)
    except (OSError, ValueError, TypeError) as exc:
        log(f"[results] the outside logs could not be read: {exc}")
        return False
    return True


def views_at(snapshots: list[list], created: float, age: float = AT) -> tuple[float, bool] | None:
    """(views at `age` seconds after posting, exact): between two snapshots around it on a log scale; with only later
    snapshots the earliest one stands in (not exact); None while the post is younger than that."""
    points = sorted((s[0] - created, s[1]) for s in snapshots if s[0] > created)
    if not points or points[-1][0] < min(age, RIPE):
        return None
    before = [p for p in points if p[0] <= age]
    after = [p for p in points if p[0] >= age]
    if before and after:
        (a0, v0), (a1, v1) = before[-1], after[0]
        if a1 == a0:
            return float(v1), True
        share = (age - a0) / (a1 - a0)
        return math.expm1(math.log1p(v0) + share * (math.log1p(v1) - math.log1p(v0))), a1 - a0 <= 2 * NEAR
    a1, v1 = after[0] if after else before[-1]
    return float(v1), abs(a1 - age) <= NEAR


def scores(data: dict) -> list[dict]:
    """Every clip with ripe posts: how it did against the usual of our clips on the same platform, as a factor,
    pulled toward 1 while a platform has few clips (empirical Bayes: n / (n + SHRINK) of the log effect)."""
    per_platform: dict[str, list[tuple[str, float, bool]]] = {}
    for post in data["posts"].values():
        got = views_at(post["snapshots"], post["created"])
        if got is not None and post["clip"] in data["clips"]:
            per_platform.setdefault(post["platform"], []).append((post["clip"], math.log1p(got[0]), got[1]))
    effects: dict[str, list[tuple[str, float, bool]]] = {}
    for platform, items in per_platform.items():
        if len(items) < MIN_PLATFORM:
            continue
        usual = statistics.median(v for _, v, _ in items)
        weight = len(items) / (len(items) + SHRINK)
        for key, value, exact in items:
            effects.setdefault(key, []).append((platform, weight * (value - usual) / math.log(2), exact))
    out = []
    for key, items in effects.items():
        clip = data["clips"][key]
        out.append({**{k: clip[k] for k in ("video", "start", "end", "seconds", "artist", "title")}, "key": key,
                    "factor": round(2 ** statistics.fmean(e for _, e, _ in items), 2),
                    "platforms": sorted(p for p, _, _ in items), "exact": all(x for _, _, x in items)})
    out.sort(key=lambda s: s["factor"], reverse=True)
    return out


def _line(s: dict) -> str:
    what = f'"{s["title"]}"' if s["title"] else "a clip"
    extra = ", ".join(x for x in (s["artist"], f"{s['seconds']:.0f} s" if s["seconds"] else "") if x)
    return f"- {what}{f' ({extra})' if extra else ''}: {s['factor']}x the usual views of our clips"


def lessons(storage: Storage) -> str:
    """The clearest winners and losers in plain words for the picker (English); empty with too little data."""
    try:
        found = scores(load(storage))
    except (KeyError, TypeError, ValueError):
        return ""
    if len(found) < MIN_CLIPS:
        return ""
    best = [s for s in found if s["factor"] >= BETTER][:SHOW_BEST]
    worst = [s for s in reversed(found) if s["factor"] <= WORSE][:SHOW_WORST]
    lines = []
    if best:
        lines.append("Clips that did better than usual (look for moments like these):")
        lines += [_line(s) for s in best]
    if worst:
        lines.append("Clips that did worse than usual:")
        lines += [_line(s) for s in worst]
    return "\n".join(lines)


def golden_moments(storage: Storage) -> dict[str, list[dict]]:
    """The posted clips with a start and end, per source video: good moments for `clippy eval`; the ones that did
    clearly better than usual are a must-find (grade 3)."""
    data = load(storage)
    factor = {s["key"]: s["factor"] for s in scores(data)}
    out: dict[str, list[dict]] = {}
    for key, clip in data["clips"].items():
        if clip["start"] is None or clip["end"] is None:
            continue
        grade = GOOD_GRADE if factor.get(key, 1.0) >= BETTER else DEFAULT_GRADE
        out.setdefault(clip["video"], []).append({"start": clip["start"], "end": clip["end"], "grade": grade,
                                                  "note": clip["title"] or "posted clip"})
    return out

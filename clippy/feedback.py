"""Results of clips posted outside Clippy. A creator who posts by hand, or with their own scripts, can keep two logs:
the clips (a `klip.json` per clip folder, or one JSON list of clips) with the source link, start, end and texts, and
the posts with their public numbers (a JSON list of posts, one snapshot each). `clippy results import` reads both,
never writes them, keeps every snapshot it saw (the post log only holds the latest), and turns them into the lessons
the picker compares candidates with and into labelled good moments for `clippy eval`."""

from __future__ import annotations

import difflib
import csv
import io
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


def _engagement(snapshots: list[list]) -> float | None:
    """Weighted engagement rate (likes + 3 * comments) / views from the newest snapshot with views."""
    for s in reversed(snapshots):
        if len(s) >= 4 and s[1] > 0:
            return round((float(s[2]) + 3.0 * float(s[3])) / float(s[1]), 4)
    return None


def scores(data: dict) -> list[dict]:
    """Every clip with ripe posts: how it did against the usual of our clips on the same platform, as a factor,
    pulled toward 1 while a platform has few clips (empirical Bayes: n / (n + SHRINK) of the log effect)."""
    per_platform: dict[str, list[tuple[str, float, bool, float | None]]] = {}
    for post in data["posts"].values():
        got = views_at(post["snapshots"], post["created"])
        if got is not None and post["clip"] in data["clips"]:
            per_platform.setdefault(post["platform"], []).append(
                (post["clip"], math.log1p(got[0]), got[1], _engagement(post["snapshots"])))
    effects: dict[str, list[tuple[str, float, bool, float | None]]] = {}
    for platform, items in per_platform.items():
        if len(items) < MIN_PLATFORM:
            continue
        usual = statistics.median(v for _, v, _, _ in items)
        weight = len(items) / (len(items) + SHRINK)
        for key, value, exact, eng in items:
            effects.setdefault(key, []).append((platform, weight * (value - usual) / math.log(2), exact, eng))
    out = []
    for key, items in effects.items():
        clip = data["clips"][key]
        engs = [e for _, _, _, e in items if e is not None]
        watched_vals = [float(p["watched"]) for p in data["posts"].values()
                        if p.get("clip") == key and p.get("watched") is not None]
        hold_vals = [float(p["hold"]) for p in data["posts"].values()
                     if p.get("clip") == key and p.get("hold") is not None]
        out.append({**{k: clip[k] for k in ("video", "start", "end", "seconds", "artist", "title")}, "key": key,
                    "factor": round(2 ** statistics.fmean(e for _, e, _, _ in items), 2),
                    "engagement": round(statistics.fmean(engs), 4) if engs else None,
                    "watched": round(statistics.fmean(watched_vals), 3) if watched_vals else None,
                    "hold": round(statistics.fmean(hold_vals), 3) if hold_vals else None,
                    "platforms": sorted(p for p, _, _, _ in items), "exact": all(x for _, _, x, _ in items)})
    out.sort(key=lambda s: s["factor"], reverse=True)
    return out


def entity_rankings(scored: list[dict]) -> list[dict]:
    """Ranks artists/streamers/channels by empirical-Bayes performance factor so Clippy learns who to clip next."""
    by_entity: dict[str, list[dict]] = {}
    for s in scored:
        who = str(s.get("artist") or "").strip()
        if who:
            by_entity.setdefault(who, []).append(s)
    out = []
    for who, items in by_entity.items():
        logs = [math.log2(max(0.05, i["factor"])) for i in items]
        weight = len(items) / (len(items) + 2.0)
        factor = round(2 ** (weight * statistics.fmean(logs)), 2)
        engs = [i["engagement"] for i in items if i.get("engagement") is not None]
        holds = [i["hold"] for i in items if i.get("hold") is not None]
        out.append({
            "name": who, "factor": factor, "count": len(items),
            "engagement": round(statistics.fmean(engs), 4) if engs else None,
            "hold": round(statistics.fmean(holds), 2) if holds else None,
        })
    out.sort(key=lambda e: (e["factor"], e["count"]), reverse=True)
    return out


def import_studio_csv(storage: Storage, csv_text: str, platform: str = "tiktok") -> int:
    """Imports creator-studio CSV exports (TikTok Studio, YouTube Studio, Meta Business Suite) including avg watch
    time and completion rate that public APIs do not expose."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        return 0
    data = load(storage)
    now = time.time()
    added = 0

    def pick(row: dict, *keys: str) -> str:
        lower = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        for k in keys:
            for col, val in lower.items():
                if k in col and val not in (None, ""):
                    return str(val).strip()
        return ""

    def num(raw: str) -> float:
        cleaned = re.sub(r"[^0-9.,-]", "", raw or "").replace(",", ".")
        try:
            return float(cleaned) if cleaned else 0.0
        except ValueError:
            return 0.0

    for idx, row in enumerate(reader):
        title = pick(row, "title", "caption", "video title", "content", "post")
        views = int(num(pick(row, "total views", "video views", "views", "plays")))
        if not title and views <= 0:
            continue
        likes = int(num(pick(row, "likes", "reactions")))
        comments = int(num(pick(row, "comments")))
        duration = num(pick(row, "duration", "length"))
        avg_watch = num(pick(row, "average watch", "avg watch", "average view duration"))
        full_pct = num(pick(row, "watched full", "completion", "average percentage viewed"))
        raw_date = pick(row, "post time", "date", "published", "created")
        created = now - 3 * 86400
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d.%m.%Y"):
            try:
                created = datetime.strptime(raw_date[:19], fmt).timestamp()
                break
            except ValueError:
                continue
        artist = pick(row, "artist", "creator", "streamer", "channel")
        slug = re.sub(r"\W+", "", title.lower())[:24] or f"row{idx}"
        key = f"csv:{platform}:{slug}"
        data["clips"][key] = {
            "video": slug, "url": pick(row, "link", "url"), "where": f"csv:{platform}",
            "start": None, "end": None, "seconds": round(duration, 1) if duration > 0 else None,
            "artist": artist, "date": datetime.fromtimestamp(created).strftime("%Y-%m-%d"),
            "title": title[:TITLE_CHARS], "texts": [title],
        }
        pid = f"{platform}:csv:{slug}"
        entry = data["posts"].setdefault(pid, {"platform": platform, "created": created, "clip": key, "snapshots": []})
        snap = [now, views, likes, comments]
        if not any(abs(s[0] - now) < 3600 for s in entry["snapshots"]):
            entry["snapshots"].append(snap)
            entry["snapshots"].sort()
            added += 1
        if full_pct > 0:
            entry["watched"] = round(min(1.5, full_pct / 100.0 if full_pct > 1.5 else full_pct), 3)
        elif avg_watch > 0 and duration > 0:
            entry["watched"] = round(min(1.5, avg_watch / duration), 3)
    if added:
        write_json(store_path(storage), data)
    return added


LENGTH_BUCKETS = ((20, "0-20s"), (35, "20-35s"), (50, "35-50s"), (10 ** 6, "50+s"))


def patterns(scored: list[dict]) -> list[str]:
    """Clear length and title-style patterns discovered across scored clips."""
    if len(scored) < MIN_CLIPS:
        return []
    notes: list[str] = []
    by_len: dict[str, list[float]] = {}
    for s in scored:
        sec = s.get("seconds")
        if sec is not None and sec > 0:
            bucket = next(name for limit, name in LENGTH_BUCKETS if sec <= limit)
            by_len.setdefault(bucket, []).append(math.log2(max(0.05, s["factor"])))
    for bucket, vals in sorted(by_len.items()):
        if len(vals) >= 2 and len(vals) < len(scored):
            f = round(2 ** statistics.fmean(vals), 2)
            if f >= BETTER or f <= WORSE:
                notes.append(f"- length {bucket}: {f}x the usual views ({len(vals)} clips)")
    title_traits = {
        "titles with a question": lambda t: "?" in t,
        "titles with a concrete number": lambda t: bool(re.search(r"\d", t)),
        "short titles (<= 45 chars)": lambda t: 0 < len(t) <= 45,
    }
    titled = [s for s in scored if s.get("title")]
    for label, pred in title_traits.items():
        hits = [math.log2(max(0.05, s["factor"])) for s in titled if pred(s["title"])]
        if len(hits) >= 2 and len(hits) < len(titled):
            f = round(2 ** statistics.fmean(hits), 2)
            if f >= BETTER or f <= WORSE:
                notes.append(f"- {label}: {f}x the usual views ({len(hits)} clips)")
    engs = [(s, s["engagement"]) for s in scored if s.get("engagement") is not None]
    if engs and len(engs) >= MIN_CLIPS:
        med_eng = statistics.median(e for _, e in engs)
        if med_eng > 0:
            top_eng = [s for s, e in engs if e >= 1.6 * med_eng and s["factor"] >= 1.0][:2]
            for s in top_eng:
                if s["title"]:
                    notes.append(f'- high engagement ("{s["title"]}"): {round(100 * s["engagement"], 1)}% like/comment rate')
    for ent in entity_rankings(scored)[:3]:
        if ent["count"] >= 2 and ent["factor"] >= BETTER:
            notes.append(f"- subject/creator '{ent['name']}': {ent['factor']}x the usual views ({ent['count']} clips)")
    return notes


def _line(s: dict) -> str:
    what = f'"{s["title"]}"' if s["title"] else "a clip"
    extra = ", ".join(x for x in (s["artist"], f"{s['seconds']:.0f} s" if s["seconds"] else "") if x)
    return f"- {what}{f' ({extra})' if extra else ''}: {s['factor']}x the usual views of our clips"


def lessons(storage: Storage) -> str:
    """The clearest winners, losers and discovered patterns in plain words for the picker (English)."""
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
    found_patterns = patterns(found)
    if found_patterns:
        lines.append("Patterns from your posted clips:")
        lines += found_patterns
    return "\n".join(lines)


def sync_youtube_channel(storage: Storage, http, tokens, limit: int = 50) -> int:
    """Import the creator's own YouTube Shorts into the outside results store so the picker learns from the whole channel."""
    from .publish.stats import youtube_channel_shorts

    found = youtube_channel_shorts(http, tokens, limit=limit)
    if not found:
        return 0
    data = load(storage)
    now = time.time()
    added = 0
    for item in found:
        vid = item["id"]
        key = f"yt:{vid}"
        data["clips"][key] = {
            "video": vid, "url": f"https://www.youtube.com/shorts/{vid}", "where": f"youtube:{item['channel']}",
            "start": None, "end": None, "seconds": round(float(item["seconds"]), 1),
            "artist": item["channel"], "date": datetime.fromtimestamp(item["published"] or now).strftime("%Y-%m-%d"),
            "title": item["title"][:TITLE_CHARS], "texts": [item["title"], item["description"][:200]],
        }
        st = item["stats"]
        pid = f"youtube:{vid}"
        entry = data["posts"].setdefault(pid, {"platform": "youtube", "created": float(item["published"] or now),
                                               "clip": key, "snapshots": []})
        snap = [now, int(st.get("engaged") if st.get("engaged") is not None else st.get("views", 0)),
                int(st.get("likes", 0)), int(st.get("comments", 0))]
        if not any(abs(s[0] - snap[0]) < 3600 for s in entry["snapshots"]):
            entry["snapshots"].append(snap)
            entry["snapshots"].sort()
            added += 1
        if st.get("watched") is not None:
            entry["watched"] = st["watched"]
        if st.get("hold") is not None:
            entry["hold"] = st["hold"]
    write_json(store_path(storage), data)
    return added


def add_profile_posts(data: dict, platform: str, handle: str, items: list[dict], now: float) -> int:
    """Puts the posts read from a public profile into the store and returns the snapshots added: a known post gets
    a snapshot (one an hour at most), a new one joins the clip its title clearly matches unless that clip already has
    a post on this platform, and otherwise becomes a clip of its own."""
    clips, posts = data["clips"], data["posts"]
    added = 0
    for item in items:
        pid = f"{platform}:{item['id']}"
        title = str(item.get("title") or "").strip()
        entry = posts.get(pid)
        if entry is None:
            taken = {p["clip"] for p in posts.values() if p["platform"] == platform}
            key = match({"text": title}, {k: c for k, c in clips.items() if k not in taken})
            created = float(item.get("created") or now)
            if key is None:
                key = f"{'yt' if platform == 'youtube' else platform}:{item['id']}"
                seconds = item.get("seconds")
                clips.setdefault(key, {
                    "video": str(item["id"]), "url": str(item.get("url") or ""), "where": f"{platform}:{handle}",
                    "start": None, "end": None, "seconds": round(float(seconds), 1) if seconds else None,
                    "artist": "", "date": datetime.fromtimestamp(created).strftime("%Y-%m-%d"),
                    "title": title.splitlines()[0][:TITLE_CHARS] if title else "", "texts": [title] if title else []})
            elif title and title not in clips[key]["texts"]:
                clips[key]["texts"].append(title)
            entry = posts[pid] = {"platform": platform, "created": created, "clip": key, "snapshots": []}
        last = entry["snapshots"][-1] if entry["snapshots"] else [0, 0, 0, 0]
        snap = [now, int(item.get("views") or 0),
                int(last[2] if item.get("likes") is None else item["likes"]),
                int(last[3] if item.get("comments") is None else item["comments"])]
        if not any(abs(s[0] - now) < 3600 for s in entry["snapshots"]):
            entry["snapshots"].append(snap)
            entry["snapshots"].sort()
            added += 1
    return added


def build_playbook(storage: Storage, db_lessons: str = "") -> dict:
    """A structured Channel Playbook combining outside logs and in-app post analytics."""
    data = load(storage)
    scored = scores(data)
    best = [s for s in scored if s["factor"] >= BETTER][:6]
    worst = [s for s in reversed(scored) if s["factor"] <= WORSE][:5]
    brief_parts = [x for x in (db_lessons.strip(), lessons(storage).strip()) if x]
    doc = {
        "format": 1, "updated": round(time.time(), 1), "total_clips": len(scored),
        "winners": [{"title": s["title"], "artist": s.get("artist", ""), "factor": s["factor"], "seconds": s["seconds"],
                     "engagement": s["engagement"], "watched": s.get("watched"), "hold": s.get("hold")} for s in best],
        "losers": [{"title": s["title"], "artist": s.get("artist", ""), "factor": s["factor"],
                    "seconds": s["seconds"]} for s in worst],
        "entities": entity_rankings(scored)[:10],
        "patterns": patterns(scored), "brief": "\n".join(brief_parts),
    }
    return doc


def save_playbook(storage: Storage, db_lessons: str = "") -> dict:
    """The Channel Playbook, saved for the picker."""
    doc = build_playbook(storage, db_lessons)
    write_json(storage.channel_playbook, doc)
    return doc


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

"""Learning from the posted clips: how each did against the creator's own usual (the median of the same platform),
which kinds of clips do better and which openings keep viewers past the first 3 seconds. The picker gets the clear
patterns as a soft preference. A post the creator made by hand counts once its link is on the clip."""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from datetime import datetime

from .. import feedback
from ..highlights import PEAK_REASON
from ..publish.registry import LABELS
from ..publish.stats import (facebook_stats, instagram_code, instagram_media, instagram_stats, tiktok_stats,
                             youtube_stats)
from ..tools import ClippyError, log

EVERY = 6 * 3600
MAX_AGE = 30 * 86400
MIN_AGE = 2 * 86400
MIN_POSTS = 5
MIN_GROUP = 2
MIN_EFFECT = 0.3
MIN_HOLD = 0.08
AGREE = 2 / 3
TOP = 8
HALF_LIFE_DAYS = 90.0
PICKING = ("hook", "length", "kind", "category", "formula", "variant", "topic", "entity", "layout")
HOLDING = ("hook", "kind", "category", "formula", "variant")
LENGTHS = ((20, "0-20"), (35, "20-35"), (50, "35-50"), (10 ** 6, "50+"))
HOURS = ((6, "night"), (12, "morning"), (17, "afternoon"), (22, "evening"), (24, "night"))


def find_instagram(db, accounts) -> int:
    """Gives the Reels linked by hand their media id and the time they went up, from the account's own posts."""
    posts = db.posts_to_find("instagram")
    if not posts:
        return 0
    found = instagram_media(accounts.http, accounts.tokens("instagram"), {instagram_code(p["url"]) for p in posts})
    for p in posts:
        if instagram_code(p["url"]) in found:
            db.set_post_found(p["id"], *found[instagram_code(p["url"])])
    return sum(instagram_code(p["url"]) in found for p in posts)


def refresh(db, accounts, now: float | None = None) -> int:
    """Reads how the recent posts are doing; a platform that cannot tell (not connected, no permission) is skipped."""
    now = now or time.time()
    try:
        find_instagram(db, accounts)
    except Exception as exc:
        log(f"[results] Instagram posts not looked up: {type(exc).__name__}: {exc}")
    due = db.posts_to_measure(now, EVERY, MAX_AGE)
    done = 0
    for platform in ("youtube", "instagram", "facebook", "tiktok"):
        posts = [p for p in due if p["platform"] == platform]
        if not posts:
            continue
        try:
            tokens = accounts.tokens(platform)
            if platform == "youtube":
                found = youtube_stats(accounts.http, tokens, [p["remote_id"] for p in posts],
                                      {p["remote_id"]: length_of(p) for p in posts})
                read = {p["id"]: found.get(p["remote_id"]) for p in posts}
                for p in posts:
                    if p["state"] == "linked" and read[p["id"]] is not None and read[p["id"]].published:
                        db.set_post_found(p["id"], p["remote_id"], read[p["id"]].published)
            elif platform == "instagram":
                read = {p["id"]: instagram_stats(accounts.http, tokens, p["remote_id"], length_of(p)) for p in posts}
            elif platform == "facebook":
                read = {p["id"]: facebook_stats(accounts.http, tokens, p["remote_id"], length_of(p)) for p in posts}
            else:
                found = tiktok_stats(accounts.http, tokens, [p["remote_id"] for p in posts])
                read = {p["id"]: found.get(p["remote_id"]) for p in posts}
        except (ClippyError, OSError) as exc:
            log(f"[results] {LABELS[platform]} skipped: {exc}")
            continue
        except Exception as exc:
            log(f"[results] {LABELS[platform]} skipped: {type(exc).__name__}: {exc}")
            continue
        for post_id, stats in read.items():
            if stats is not None:
                db.set_post_stats(post_id, stats.to_json(), now)
                done += 1
    return done


def length_of(post: dict) -> float:
    clip, info = post.get("clip") or {}, post.get("info") or {}
    return float(info.get("duration_out") or (clip.get("end", 0) - clip.get("start", 0)))


def kept(db, chat_id: int) -> list[dict]:
    """What stays of a chat's posts when it is deleted: the platform's id and numbers, and the clip's hook type,
    length, category, title formula and kind of moment, so Clippy keeps learning from them. No texts, links or files."""
    out = []
    for p in db.chat_results(chat_id):
        clip = p.get("clip") or {}
        reaction = str(clip.get("reason") or "").startswith(PEAK_REASON)
        saved = {"hook_type": str(clip.get("hook_type") or ""), "reason": PEAK_REASON if reaction else ""}
        if clip.get("category"):
            saved["category"] = str(clip["category"])
        if clip.get("hook_formula"):
            saved["hook_formula"] = str(clip["hook_formula"])
        if clip.get("topic"):
            saved["topic"] = str(clip["topic"])[:40]
        if p.get("variant"):
            saved["variant"] = str(p["variant"]).lower()
        info = p.get("info") or {}
        kept_info = {"duration_out": length_of(p)}
        if info.get("layout_frames"):
            kept_info["layout"] = max(info["layout_frames"], key=info["layout_frames"].get)
        out.append({**{k: p[k] for k in ("platform", "state", "remote_id", "created", "stats", "stats_at")},
                    "clip": saved, "info": kept_info})
    return out


def measures(posts: list[dict]) -> dict[str, str]:
    """What each platform's posts are compared by: the engaged views when every one has them (a Short's plain views
    also count each start and replay), else the views, never a mix."""
    return {platform: "engaged" if all(p["stats"].get("engaged") is not None for p in posts
                                       if p["platform"] == platform) else "views"
            for platform in {p["platform"] for p in posts}}


def features(post: dict) -> dict[str, str]:
    clip = post.get("clip") or {}
    hour = datetime.fromtimestamp(post["created"]).hour
    out = {"length": next(name for limit, name in LENGTHS if length_of(post) <= limit),
           "hour": next(name for limit, name in HOURS if hour < limit),
           "kind": "reaction" if str(clip.get("reason") or "").startswith(PEAK_REASON) else "speech"}
    if clip.get("hook_type"):
        out["hook"] = str(clip["hook_type"])
    if clip.get("category"):
        out["category"] = str(clip["category"])
    if clip.get("hook_formula"):
        out["formula"] = str(clip["hook_formula"])
    if clip.get("topic"):
        out["topic"] = str(clip["topic"]).strip()[:40]
    info = post.get("info") or {}
    layout = info.get("layout") or (max(info["layout_frames"], key=info["layout_frames"].get)
                                    if isinstance(info.get("layout_frames"), dict) and info["layout_frames"] else "")
    if layout:
        out["layout"] = str(layout)
    variant = str(post.get("variant") or clip.get("variant") or "").strip().lower()
    if variant in ("a", "b"):
        out["variant"] = variant
    return out


def holds(ripe: list[dict]) -> tuple[int, list[dict]]:
    """(clips with a 3 s hold, openings that keep clearly more or fewer viewers past 3 s than the creator's usual):
    the usual is the median of the same platform; a group needs two clips or more, most of them on the same side."""
    held = [p for p in ripe if p["stats"].get("hold") is not None]
    if len(held) < MIN_POSTS:
        return len(held), []
    usual = {platform: statistics.median([p["stats"]["hold"] for p in held if p["platform"] == platform])
             for platform in {p["platform"] for p in held}}
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for p in held:
        for dimension, value in features(p).items():
            if dimension in HOLDING:
                groups[(dimension, value)].append((p["stats"]["hold"], usual[p["platform"]]))
    out = []
    for (dimension, value), items in groups.items():
        gaps = [h - u for h, u in items]
        gap = statistics.fmean(gaps)
        agree = sum(1 for g in gaps if g * gap > 0) / len(gaps)
        if len(items) < MIN_GROUP or len(items) == len(held) or abs(gap) < MIN_HOLD or agree < AGREE:
            continue
        out.append({"dimension": dimension, "value": value, "hold": round(statistics.fmean(h for h, _ in items), 2),
                    "usual": round(statistics.fmean(u for _, u in items), 2), "count": len(items)})
    out.sort(key=lambda f: abs(f["hold"] - f["usual"]), reverse=True)
    return len(held), out[:TOP]


def _has_rich_engagement(stats: dict) -> bool:
    return bool(int(stats.get("shares") or 0) or int(stats.get("saved") or 0) or int(stats.get("subscribers") or 0)
                or int(stats.get("likes") or 0) >= 5 or int(stats.get("comments") or 0) >= 3)


def _views_of(stats: dict, measure_name: str) -> int:
    return int(stats.get(measure_name) if stats.get(measure_name) is not None else stats.get("views") or 0)


def _post_effect(stats: dict, measure_name: str, med_views: float, med_eng: float, rich_platform: bool) -> float:
    """Composite log2 performance effect blending views with likes, comments, shares, saves and new followers."""
    v_ratio = math.log2((_views_of(stats, measure_name) + 1) / (med_views + 1))
    if not rich_platform:
        return v_ratio
    e_ratio = max(-2.5, min(2.5, math.log2((_engagement_score(stats) + 0.002) / (med_eng + 0.002))))
    return 0.55 * v_ratio + 0.45 * e_ratio


def insights(db, now: float | None = None) -> dict:
    """{"measured", "compared", "findings": [{dimension, value, factor, watched, count}], "held", "holds": [{dimension,
    value, hold, usual, count}]}: groups of at least two clips that did clearly better or worse than the creator's
    usual across views, likes, shares, saves and new followers, and openings that keep viewers past 3 s."""
    now = now or time.time()
    posts = [p for p in db.measured_posts() if p.get("stats")]
    ripe = [p for p in posts if now - p["created"] >= MIN_AGE]
    measure = measures(ripe)
    medians = {platform: statistics.median([_views_of(p["stats"], name) for p in ripe if p["platform"] == platform])
               for platform, name in measure.items()}
    rich_platforms = {pl: any(_has_rich_engagement(p["stats"]) for p in ripe if p["platform"] == pl) for pl in measure}
    med_eng = {pl: max(0.002, statistics.median([_engagement_score(p["stats"]) for p in ripe if p["platform"] == pl]))
               for pl in measure}
    groups: dict[tuple[str, str], list[tuple[float, float, dict, str]]] = defaultdict(list)
    for p in ripe:
        pl = p["platform"]
        st = p["stats"]
        effect = _post_effect(st, measure[pl], medians[pl], med_eng[pl], rich_platforms[pl])
        w = _decay_weight(p["created"], now)
        for dimension, value in features(p).items():
            groups[(dimension, value)].append((effect, w, st, measure[pl]))
    findings = []
    if len(ripe) >= MIN_POSTS:
        for (dimension, value), items in groups.items():
            wsum = sum(w for _, w, _, _ in items) or 1.0
            mean = sum(e * w for e, w, _, _ in items) / wsum
            if len(items) < MIN_GROUP or abs(mean) < MIN_EFFECT or len(items) == len(ripe):
                continue
            watched = [st["watched"] for _, _, st, _ in items if st.get("watched") is not None]
            entry = {"dimension": dimension, "value": value, "factor": round(2 ** mean, 2),
                     "watched": round(statistics.fmean(watched), 2) if watched else None,
                     "count": len(items)}
            if any(_has_rich_engagement(st) for _, _, st, _ in items):
                engs = [_engagement_score(st) for _, _, st, _ in items]
                entry["engagement"] = round(statistics.fmean(engs), 4)
                views_tot = sum(max(1, _views_of(st, mn)) for _, _, st, mn in items)
                shares_tot = sum(int(st.get("shares") or 0) for _, _, st, _ in items)
                saved_tot = sum(int(st.get("saved") or 0) for _, _, st, _ in items)
                subs_tot = sum(int(st.get("subscribers") or 0) for _, _, st, _ in items)
                if shares_tot:
                    entry["share_rate"] = round(shares_tot / views_tot, 4)
                if saved_tot:
                    entry["save_rate"] = round(saved_tot / views_tot, 4)
                if subs_tot:
                    entry["follow_rate"] = round(subs_tot / views_tot, 4)
            findings.append(entry)
    findings.sort(key=lambda f: abs(math.log2(f["factor"])), reverse=True)
    held, kept = holds(ripe)
    return {"measured": len(posts), "compared": len(ripe), "findings": findings[:TOP], "held": held, "holds": kept}


def lessons(found: dict, dimensions: tuple[str, ...] = PICKING) -> str:
    """The findings in plain words for the LLM (English); empty while there is too little to learn from."""
    def what(f: dict) -> str:
        return {"hook": f"hook type '{f['value']}'", "length": f"clips of {f['value']} s",
                "kind": "moments picked by reactions" if f["value"] == "reaction" else "moments picked by what is said",
                "hour": f"posts in the {f['value']}",
                "category": f"'{f['value']}' clips",
                "formula": f"title formula '{f['value']}'",
                "topic": f"topic '{f['value']}'",
                "entity": f"creator/subject '{f['value']}'",
                "layout": f"layout '{f['value']}'",
                "variant": f"title variant '{f['value'].upper()}'"}[f["dimension"]]

    def format_finding(f: dict) -> str:
        extras = []
        if f.get("watched") is not None:
            extras.append(f"{round(100 * f['watched'])}% watched")
        if f.get("engagement") is not None:
            extras.append(f"{round(100 * f['engagement'], 1)}% engagement")
        if f.get("share_rate"):
            extras.append(f"{round(100 * f['share_rate'], 2)}% shares")
        if f.get("save_rate"):
            extras.append(f"{round(100 * f['save_rate'], 2)}% saves")
        if f.get("follow_rate"):
            extras.append(f"{round(100 * f['follow_rate'], 2)}% new followers")
        suffix = f", {', '.join(extras)}" if extras else ""
        return f"- {what(f)}: {f['factor']}x the usual performance{suffix} ({f['count']} clips)"

    lines = []
    relevant = [f for f in (found.get("findings") or []) if f["dimension"] in dimensions]
    winners = [f for f in relevant if f["factor"] >= 1.0]
    losers = [f for f in relevant if f["factor"] < 1.0]
    if winners:
        lines.append("What worked well (prefer moments like these):")
        lines.extend(format_finding(f) for f in winners)
    if losers:
        lines.append("What underperformed (avoid these unless clearly exceptional):")
        lines.extend(format_finding(f) for f in losers)
    for f in found.get("holds") or []:
        if f["dimension"] in dimensions:
            lines.append(f"- {what(f)}: {round(100 * f['hold'])} of 100 viewers still watching after the first 3 s, "
                         f"against the usual {round(100 * f['usual'])} ({f['count']} clips)")
    return "\n".join(lines)


def unified_lessons(db, storage, dimensions: tuple[str, ...] = PICKING) -> str:
    """All performance lessons (in-app DB posts + outside logs), refreshing the saved Channel Playbook."""
    db_text = lessons(insights(db), dimensions)
    feedback.refresh(storage)
    outside = feedback.lessons(storage)
    if db_text or outside:
        try:
            feedback.save_playbook(storage, db_text)
        except OSError:
            pass
    return "\n".join(x for x in (db_text, outside) if x)


def _engagement_score(stats: dict) -> float:
    views = max(1, int(stats.get("engaged") if stats.get("engaged") is not None else stats.get("views") or 0))
    weighted = (int(stats.get("likes") or 0) + 2.5 * int(stats.get("comments") or 0)
                + 4.0 * int(stats.get("shares") or 0) + 4.0 * int(stats.get("saved") or 0)
                + 8.0 * int(stats.get("subscribers") or 0))
    return weighted / views


def _decay_weight(created: float, now: float) -> float:
    age_days = max(0.0, (now - created) / 86400.0)
    return 0.5 ** (age_days / HALF_LIFE_DAYS)


def entity_weights(db, storage) -> dict[str, float]:
    """Multipliers (>1.0 outperformers, <1.0 underperformers) for streamers/artists learned from channel results."""
    scored = feedback.scores(feedback.load(storage))
    out: dict[str, float] = {}
    for ent in feedback.entity_rankings(scored):
        if ent["count"] >= 2:
            out[ent["name"].lower()] = max(0.5, min(2.0, float(ent["factor"])))
    return out


def overview(db, storage, now: float | None = None) -> dict:
    """Results 2.0 unified dashboard payload: composite performance score, top subjects/streamers, best formats,
    optimal posting hours, platform breakdown, and concrete next-video recommendations."""
    now = now or time.time()
    base = insights(db, now)
    playbook = feedback.build_playbook(storage, lessons(base))
    posts = [p for p in db.measured_posts() if p.get("stats")]
    ripe = [p for p in posts if now - p["created"] >= MIN_AGE]
    by_platform: dict[str, dict] = {}
    for p in posts:
        plat = p["platform"]
        slot = by_platform.setdefault(plat, {"platform": plat, "posts": 0, "views": 0, "likes": 0, "comments": 0,
                                             "shares": 0, "saved": 0, "subscribers": 0})
        st = p["stats"]
        slot["posts"] += 1
        slot["views"] += int(st.get("engaged") if st.get("engaged") is not None else st.get("views") or 0)
        slot["likes"] += int(st.get("likes") or 0)
        slot["comments"] += int(st.get("comments") or 0)
        slot["shares"] += int(st.get("shares") or 0)
        slot["saved"] += int(st.get("saved") or 0)
        slot["subscribers"] += int(st.get("subscribers") or 0)
    outside = feedback.load(storage)
    owned = {(p["platform"], str(p["remote_id"])) for p in posts if p.get("remote_id")}
    outside_clips: set[str] = set()
    outside_seen = 0.0
    for pid, post in outside["posts"].items():
        if not post["snapshots"] or (post["platform"], pid.rpartition(":")[2]) in owned:
            continue
        seen, views, likes, comments, shares, saved, subs = feedback._snap_metrics(post["snapshots"][-1])
        slot = by_platform.setdefault(post["platform"], {"platform": post["platform"], "posts": 0, "views": 0,
                                                         "likes": 0, "comments": 0, "shares": 0, "saved": 0,
                                                         "subscribers": 0})
        slot["posts"] += 1
        slot["views"] += int(views)
        slot["likes"] += int(likes)
        slot["comments"] += int(comments)
        slot["shares"] += int(shares)
        slot["saved"] += int(saved)
        slot["subscribers"] += int(subs)
        outside_clips.add(post["clip"])
        outside_seen = max(outside_seen, float(seen))
    hour_buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
    if ripe:
        measure = measures(ripe)
        med_views = {pl: statistics.median([p["stats"].get(n, 0) for p in ripe if p["platform"] == pl])
                     for pl, n in measure.items()}
        med_eng = {pl: max(0.001, statistics.median([_engagement_score(p["stats"]) for p in ripe if p["platform"] == pl]))
                   for pl in measure}
        for p in ripe:
            pl = p["platform"]
            st = p["stats"]
            v_ratio = math.log2((st.get(measure[pl], 0) + 1) / (med_views[pl] + 1))
            e_ratio = math.log2((_engagement_score(st) + 0.001) / (med_eng[pl] + 0.001))
            ret = (st.get("watched") or 0.5) - 0.5
            composite = 0.45 * v_ratio + 0.30 * e_ratio + 0.25 * (ret * 2.0)
            w = _decay_weight(p["created"], now)
            hour_buckets[datetime.fromtimestamp(p["created"]).hour].append((composite, w))
    best_hours = []
    for hr, pairs in hour_buckets.items():
        if len(pairs) >= 2:
            wsum = sum(w for _, w in pairs) or 1.0
            score = sum(c * w for c, w in pairs) / wsum
            best_hours.append({"hour": f"{hr:02d}:00", "factor": round(2 ** score, 2), "count": len(pairs)})
    best_hours.sort(key=lambda h: h["factor"], reverse=True)
    recommendations: list[dict] = []
    top_entities = playbook.get("entities") or []
    if top_entities and top_entities[0]["factor"] >= 1.2:
        top = top_entities[0]
        recommendations.append({
            "kind": "entity", "title": f"Feature {top['name']} next",
            "detail": f"{top['factor']}x usual views across {top['count']} clips.",
        })
    for f in (base.get("findings") or [])[:4]:
        if f["factor"] >= 1.25:
            recommendations.append({
                "kind": f["dimension"], "title": f"Double down on {f['dimension']}: {f['value']}",
                "detail": f"{f['factor']}x usual performance ({f['count']} clips).",
            })
        elif f["factor"] <= 0.75:
            recommendations.append({
                "kind": f["dimension"], "title": f"Avoid {f['dimension']}: {f['value']}",
                "detail": f"{f['factor']}x usual performance ({f['count']} clips).",
            })
    if best_hours and best_hours[0]["factor"] >= 1.15:
        recommendations.append({
            "kind": "hour", "title": f"Post around {best_hours[0]['hour']}",
            "detail": f"{best_hours[0]['factor']}x composite performance ({best_hours[0]['count']} clips).",
        })
    last_read = max([float(p.get("stats_at") or 0.0) for p in posts] + [outside_seen])
    totals = {"clips": len(posts) + len(outside_clips)}
    totals.update({k: sum(p[k] for p in by_platform.values())
                   for k in ("views", "likes", "comments", "shares", "saved", "subscribers")})
    return {
        **base,
        "playbook": playbook,
        "platforms": sorted(by_platform.values(), key=lambda p: p["views"], reverse=True),
        "totals": totals,
        "entities": top_entities,
        "best_hours": best_hours[:5],
        "recommendations": recommendations,
        "last_synced": last_read or float(playbook.get("updated") or 0.0),
    }

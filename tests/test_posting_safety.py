import time

import pytest
import requests
from test_publish import FakeHTTP, Resp, make_runner, run_all

from clippy import highlights, recovery
from clippy.highlights import PEAK_REASON, Clip
from clippy.publish import Tokens, facebook, instagram, tiktok, x, youtube
from clippy.publish.accounts import AccountStore
from clippy.publish.registry import POSTING, default_platforms
from clippy.publish.stats import YOUTUBE_ANALYTICS, YOUTUBE_API, youtube_stats
from clippy.storage import Storage
from clippy.web import handlers, results, schedule
from clippy.web.db import DB
from clippy.web.hub import Hub
from clippy.web.watch import Watcher

IG, FB, TT, XA = instagram.GRAPH, facebook.GRAPH, tiktok.API, x.API
SESSION, FB_UP, TT_UP = "https://up.example/yt", "https://up.example/fb", "https://up.example/tt"
PUBLISH = ("POST", f"{IG}/me1/media_publish")
REELS = ("POST", f"{FB}/me1/video_reels")
TWEETS = ("POST", f"{XA}/tweets")
TT_STATUS = ("POST", f"{TT}/post/publish/status/fetch/")
IN_INBOX = Resp(200, {"data": {"status": "SEND_TO_USER_INBOX"}, "error": {"code": "ok"}})
DAY = 86400.0


def down():
    return requests.ConnectionError("connection lost")


def answers():
    return {
        ("POST", youtube.UPLOAD): Resp(200, {}, {"Location": SESSION}),
        ("PUT", SESSION): Resp(200, {"id": "yt1", "status": {"privacyStatus": "public"}}),
        ("POST", f"{IG}/me1/media"): Resp(200, {"id": "c1"}),
        ("POST", f"{instagram.RUPLOAD}/c1"): Resp(200, {"success": True}),
        ("GET", f"{IG}/c1"): Resp(200, {"status_code": "FINISHED"}),
        PUBLISH: Resp(200, {"id": "m1"}),
        ("GET", f"{IG}/m1"): Resp(200, {"permalink": "https://instagram.example/reel/1"}),
        REELS: Resp(200, {"video_id": "v1", "upload_url": FB_UP}),
        ("POST", FB_UP): Resp(200, {"success": True}),
        ("GET", f"{FB}/v1"): Resp(200, {"status": {"video_status": "ready"}}),
        ("POST", f"{TT}/post/publish/inbox/video/init/"): Resp(200, {
            "data": {"publish_id": "p1", "upload_url": TT_UP}, "error": {"code": "ok"}}),
        ("PUT", TT_UP): Resp(201),
        TT_STATUS: IN_INBOX,
        ("POST", f"{XA}/media/upload/initialize"): Resp(200, {"data": {"id": "x1"}}),
        ("POST", f"{XA}/media/upload/x1/append"): Resp(200, {}),
        ("POST", f"{XA}/media/upload/x1/finalize"): Resp(200, {"data": {}}),
        TWEETS: Resp(200, {"data": {"id": "t1"}}),
    }


class Desk:
    """A chat with clips, every posting account signed in, the real adapters and answers instead of the network."""

    def __init__(self, folder, clips=1):
        self.storage, self.db = Storage(folder / "data", folder / "library"), DB(folder / "t.db")
        self.chat = self.db.create_chat("c")["id"]
        for number in range(1, clips + 1):
            mp4 = self.storage.chat_clips(self.chat) / f"clip_{number:02d}_v1.mp4"
            mp4.write_bytes(b"0123456789")
            clip = Clip(0.0, 20.0, 80, title="Title", description="Teaser", hook_type="question",
                        reason=f"{PEAK_REASON}: loud").to_dict()
            self.db.add_clip(self.chat, number, 1, clip, {}, {"duration_out": 20.0}, str(mp4),
                             str(mp4.with_suffix(".jpg")), "")
        self.http = FakeHTTP(answers())
        platforms = default_platforms()
        for platform in platforms.values():
            platform.sleep = lambda seconds: None
        self.accounts = AccountStore(self.storage, platforms, http=self.http)
        for name in POSTING:
            self.accounts.save(name, Tokens("token", expires_at=time.time() + 90 * DAY, user_id="me1"))
        self.runner = make_runner(self.storage, self.db, self.accounts)

    def answer(self, route, *replies):
        self.http.routes[route] = list(replies)

    def post(self, *platforms, options=None, **payload):
        self.runner.submit(self.chat, "publish", {"clip": 1, "platforms": list(platforms), "options": options or {},
                                                  **payload})
        run_all(self.runner)
        return [(p["platform"], p["state"]) for p in self.db._all("SELECT * FROM posts ORDER BY id")]

    def count(self, route):
        return sum((method, url) == route for method, url, _ in self.http.calls)

    @property
    def payload(self):
        cards = [m for m in self.db.list_messages(self.chat) if m["data"].get("job")]
        return cards[-1]["data"]["job"]["payload"]


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path, clips=3)


def finishes(desk):
    return sum((m, u) == REELS and kw["data"].get("upload_phase") == "finish" for m, u, kw in desk.http.calls)


def test_every_platform_posts_once_and_leaves_no_mark(desk):
    assert desk.post(*POSTING) == [("youtube", "public"), ("instagram", "public"), ("facebook", "public"),
                                   ("tiktok", "draft"), ("x", "public")]
    assert desk.count(PUBLISH) == finishes(desk) == desk.count(("PUT", TT_UP)) == desk.count(TWEETS) == 1
    assert "sending" not in desk.payload and set(desk.payload["done"]) == set(POSTING)


def test_instagram_is_posted_when_only_its_link_cannot_be_read(desk):
    desk.answer(("GET", f"{IG}/m1"), down())
    assert desk.post("instagram") == [("instagram", "public")]
    assert desk.count(PUBLISH) == 1


@pytest.mark.parametrize("reply", [down(), Resp(502), Resp(200, {})])
@pytest.mark.parametrize("platform, route", [("instagram", PUBLISH), ("x", TWEETS)])
def test_a_post_without_a_clear_answer_is_unconfirmed_and_never_sent_again(desk, platform, route, reply):
    desk.answer(route, reply, Resp(200, {"id": "second", "data": {"id": "second"}}))
    assert desk.post(platform) == [(platform, "unconfirmed")]
    assert desk.count(route) == 1
    assert desk.payload["failed"][platform]["key"] == "error.post_unconfirmed" and "sending" not in desk.payload


def test_a_clear_refusal_is_still_a_failure(desk):
    desk.answer(TWEETS, Resp(403, {"detail": "not allowed"}))
    assert desk.post("x") == [("x", "failed")]
    assert desk.payload["failed"]["x"]["key"] == "error.platform_rejected" and "sending" not in desk.payload


def test_facebook_and_tiktok_ask_again_for_a_status_they_could_not_read(desk):
    desk.answer(("GET", f"{FB}/v1"), down(), Resp(503), Resp(200, {"status": {"video_status": "ready"}}))
    desk.answer(TT_STATUS, down(), Resp(500), IN_INBOX)
    assert desk.post("facebook", "tiktok") == [("facebook", "public"), ("tiktok", "draft")]
    assert finishes(desk) == 1 and desk.count(("PUT", TT_UP)) == 1


def test_a_status_that_never_comes_leaves_the_post_unconfirmed(desk):
    desk.answer(("GET", f"{FB}/v1"), Resp(200, {"status": {"video_status": "processing"}}))
    desk.answer(TT_STATUS, down())
    assert desk.post("facebook", "tiktok") == [("facebook", "unconfirmed"), ("tiktok", "unconfirmed")]
    assert finishes(desk) == 1 and desk.count(("PUT", TT_UP)) == 1


def test_facebook_without_an_answer_to_the_last_step_is_unconfirmed(desk):
    desk.answer(REELS, Resp(200, {"video_id": "v1", "upload_url": FB_UP}), down())
    assert desk.post("facebook") == [("facebook", "unconfirmed")]
    assert finishes(desk) == 1


@pytest.mark.parametrize("reply", [down(), Resp(503)])
def test_tiktoks_status_tells_whether_the_last_part_arrived(desk, reply):
    desk.answer(("PUT", TT_UP), reply)
    assert desk.post("tiktok") == [("tiktok", "draft")]
    assert desk.count(("PUT", TT_UP)) == 1


def test_a_connection_lost_before_the_last_step_is_tried_again(desk):
    desk.answer(("POST", f"{instagram.RUPLOAD}/c1"), down(), Resp(200, {"success": True}))
    desk.answer(("POST", f"{XA}/media/upload/x1/append"), down(), Resp(200, {}))
    assert desk.post("instagram", "x") == [("instagram", "failed"), ("x", "failed"), ("instagram", "public"),
                                           ("x", "public")]
    assert desk.count(PUBLISH) == desk.count(TWEETS) == 1


def test_youtube_finds_the_finished_upload_after_a_lost_answer(desk):
    desk.answer(("PUT", SESSION), down(), down(), Resp(200, {"id": "yt1"}))
    assert desk.post("youtube") == [("youtube", "public")]
    assert desk.count(("POST", youtube.UPLOAD)) == 1


@pytest.mark.parametrize("replies", [[down()], [down(), Resp(404)], [down(), Resp(308, None, {"Range": "bytes=0-9"})],
                                     [Resp(200, {})]])
def test_youtube_never_starts_a_second_upload_when_the_video_may_be_up(desk, replies):
    desk.answer(("PUT", SESSION), *replies)
    assert desk.post("youtube") == [("youtube", "unconfirmed")]
    assert desk.count(("POST", youtube.UPLOAD)) == 1


def test_youtube_starts_again_when_the_last_chunk_was_never_sent(desk, monkeypatch):
    monkeypatch.setattr(youtube, "CHUNK", 6)
    desk.answer(("PUT", SESSION), *[down() for _ in range(1 + youtube.TRIES)],
                Resp(308, None, {"Range": "bytes=0-5"}), Resp(200, {"id": "yt1"}))
    assert desk.post("youtube") == [("youtube", "failed"), ("youtube", "public")]
    assert desk.count(("POST", youtube.UPLOAD)) == 2


def test_the_mark_is_stored_before_the_post_goes_out(desk):
    seen = []
    send = desk.http.post

    def post(url, **kw):
        if ("POST", url) == TWEETS:
            seen.append(desk.payload.get("sending"))
        return send(url, **kw)

    desk.http.post = post
    desk.post("x")
    assert seen == ["x"]


def test_a_restart_in_the_last_step_posts_only_to_the_other_platforms(desk):
    assert desk.post("instagram", "x", sending="instagram") == [("instagram", "unconfirmed"), ("x", "public")]
    assert desk.count(PUBLISH) == 0 and desk.count(TWEETS) == 1


def test_an_unexpected_error_after_the_last_step_is_unconfirmed(desk, monkeypatch):
    def publish(http, tokens, upload, post, options):
        upload.commit()
        raise KeyError("id")

    monkeypatch.setattr(desk.accounts.platform("x"), "publish", publish)
    assert desk.post("x") == [("x", "unconfirmed")]


def test_the_same_clip_is_not_posted_twice_in_a_row(desk):
    desk.post("x")
    assert desk.post("x") == [("x", "public")]
    assert desk.count(TWEETS) == 1 and desk.payload["failed"]["x"]["key"] == "error.already_posted"
    desk.db._exec("UPDATE posts SET created = created - ?", (handlers.REPEAT + 1,))
    assert desk.post("x") == [("x", "public"), ("x", "public")]
    assert desk.count(TWEETS) == 2


def test_an_unconfirmed_post_can_be_sent_again_by_hand(desk):
    desk.answer(TWEETS, down(), Resp(200, {"data": {"id": "t2"}}))
    desk.post("x")
    assert desk.post("x") == [("x", "unconfirmed"), ("x", "public")]
    assert {"error.post_unconfirmed", "error.already_posted"} <= recovery.FINAL


def test_a_youtube_time_too_near_for_an_upload_waits_in_clippys_plan(desk):
    now = time.time()
    near = schedule.post_at(desk.db, desk.runner, desk.chat, 1, ["youtube", "x"], {}, now + 90, now)
    assert set(near) == {"scheduled"} and desk.runner.pending == []
    assert desk.db.get_scheduled(near["scheduled"])["platforms"] == ["youtube", "x"]
    far = schedule.post_at(desk.db, desk.runner, desk.chat, 2, ["youtube", "x"], {}, now + schedule.OWN_LEAD, now)
    assert set(far) == {"job", "scheduled"}
    assert schedule.taken_times(desk.db, now, desk.runner.jobs_of("publish")) >= {
        float(int((now + schedule.OWN_LEAD) // 60) * 60)}


def test_posts_missed_while_the_computer_was_off_go_out_an_hour_apart(desk):
    now = [1_800_000_000.0]
    for number, days in ((1, 1), (2, 3), (3, 2)):
        desk.db.add_scheduled(desk.chat, number, ["x"], {}, now[0] - days * DAY)
    on_time = desk.db.add_scheduled(desk.chat, 1, ["tiktok"], {}, now[0] - 20)
    watcher = Watcher(desk.db, desk.runner, Hub(), lister=lambda *a: ("", []), clock=lambda: now[0])
    assert watcher.post_due() == 2 and desk.db.get_scheduled(on_time["id"])["state"] == "started"
    assert [j.payload["clip"] for j in desk.runner.pending] == [2, 1]
    assert [(i["number"], i["due"] - now[0]) for i in desk.db.planned()] == [(3, 3600.0), (1, 7200.0)]
    assert watcher.post_due() == 0
    now[0] += 3600
    assert watcher.post_due() == 1 and [i["number"] for i in desk.db.planned()] == [1]


def posted(desk, number, remote_id, age=5 * DAY, stats=None, **fields):
    row = desk.db.current_clip(desk.chat, number)
    post = desk.db.add_post(row, fields.get("platform", "youtube"), fields.get("state", "public"),
                            f"https://example/{remote_id}", remote_id)
    desk.db._exec("UPDATE posts SET created = ? WHERE id = ?", (time.time() - age, post["id"]))
    if stats is not None:
        desk.db.set_post_stats(post["id"], stats, time.time() - 7 * 3600)
    return post


def test_results_stay_when_the_chat_is_deleted_without_its_texts(desk):
    posted(desk, 1, "measured", stats={"views": 900, "engaged": 400})
    posted(desk, 2, "fresh", age=3600)
    posted(desk, 3, "", state="unconfirmed")
    before = {p["remote_id"]: results.features(p) for p in desk.db.chat_results(desk.chat)}
    desk.db.delete_chat(desk.chat, results.kept(desk.db, desk.chat))
    assert desk.db.list_chats() == [] and desk.db._all("SELECT * FROM posts") == []
    stored = desk.db._all("SELECT * FROM kept_results ORDER BY id")
    assert [k["remote_id"] for k in stored] == ["measured", "fresh"]
    assert stored[0]["clip"] == {"hook_type": "question", "reason": PEAK_REASON}
    assert stored[0]["info"] == {"duration_out": 20.0} and "Title" not in str(stored) and "Teaser" not in str(stored)
    [kept] = desk.db.measured_posts()
    assert kept["id"] < 0 and results.features(kept) == before["measured"]
    due = {p["remote_id"]: p for p in desk.db.posts_to_measure(time.time(), results.EVERY, results.MAX_AGE)}
    assert set(due) == {"measured", "fresh"}
    desk.db.set_post_stats(due["fresh"]["id"], {"views": 70}, time.time())
    assert {p["remote_id"]: p["stats"]["views"] for p in desk.db.measured_posts()} == {"measured": 900, "fresh": 70}
    assert results.insights(desk.db)["measured"] == 2


def test_a_kept_result_linked_again_counts_once_and_failed_deletes_keep_everything(desk):
    posted(desk, 1, "same", stats={"views": 10})
    with pytest.raises(KeyError):
        desk.db.delete_chat(desk.chat, [*results.kept(desk.db, desk.chat), {"platform": "youtube"}])
    assert desk.db.get_chat(desk.chat) is not None and desk.db._all("SELECT * FROM kept_results") == []
    kept = results.kept(desk.db, desk.chat)
    desk.db.delete_chat(desk.chat, kept)
    desk.chat = desk.db.create_chat("again")["id"]
    desk.db.add_clip(desk.chat, 1, 1, Clip(0.0, 20.0, 80).to_dict(), {}, {}, "", "", "")
    posted(desk, 1, "same", stats={"views": 12})
    assert [p["stats"]["views"] for p in desk.db.measured_posts()] == [12]
    desk.db.delete_chat(desk.chat, results.kept(desk.db, desk.chat))
    assert [p["stats"]["views"] for p in desk.db.measured_posts()] == [12]


def test_clips_are_compared_by_engaged_views_only_when_every_post_has_them():
    def post(platform, **stats):
        return {"platform": platform, "stats": stats}

    full = [post("youtube", views=9, engaged=0), post("youtube", views=5, engaged=2), post("instagram", views=7)]
    assert results.measures(full) == {"youtube": "engaged", "instagram": "views"}
    assert results.measures([*full, post("youtube", views=1)])["youtube"] == "views"


def test_youtube_engaged_views_are_read():
    names = ("video", "engagedViews", "averageViewPercentage", "shares")
    http = FakeHTTP({("GET", f"{YOUTUBE_API}/videos"): Resp(200, {"items": [{"id": "a", "statistics": {
                         "viewCount": "52"}}, {"id": "b", "statistics": {"viewCount": "3"}}]}),
                     ("GET", YOUTUBE_ANALYTICS): Resp(200, {"columnHeaders": [{"name": n} for n in names],
                                                            "rows": [["a", 19, 33.0, 1]]})})
    found = youtube_stats(http, Tokens("token"), ["a", "b"])
    assert (found["a"].views, found["a"].engaged) == (52, 19) and "engaged" not in found["b"].to_json()
    assert http.calls[1][2]["params"]["metrics"] == "engagedViews,averageViewPercentage,shares,subscribersGained"


class Picker:
    def describe(self):
        return "picker"

    def chat_json(self, *args, **kwargs):
        return {"clips": [{"id": 0, "score": 90}, {"id": 1}, {"id": 2, "score": 70}]}


def test_the_risk_penalty_survives_the_re_ranking():
    clips = [Clip(0, 20, 60, risks=["defamation"]), Clip(30, 50, 55, risks=["spoiler"]), Clip(60, 80, 50)]
    ranked = highlights._rerank(Picker(), clips, [], 3, "t", "English", "English")
    assert [c.start for c in ranked] == [0, 30, 60]
    assert [c.score for c in ranked] == [60, 55, 70]

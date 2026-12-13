import pytest
from fastapi.testclient import TestClient

from clippy import feedback
from clippy.storage import Storage
from clippy.tools import ClippyError
from clippy.web import profiles
from clippy.web.clips import ClipLibrary, ClipPresenter
from clippy.web.db import DB
from clippy.web.hub import Hub
from clippy.web.jobs import Runner
from clippy.web.media import MediaStore
from clippy.web.server import create_app

NOW = 1_800_000_000.0
TITLE = "How a goat learned to dance on the roof of a barn"
CSRF = {"X-Clippy-Request": "1"}


class NoAccounts:
    http = None

    def tokens(self, name):
        raise ClippyError(key="error.account_missing", platform=name)


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


def item(vid, title=TITLE, views=100, **more):
    return {"id": vid, "url": f"https://example.test/{vid}", "title": title, "created": NOW - 86400, "seconds": 20.0,
            "views": views, "likes": 5, "comments": 1, **more}


def test_profile_links_are_normalised():
    assert profiles.parse("https://www.youtube.com/@Somebody/shorts?feature=share") == (
        "youtube", "somebody", "https://www.youtube.com/@somebody")
    assert profiles.parse("https://youtube.com/@some-body")[2] == "https://www.youtube.com/@some-body"
    assert profiles.parse("https://m.tiktok.com/@some.body_/")[2] == "https://www.tiktok.com/@some.body_"
    assert profiles.parse("  https://instagram.com/Somebody/ ")[2] == "https://www.instagram.com/somebody"


@pytest.mark.parametrize("link", [
    "", "somebody", "@somebody", "www.tiktok.com/@somebody", "http://www.tiktok.com/@somebody",
    "https://www.tiktok.com/somebody", "https://www.tiktok.com/@somebody/video/1234567",
    "https://www.tiktok.com/@", "https://www.tiktok.com/@a", "https://www.tiktok.com/@some body",
    "https://www.youtube.com/watch?v=abcdefghijk", "https://www.youtube.com/@somebody/videos",
    "https://www.youtube.com/@so", "https://www.youtube.com/channel/UCabcdefghij", "https://youtu.be/abcdefghijk",
    "https://www.instagram.com/", "https://www.instagram.com/p/abcdef/", "https://www.instagram.com/reel/abcdef/",
    "https://www.instagram.com/some/body", "https://127.0.0.1/@somebody", "https://localhost/@somebody",
    "https://[::1]/@somebody", "https://192.168.0.2/somebody", "https://tiktok.com.example.test/@somebody",
    "https://example.test/https://www.tiktok.com/@somebody", "https://user:pw@www.tiktok.com/@somebody",
    "https://www.tiktok.com:8443/@somebody", "https://www.tiktok.com//@somebody", "ftp://www.tiktok.com/@somebody",
    "https://www.facebook.com/somebody", "https://www.tiktok.com/@%73omebody"])
def test_anything_but_a_profile_link_is_refused(link):
    with pytest.raises(ClippyError) as caught:
        profiles.parse(link)
    assert caught.value.key == "error.bad_profile"


def test_the_list_is_saved_checked_and_keeps_what_a_profile_found(storage):
    first = profiles.replace(storage, ["https://www.tiktok.com/@somebody"])
    assert first == [{"url": "https://www.tiktok.com/@somebody", "platform": "tiktok", "handle": "somebody",
                      "read_at": None, "clips": 0, "problem": None}]
    profiles._update(storage, first[0]["url"], read_at=NOW, clips=7, problem=None, tried=NOW)
    both = profiles.replace(storage, ["https://www.tiktok.com/@somebody", "https://instagram.com/somebody"])
    assert [p["clips"] for p in both] == [7, 0] and both[0]["read_at"] == NOW
    for bad, key in ((["https://www.tiktok.com/@somebody", "https://tiktok.com/@Somebody/"], "error.profile_twice"),
                     ([f"https://www.tiktok.com/@somebody{i}" for i in range(7)], "error.too_many_profiles"),
                     (["https://example.test/@somebody"], "error.bad_profile")):
        with pytest.raises(ClippyError) as caught:
            profiles.replace(storage, bad)
        assert caught.value.key == key
    assert [p["handle"] for p in profiles.listing(storage)] == ["somebody", "somebody"]


def test_a_read_writes_one_snapshot_an_hour_and_one_post_per_video(storage):
    profiles.replace(storage, ["https://www.tiktok.com/@somebody"])
    reads = []

    def tiktok(handle, known):
        reads.append((handle, set(known)))
        return [item("1111111", views=100), item("2222222", title="Another one", views=50)]

    readers = {"tiktok": tiktok}
    assert profiles.sync_profiles(storage, NoAccounts(), readers, NOW) == 2
    assert profiles.sync_profiles(storage, NoAccounts(), readers, NOW + 600) == 0
    assert profiles.sync_profiles(storage, NoAccounts(), readers, NOW + 7200) == 2
    data = feedback.load(storage)
    assert set(data["posts"]) == {"tiktok:1111111", "tiktok:2222222"}
    assert [s[1] for s in data["posts"]["tiktok:1111111"]["snapshots"]] == [100, 100]
    assert data["posts"]["tiktok:1111111"]["snapshots"][0][2:] == [5, 1, 0, 0, 0]
    assert reads[0] == ("somebody", set()) and reads[-1][1] == {"1111111", "2222222"}
    shown = profiles.listing(storage)[0]
    assert shown["clips"] == 2 and shown["read_at"] == NOW + 7200 and shown["problem"] is None


def test_a_known_post_without_likes_keeps_the_last_ones(storage):
    profiles.replace(storage, ["https://www.youtube.com/@somebody"])
    first = item("abcdefghijk")
    again = {**first, "views": 300, "likes": None, "comments": None, "created": None}
    profiles.sync_profiles(storage, NoAccounts(), {"youtube": lambda handle, known: [first]}, NOW)
    profiles.sync_profiles(storage, NoAccounts(), {"youtube": lambda handle, known: [again]}, NOW + 7200)
    post = feedback.load(storage)["posts"]["youtube:abcdefghijk"]
    assert post["created"] == NOW - 86400 and [s[1:] for s in post["snapshots"]] == [[100, 5, 1, 0, 0, 0], [300, 5, 1, 0, 0, 0]]


def test_one_clip_posted_on_three_platforms_is_one_clip_with_three_posts(storage):
    data = feedback.load(storage)
    data["clips"]["src@10.0"] = {"video": "src", "url": "https://example.test/src", "where": "x", "start": 10.0,
                                 "end": 30.0, "seconds": 20.0, "artist": "", "date": "2026-01-01", "title": TITLE,
                                 "texts": [TITLE]}
    feedback.write_json(feedback.store_path(storage), data)
    profiles.replace(storage, ["https://www.tiktok.com/@somebody", "https://www.youtube.com/@somebody",
                               "https://www.instagram.com/somebody"])
    readers = {"tiktok": lambda h, k: [item("1111111", TITLE + " #fyp"), item("3333333", "Nothing like the other one at all", views=9)],
               "youtube": lambda h, k: [item("abcdefghijk", TITLE)],
               "instagram": lambda h, k: [item("17900000000", TITLE + " #reels")]}
    profiles.sync_profiles(storage, NoAccounts(), readers, NOW)
    data = feedback.load(storage)
    assert data["posts"]["tiktok:1111111"]["clip"] == "src@10.0"
    assert data["posts"]["youtube:abcdefghijk"]["clip"] == "src@10.0"
    assert data["posts"]["instagram:17900000000"]["clip"] == "src@10.0"
    assert data["posts"]["tiktok:3333333"]["clip"] == "tiktok:3333333"
    assert set(data["clips"]) == {"src@10.0", "tiktok:3333333"}
    assert sorted(p["platform"] for p in data["posts"].values() if p["clip"] == "src@10.0") == [
        "instagram", "tiktok", "youtube"]


def test_a_title_that_matches_nothing_becomes_a_clip_of_its_own(storage):
    profiles.replace(storage, ["https://www.youtube.com/@somebody"])
    profiles.sync_profiles(storage, NoAccounts(), {"youtube": lambda h, k: [item("abcdefghijk", "Short one")]}, NOW)
    data = feedback.load(storage)
    clip = data["clips"]["yt:abcdefghijk"]
    assert data["posts"]["youtube:abcdefghijk"]["clip"] == "yt:abcdefghijk"
    assert clip["title"] == "Short one" and clip["seconds"] == 20.0 and clip["where"] == "youtube:somebody"


def test_a_failing_profile_is_recorded_and_the_others_still_read(storage):
    profiles.replace(storage, ["https://www.youtube.com/@somebody", "https://www.tiktok.com/@somebody",
                               "https://www.instagram.com/somebody"])

    def broken(handle, known):
        raise OSError("timed out")

    readers = {"youtube": broken, "tiktok": lambda h, k: [item("1111111")],
               "instagram": lambda h, k: (_ for _ in ()).throw(ClippyError(key="profile.empty"))}
    assert profiles.sync_profiles(storage, NoAccounts(), readers, NOW) == 1
    youtube, tiktok, instagram = profiles.listing(storage)
    assert youtube["problem"]["key"] == "profile.unreachable" and youtube["read_at"] is None
    assert tiktok["problem"] is None and tiktok["clips"] == 1
    assert instagram["problem"]["key"] == "profile.empty"
    profiles.sync_profiles(storage, NoAccounts(), {**readers, "youtube": lambda h, k: [item("abcdefghijk")]}, NOW + 60)
    assert profiles.listing(storage)[0]["problem"] is None


def test_instagram_without_a_connected_account_says_it_needs_one(storage):
    profiles.replace(storage, ["https://www.instagram.com/somebody"])
    assert profiles.sync_profiles(storage, NoAccounts(), None, NOW) == 0
    assert profiles.listing(storage)[0]["problem"] == {"key": "profile.needs_instagram", "params": {}}
    assert feedback.load(storage)["posts"] == {}


def test_instagram_reads_only_the_connected_account(storage, monkeypatch):
    class Accounts:
        http = object()

        def tokens(self, name):
            return object()

    monkeypatch.setattr(profiles, "instagram_username", lambda http, tokens: "Someone")
    monkeypatch.setattr(profiles, "instagram_reels", lambda http, tokens: [item("17900000000")])
    with pytest.raises(ClippyError) as caught:
        profiles.read_instagram(Accounts(), "somebody")
    assert caught.value.key == "profile.instagram_other" and caught.value.params == {"name": "Someone"}
    assert profiles.read_instagram(Accounts(), "someone")[0]["id"] == "17900000000"


def test_the_saved_profiles_are_read_again_after_six_hours(storage):
    assert not profiles.due(storage, NOW)
    profiles.replace(storage, ["https://www.tiktok.com/@somebody"])
    assert profiles.due(storage, NOW)
    profiles.sync_profiles(storage, NoAccounts(), {"tiktok": lambda h, k: [item("1111111")]}, NOW)
    assert not profiles.due(storage, NOW + 3600) and profiles.due(storage, NOW + profiles.EVERY)


@pytest.fixture
def client(tmp_path, monkeypatch):
    storage = Storage(tmp_path / "data", tmp_path / "library")
    db = DB(tmp_path / "t.db")
    runner = Runner(db, Hub(), storage, ClipPresenter(MediaStore(storage), db), ClipLibrary(storage), start=False)
    app = create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False)
    return TestClient(app, headers=CSRF)


def test_the_profile_routes_save_the_list_and_refuse_nonsense(client):
    assert client.get("/api/results/profiles").json() == {"profiles": []}
    saved = client.put("/api/results/profiles", json={"profiles": ["https://www.tiktok.com/@somebody"]})
    assert saved.status_code == 200 and saved.json()["profiles"][0]["handle"] == "somebody"
    assert client.get("/api/results/profiles").json() == saved.json()
    bad = client.put("/api/results/profiles", json={"profiles": ["https://example.test/@somebody"]})
    assert bad.status_code == 400 and bad.json()["detail"]["key"] == "error.bad_profile"
    assert client.get("/api/results/profiles").json() == saved.json()
    assert client.put("/api/results/profiles", json={"profiles": []}).json() == {"profiles": []}
    assert client.put("/api/results/profiles", json={"profiles": ["https://www.tiktok.com/@somebody"]},
                      headers={"X-Clippy-Request": ""}).status_code == 403


def test_sync_reads_the_profiles_and_the_overview_shows_every_platform(client, monkeypatch):
    client.put("/api/results/profiles", json={"profiles": [
        "https://www.tiktok.com/@somebody", "https://www.youtube.com/@somebody", "https://www.instagram.com/somebody"]})
    monkeypatch.setattr(profiles, "read_tiktok", lambda handle: [item("1111111", views=1000)])
    monkeypatch.setattr(profiles, "read_youtube", lambda handle, known: [
        item("abcdefghijk", "A completely different story about a fox", views=500)])
    answer = client.post("/api/results/sync").json()
    assert answer["synced"] == 2 and answer["channel"] is None
    states = {p["platform"]: p for p in answer["profiles"]}
    assert states["tiktok"]["clips"] == 1 and states["youtube"]["problem"] is None
    assert states["instagram"]["problem"]["key"] == "profile.needs_instagram"
    overview = answer["overview"]
    assert {p["platform"]: (p["posts"], p["views"], p["likes"], p["comments"]) for p in overview["platforms"]} == {
        "tiktok": (1, 1000, 5, 1), "youtube": (1, 500, 5, 1)}
    assert overview["platforms"][0]["platform"] == "tiktok"
    assert overview["totals"] == {"clips": 2, "views": 1500, "likes": 10, "comments": 2, "shares": 0, "saved": 0, "subscribers": 0}
    assert overview["last_synced"] > 0
    assert client.get("/api/results/overview").json()["totals"]["views"] == 1500

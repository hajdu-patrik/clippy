import pytest

from clippy.download import require_public_url
from clippy.storage import Storage
from clippy.tools import ClippyError, safe_name


def test_purge_chat_and_source(tmp_path):
    st = Storage(tmp_path / "data", tmp_path / "lib")
    (st.chat_clips(3) / "clip_01_v1.mp4").write_bytes(b"x")
    (st.chat_work(3) / "tmp.ass").write_text("x")
    for kind, name in (("downloads", "abc.mkv"), ("audio", "abc.vocals.flac"), ("transcripts", "abc.large-v3.json"),
                       ("downloads", "other.mkv"), ("analysis", "abc.0123.json"), ("analysis", "other.0123.json")):
        (st.cache(kind) / name).write_bytes(b"x")
    st.purge_chat(3)
    assert not (tmp_path / "data" / "chats" / "3").exists()
    removed = st.purge_source("abc")
    assert sorted(p.name for p in removed) == ["abc.0123.json", "abc.large-v3.json", "abc.mkv", "abc.vocals.flac"]
    assert (st.cache("downloads") / "other.mkv").exists() and (st.cache("analysis") / "other.0123.json").exists()


def test_scratch_folders_are_unique(tmp_path):
    st = Storage(tmp_path / "data", tmp_path / "lib")
    assert st.scratch() != st.scratch()


def test_library_folder_names_are_windows_safe(tmp_path):
    st = Storage(tmp_path / "data", tmp_path / "lib")
    assert st.library_dir('DESH: "a/b" <c>?').name == "DESH a b c"
    assert safe_name("...") == "Untitled"


@pytest.mark.parametrize("url", ["http://127.0.0.1:7860/api", "http://localhost/x", "http://10.0.0.5/v",
                                 "http://[::1]/v", "file:///C:/Windows/win.ini", "ftp://example.com/x"])
def test_private_and_non_http_links_are_refused(url):
    with pytest.raises(ClippyError):
        require_public_url(url)


def test_public_ip_is_accepted():
    assert require_public_url("https://93.184.216.34/video") == "https://93.184.216.34/video"


def test_purge_source_removes_hidden_parts_and_download_partial_dirs(tmp_path):
    st = Storage(tmp_path / "data", tmp_path / "lib")
    (st.cache("audio") / ".abc.vocals.12345678.part.flac").write_bytes(b"p")
    part_dir = st.cache("downloads") / ".part-abc-deadbeef"
    part_dir.mkdir()
    (part_dir / "abc.mkv.part").write_bytes(b"z")
    (st.cache("downloads") / "abc.mkv").write_bytes(b"v")
    removed = st.purge_source("abc")
    assert len(removed) == 3
    assert not part_dir.exists()
    assert not (st.cache("audio") / ".abc.vocals.12345678.part.flac").exists()


def test_gc_cleans_orphan_cache_while_protecting_golden_transcripts(tmp_path):
    import json

    st = Storage(tmp_path / "data", tmp_path / "lib")
    st.golden_file.write_text(json.dumps({"format": 1, "videos": [{"id": "gold1"}]}), encoding="utf-8")
    (st.cache("transcripts") / "gold1.aligned.json").write_text("{}", encoding="utf-8")
    (st.cache("signals") / "gold1.2hv.json").write_text("{}", encoding="utf-8")
    (st.cache("audio") / "gold1.vocals.flac").write_bytes(b"0" * 1024)
    (st.cache("audio") / "orphan1.vocals.flac").write_bytes(b"1" * 2048)
    (st.cache("audio") / "live1.vocals.flac").write_bytes(b"2" * 512)
    (st.chat_clips(99) / "clip_01_v1.mp4").write_bytes(b"3" * 256)
    summary = st.storage_summary({1}, {"live1"}, protect_golden=True)
    assert summary["orphan_bytes"] == 1024 + 2048 + 256
    result = st.gc({1}, {"live1"}, protect_golden=True, sweep_temp=False)
    assert result["freed_bytes"] == 1024 + 2048 + 256
    assert (st.cache("transcripts") / "gold1.aligned.json").exists()
    assert (st.cache("signals") / "gold1.2hv.json").exists()
    assert (st.cache("audio") / "live1.vocals.flac").exists()
    assert not (st.cache("audio") / "gold1.vocals.flac").exists()
    assert not (st.cache("audio") / "orphan1.vocals.flac").exists()
    assert not (tmp_path / "data" / "chats" / "99").exists()


def test_delete_chat_scrubs_daily_and_campaigns_and_purges_all_sources(tmp_path):
    from clippy.web.chats import ChatService
    from clippy.web.clips import ClipLibrary, ClipPresenter
    from clippy.web.db import DB
    from clippy.web.hub import Hub
    from clippy.web.jobs import Runner
    from clippy.web.media import MediaStore

    st = Storage(tmp_path / "data", tmp_path / "lib")
    db = DB(tmp_path / "t.db")
    hub = Hub()
    lib = ClipLibrary(st)
    runner = Runner(db, hub, st, ClipPresenter(MediaStore(st), db), lib, start=False)
    svc = ChatService(db, hub, runner, st, ClipPresenter(MediaStore(st), db), lib, lambda: None)
    chat = db.create_chat("multi")
    db.register_chat_source(chat["id"], "vidA", "https://example.com/a")
    db.register_chat_source(chat["id"], "vidB", "https://example.com/b")
    db.update_chat(chat["id"], video_id="vidB")
    for stem in ("vidA", "vidB"):
        (st.cache("audio") / f"{stem}.vocals.flac").write_bytes(b"x" * 100)
    daily = db.add_daily("gta", {})
    db.update_daily(daily["id"], picks=[{"chat_id": chat["id"], "title": "gone"}, {"chat_id": 999, "title": "keep"}])
    camp = db.add_campaign("camp1", chat_ids={"https://example.com/a": chat["id"], "https://example.com/other": 999})
    out = svc.delete(chat["id"])
    assert out["ok"] is True and out["freed_bytes"] >= 200 and out["deferred"] == 0
    assert not (st.cache("audio") / "vidA.vocals.flac").exists()
    assert not (st.cache("audio") / "vidB.vocals.flac").exists()
    assert db.get_daily(daily["id"])["picks"] == [{"chat_id": 999, "title": "keep"}]
    assert db.get_campaign(camp["id"])["chat_ids"] == {"https://example.com/other": 999}

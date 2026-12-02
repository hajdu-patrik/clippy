import json
import math
import os
from datetime import datetime

from clippy import evaluation, feedback
from clippy.cli import results_main
from clippy.storage import Storage

DAY = 86400.0
T0 = datetime(2026, 11, 20, 13, 0).timestamp()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def clip_folder(root, date, n, artist, caption, title, start, end, video="vid1"):
    folder = root / date / ("2" if n == 2 else "")
    write(folder / "klip.json", {"artist": artist, "source": {"url": f"https://www.youtube.com/watch?v={video}"},
                                 "caption": caption, "ytTitle": title, "start": start, "end": end,
                                 "seconds": end - start})


def post(pid, platform, ts, text, views, measured, artists=("Act",)):
    return {"id": pid, "platform": platform, "ts": ts, "szoveg": text, "nezes": views, "like": 1, "komment": 0,
            "mert": datetime.fromtimestamp(measured).strftime("%Y-%m-%dT%H:%M"), "podcast": True,
            "eloado": list(artists)}


def setup_logs(tmp_path, n_clips=5, views=(100, 200, 400, 800, 3200)):
    clips = tmp_path / "klipek"
    posts = []
    for i in range(n_clips):
        date = datetime.fromtimestamp(T0 + i * DAY).strftime("%Y-%m-%d")
        caption = f"Artist {i} tells the story number {i} about touring and the first big concert of the band"
        clip_folder(clips, date, 1, f"Artist {i}", caption, f"Story {i}", 100.0 + i, 130.0 + i, video=f"vid{i}")
        ts = T0 + i * DAY + 3 * 3600
        posts.append(post(f"tiktok:{i}", "tiktok", ts, caption + " #tag", views[i], ts + 3 * DAY, (f"Artist {i}",)))
    posts_file = tmp_path / "posts.json"
    write(posts_file, posts)
    return clips, posts_file


def test_posts_are_matched_to_their_clips_and_scored_against_the_usual(tmp_path):
    clips, posts_file = setup_logs(tmp_path)
    storage = Storage(data=tmp_path / "data")
    done = feedback.import_logs(storage, [clips], posts_file)
    assert (done["matched"], done["unmatched"], done["clips"]) == (5, 0, 5)
    found = feedback.scores(feedback.load(storage))
    assert [s["title"] for s in found] == ["Story 4", "Story 3", "Story 2", "Story 1", "Story 0"]
    median = math.log1p(400)
    weight = 5 / (5 + feedback.SHRINK)
    assert found[0]["factor"] == round(2 ** (weight * (math.log1p(3200) - median) / math.log(2)), 2)
    assert next(s for s in found if s["title"] == "Story 2")["factor"] == 1.0


def test_lessons_name_the_clear_winners_and_losers_only_with_enough_clips(tmp_path):
    clips, posts_file = setup_logs(tmp_path)
    storage = Storage(data=tmp_path / "data")
    feedback.import_logs(storage, [clips], posts_file)
    text = feedback.lessons(storage)
    assert text.splitlines()[0].startswith("Clips that did better")
    assert '"Story 4" (Artist 4, 30 s)' in text and '"Story 0"' in text
    assert '"Story 2"' not in text
    few_clips, few_posts = setup_logs(tmp_path / "few", n_clips=3)
    few = Storage(data=tmp_path / "few" / "data")
    feedback.import_logs(few, [few_clips], few_posts)
    assert feedback.lessons(few) == ""


def test_a_shortened_caption_still_matches_and_a_text_less_line_matches_by_day_and_act(tmp_path):
    caption = "Someone explains in detail why the empty shows of the first tour were the hardest part of it all"
    clips = {"a": {"texts": [caption[:60]], "artist": "Other", "date": "2026-11-20"},
             "b": {"texts": [], "artist": "Act One × Act Two", "date": "2026-11-21"},
             "c": {"texts": [], "artist": "Act Three", "date": "2026-11-21"}}
    assert feedback.match({"szoveg": caption + " #hashtag", "ts": T0}, clips) == "a"
    ts = datetime(2026, 11, 21, 14, 0).timestamp()
    assert feedback.match({"szoveg": "Totally different words here and there", "ts": ts, "eloado": ["Act Two"]},
                          clips) == "b"
    assert feedback.match({"szoveg": "Totally different words here and there", "ts": ts, "eloado": ["Nobody"]},
                          clips) is None


def test_two_clips_of_the_same_act_on_one_day_are_not_guessed():
    clips = {"a": {"texts": [], "artist": "Act", "date": "2026-11-21"},
             "b": {"texts": [], "artist": "Act", "date": "2026-11-21"}}
    ts = datetime(2026, 11, 21, 14, 0).timestamp()
    assert feedback.match({"szoveg": "x" * 40, "ts": ts, "eloado": ["Act"]}, clips) is None


def test_every_new_snapshot_is_kept_once_and_views_at_two_days_come_between_them(tmp_path):
    clips, posts_file = setup_logs(tmp_path, n_clips=1, views=(100,))
    storage = Storage(data=tmp_path / "data")
    feedback.import_logs(storage, [clips], posts_file)
    feedback.import_logs(storage, [clips], posts_file)
    entry = feedback.load(storage)["posts"]["tiktok:0"]
    assert len(entry["snapshots"]) == 1
    created = entry["created"]
    snaps = [[created + 1 * DAY, 100, 0, 0], [created + 3 * DAY, 10000, 0, 0]]
    views, exact = feedback.views_at(snaps, created)
    assert round(views) == round(math.expm1((math.log1p(100) + math.log1p(10000)) / 2))
    assert exact is False
    assert feedback.views_at([[created + 1 * DAY, 100, 0, 0]], created) is None
    assert feedback.views_at([[created + 2.2 * DAY, 500, 0, 0]], created) == (500.0, True)
    assert feedback.views_at([[created + 9 * DAY, 900, 0, 0]], created) == (900.0, False)


def test_the_logs_are_read_again_only_when_they_change(tmp_path):
    clips, posts_file = setup_logs(tmp_path)
    storage = Storage(data=tmp_path / "data")
    feedback.import_logs(storage, [clips], posts_file)
    assert feedback.refresh(storage) is False
    data = json.loads(posts_file.read_text(encoding="utf-8"))
    data[0]["nezes"], data[0]["mert"] = 150, datetime.fromtimestamp(data[0]["ts"] + 4 * DAY).strftime("%Y-%m-%dT%H:%M")
    write(posts_file, data)
    stamp = posts_file.stat().st_mtime_ns + 10 ** 9
    os.utime(posts_file, ns=(stamp, stamp))
    assert feedback.refresh(storage) is True
    assert len(feedback.load(storage)["posts"]["tiktok:0"]["snapshots"]) == 2


def test_posted_clips_join_the_golden_set_without_duplicates(tmp_path):
    clips, posts_file = setup_logs(tmp_path)
    storage = Storage(data=tmp_path / "data")
    feedback.import_logs(storage, [clips], posts_file)
    (storage.cache("transcripts") / "vid4.abc.aligned.json").write_text("{}", encoding="utf-8")
    (storage.cache("transcripts") / "vid0.abc.aligned.json").write_text("{}", encoding="utf-8")
    golden = tmp_path / "golden.json"
    write(golden, {"format": 1, "videos": [{"id": "vid0", "title": "kept by hand", "transcript": "vid0.abc.aligned.json",
                                            "moments": [{"start": 100.0, "end": 130.0, "grade": 1}]}]})
    done = evaluation.from_results(storage, golden)
    assert (done["videos"], done["moments"]) == (1, 1)
    assert sorted(done["missing"]) == ["vid1", "vid2", "vid3"]
    videos = {v["id"]: v for v in json.loads(golden.read_text(encoding="utf-8"))["videos"]}
    assert videos["vid0"]["moments"] == [{"start": 100.0, "end": 130.0, "grade": 1}]
    assert videos["vid4"]["moments"][0]["grade"] == feedback.GOOD_GRADE
    assert evaluation.from_results(storage, golden)["moments"] == 0


def test_the_results_command_imports_and_shows(tmp_path, capsys):
    clips, posts_file = setup_logs(tmp_path)
    data = str(tmp_path / "data")
    assert results_main(["import", "--clips", str(clips), "--posts", str(posts_file), "--data", data]) == 0
    out = capsys.readouterr().out
    assert "Story 4" in out and "Clips that did better" in out
    assert results_main(["import", "--data", data]) == 2


def test_video_ids_come_from_every_youtube_link_shape():
    assert feedback.video_id("https://www.youtube.com/watch?v=abc123&t=5") == "abc123"
    assert feedback.video_id("https://youtu.be/xyz789") == "xyz789"
    assert feedback.video_id("https://www.youtube.com/shorts/s1") == "s1"

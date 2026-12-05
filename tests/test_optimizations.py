import json
from datetime import datetime

import numpy as np
from PIL import Image

from clippy import align, audio, captions, claims, covers, feedback, llm, packaging, render, signals, transcribe
from clippy.analysis import ClipAnalysis, FaceObs
from clippy.compositing import LayoutCompositor, SplitCompositor
from clippy.director import plan_frames
from clippy.edit import build_edit
from clippy.highlights import Clip
from clippy.publish import Tokens
from clippy.publish.stats import YOUTUBE_ANALYTICS, youtube_channel_shorts
from clippy.storage import Storage
from clippy.web import results


def test_hungarian_laugh_regex_avoids_false_positives():
    words = [
        {"word": "nevet", "start": 1.0, "end": 1.3},
        {"word": "nevetséges", "start": 2.0, "end": 2.5},
        {"word": "nevetett", "start": 5.0, "end": 5.4},
        {"word": "röhögés", "start": 8.0, "end": 8.4},
        {"word": "hahaha", "start": 11.0, "end": 11.4},
    ]
    built = signals.build(None, words)
    assert built.laughs == [5.0, 8.0, 11.0]


def test_speech_rate_rises_and_banter_spans():
    words = []
    t = 0.0
    for i in range(60):
        step = 0.14 if 30 <= i < 45 else 0.7
        words.append({"word": f"w{i}", "start": t, "end": t + step * 0.8})
        t += step
    fast = signals.speech_rate_rises(words, int(t / 0.5) + 2, 0.5)
    assert max(fast) >= 0.4
    sents = [
        {"start": 0.0, "end": 2.0, "speaker": "A", "text": "one."},
        {"start": 2.2, "end": 4.0, "speaker": "B", "text": "two."},
        {"start": 4.2, "end": 5.8, "speaker": "A", "text": "three."},
        {"start": 6.0, "end": 7.5, "speaker": "B", "text": "four."},
    ]
    spans = signals.banter_spans(sents)
    assert len(spans) == 1 and spans[0][0] <= 2.2 and spans[0][1] >= 6.0


def test_hybrid_smart_llm_routing(tmp_path, monkeypatch):
    storage = Storage(data=tmp_path / "data")
    primary = llm.OllamaLLM("clippy-qwen3:14b-q6k", llm.OLLAMA_URL)
    monkeypatch.delenv("CLIPPY_LLM_SMART_BACKEND", raising=False)
    assert llm.create_smart_llm(primary, storage) is primary
    monkeypatch.setenv("CLIPPY_LLM_SMART_BACKEND", "openrouter")
    monkeypatch.setenv("CLIPPY_LLM_SMART_MODEL", "qwen/qwen3-235b-a22b:free")
    monkeypatch.setenv("CLIPPY_LLM_SMART_API_KEY", "sk-test")
    smart = llm.create_smart_llm(primary, storage)
    assert smart.backend == "openrouter" and smart.model == "qwen/qwen3-235b-a22b:free"


def test_viral_packaging_and_creative_claims_rewrite():
    class FakeSmart:
        backend = "fake"

        def chat_json(self, system, user, think=False, schema=None):
            if schema is packaging.PACKAGING_SCHEMA:
                return {"clips": [{
                    "id": 0, "title": "Péter elárulta, miért maradt üres a 30 milliós koncert",
                    "alt_title": "Miért nem jött el senki a 30 milliós dal után?",
                    "hook_formula": "number", "hook": "30 milliós dal, üres terem",
                    "alt_hook": "Ezt senki sem hitte el", "description": "Őszinte vallomás a turnéról.",
                    "question": "Te jártál már így?", "topic": "Péter", "hashtags": ["#podcast", "#zene"],
                    "youtube": "30 milliós dal, mégis üres terem.", "tiktok": "Ez kemény vallomás volt.",
                    "instagram": "Küldd el egy haverodnak.",
                }]}
            if schema is claims.CLAIMS_SCHEMA:
                return {"clips": [{"id": 0, "texts": [{"field": "title", "claims": [
                    {"claim": "50 milliós dal", "factual": True, "quote": "", "supported": False}],
                    "fixed": "Péter elárulta a koncert történetét"}]}]}
            if schema is packaging.REWRITE_SCHEMA:
                return {"rewrites": [{"field": "title", "text": "Péter: 30 milliós dal után üres koncert"}]}
            return {}

    smart = FakeSmart()
    clip = Clip(0.0, 20.0, 88, title="Old title", category="confession")
    words = [{"word": w, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, w in enumerate(
        "Harminc 30 milliós dalok után is üres volt a koncert terem és ezt nehéz volt megélni őszintén".split())]
    assert packaging.package_clips(smart, [clip], words, "Péter interjú", "Hungarian") == 1
    assert clip.hook_formula == "number" and clip.platform_texts["instagram"] == "Küldd el egy haverodnak."
    clip.title = "Péter 50 milliós dala után üres koncert"
    changed = claims.check_claims(
        smart, [clip], words, "Péter interjú", "Hungarian",
        rewriter=lambda speech, flagged: packaging.rewrite_flagged(smart, speech, "Péter interjú", "Hungarian", flagged),
    )
    assert changed == 1 and clip.title == "Péter: 30 milliós dal után üres koncert"


def test_align_romanize_expands_numbers_by_language():
    assert align.romanize("10-ben") == "ben"
    assert align.romanize("10-ben", "hu") == "tizben"
    assert align.romanize("100%", "hu") == "szazszazalek"
    assert align.romanize("25%", "en") == "twentyfivepercent"


def test_glossary_and_clip_subtitle_polish(tmp_path):
    storage = Storage(data=tmp_path / "data")
    storage.glossary_file.write_text(json.dumps(["Kovács", "Aréna"]), encoding="utf-8")
    assert "Kovács" in transcribe.glossary_words(storage)
    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
             for i, w in enumerate(["Kovacs", "koncert", "volt", "az", "arenaban"])]

    class ProofLLM:
        backend = "fake"

        def chat_json(self, system, user, think=False, schema=None):
            return {"clips": [{"id": 0, "text": "Kovács koncert volt az Arénában."}]}

    assert transcribe.polish_clip_words(ProofLLM(), [Clip(0.0, 3.0, 90)], words, "Kovács", "Hungarian") == 2
    assert [w["word"] for w in words] == ["Kovács", "koncert", "volt", "az", "Arénában."]


def test_channel_playbook_engagement_and_youtube_channel_sync(tmp_path):
    storage = Storage(data=tmp_path / "data")

    class Resp:
        def __init__(self, data):
            self.status_code, self._data, self.headers = 200, data, {}
            self.content = json.dumps(data).encode()

        def json(self):
            return self._data

    class HTTP:
        def get(self, url, params=None, **kw):
            if url.endswith("/channels"):
                return Resp({"items": [{"snippet": {"title": "MyCh"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]})
            if url.endswith("/playlistItems"):
                return Resp({"items": [{"contentDetails": {"videoId": f"vid0000000{i}"}} for i in range(4)]})
            if url.endswith("/videos"):
                return Resp({"items": [
                    {"id": f"vid0000000{i}", "snippet": {"title": f"Why #{i}?", "description": "d",
                                                         "publishedAt": "2026-11-01T12:00:00Z"},
                     "contentDetails": {"duration": f"PT{20 + 10 * i}S"},
                     "statistics": {"viewCount": str(200 * (i + 1) ** 2), "likeCount": str(20 * (i + 1)), "commentCount": str(5 * i)}}
                    for i in range(4)]})
            if url == YOUTUBE_ANALYTICS:
                return Resp({"columnHeaders": [], "rows": []})
            raise AssertionError(url)

    tokens = Tokens(access_token="t", expires_at=9e12)
    shorts = youtube_channel_shorts(HTTP(), tokens, limit=10)
    assert len(shorts) == 4 and shorts[0]["seconds"] == 20.0
    added = feedback.sync_youtube_channel(storage, HTTP(), tokens, limit=10)
    assert added == 4
    doc = feedback.save_playbook(storage)
    assert storage.channel_playbook.is_file() and doc["total_clips"] == 4
    feats = results.features({"created": datetime(2026, 11, 20, 19, 0).timestamp(),
                              "clip": {"hook_type": "question", "category": "funny", "hook_formula": "number"},
                              "info": {"duration_out": 28.0}})
    assert feats["category"] == "funny" and feats["formula"] == "number"


def test_split_screen_punchline_zoom_comedic_edit_captions_and_cover():
    def faces(i):
        return [FaceObs(0.15, 0.25, 0.12, 0.2, 0.95, 0.32, track=1, mouth=0.05 if i == 60 else 0.01),
                FaceObs(0.72, 0.25, 0.12, 0.2, 0.95, 0.32, track=2, mouth=0.01)]

    an = ClipAnalysis(25.0, 125, 1920, 1080, [faces(i) for i in range(125)], [0], "test")
    plans, shots = plan_frames(an, layout="split")
    assert shots[0][2] == "split" and plans[10].mode == "split" and plans[10].cx2 is not None
    frame = np.random.randint(0, 255, (1080, 1920, 3), np.uint8)
    composed = LayoutCompositor().compose(frame, plans[10])
    assert composed.shape == (1920, 1080, 3) and (composed[SplitCompositor.HALF_H] == 0).all()

    crop_plans, _ = plan_frames(an, layout="face", punch=True, punchline_frame=100)
    assert crop_plans[95].zoom > crop_plans[10].zoom and crop_plans[100].zoom == 1.0

    ws = [{"word": w, "start": t, "end": t + 0.3, "speaker": "A" if i < 2 else "B"}
          for i, (w, t) in enumerate([("setup", 0.0), ("wait", 0.4), ("punchline!", 1.8), ("boom", 2.3)])]
    env = np.full(300, -70.0)
    ep = build_edit(ws, 0.0, 3.0, 25.0, env=env, tighten=True, preserve_spans=((0.3, 2.0),))
    assert len(ep.intervals) == 1
    ass = captions.build_ass(ws, 0.0, 3.0, captions.CaptionStyle())
    assert captions.COLORS["cyan"] in ass and r"\fscx114" in ass

    at = render.best_cover_time(an, ep, 3.0, ws, clean_source=True)
    assert 0.2 <= at <= 2.8
    img = Image.fromarray(np.full((1920, 1080, 3), 180, np.uint8))
    drawn = covers.draw_title(img, "TESZT CÍM", None)
    assert drawn.size == (1080, 1920)
    assert "equalizer=f=6800" in audio.processing_chain("voice")


def test_cold_open_prepends_payoff_interval_and_shifts_captions():
    ws = [{"word": f"w{i}", "start": float(i), "end": float(i) + 0.5} for i in range(12)]
    ep = build_edit(ws, 0.0, 12.0, 25.0, tighten=False, cold_open=(8.0, 10.0))
    assert len(ep.intervals) == 2 and ep.intervals[0] == (8.0, 10.0) and ep.intervals[1] == (0.0, 12.0)
    assert ep.duration == 14.0
    assert ep.words[0]["word"] == "w8" and ep.words[0]["start"] == 0.0
    assert any(w["word"] == "w0" and w["start"] == 2.0 for w in ep.words)


def test_ab_variant_tracking_platform_captions_and_playbook_route(tmp_path):
    from fastapi.testclient import TestClient

    from clippy.web.clips import ClipLibrary, ClipPresenter
    from clippy.web.db import DB
    from clippy.web.handlers import post_of
    from clippy.web.hub import Hub
    from clippy.web.jobs import Runner
    from clippy.web.media import MediaStore
    from clippy.web.server import create_app

    storage = Storage(tmp_path / "data", tmp_path / "library")
    db = DB(tmp_path / "t.db")
    chat = db.create_chat("c")
    clip = Clip(0.0, 30.0, 85, title="Title A", alt_title="Title B", description="Main desc.",
                platform_texts={"instagram": "IG specific teaser."}).to_dict()
    row = db.add_clip(chat["id"], 1, 1, clip, {}, {"duration_out": 30.0}, "x.mp4", "x.jpg", "")
    post = db.add_post(row, "youtube", "public", "https://youtube.com/shorts/abc12345678", "abc12345678", variant="b")
    assert post["variant"] == "b"
    ig = post_of(row, "b", "instagram")
    assert ig.title == "Title B" and ig.caption == "IG specific teaser."
    feats = results.features({"created": datetime(2026, 11, 20, 19, 0).timestamp(), "variant": "b",
                              "clip": clip, "info": {"duration_out": 30.0}})
    assert feats["variant"] == "b"

    runner = Runner(db, Hub(), storage, ClipPresenter(MediaStore(storage), db), ClipLibrary(storage), start=False)
    client = TestClient(create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False),
                        headers={"X-Clippy-Request": "1"})
    pb = client.get("/api/results/playbook")
    assert pb.status_code == 200 and pb.json()["format"] == 1
    assert not storage.channel_playbook.exists()


def test_hungarian_compound_merges_and_splits_in_asr_polish():
    words = [
        {"word": "A", "start": 0.0, "end": 0.2},
        {"word": "színpad", "start": 0.2, "end": 0.5},
        {"word": "on", "start": 0.5, "end": 0.7},
        {"word": "volt", "start": 0.7, "end": 1.0},
        {"word": "megvan", "start": 1.0, "end": 1.5},
    ]

    class CompoundLLM:
        backend = "fake"

        def chat_json(self, system, user, think=False, schema=None):
            return {"clips": [{"id": 0, "text": "A színpadon volt meg van."}]}

    fixed = transcribe.polish_clip_words(CompoundLLM(), [Clip(0.0, 2.0, 90)], words, "Koncert", "Hungarian")
    assert fixed > 0
    assert [w["word"] for w in words] == ["A", "színpadon", "volt", "meg", "van."]
    assert words[1]["start"] == 0.2 and words[1]["end"] == 0.7


def test_packaging_verifies_verbatim_quote_and_post_text_hides_unknown_hooktype():
    from clippy.pipeline import post_text

    clip = Clip(0.0, 20.0, 90, title="Bagossy: ettől megőrült a közönség",
                alt_title="Bagossy: ettől megőrült a közönség", hook_type="confession",
                description="A Bagossy Brothers a dalról.", quote="tényleg felrobbant a hely",
                hashtags=["#fyp", "bagossy", "#koncert"])
    packaging.verify_packaging(clip, "Ez volt az amikor tényleg felrobbant a hely este.", "Hungarian")
    assert clip.alt_title == "" and clip.quote == "tényleg felrobbant a hely"
    assert clip.hashtags == ["#bagossy", "#koncert"]
    text = post_text(clip, "https://youtu.be/abc", {"duration_out": 20.0, "dead_air_removed": 1.0})
    assert "„tényleg felrobbant a hely”" in text
    assert "hooktype." not in text
    clip_fake = Clip(0.0, 20.0, 90, title="T", quote="ezt soha nem mondta ki senki")
    packaging.verify_packaging(clip_fake, "Teljesen más szöveg hangzott el.", "Hungarian")
    assert clip_fake.quote == ""


def test_captions_avoid_trailing_hungarian_orphan_article():
    ws = [{"word": w, "start": i * 0.3, "end": i * 0.3 + 0.25}
          for i, w in enumerate("Utána jön a következő nagy rész".split())]
    groups = captions.group_words(ws, 3, 18)
    assert [w["word"] for w in groups[0]] == ["Utána", "jön"]
    assert groups[1][0]["word"] == "a"


from fastapi.testclient import TestClient

from clippy import captions, evaluation, feedback, validation
from clippy.boundaries import Boundaries
from clippy.editing.operations import OperationCatalogue
from clippy.editing.operations.text import EditText, StyleCaptions
from clippy.editing.planner import EditPlanner, EditRequest, PromptFormatter
from clippy.editing.render.base import BaseRender, BaseStore
from clippy.editing.timeline import CaptionLayer, Cut, TextLayer, TextStyle, TimeRange, Timeline, Transform
from clippy.highlights import Clip
from clippy.storage import Storage
from clippy.web import agent, results
from clippy.web.clips import ClipLibrary, ClipPresenter
from clippy.web.db import DB
from clippy.web.hub import Hub
from clippy.web.jobs import Runner
from clippy.web.media import MediaStore
from clippy.web.server import create_app

DAY = 86400.0
NOW = 1_800_000_000.0


def _speech(text: str, start: float = 0.0, step: float = 0.5, pause_after: dict | None = None) -> list[dict]:
    words, t = [], start
    for i, word in enumerate(text.split()):
        words.append({"word": word, "start": round(t, 3), "end": round(t + step * 0.8, 3)})
        t += step + (pause_after or {}).get(i, 0.0)
    return words


def test_five_signal_learning_scores_shares_saves_and_followers_in_results_and_csv(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "library")
    db = DB(tmp_path / "t.db")
    csv_data = (
        "Title,Artist,Total Views,Likes,Comments,Shares,Saves,New Followers,Duration,Post Time\n"
        "High value breakdown,CreatorA,4000,420,45,180,260,95,30,2026-11-01 18:00:00\n"
        "Tutorial step by step,CreatorA,3800,380,35,160,240,80,32,2026-11-02 18:00:00\n"
        "Clickbait empty clip,CreatorB,5200,10,0,0,0,0,28,2026-11-03 18:00:00\n"
        "Boring filler one,CreatorC,3500,15,1,0,0,0,40,2026-11-04 18:00:00\n"
        "Boring filler two,CreatorD,3600,12,0,0,0,0,42,2026-11-05 18:00:00\n"
    )
    assert feedback.import_studio_csv(storage, csv_data, "tiktok") == 5
    scored = feedback.scores(feedback.load(storage))
    assert scored[0]["artist"] == "CreatorA"
    assert scored[0]["shares"] == 180 and scored[0]["saved"] == 260 and scored[0]["subscribers"] == 95
    text = feedback.lessons(storage)
    assert "shares" in text and "saves" in text and "followers" in text
    ov = results.overview(db, storage, NOW)
    assert ov["totals"]["shares"] == 340 and ov["totals"]["saved"] == 500 and ov["totals"]["subscribers"] == 175


def test_in_app_results_and_manual_stats_endpoint_drive_learning(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "library")
    db = DB(tmp_path / "t.db")
    runner = Runner(db, Hub(), storage, ClipPresenter(MediaStore(storage), db), ClipLibrary(storage), start=False)
    client = TestClient(create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False),
                        headers={"X-Clippy-Request": "1"})

    specs = [
        ("contrarian", {"views": 2500, "likes": 300, "comments": 30, "shares": 120, "saved": 150, "subscribers": 40}),
        ("contrarian", {"views": 2600, "likes": 310, "comments": 25, "shares": 110, "saved": 140, "subscribers": 35}),
        ("question", {"views": 2500, "likes": 10, "comments": 0, "shares": 0, "saved": 0, "subscribers": 0}),
        ("question", {"views": 2400, "likes": 8, "comments": 0, "shares": 0, "saved": 0, "subscribers": 0}),
        ("cold_open", {"views": 2500, "likes": 50, "comments": 4, "shares": 8, "saved": 10, "subscribers": 2}),
    ]
    post_ids = []
    for i, (hook_type, st) in enumerate(specs, 1):
        chat = db.create_chat(f"c{i}")
        row = db.add_clip(chat["id"], 1, 1, Clip(0.0, 30.0, 80, title=f"Clip {i}", hook_type=hook_type).to_dict(),
                          {}, {"duration_out": 30.0}, "x.mp4", "x.jpg", "x.txt")
        post = db.add_post(row, "tiktok", "public", f"https://tiktok.com/@a/video/{i}", f"vid{i}")
        db._exec("UPDATE posts SET created = ? WHERE id = ?", (NOW - 5 * DAY, post["id"]))
        res = client.patch(f"/api/chats/{chat['id']}/clips/1/posts/{post['id']}/stats", json=st)
        assert res.status_code == 200
        post_ids.append(post["id"])

    found = results.insights(db, NOW)
    hooks = {f["value"]: f for f in found["findings"] if f["dimension"] == "hook"}
    assert hooks["contrarian"]["factor"] > 1.5 and hooks["contrarian"]["follow_rate"] > 0.01
    assert hooks["question"]["factor"] < 0.7
    text = results.lessons(found)
    assert "What worked well" in text and "What underperformed" in text
    assert "new followers" in text and "shares" in text and "saves" in text


def test_deterministic_boundary_validation_repairs_mid_sentence_and_hanging_cuts():
    words = _speech("This story starts clearly. Then he explained why it happened, and nobody believed him at all. "
                    "After that the whole crowd laughed.")
    bounds = Boundaries(words)
    cut_mid = next(i for i, w in enumerate(words) if w["word"] == "happened,")
    clip = Clip(words[0]["start"], words[cut_mid]["end"], 80)
    assert "hanging_end" in bounds.span_issues(0, cut_mid)
    chk = validation.repair_deterministic(clip, words, bounds, min_len=2.0, max_len=25.0)
    assert chk.repaired and chk.valid
    last_word = next(w["word"] for w in reversed(words) if w["end"] <= clip.end)
    assert last_word == "all."

    loop_words = _speech("Köszönöm. Köszönöm. Köszönöm. Köszönöm. Köszönöm. Köszönöm. Köszönöm. Köszönöm.")
    assert "hallucination_loop" in Boundaries(loop_words).span_issues(0, len(loop_words) - 1)


def test_semantic_validation_extends_cut_off_clip_and_replaces_rejected_with_spare():
    words = _speech("Intro line here. The setup starts now. Then the punchline finally drops hard. "
                    "Next topic begins cleanly. Another great standalone joke lands here.")
    bounds = Boundaries(words)
    setup_end = next(i for i, w in enumerate(words) if w["word"] == "now.")
    bad = Clip(words[3]["start"], words[setup_end]["end"], 75)
    broken = Clip(words[0]["start"], words[2]["end"], 60)
    spare_start = next(i for i, w in enumerate(words) if w["word"] == "Another")
    spare = Clip(words[spare_start]["start"], words[-1]["end"], 70)

    class ValidatorLLM:
        backend = "ollama"

        def chat_json(self, system, user, think=False, schema=None):
            assert schema is validation.VALIDATE_SCHEMA
            return {"clips": [
                {"id": 0, "makes_sense": True, "complete_start": True, "complete_end": False,
                 "action": "extend_end", "sentences": 1, "reason": "punchline is in next sentence"},
                {"id": 1, "makes_sense": False, "complete_start": False, "complete_end": False,
                 "action": "reject", "sentences": 1, "reason": "cut out of context"},
            ]}

    out = validation.validate_clips(ValidatorLLM(), [bad, broken], words, bounds, min_len=1.0, max_len=30.0,
                                    language="English", spares=[spare])
    assert evaluation.step_of(validation.VALIDATE_PROMPT, validation.VALIDATE_SCHEMA) == "validate"
    assert next(w["word"] for w in reversed(words) if w["end"] <= out[0].end) == "hard."
    assert out[1].start == spare.start and out[1].end == spare.end


def test_named_hungarian_and_hex_colors_work_for_text_captions_and_ass():
    assert captions.normalize_hex("narancs") == "#FF8C00"
    assert captions.normalize_hex("piros") == "#FF3C3C"
    assert captions.normalize_hex("#f0a") == "#FF00AA"
    assert captions.normalize_highlight("narancs") == "orange"
    assert captions.normalize_highlight("piros") == "red"
    assert captions.normalize_highlight("#12AB34") == "#12AB34"

    ops, errors = OperationCatalogue().parse([
        {"kind": "edit_text", "layer": "text-1", "color": "piros", "box_color": "fekete"},
        {"kind": "style_captions", "highlight": "piros", "color": "fehér", "outline_color": "#112233",
         "box": True, "box_color": "narancs", "position": 0.55},
    ])
    assert not errors and len(ops) == 2
    assert isinstance(ops[0], EditText) and ops[0].color == "#FF3C3C" and ops[0].box_color == "#000000"
    assert isinstance(ops[1], StyleCaptions) and ops[1].highlight == "red" and ops[1].color == "#FFFFFF"
    assert ops[1].box is True and ops[1].box_color == "#FF8C00" and ops[1].position == 0.55

    ass = captions.build_ass(
        [{"word": "Hello", "start": 0.1, "end": 0.5}, {"word": "world", "start": 0.6, "end": 1.0}],
        0.0, 2.0,
        captions.CaptionStyle(highlight="#FF3C3C", text_color="#FFF000", box=True, box_color="#112233"),
    )
    assert "&H003C3CFF" in ass and "&H0000F0FF" in ass and "&H00332211" in ass


def test_edit_planner_shows_layer_colors_and_retries_on_noop_empty_operations(tmp_path):
    from clippy.editing.assets import AssetIndex
    from clippy.editing.operations import EditContext
    from clippy.editing.timeref import Clock, TimeResolver

    tl = Timeline(
        cut=Cut(source=TimeRange(start=0, end=10)),
        layers=(
            CaptionLayer(id="captions", highlight="orange", color="#FFFFFF"),
            TextLayer(id="text-1", text="FIGYELJ!", style=TextStyle(color="#FF8C00", box_color="#000000"),
                      transform=Transform(x=0.5, y=0.2, width=0.85)),
        ),
    )
    req = EditRequest("legyen ez a szöveg narancs helyett piros", tl, (), (), (), 1, "T")
    state_text = PromptFormatter().state(req)
    assert "color #FF8C00" in state_text and "highlight orange" in state_text

    class RetryLLM:
        def __init__(self):
            self.calls = 0

        def chat_json(self, system, prompt, think=False, schema=None):
            self.calls += 1
            if self.calls == 1:
                return {"reply": "Done.", "operations": []}
            assert "No operations were returned" in prompt
            return {"reply": "Changed to red.", "operations": [{"kind": "edit_text", "layer": "text-1", "color": "piros"}]}

    ctx = EditContext(assets=AssetIndex(), resolver=TimeResolver(10.0, []), clock=Clock(((0.0, 10.0),)),
                      source_duration=60.0)
    llm = RetryLLM()
    plan = EditPlanner(llm).plan(req, ctx)
    assert llm.calls == 2 and plan.result.ok and plan.result.timeline.layer("text-1").style.color == "#FF3C3C"
    assert agent.VIDEO_CHANGE.search("legyen ez a szöveg narancs helyett piros")


def test_clip_appearance_api_returns_state_words_and_queues_style_job(tmp_path):
    storage = Storage(tmp_path / "data", tmp_path / "library")
    db = DB(tmp_path / "t.db")
    runner = Runner(db, Hub(), storage, ClipPresenter(MediaStore(storage), db), ClipLibrary(storage), start=False)
    client = TestClient(create_app(storage, db_path=tmp_path / "t.db", runner=runner, start_worker=False),
                        headers={"X-Clippy-Request": "1"})

    chat = db.create_chat("Styled clip")
    db.update_chat(chat["id"], source="https://example.com/v")
    tl = Timeline(
        cut=Cut(source=TimeRange(start=10.0, end=30.0)),
        layers=(
            CaptionLayer(id="captions", font="Arial Black", size=80, highlight="orange", color="#FFFFFF", position=0.71),
            TextLayer(id="hook", role="hook", text="Watch this", style=TextStyle(color="#FF8C00"),
                      transform=Transform(x=0.5, y=0.2, width=0.85)),
        ),
    )
    row = db.add_clip(chat["id"], 1, 1, Clip(10.0, 30.0, 88, title="Test", hook="Watch this").to_dict(),
                      {}, {"duration_out": 20.0}, "", "", "", tl.to_json())
    base_video = tmp_path / "fake.mkv"
    base_video.write_bytes(b"mkv")
    BaseStore(storage.chat_base(chat["id"])).put(
        tl.base_key(), BaseRender(base_video, 20.0, 30.0, "30",
                                  [{"word": "Hello", "start": 0.2, "end": 0.6}, {"word": "world.", "start": 0.7, "end": 1.2}],
                                  ((10.0, 30.0),), {}))

    got = client.get(f"/api/chats/{chat['id']}/clips/1/appearance")
    assert got.status_code == 200
    body = got.json()
    assert body["captions"]["highlight"] == "orange" and body["captions"]["highlight_hex"] == "#FF8C00"
    assert len(body["words"]) == 2 and body["preview_url"] is not None
    assert body["texts"][0]["id"] == "hook" and body["texts"][0]["color"] == "#FF8C00"

    applied = client.post(f"/api/chats/{chat['id']}/clips/1/appearance", json={
        "captions": {"highlight": "#FF3C3C", "color": "#FFFFFF", "size": 92, "position": 0.55, "box": True, "box_color": "#111111"},
        "texts": [{"layer": "hook", "color": "#FF3C3C"}],
    })
    assert applied.status_code == 200 and applied.json()["job"] > 0
    assert row["id"] > 0

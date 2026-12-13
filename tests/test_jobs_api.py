import itertools

import pytest
from fastapi.testclient import TestClient

import test_web
from clippy.editing.service import EditOutcome
from clippy.tools import ClippyError
from clippy.web import jobstate
from clippy.web.api_jobs import state_of
from clippy.web.jobstate import JobState, TRANSITIONS, advance, ending
from test_progress import make
from test_web import CSRF, FakeProject, run_pending

env = test_web.env
A, B = "https://youtu.be/aaaaaaaaaaa", "https://youtu.be/bbbbbbbbbbb"
REASONS = ("fused_below_threshold", "open_end")


class Gated(FakeProject):
    bad: dict[str, tuple[str, ...]] = {}
    asked: list[str] = []

    def select(self, **kwargs):
        Gated.asked.append(self.source)
        if self.source in Gated.bad:
            raise ClippyError(key="error.quality_gate", best="0.31", threshold="0.50", reasons=Gated.bad[self.source])
        return super().select(**kwargs)

    def fuse(self, clips, role="standalone"):
        return []


@pytest.fixture
def web(env, monkeypatch):
    client, runner, _ = env
    Gated.bad, Gated.asked = {}, []
    runner.project_factory = Gated
    runner.edit_service(None).apply = lambda project, chat, row, ops, reply="": EditOutcome(row["number"], reply)
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    local = TestClient(client.app, headers=CSRF, client=("127.0.0.1", 50000))
    return local, runner, client


def card_of(runner, chat_id):
    return next(m for m in runner.db.list_messages(chat_id) if m["kind"] in ("progress", "error"))


def test_the_table_allows_exactly_the_moves_a_job_can_make():
    assert {s: {t.value for t in to} for s, to in TRANSITIONS.items() if to} == {
        JobState.QUEUED: {"running", "cancelled"},
        JobState.RUNNING: {"retrying", "needs_source", "done", "failed", "cancelled"},
        JobState.RETRYING: {"running", "failed", "cancelled"},
        JobState.NEEDS_SOURCE: {"running", "cancelled"}}
    assert [s.value for s in JobState] == ["queued", "running", "retrying", "needs_source", "done", "failed", "cancelled"]
    for old, new in itertools.product(JobState, JobState):
        if new in TRANSITIONS[old]:
            assert advance(old, new) is new
        else:
            with pytest.raises(ClippyError) as caught:
                advance(old, new)
            assert caught.value.key == "error.job_transition"
            assert f"from {old.value} to {new.value}" in str(caught.value)


def test_how_a_job_ends_follows_its_error():
    assert ending(ClippyError(key="error.quality_gate", best="0", threshold="1", reasons=REASONS)) == (
        JobState.NEEDS_SOURCE, REASONS)
    assert ending(ClippyError(key="error.chat_deleted")) == (JobState.CANCELLED, ())
    assert ending(ClippyError(key="error.no_clip", clip=3)) == (JobState.FAILED, ("error.no_clip",))
    assert ending(ValueError("boom")) == (JobState.FAILED, ())


def test_the_card_stores_and_publishes_the_state_with_its_progress(tmp_path):
    p, db = make(tmp_path)
    stored = lambda: db.get_message(p.message["id"])["data"]
    assert p.data(False)["state"] == "queued" and p.data(False)["reasons"] == []
    p.begin()
    assert stored()["state"] == "running"
    p.retry({"key": "retry.network", "params": {}}, 2)
    assert stored()["state"] == "retrying"
    p.attempt()
    p.needs_source(REASONS)
    assert (stored()["state"], stored()["reasons"]) == ("needs_source", list(REASONS))
    p.attempt()
    assert (stored()["state"], stored()["reasons"]) == ("running", [])
    p.finish({"key": "done.more", "params": {"n": 1}})
    assert (stored()["state"], stored()["done"]) == ("done", True)
    for step in (lambda: p.finish({"key": "done.more", "params": {}}), p.begin,
                 lambda: p.needs_source(REASONS), lambda: p.retry({"key": "retry.network", "params": {}}, 2)):
        with pytest.raises(ClippyError):
            step()
    assert stored()["state"] == "done"


def test_a_card_cannot_end_before_it_began(tmp_path):
    p, _ = make(tmp_path)
    with pytest.raises(ClippyError) as caught:
        p.finish({"key": "done.more", "params": {"n": 1}})
    assert caught.value.key == "error.job_transition"
    q, _ = make(tmp_path)
    q.begin()
    q.finish({"key": "error.plain", "params": {"error": "boom"}}, error=True)
    assert q.data(True)["state"] == "failed"


def test_a_gate_failure_ends_the_job_as_needs_source_with_the_reasons_and_is_not_retried(web):
    _, runner, _ = web
    chat = runner.db.create_chat("t")
    Gated.bad[A] = REASONS
    runner.submit(chat["id"], "generate", {"type": "generate", "url": A, "n": 2})
    run_pending(runner)
    card = card_of(runner, chat["id"])
    assert card["kind"] == "error" and "quality bar" in card["content"]
    assert (card["data"]["state"], card["data"]["reasons"]) == ("needs_source", list(REASONS))
    assert Gated.asked == [A] and runner.db.current_clips(chat["id"]) == []


def test_a_second_source_is_tried_when_the_first_does_not_reach_the_bar(web, monkeypatch):
    _, runner, _ = web
    moves = []
    real = jobstate.advance
    monkeypatch.setattr("clippy.web.progress.advance", lambda old, new: (moves.append((old.value, new.value)),
                                                                          real(old, new))[1])
    chat = runner.db.create_chat("t")
    Gated.bad[A] = REASONS
    runner.submit(chat["id"], "generate", {"type": "generate", "url": A, "sources": [A, B], "n": 2})
    run_pending(runner)
    card = card_of(runner, chat["id"])
    assert Gated.asked == [A, B]
    assert card["kind"] == "progress" and card["data"]["state"] == "done" and card["data"]["reasons"] == []
    assert card["data"]["job"]["payload"]["tried"] == [{"source": A, "reasons": list(REASONS)}]
    assert [c["number"] for c in runner.db.current_clips(chat["id"])] == [1, 2]
    assert runner.db.get_chat(chat["id"])["source"] == B
    assert moves == [("queued", "running"), ("running", "needs_source"), ("needs_source", "running"),
                     ("running", "done")]


def test_when_every_source_falls_short_the_job_needs_a_source_and_says_why_for_each(web):
    _, runner, _ = web
    chat = runner.db.create_chat("t")
    Gated.bad.update({A: ("open_end",), B: ("needs_context",)})
    runner.submit(chat["id"], "generate", {"type": "generate", "url": A, "sources": [A, B], "n": 2})
    run_pending(runner)
    card = card_of(runner, chat["id"])
    assert Gated.asked == [A, B]
    assert (card["data"]["state"], card["data"]["reasons"]) == ("needs_source", ["needs_context"])
    assert card["data"]["job"]["payload"]["tried"] == [{"source": A, "reasons": ["open_end"]},
                                                       {"source": B, "reasons": ["needs_context"]}]


def test_the_endpoint_starts_a_job_in_a_chat_of_its_own_and_reads_it_back(web):
    local, runner, _ = web
    started = local.post("/api/jobs", json={"mode": "funny_montage", "source": A, "prompt": "the best bits",
                                            "options": {"n": 2, "hook": True, "nonsense": 1}})
    assert started.status_code == 200
    job = started.json()
    assert (job["state"], job["mode"], job["kind"], job["done"], job["results"]) == (
        "queued", "funny_montage", "generate", False, [])
    [queued] = runner.pending
    assert queued.chat_id == job["chat_id"] and queued.kind == "generate"
    assert queued.payload == {"type": "generate", "url": A, "sources": [A], "n": 2, "instructions": "the best bits",
                              "options": {"hook": True}, "mode": "funny_montage"}
    assert local.get(f"/api/jobs/{job['id']}").json()["state"] == "queued"
    run_pending(runner)
    done = local.get(f"/api/jobs/{job['id']}").json()
    assert (done["state"], done["done"], done["reasons"], done["tried"]) == ("done", True, [], [])
    assert [(r["number"], r["version"]) for r in done["results"]] == [(1, 1), (2, 1)]
    assert done["results"][0]["mp4"].startswith(f"/media/{job['chat_id']}/") and done["results"][0]["title"]


def test_a_job_with_an_edit_is_done_only_when_its_clip_carries_the_edit(web):
    local, runner, _ = web
    job = local.post("/api/jobs", json={"mode": "custom_edit", "source": A, "prompt": "add a title at the top"}).json()
    runner.run_one(runner.pending[0])  # the clip is made and its edit is queued
    made = local.get(f"/api/jobs/{job['id']}").json()
    assert (made["state"], made["done"], "message" in made) == ("running", False, False)
    assert [j.kind for j in runner.pending] == ["edit"]
    run_pending(runner)
    done = local.get(f"/api/jobs/{job['id']}").json()
    assert (done["state"], done["done"]) == ("done", True) and done["message"]


def test_a_job_whose_edit_fails_is_failed_and_says_why(web):
    local, runner, _ = web

    def broken(project, chat, row, request, attached=()):
        raise ClippyError("the edit could not be made")

    job = local.post("/api/jobs", json={"mode": "custom_edit", "source": A, "prompt": "add a title at the top"}).json()
    runner.edit_service(None).edit = broken
    run_pending(runner)
    ended = local.get(f"/api/jobs/{job['id']}").json()
    assert (ended["state"], ended["done"]) == ("failed", True) and "could not be made" in ended["message"]


def test_the_endpoint_reports_a_job_that_needs_another_source(web):
    local, runner, _ = web
    Gated.bad[A] = REASONS
    job = local.post("/api/jobs", json={"sources": [A, A, B, " "], "options": {"n": 1}}).json()
    assert runner.pending[0].payload["sources"] == [A, B] and runner.pending[0].payload["mode"] == "podcast_clip"
    Gated.bad[B] = ("open_end",)
    run_pending(runner)
    seen = local.get(f"/api/jobs/{job['id']}").json()
    assert (seen["state"], seen["reasons"], seen["done"], seen["results"]) == ("needs_source", ["open_end"], True, [])
    assert [t["source"] for t in seen["tried"]] == [A, B] and "quality bar" in seen["message"]


def test_the_endpoint_keeps_the_request_header_the_same_computer_and_the_public_address(web, monkeypatch):
    local, runner, client = web
    body = {"source": A, "mode": "podcast_clip"}
    no_header = TestClient(client.app, client=("127.0.0.1", 50000))
    assert no_header.post("/api/jobs", json=body).status_code == 403
    away = TestClient(client.app, headers=CSRF, client=("192.168.1.20", 50000))
    assert away.post("/api/jobs", json=body).json()["detail"]["key"] == "error.jobs_here_only"
    job = local.post("/api/jobs", json=body).json()
    assert away.get(f"/api/jobs/{job['id']}").status_code == 403
    assert runner.pending and len(runner.db.list_chats()) == 1
    monkeypatch.undo()
    for source in ("http://127.0.0.1:8000/x", "file:///etc/passwd", "ftp://example.com/v"):
        refused = local.post("/api/jobs", json={"source": source})
        assert refused.status_code == 400 and refused.json()["detail"]["key"] in ("error.not_public", "error.only_http")
    assert len(runner.db.list_chats()) == 1


def test_the_endpoint_refuses_what_cannot_be_done_before_any_chat_is_made(web):
    local, runner, _ = web
    checks = [({"mode": "dance", "source": A}, "error.unknown_mode"), ({"mode": "custom_edit", "source": A},
                                                                       "error.mode_prompt"),
              ({"mode": "custom_edit", "source": A, "prompt": "x", "span": [9, 3]}, "error.span_invalid"),
              ({"mode": "custom_edit", "source": A, "prompt": "x", "span": [9]}, "error.span_invalid"),
              ({"prompt": "x"}, "error.job_needs_source")]
    for body, key in checks:
        refused = local.post("/api/jobs", json=body)
        assert (refused.status_code, refused.json()["detail"]["key"]) == (400, key), body
    assert local.post("/api/jobs", json={"sources": [A] * 11}).status_code == 422
    assert runner.db.list_chats() == [] and runner.pending == []


def test_a_job_that_is_not_there_or_is_no_job_is_not_found(web):
    local, runner, _ = web
    chat = runner.db.create_chat("t")
    say = runner.db.add_message(chat["id"], "user", "hello")
    assert local.get("/api/jobs/9999").status_code == 404 and local.get(f"/api/jobs/{say['id']}").status_code == 404


def test_a_card_stored_before_states_were_kept_is_read_from_its_phase():
    assert state_of({}) == "queued" and state_of({"started": 5.0}) == "running"
    assert state_of({"done": True}) == "done" and state_of({"done": True, "error": True}) == "failed"
    assert state_of({"state": "needs_source", "done": True}) == "needs_source"

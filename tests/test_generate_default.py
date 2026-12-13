import pytest

from clippy.editing.service import EditOutcome
from clippy.web import agent
import test_web
from test_web import FakeProject, run_pending

LINK = "https://youtu.be/abcdefghijk"
env = test_web.env


class Recording(FakeProject):
    calls: list[dict] = []

    def select(self, **kwargs):
        Recording.calls.append(kwargs)
        return super().select(**kwargs)


@pytest.fixture
def recorded(env):
    client, runner, storage = env
    Recording.calls = []
    runner.project_factory = Recording
    applied = []
    fake = runner.edit_service(None)
    fake.apply = lambda project, chat, row, ops, reply="": (applied.append((row["number"], list(ops))),
                                                           EditOutcome(row["number"], reply))[1]
    return client, runner, storage, applied


def test_a_generate_job_without_a_mode_picks_and_renders_as_it_always_did(recorded):
    client, runner, _, applied = recorded
    cid = client.post("/api/chats").json()["id"]
    runner.submit(cid, "generate", {"type": "generate", "url": LINK, "n": 2, "instructions": "the best",
                                    "options": {"min_len": 20}})
    run_pending(runner)
    assert [(c["n"], c["exclude"], c["instructions"]) for c in Recording.calls] == [(2, [], "the best")]
    assert set(Recording.calls[0]) == {"n", "exclude", "instructions", "lessons"}
    assert [(c["number"], c["clip"]["start"], c["clip"]["score"]) for c in runner.db.current_clips(cid)] == [
        (1, 0.0, 80), (2, 20.0, 79)]
    assert applied == [] and runner.pending == []
    assert runner.db.get_chat(cid)["options"] == {"min_len": 20}


def test_the_montage_preset_still_orders_by_score(recorded):
    client, runner, _, applied = recorded
    cid = client.post("/api/chats").json()["id"]
    runner.submit(cid, "generate", {"type": "generate", "url": LINK, "n": 4, "montage": True})
    run_pending(runner)
    base, ops = applied[0][0], applied[0][1]
    assert [base, *(op.clip for op in ops)] == [1, 4, 3, 2]


def test_an_action_without_a_mode_is_validated_as_before():
    v = agent.ActionValidator(set(), {}, f"clips from {LINK}")
    assert v.validate([{"type": "generate", "url": LINK, "n": 3, "options": {"min_len": 30}}]) == [
        {"type": "generate", "url": LINK, "n": 3, "instructions": "", "options": {"min_len": 30.0}}]

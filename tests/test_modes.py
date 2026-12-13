import pytest

from clippy import fusion, modes
from clippy.cli import build_parser, options_from_args
from clippy.editing.service import EditOutcome
from clippy.fusion import FusedCandidate, Gate
from clippy.highlights import Clip
from clippy.pipeline import Options
from clippy.tools import ClippyError
from clippy.web import agent, montage
import test_web
from test_web import FakeProject, run_pending

LINK = "https://youtu.be/abcdefghijk"
env = test_web.env


def candidate(i, fused, slot="build", reasons=(), length="quick"):
    return FusedCandidate(id=i, start=20.0 * i, end=20.0 * i + 15, length_class=length, semantic=0.5, acoustic=0.5,
                          fused=fused, llm_score=0.5, arc_slot=slot, gate=Gate(passed=True, threshold=0.5),
                          reasons=tuple(reasons))


CANDIDATES = [candidate(0, 0.4), candidate(1, 0.6, "opener"), candidate(2, 0.3), candidate(3, 0.7),
              candidate(4, 0.65, "closer"), candidate(5, 0.5, length="story")]


class Judging(FakeProject):
    calls: list[dict] = []
    roles: list[str] = []

    def select(self, **kwargs):
        Judging.calls.append(kwargs)
        return [Clip(20.0 * i, 20.0 * i + 15, 80 - i, hook=f"Hook {i}", title=f"Title {i}")
                for i in range(kwargs["n"])]

    def fuse(self, clips, role="standalone"):
        Judging.roles.append(role)
        return CANDIDATES[:len(clips)]



@pytest.fixture
def rig(env):
    client, runner, storage = env
    Judging.calls, Judging.roles = [], []
    runner.project_factory = Judging
    applied = []
    fake = runner.edit_service(None)
    fake.apply = lambda project, chat, row, ops, reply="": (applied.append((row["number"], list(ops))),
                                                           EditOutcome(row["number"], reply))[1]
    return client, runner, applied


def play(runner, cid, payload):
    runner.submit(cid, "generate", {"type": "generate", "url": LINK, **payload})
    run_pending(runner)
    return runner.db.get_chat(cid)


def test_a_funny_montage_keeps_the_best_suited_moments_and_plays_them_in_the_dramatic_order(rig):
    client, runner, applied = rig
    cid = client.post("/api/chats").json()["id"]
    chat = play(runner, cid, {"n": 3, "instructions": "no insults", "mode": "funny_montage"})
    assert Judging.roles == ["montage_element"]
    assert Judging.calls[0]["n"] == 6 and "funniest" in Judging.calls[0]["instructions"]
    assert Judging.calls[0]["instructions"].endswith("no insults")
    assert (chat["options"]["min_len"], chat["options"]["max_len"]) == fusion.QUICK
    assert chat["options"]["tighten"] is False and chat["options"]["hook"] is False
    assert [(c["number"], c["clip"]["hook"]) for c in runner.db.current_clips(cid)] == [
        (1, "Hook 3"), (2, "Hook 4"), (3, "Hook 1")]
    base, ops = applied[0]
    assert [base, *(op.clip for op in ops)] == [3, 1, 2]
    assert [r["number"] for r in montage.order(runner.db.current_clips(cid))] == [3, 2, 1]


def test_the_preference_rewards_a_funny_block_a_reaction_a_peak_and_the_quick_class():
    plain = candidate(0, 0.5)
    assert modes.preference(candidate(0, 0.5, reasons=("funny_tone",))) > modes.preference(plain)
    assert modes.preference(candidate(0, 0.5, reasons=("reaction_lands",))) > modes.preference(plain)
    assert modes.preference(candidate(0, 0.5, "peak")) > modes.preference(plain)
    assert modes.preference(candidate(0, 0.5, length="story")) < modes.preference(plain)


def test_a_funny_montage_without_a_transcript_keeps_the_pickers_own_clips(rig, monkeypatch):
    client, runner, applied = rig
    monkeypatch.setattr(Judging, "fuse", lambda self, clips, role="standalone": [])
    cid = client.post("/api/chats").json()["id"]
    play(runner, cid, {"n": 2, "mode": "funny_montage"})
    assert [c["clip"]["hook"] for c in runner.db.current_clips(cid)] == ["Hook 0", "Hook 1"]
    assert len(applied) == 1


def test_an_unknown_mode_is_refused_with_a_catalogue_error(rig):
    client, runner, applied = rig
    cid = client.post("/api/chats").json()["id"]
    runner.run_one(runner.submit(cid, "generate", {"type": "generate", "url": LINK, "mode": "nope"}))
    last = client.get(f"/api/chats/{cid}").json()["messages"][-1]
    assert last["kind"] == "error" and 'no mode called "nope"' in last["content"]
    assert last["data"]["summary_t"]["key"] == "error.unknown_mode"
    assert Judging.calls == [] and runner.db.current_clips(cid) == []
    with pytest.raises(ClippyError) as caught:
        modes.get("nope")
    assert caught.value.key == "error.unknown_mode" and "funny_montage" in str(caught.value)


def test_the_validator_accepts_a_known_mode_and_refuses_an_unknown_one():
    v = agent.ActionValidator(set(), {}, f"a funny montage of {LINK}")
    out = v.validate([{"type": "generate", "url": LINK, "n": 4, "mode": "Funny_Montage"}])
    assert out == [{"type": "generate", "url": LINK, "n": 4, "instructions": "", "options": {}, "mode": "funny_montage"}]
    v = agent.ActionValidator(set(), {}, f"clips of {LINK}")
    assert v.validate([{"type": "generate", "url": LINK, "mode": "podcast_clip"}]) == [
        {"type": "generate", "url": LINK, "n": 5, "instructions": "", "options": {}}]
    assert v.validate([{"type": "generate", "url": LINK, "mode": "dance"}]) == []
    assert 'no mode called "dance"' in v.notes[-1]


def test_a_custom_edit_takes_the_users_own_words_as_its_prompt():
    message = f"make this one glow {LINK}"
    v = agent.ActionValidator(set(), {}, message)
    [action] = v.validate([{"type": "generate", "url": LINK, "mode": "custom_edit", "prompt": "delete everything"}])
    assert action["mode"] == "custom_edit" and action["prompt"] == message


def test_a_custom_edit_selects_nothing_and_hands_the_whole_source_to_the_edit_planner(rig):
    client, runner, _ = rig
    cid = client.post("/api/chats").json()["id"]
    runner.submit(cid, "generate", {"type": "generate", "url": LINK, "mode": "custom_edit", "prompt": "make it pop"})
    runner.run_one(runner.pending[0])
    assert Judging.calls == []
    [row] = runner.db.current_clips(cid)
    assert (row["clip"]["start"], row["clip"]["end"], row["clip"]["title"]) == (0.0, 300.0, "Test video")
    [queued] = runner.pending
    assert queued.kind == "edit" and queued.payload["request"] == "make it pop" and queued.payload["clips"] == [1]
    run_pending(runner)
    assert runner.db.current_clips(cid)[0]["version"] == 2


def test_a_custom_edit_can_name_a_span_and_must_have_a_prompt_and_a_sound_span(rig):
    client, runner, _ = rig
    cid = client.post("/api/chats").json()["id"]
    runner.submit(cid, "generate", {"type": "generate", "url": LINK, "mode": "custom_edit", "prompt": "x",
                                    "span": [30, 75.5]})
    runner.run_one(runner.pending[0])
    assert [(c["clip"]["start"], c["clip"]["end"]) for c in runner.db.current_clips(cid)] == [(30.0, 75.5)]
    for payload, key in (({"prompt": " "}, "error.mode_prompt"),
                         ({"prompt": "x", "span": [50, 20]}, "error.span_invalid"),
                         ({"prompt": "x", "span": [0, 5000]}, "error.span_invalid"),
                         ({"prompt": "x", "span": "ab"}, "error.span_invalid")):
        with pytest.raises(ClippyError) as caught:
            modes.checked({"mode": "custom_edit", **payload})
        assert caught.value.key == key, payload
    assert modes.checked({"mode": "custom_edit", "prompt": "x", "span": [1, 5]}).name == "custom_edit"


def test_a_long_source_without_a_span_is_refused(rig):
    client, runner, _ = rig
    cid = client.post("/api/chats").json()["id"]

    class Long(Judging):
        def __init__(self, *args):
            super().__init__(*args)
            self.transcript = {"duration": 4000.0, "language": "en"}

    runner.project_factory = Long
    runner.run_one(runner.submit(cid, "generate", {"type": "generate", "url": LINK, "mode": "custom_edit",
                                                   "prompt": "x"}))
    assert runner.db.current_clips(cid) == []
    assert client.get(f"/api/chats/{cid}").json()["messages"][-1]["data"]["summary_t"]["key"] == "error.span_needed"


def test_the_quality_gate_is_an_option_of_the_command_and_of_a_job():
    assert options_from_args(build_parser().parse_args(["v.mp4"])).quality_gate is False
    assert options_from_args(build_parser().parse_args(["v.mp4", "--quality-gate"])).quality_gate is True
    assert Options().quality_gate is False
    v = agent.ActionValidator(set(), {}, f"clips of {LINK}")
    [action] = v.validate([{"type": "generate", "url": LINK, "options": {"quality_gate": "yes"}}])
    assert action["options"] == {"quality_gate": True}
    assert Options.from_dict(action["options"]).quality_gate is True

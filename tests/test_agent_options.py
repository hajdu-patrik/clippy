
import test_modes
import test_web
from clippy.web import agent
from test_modes import Judging, LINK, play

env = test_web.env
rig = test_modes.rig


def validate(message, action):
    v = agent.ActionValidator(set(), {}, message)
    return v.validate([action]), v


def test_the_prompt_describes_every_new_option_the_way_it_describes_the_others():
    prompt = agent.SYSTEM_PROMPT
    for word in ("quality_gate (true/false", "active_speaker (true/false", "dramatic_order (true/false",
                 '"mode": "<mode>"', "podcast_clip", "funny_montage", "custom_edit", "J-cut", "L-cut"):
        assert word in prompt, word
    assert "mode" in agent.AGENT_SCHEMA["properties"]["actions"]["items"]["properties"]


def test_the_new_options_are_accepted_as_booleans_and_a_bad_value_is_dropped_with_a_note():
    out, v = validate(f"funny clips of {LINK}", {"type": "generate", "url": LINK, "mode": "funny_montage",
                                                  "options": {"quality_gate": True, "active_speaker": "yes",
                                                              "dramatic_order": "on"}})
    assert out[0]["options"] == {"quality_gate": True, "active_speaker": True, "dramatic_order": True}
    assert out[0]["mode"] == "funny_montage" and v.notes == []
    out, v = validate(f"clips of {LINK}", {"type": "generate", "url": LINK,
                                           "options": {"quality_gate": "maybe", "dramatic_order": 7.5}})
    assert out[0]["options"] == {} and len(v.notes) == 2
    assert all("quality_gate" in n or "dramatic_order" in n for n in v.notes)


def test_an_unknown_mode_is_refused_through_the_existing_error_path():
    out, v = validate(f"clips of {LINK}", {"type": "generate", "url": LINK, "mode": "remix"})
    assert out == [] and 'no mode called "remix"' in v.notes[0]


def test_a_montage_keeps_its_order_by_score_unless_the_story_order_is_asked_for(rig):
    client, runner, applied = rig
    cid = client.post("/api/chats").json()["id"]
    play(runner, cid, {"n": 3, "montage": True})
    assert Judging.roles == []
    base, ops = applied[0]
    assert [base, *(op.clip for op in ops)] == [1, 3, 2]


def test_the_story_order_option_lays_a_montage_out_by_the_fused_candidates(rig):
    client, runner, applied = rig
    cid = client.post("/api/chats").json()["id"]
    play(runner, cid, {"n": 3, "montage": True, "options": {"dramatic_order": True}})
    assert Judging.roles == ["montage_element"]
    base, ops = applied[0]
    assert [base, *(op.clip for op in ops)] == [2, 3, 1]


def test_the_story_order_falls_back_to_the_score_order_when_the_judging_is_partial(rig, monkeypatch):
    client, runner, applied = rig
    monkeypatch.setattr(Judging, "fuse", lambda self, clips, role="standalone": [])
    cid = client.post("/api/chats").json()["id"]
    play(runner, cid, {"n": 3, "montage": True, "options": {"dramatic_order": True}})
    base, ops = applied[0]
    assert [base, *(op.clip for op in ops)] == [1, 3, 2]

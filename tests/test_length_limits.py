from pathlib import Path

import numpy as np

from clippy import highlights, pipeline
from clippy.cli import build_parser, options_from_args
from clippy.highlights import Clip, find_highlights
from clippy.pipeline import Options, Project
from clippy.web import agent

PICKS = [(0.0, 25.0, 90), (24.0, 48.0, 80), (60.0, 85.0, 70), (90.0, 115.0, 60)]


class Windows:
    backend = "fake"
    local = True

    def describe(self):
        return "fake:model"

    def chat_json(self, system, user, think=False, schema=None):
        if user.startswith("TRANSCRIPT:"):
            return {"clips": [{"start": a, "end": b, "score": s, "hook": "h", "hook_type": "question", "title": "T",
                               "description": "d", "hashtags": [], "risks": [], "reason": "r"} for a, b, s in PICKS]}
        return {}


def transcript(seconds=130):
    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
             for i, w in enumerate(("We", "start", "the", "heist", "now.") * int(seconds / 2.5))]
    return {"segments": [{"words": words}], "language": "en", "duration": float(seconds)}


def pick(max_len, n=3, strict=False):
    return find_highlights(transcript(), Windows(), max_clips=n, min_len=10, max_len=max_len, title="Heist",
                           strict_len=strict)


def keep_all(monkeypatch):
    monkeypatch.setattr(highlights, "_rerank", lambda llm, unique, words, n, *a, **k: unique)


def test_a_stated_ceiling_is_kept_exactly(monkeypatch):
    keep_all(monkeypatch)
    for limit in (20, 26, 30, 45):
        clips = pick(limit, strict=True)
        assert clips and all(c.end - c.start <= limit for c in clips), (limit, [(c.start, c.end) for c in clips])


def test_without_a_ceiling_a_clip_may_still_finish_its_thought(monkeypatch):
    keep_all(monkeypatch)
    clips = pick(26)
    assert clips and all(c.end - c.start <= 26 + 6.5 for c in clips)


def test_joined_picks_are_made_up_from_the_other_candidates(monkeypatch):
    keep_all(monkeypatch)
    for strict in (False, True):
        clips = pick(30, strict=strict)
        assert len(clips) == 3
        ordered = sorted(clips, key=lambda c: c.start)
        assert all(b.start >= a.end for a, b in zip(ordered, ordered[1:]))


def test_the_chat_agent_takes_the_ceiling_option_as_a_yes_or_no():
    assert agent.clean_options({"strict_len": True, "max_len": 30})[0] == {"strict_len": True, "max_len": 30.0}
    assert agent.clean_options({"strict_len": "igen"})[0] == {"strict_len": True}
    assert agent.clean_options({"strict_len": "false"})[0] == {"strict_len": False}
    opts, notes = agent.clean_options({"strict_len": "maybe"})
    assert opts == {} and notes
    assert "strict_len" in agent.SYSTEM_PROMPT and "under 30 seconds" in agent.SYSTEM_PROMPT
    assert "30 mp alatt" in agent.SYSTEM_PROMPT and "about 30 s" in agent.SYSTEM_PROMPT
    assert Options.from_dict({"strict_len": True}).strict_len and not Options().strict_len


def test_the_users_own_words_decide_whether_a_length_is_a_ceiling():
    ceilings = ["Make 3 clips under 30 seconds", "clips of at most 25 seconds", "Csinálj 3 klipet 30 mp alatt",
                "Legfeljebb 40 másodperces klipeket", "max 30s clips", "no longer than 1 minute",
                "30 másodperc alatti klipek", "nem hosszabb, mint 30 mp"]
    targets = ["Make 3 30-second clips", "about 45 second clips", "Csinálj 30 másodperces klipeket", "Make 3 clips",
               "up to 5 clips", "max 3 clips", "legfeljebb 3 klipet", "45 mp körüli klipek"]
    assert all(agent.states_ceiling(m) for m in ceilings)
    assert not any(agent.states_ceiling(m) for m in targets)
    url = " https://www.youtube.com/watch?v=abc"
    raw = [{"type": "generate", "url": url.strip(), "options": {"max_len": 30, "strict_len": True}}]
    target = agent.ActionValidator(set(), {}, "Make 3 30-second clips" + url).validate(raw)
    ceiling = agent.ActionValidator(set(), {}, "Make 3 clips under 30 seconds" + url).validate(
        [{**raw[0], "options": {"max_len": 30, "strict_len": False}}])
    assert target[0]["options"]["strict_len"] is False and ceiling[0]["options"]["strict_len"] is True


def test_the_command_line_flag_sets_the_ceiling():
    assert options_from_args(build_parser().parse_args(["v.mp4", "--max", "30", "--strict-max"])).strict_len is True
    assert options_from_args(build_parser().parse_args(["v.mp4", "--max", "30"])).strict_len is False


def test_the_landing_never_takes_a_ceiling_clip_past_the_maximum(monkeypatch):
    words = [{"word": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(80)]
    project = Project.__new__(Project)
    project.words, project.stems, project.sound = words, None, Path("voice.wav")
    monkeypatch.setattr(pipeline.audio, "envelope", lambda *a, **k: np.full(400, -10.0))
    monkeypatch.setattr(pipeline, "landing", lambda *a, **k: 2.5)
    free = project.land([Clip(0.0, 19.9, 50)], 60.0)[0]
    capped = project.land([Clip(0.0, 19.9, 50)], 60.0, 20.0)[0]
    assert free.end > 20.0 and capped.end == 20.0

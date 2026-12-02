import re

import pytest

from clippy import highlights, tournament
from clippy.highlights import Clip, PickCache, _merge_passes, _windows, find_highlights
from clippy.tools import ClippyError
from clippy.tournament import GROUP_PROMPT, GROUP_SCHEMA, schedule, strengths


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 12, 13, 19])
def test_groups_hold_three_or_four_and_the_two_rounds_connect_every_candidate(n):
    groups = schedule(n)
    assert all(2 <= len(g) <= 4 for g in groups)
    half = len(groups) // 2 if len(groups) > 1 else 1
    for rnd in (groups[:half], groups[half:]) if len(groups) > 1 else (groups,):
        assert sorted(i for g in rnd for i in g) == list(range(n))
    seen = {0}
    for _ in groups:
        for g in groups:
            if seen & set(g):
                seen |= set(g)
    assert seen == set(range(n))



@pytest.fixture(autouse=True)
def groups_on(monkeypatch):
    """The tournament is opt-in (CLIPPY_PICK_COMPARE); these tests are about it, so it is on."""
    monkeypatch.setenv("CLIPPY_PICK_COMPARE", "on")


def test_the_strengths_follow_the_wins_and_a_prior_never_beats_them():
    rankings = [[0, 1, 2, 3], [0, 2, 1, 3], [1, 0, 2, 3], [0, 1, 3, 2]]
    found = strengths(4, rankings, [0.5] * 4)
    assert found[0] > found[1] > found[2] > found[3] and 0 < min(found) and max(found) < 100
    assert strengths(4, [], [0.9, 0.5, 0.5, 0.1]) == sorted(strengths(4, [], [0.9, 0.5, 0.5, 0.1]), reverse=True)
    liked = strengths(2, [[1, 0]] * 4, [0.9, 0.1])
    assert liked[1] > liked[0]
    assert strengths(3, [[0, 1]], [0.5, 0.5, 0.5])[2] == pytest.approx(50.0, abs=1.0)


class Judge:
    """Ranks the clips of a group by the number in their hook, and prefers whatever is shown first when `lean`."""

    backend = "fake"
    local = True
    parallel = 2

    def __init__(self, lean=False, fail=False):
        self.lean, self.fail, self.calls, self.final = lean, fail, [], []

    def describe(self):
        return "fake:model"

    def chat_json(self, system, user, think=False, schema=None):
        self.calls.append((system, user, schema))
        if schema is GROUP_SCHEMA:
            if self.fail:
                raise ClippyError(key="error.llm")
            letters = re.findall(r"^([A-D])\)$", user, re.M)
            if self.lean:
                return {"ranking": letters}
            quality = {m[1]: int(m[2]) for m in re.finditer(r"^([A-D])\)\n\d+s \| hook: h(\d+)", user, re.M)}
            return {"ranking": sorted(letters, key=lambda x: -quality[x])}
        self.final.append(user)
        ids = [int(i) for i in re.findall(r"^id=(\d+)", user, re.M)]
        return {"clips": [{"id": i, "score": 80 - i, "hook": "better", "title": "t"} for i in ids]}

    def groups(self):
        return [c for c in self.calls if c[2] is GROUP_SCHEMA]


def candidates(n=14):
    return [Clip(10.0 * i, 10.0 * i + 8, 60.0, hook=f"h{(i * 11) % n}") for i in range(n)]


def test_the_tournament_finds_the_best_clips_whatever_their_window_scores_were():
    cands = candidates(14)
    judge = Judge()
    best = [c.start for c in sorted(cands, key=lambda c: -int(c.hook[1:]))]
    ranked = highlights._rerank(judge, cands, [], 3, "t", "English", "English")
    assert {c.start for c in ranked[:3]} <= set(best[:5]) and len(judge.final) == 1
    assert len(judge.groups()) == 2 * len(schedule(14))
    assert judge.groups()[0][0] == judge.groups()[1][0] and GROUP_PROMPT[:80] in judge.groups()[0][0]


def test_each_group_is_asked_in_both_orders_so_a_lean_toward_the_first_one_cancels():
    cands = candidates(12)
    judge = Judge(lean=True)
    ranked = highlights._rerank(judge, cands, [], 3, "t", "English", "English")
    asked = [tuple(re.findall(r"hook: (h\d+)", call[1])) for call in judge.groups()]
    assert all(order[::-1] in asked and order != order[::-1] for order in asked) and len(ranked) == 12


def test_the_risk_penalty_lowers_a_clip_after_the_tournament():
    cands = candidates(12)
    cands[0].risks = ["defamation"]
    top_hook = max(cands, key=lambda c: int(c.hook[1:]))
    top_hook.risks = ["defamation"]
    judge = Judge()
    ranked = highlights._rerank(judge, cands, [], 12, "t", "English", "English")
    assert ranked and all(c.score <= 80 for c in ranked)


def test_when_no_group_can_be_ranked_the_window_scores_stay_and_the_candidates_still_come_back():
    cands = candidates(14)
    for i, c in enumerate(cands):
        c.score = 90 - i
    judge = Judge(fail=True)
    ranked = highlights._rerank(judge, cands, [], 3, "t", "English", "English")
    assert [c.start for c in ranked[:3]] == [c.start for c in cands[:3]] and len(ranked) == len(cands)


def test_a_few_candidates_skip_the_tournament_and_a_pool_is_capped():
    judge = Judge()
    highlights._rerank(judge, candidates(4), [], 3, "t", "English", "English")
    assert not judge.groups() and len(judge.final) == 1
    many, big = Judge(), candidates(40)
    highlights._rerank(many, big, [], 3, "t", "English", "English")
    assert len(many.groups()) == 2 * len(schedule(max(tournament.MIN_POOL, tournament.POOL_PER_CLIP * 3)))


def test_the_group_answers_are_cached_with_the_lessons_in_their_key(tmp_path):
    cache, cands = PickCache(tmp_path, "vid"), candidates(12)
    judge = Judge()
    highlights._rerank(judge, cands, [], 3, "t", "English", "English", cache=cache)
    again = Judge()
    highlights._rerank(again, candidates(12), [], 3, "t", "English", "English", cache=cache)
    assert judge.groups() and not again.groups() and len(again.final) == 1
    learned = Judge()
    highlights._rerank(learned, candidates(12), [], 3, "t", "English", "English", lessons="- hook x", cache=cache)
    assert learned.groups() and "- hook x" in learned.groups()[0][0]


def clip(start, end, score, **kwargs):
    return Clip(start, end, score, **kwargs)


def test_a_moment_both_splits_find_is_one_candidate_with_the_mean_score_and_a_bonus():
    first = [clip(10, 40, 80, hook="a"), clip(100, 130, 70, hook="only first")]
    second = [clip(14, 44, 60, hook="b"), clip(300, 330, 90, hook="only second")]
    merged = _merge_passes(first, second)
    both = [c for c in merged if c.start < 50]
    assert len(merged) == 3 and len(both) == 1
    assert both[0].hook == "a" and both[0].score == 70 + highlights.AGREE_BONUS
    assert sorted(c.hook for c in merged if c.start > 50) == ["only first", "only second"]
    assert _merge_passes([clip(0, 10, 50)], [clip(20, 30, 50)]) and len(_merge_passes([clip(0, 10, 50)], [])) == 1


def test_the_shifted_split_has_its_borders_half_a_window_away():
    sents = [{"start": i * 10.0, "end": i * 10.0 + 9, "text": "x"} for i in range(200)]
    plain, shifted = _windows(sents, 480, 60), _windows(sents, 480, 60, shift=0.5)
    assert plain[0][-1]["end"] - plain[0][0]["start"] > 460 and shifted[0][-1]["end"] < 250
    assert {w[0]["start"] for w in plain[1:]}.isdisjoint({w[0]["start"] for w in shifted[1:]})
    assert [s for w in shifted for s in w] and shifted[-1][-1] is sents[-1]


class Reader:
    backend = "fake"
    local = True
    parallel = 2

    def __init__(self):
        self.windows = []

    def describe(self):
        return "fake:model"

    def chat_json(self, system, user, think=False, schema=None):
        if user.startswith("TRANSCRIPT:"):
            self.windows.append(user)
            first = float(re.search(r"\[(\d+\.\d+)-", user).group(1))
            return {"clips": [{"start": first, "end": first + 12.0, "score": 70, "hook": "h", "hook_type": "question",
                               "title": "T", "description": "d", "hashtags": [], "risks": [], "reason": "r"}]}
        return {}


def talk(seconds):
    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
             for i, w in enumerate(("We", "start", "the", "heist", "now.") * int(seconds / 2.5))]
    return {"segments": [{"words": words}], "language": "en", "duration": float(seconds)}


def pick(model, **kwargs):
    return find_highlights(talk(400), model, max_clips=2, min_len=10, max_len=30, window_sec=80, overlap_sec=10,
                           title="Heist", **kwargs)


def test_two_splits_read_two_times_the_windows_and_one_split_the_old_number(tmp_path, monkeypatch):
    one, two = Reader(), Reader()
    pick(one, splits=1, borders=False)
    pick(two, splits=2, borders=False)
    assert len(one.windows) >= 5 and len(two.windows) > len(one.windows) + 3
    assert len(set(two.windows)) == len(two.windows)
    monkeypatch.setenv("CLIPPY_PICK_SPLITS", "1")
    env = Reader()
    pick(env, borders=False)
    assert len(env.windows) == len(one.windows)
    monkeypatch.setenv("CLIPPY_PICK_SPLITS", "many")
    assert highlights.window_splits() == highlights.WINDOW_SPLITS


def test_a_transcript_of_one_window_is_read_once_and_the_splits_are_cached(tmp_path):
    single = Reader()
    find_highlights(talk(60), single, max_clips=1, min_len=10, max_len=30, window_sec=480, title="Heist", splits=2)
    assert len(single.windows) == 1
    cache = PickCache(tmp_path, "vid")
    pick(Reader(), cache=cache, borders=False)
    again = Reader()
    pick(again, cache=cache, borders=False)
    assert not again.windows


def test_the_eval_counts_the_topic_and_group_calls_as_steps_of_their_own():
    from clippy.evaluation import STEPS, step_of
    from clippy.topics import TOPICS_SCHEMA
    assert step_of("x", TOPICS_SCHEMA) == "topics" and step_of("x", GROUP_SCHEMA) == "compare"
    assert {"topics", "compare"} <= set(STEPS)


def test_the_pool_takes_the_best_of_each_topic_first():
    from clippy.topics import Topic, Topics
    found = Topics([Topic(0.0, 100.0, "a"), Topic(100.0, 200.0, "b")])
    cands = [Clip(10, 30, 99), Clip(40, 60, 98), Clip(70, 90, 97), Clip(110, 130, 50)]
    assert [c.score for c in highlights._pool(cands, 2, found)] == [99, 50]
    assert [c.score for c in highlights._pool(cands, 3, None)] == [99, 98, 97]
    assert [c.score for c in highlights._pool(cands, 4, found)] == [99, 50, 98, 97]


def test_the_group_comparisons_reason_only_when_everything_does(monkeypatch):
    from clippy import llm
    for mode, expected in (("rerank", False), ("windows", False), ("all", True), ("off", False)):
        monkeypatch.setenv("CLIPPY_LLM_THINK", mode)
        assert llm.thinks("compare") is expected

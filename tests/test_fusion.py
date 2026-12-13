import numpy as np
import pytest

from clippy import fusion, pipeline
from clippy.acoustics import Acoustics
from clippy.audio import HOP, envelope_db
from clippy.blocks import build_blocks
from clippy.fusion import Gate, FusedCandidate, dramatic_order, fuse, gate, length_class
from clippy.highlights import Clip, sentences
from clippy.signals import Signals
from clippy.storage import Storage
from clippy.tools import ClippyError

SR = 16000
STORY = ["I was walking home late last night.", "It was raining very hard that evening.",
         "Then I saw a small lost dog.", "The dog followed me all the way home.", "Now we are best friends forever."]


def transcript(lines: list[tuple[str, float]], step: float = 0.4, inside: float = 0.1) -> list[dict]:
    words, t = [], 0.0
    for text, pause in lines:
        t += pause
        for w in text.split():
            words.append({"word": w, "start": round(t, 3), "end": round(t + step, 3)})
            t += step + inside
    return words


LINES = ([(s, 0.4) for s in STORY] + [("Money is a different subject altogether.", 3.5),
                                       ("We talked about it and then the", 3.5)])
WORDS = transcript(LINES)
BLOCKS = build_blocks(WORDS)
LEANING = build_blocks(transcript([(s, 0.4) for s in STORY] + [("And that is why it matters.", 3.5)]))


def clip(block, score=80.0, start=None, end=None, risks=()):
    return Clip(block.start if start is None else start, block.end if end is None else end, score, risks=list(risks))


def test_the_blocks_of_the_fixture_are_a_story_a_line_and_an_open_ending():
    assert [(b.sentences, b.closed, b.depends_on_previous) for b in BLOCKS] == [
        ((0, 4), True, False), ((5, 5), True, False), ((6, 6), False, False)]
    assert [(b.sentences, b.closed, b.depends_on_previous) for b in LEANING] == [((0, 4), False, False),
                                                                                  ((5, 5), True, True)]


def test_a_story_with_its_payoff_scores_above_one_cut_before_the_payoff():
    story = BLOCKS[0]
    whole, cut = fuse([clip(story), clip(story, end=story.arc.punchline_at - 1.0)], BLOCKS)
    assert whole.semantic == 1.0 and "arc_payoff" in whole.reasons and "closed_end" in whole.reasons
    assert cut.semantic < whole.semantic and "cut_before_payoff" in cut.risks
    assert whole.fused > cut.fused
    assert whole.block_ids == (0,) and whole.role == "standalone" and whole.gate.passed


def test_the_fused_score_is_the_weighted_sum_less_a_step_for_every_new_risk():
    story = BLOCKS[0]
    clean, cut = fuse([clip(story, score=60.0), clip(story, score=60.0, end=story.arc.punchline_at - 1.0)], BLOCKS)
    w = fusion.WEIGHTS
    assert clean.llm_score == 0.6 and clean.acoustic == fusion.NEUTRAL
    assert clean.fused == round(w["semantic"] * clean.semantic + w["acoustic"] * clean.acoustic + w["llm"] * 0.6, 3)
    expected = w["semantic"] * cut.semantic + w["acoustic"] * cut.acoustic + w["llm"] * 0.6 - fusion.RISK_STEP
    assert cut.fused == round(expected, 3)


def test_the_llms_own_risks_lower_its_score_and_are_not_charged_twice():
    story = BLOCKS[0]
    plain, risky = fuse([clip(story), clip(story, risks=["spoiler"])], BLOCKS)
    assert risky.llm_score == 0.7 and risky.risks == ("spoiler",) and plain.fused - risky.fused < 0.05


def test_a_line_that_leans_on_the_one_before_fails_as_a_standalone_but_not_as_a_montage_element():
    line = LEANING[1]
    alone, = fuse([clip(line)], LEANING)
    assert "needs_context" in alone.risks and alone.gate.failed == ("needs_context",) and not alone.gate.passed
    part, = fuse([clip(line)], LEANING, role="montage_element")
    assert part.gate.passed and part.role == "montage_element"


def test_an_unfinished_ending_fails_the_gate_even_with_a_good_score():
    ending, = fuse([clip(BLOCKS[2], score=95.0)], BLOCKS)
    assert "open_end" in ending.risks and "open_end" in ending.gate.failed


def test_a_clip_over_no_block_is_neutral():
    nothing, = fuse([Clip(900.0, 930.0, 70.0)], BLOCKS)
    assert nothing.block_ids == () and nothing.semantic == fusion.NEUTRAL and nothing.reasons == ("no_block",)


def test_the_threshold_decides_the_fused_part_of_the_gate():
    story = BLOCKS[0]
    low, = fuse([clip(story, score=10.0)], BLOCKS, threshold=0.9)
    assert low.gate.failed == ("fused_below_threshold",) and low.gate.threshold == 0.9
    high, = fuse([clip(story, score=10.0)], BLOCKS, threshold=0.3)
    assert high.gate.passed


def test_lengths_are_classed_quick_story_or_custom():
    assert [length_class(x) for x in (14.9, 15.0, 25.0, 25.1, 39.9, 40.0, 55.0, 55.1)] == [
        "custom", "quick", "quick", "custom", "custom", "story", "story", "custom"]


def sound_of(words, reaction_at=None):
    end = words[-1]["end"] + 3.0
    samples = np.full(int(SR * end), 0.0005, np.float32)
    rng = np.random.default_rng(11)
    for w in words:
        a, b = int(SR * w["start"]), int(SR * w["end"])
        samples[a:b] = rng.normal(0.0, 0.2, b - a)
    laughter = [0.0] * int(end / 0.5 + 1)
    if reaction_at is not None:
        laughter[int(reaction_at / 0.5)] = 0.9
    return Acoustics(envelope_db(samples, SR, HOP), HOP, 0.0, Signals(hop=0.5, laughter=laughter), words)


def test_a_reaction_at_the_end_lifts_the_acoustic_score_and_names_the_slot():
    story = BLOCKS[0]
    plain = fuse([clip(story)], BLOCKS, sound_of(WORDS))[0]
    laughed = fuse([clip(story)], BLOCKS, sound_of(WORDS, story.end - 1.0))[0]
    assert "reaction_lands" in laughed.reasons and "reaction_lands" not in plain.reasons
    assert laughed.acoustic > plain.acoustic and laughed.fused > plain.fused
    assert laughed.arc_slot in ("peak", "closer")
    assert fuse([clip(story)], BLOCKS)[0].arc_slot == "opener"
    assert fuse([clip(BLOCKS[2])], BLOCKS)[0].arc_slot == "build"


def candidate(n, fused, slot, start=0.0):
    return FusedCandidate(id=n, start=start, end=start + 20.0, length_class="quick", semantic=0.5, acoustic=0.5,
                          fused=fused, llm_score=0.5, arc_slot=slot, gate=Gate(passed=True, threshold=0.5))


def test_a_montage_opens_on_its_opener_closes_on_its_closer_and_rises_between():
    pool = [candidate(0, 0.9, "peak"), candidate(1, 0.6, "build"), candidate(2, 0.7, "opener"),
            candidate(3, 0.5, "closer"), candidate(4, 0.4, "build"), candidate(5, 0.8, "peak")]
    order = [c.id for c in dramatic_order(pool)]
    assert order == [2, 4, 1, 5, 0, 3]


def test_without_an_opener_or_closer_the_strongest_opens_and_the_second_strongest_closes():
    pool = [candidate(0, 0.5, "build"), candidate(1, 0.9, "peak"), candidate(2, 0.7, "build"),
            candidate(3, 0.3, "build"), candidate(4, 0.8, "peak")]
    assert [c.id for c in dramatic_order(pool)] == [1, 3, 0, 2, 4]


def test_a_short_pool_goes_strongest_first_and_every_candidate_is_kept_once():
    pool = [candidate(0, 0.4, "build"), candidate(1, 0.9, "peak")]
    assert [c.id for c in dramatic_order(pool)] == [1, 0]
    many = [candidate(n, 0.5, "build", start=float(n)) for n in range(6)]
    assert sorted(c.id for c in dramatic_order(many)) == list(range(6))
    assert dramatic_order([]) == []


def test_the_gate_reports_when_no_candidate_reaches_the_threshold():
    story = BLOCKS[0]
    weak = fuse([clip(story, score=5.0), clip(BLOCKS[2], score=5.0)], BLOCKS, threshold=0.95)
    report = gate(weak, 0.95)
    assert not report.passed and report.passing == () and 0 < report.best < 0.95 and report.threshold == 0.95
    fine = gate(fuse([clip(story), clip(BLOCKS[2], score=5.0)], BLOCKS))
    assert fine.passed and fine.passing == (0,)
    assert not gate([]).passed and gate([]).best == 0.0


def test_a_candidate_is_validated():
    with pytest.raises(ValueError):
        FusedCandidate.model_validate({**candidate(0, 0.5, "build").model_dump(), "arc_slot": "middle"})
    with pytest.raises(ValueError):
        FusedCandidate.model_validate({**candidate(0, 0.5, "build").model_dump(), "fused": 1.5})


def test_screen_keeps_what_passes_and_raises_when_nothing_does(monkeypatch):
    story = BLOCKS[0]
    monkeypatch.setattr(fusion, "loudness_db", lambda voice, hop: np.zeros(0))
    good, open_end = clip(story), clip(BLOCKS[2], score=95.0)
    assert fusion.screen([good, open_end], WORDS, None, None) == [good]
    with pytest.raises(ClippyError) as caught:
        fusion.screen([open_end], WORDS, None, None)
    assert caught.value.key == "error.quality_gate" and "needed" in str(caught.value)
    assert "open_end" in caught.value.params["reasons"]
    assert fusion.screen([open_end], [], None, None) == [open_end]
    assert fusion.screen([], WORDS, None, None) == []


def project(monkeypatch, tmp_path, options):
    clips = [Clip(10.0, 40.0, 80.0, hook="a"), Clip(100.0, 130.0, 70.0, hook="b")]
    monkeypatch.setattr(pipeline, "find_highlights", lambda *a, **kw: [Clip(c.start, c.end, c.score, hook=c.hook)
                                                                       for c in clips])
    monkeypatch.setattr(pipeline, "create_llm", lambda *a: type("L", (), {"describe": lambda self: "fake"})())
    proj = pipeline.Project("https://x", options, Storage(tmp_path / "d", tmp_path / "l"))
    proj.transcript, proj.words, proj.title = {"duration": 3300.0}, [{"word": "hi", "start": 0.5, "end": 1.0}], "T"
    return proj


def test_the_default_selection_never_meets_the_quality_gate(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("the gate ran")

    monkeypatch.setattr(fusion, "screen", refuse)
    assert pipeline.Options().quality_gate is False
    picked = project(monkeypatch, tmp_path, pipeline.Options()).select(n=2)
    assert [(c.start, c.end, c.score, c.hook) for c in picked] == [(10.0, 40.0, 80.0, "a"), (100.0, 130.0, 70.0, "b")]
    assert pipeline.Options.from_dict(pipeline.Options().to_dict()).quality_gate is False


def test_with_the_option_on_the_selection_goes_through_the_gate(monkeypatch, tmp_path):
    seen = {}

    def screen(clips, words, voice, reactions, turns=(), chapters=()):
        seen.update(n=len(clips), words=len(words), voice=voice, turns=list(turns), chapters=list(chapters))
        return clips[:1]

    monkeypatch.setattr(fusion, "screen", screen)
    options = pipeline.Options(quality_gate=True)
    assert len(project(monkeypatch, tmp_path, options).select(n=2)) == 1
    assert seen == {"n": 2, "words": 1, "voice": None, "turns": [], "chapters": []}

    def refuse(*args, **kwargs):
        raise ClippyError(key="error.quality_gate", best="0.30", threshold="0.50")

    monkeypatch.setattr(fusion, "screen", refuse)
    with pytest.raises(ClippyError) as caught:
        project(monkeypatch, tmp_path, options).select(n=2)
    assert caught.value.key == "error.quality_gate"


OTHER = ["We moved to the coast two years ago.", "The first winter there was very quiet.", "Then the neighbours came by.",
         "They brought bread and a lot of advice.", "Now the house feels like a home."]
TWO_TALKS = transcript([(s, 0.4) for s in STORY] + [(s, 12.0 if n == 0 else 0.4) for n, s in enumerate(OTHER)])
TWO_BLOCKS = build_blocks(TWO_TALKS)
SECOND = TWO_BLOCKS[1].start


def test_a_clip_that_joins_the_end_of_one_talk_and_the_start_of_another_spans_topics():
    assert [b.sentences for b in TWO_BLOCKS] == [(0, 4), (5, 9)]
    joined = clip(TWO_BLOCKS[0], start=TWO_BLOCKS[0].start + 5.0, end=SECOND + 9.0)
    assert [b.id for b, _ in fusion._covered(TWO_BLOCKS, joined.start, joined.end)] == [0]
    inside, = fuse([clip(TWO_BLOCKS[0])], TWO_BLOCKS)
    assert inside.semantic == 1.0 and inside.gate.passed
    seen, = fuse([joined], TWO_BLOCKS, words=TWO_TALKS)
    assert seen.semantic == round(1.0 - fusion.SPAN_COST, 3) and "spans_topics" in seen.risks
    assert seen.gate.failed == ("spans_topics",) and seen.fused < inside.fused
    assert fuse([joined], TWO_BLOCKS)[0] == seen
    part, = fuse([joined], TWO_BLOCKS, role="montage_element", words=TWO_TALKS)
    assert "spans_topics" in part.risks and part.gate.passed


def test_a_clip_inside_one_block_scores_the_same_with_or_without_the_transcript():
    story = TWO_BLOCKS[0]
    plain, = fuse([clip(story)], TWO_BLOCKS)
    seen, = fuse([clip(story)], TWO_BLOCKS, words=TWO_TALKS, chapters=[{"start_time": 900.0}])
    assert seen == plain and "spans_topics" not in seen.risks and seen.gate.passed


def test_an_ordinary_pause_or_a_sliver_of_the_other_talk_is_no_jump():
    shorter = transcript([(s, 0.4) for s in STORY] + [(s, 3.0 if n == 0 else 0.4) for n, s in enumerate(OTHER)])
    blocks = build_blocks(shorter)
    both = Clip(blocks[0].start, blocks[1].end, 80.0)
    assert "spans_topics" not in fuse([both], blocks, words=shorter)[0].risks
    brief = Clip(TWO_BLOCKS[0].start, SECOND + 2.0, 80.0)
    assert "spans_topics" not in fuse([brief], TWO_BLOCKS, words=TWO_TALKS)[0].risks


def test_a_clip_across_several_jumps_loses_no_more_than_the_cap():
    words = transcript([(s, 0.4 if n == 0 else 12.0) for n, s in enumerate(STORY + OTHER + STORY)])
    blocks = build_blocks(words)
    wide, = fuse([Clip(words[0]["start"] + 1.0, words[-1]["end"] - 1.0, 80.0)], blocks, words=words)
    assert wide.risks.count("spans_topics") == 1 and wide.semantic >= 0.0 and not wide.gate.passed


def test_a_chapter_start_inside_the_clip_is_a_jump_and_one_at_its_edge_is_not():
    story = BLOCKS[0]
    chapter = (story.start + story.end) / 2
    inside, = fuse([clip(story)], BLOCKS, chapters=[{"start_time": chapter}, {"title": "no time"}])
    assert "spans_topics" in inside.risks and "spans_topics" in inside.gate.failed
    edge, = fuse([clip(story)], BLOCKS, chapters=[{"start_time": story.start + 1.0}, {"start_time": 0}])
    assert "spans_topics" not in edge.risks


def test_a_change_of_all_the_voices_between_blocks_is_a_jump():
    words = transcript([(s, 0.4) for s in STORY] + [(s, 3.5 if n == 0 else 0.4) for n, s in enumerate(OTHER)])
    sents = sentences(words)
    for k, s in enumerate(sents):
        s["speaker"] = "a" if k < 5 else "b"
    blocks = build_blocks(words, sents)
    assert [b.speakers for b in blocks] == [("a",), ("b",)]
    both = Clip(blocks[0].start, blocks[1].end, 80.0)
    assert "spans_topics" in fuse([both], blocks)[0].risks
    for s in sents[5:]:
        s["speaker"] = "a"
    same = build_blocks(words, sents)
    assert "spans_topics" not in fuse([Clip(same[0].start, same[1].end, 80.0)], same)[0].risks


def test_candidates_hand_the_speakers_and_chapters_to_the_judgement():
    story = BLOCKS[0]
    found = fusion.candidates([clip(story)], WORDS, None, None, chapters=[{"start_time": (story.start + story.end) / 2}])
    assert "spans_topics" in found[0].risks
    turns = ["a"] * 5 + ["b", "c"]
    assert fusion.candidates([clip(story)], WORDS, None, None, turns=turns)[0].block_ids == (0,)

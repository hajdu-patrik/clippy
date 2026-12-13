import pytest
from pydantic import ValidationError

from clippy import blocks
from clippy.blocks import BLOCKS_SCHEMA, Arc, ContextBlock, build_blocks, label_blocks
from clippy.highlights import PickCache, sentences
from clippy.tools import ClippyError

ANECDOTE = ["I was walking home last night.", "It was raining very hard.", "Then I saw a small dog.",
            "The dog followed me all the way.", "We ended up as best friends."]


def transcript(lines: list[tuple[str, float]], step: float = 0.4, inside: float = 0.1) -> list[dict]:
    """Words of the given sentences; each line has the pause that comes before it."""
    words, t = [], 0.0
    for text, pause in lines:
        t += pause
        for w in text.split():
            words.append({"word": w, "start": round(t, 3), "end": round(t + step, 3)})
            t += step + inside
    return words


def spans(found):
    return [(b.sentences, b.word_first, b.word_last) for b in found]


def test_a_five_sentence_anecdote_is_one_block_and_a_long_pause_starts_the_next():
    words = transcript([(s, 0.4) for s in ANECDOTE] + [("Anyway, new topic now.", 2.5), ("It is about money.", 0.4)])
    found = build_blocks(words)
    assert [b.sentences for b in found] == [(0, 4), (5, 6)]
    first = found[0]
    assert first.word_first == 0 and first.word_last == sum(len(s.split()) for s in ANECDOTE) - 1
    assert first.closed and first.closedness == 1.0 and not first.depends_on_previous
    assert first.arc.kind == "story" and first.arc.punchline_at > first.arc.setup_end
    assert first.source == "rule" and first.tone == "neutral" and first.topic == ""
    assert [b.id for b in found] == [0, 1]


def test_a_sentence_that_starts_with_a_connector_depends_on_the_previous_one():
    lines = [(s, 0.4) for s in ANECDOTE[:3]] + [("And then he left the room.", 3.5)]
    found = build_blocks(transcript(lines))
    assert [b.sentences for b in found] == [(0, 2), (3, 3)]
    assert found[1].depends_on_previous and not found[0].depends_on_previous
    assert found[1].standalone < found[0].standalone
    for pause in (0.4, 2.5):
        assert len(build_blocks(transcript(lines[:3] + [("And then he left the room.", pause)]))) == 1


def test_a_carried_sentence_after_a_colon_stays_with_it_over_a_longer_pause():
    lines = [("He said one thing:", 0.4), ("never trust a quiet dog.", 2.0)]
    assert len(build_blocks(transcript(lines))) == 1


def test_a_speaker_change_splits_unless_a_question_is_answered():
    words = transcript([("We met in Paris last spring.", 0.4), ("Why did you go there?", 0.4),
                        ("I went for work and stayed.", 0.4)])
    sents = sentences(words)
    for s, who in zip(sents, ("a", "a", "b")):
        s["speaker"] = who
    assert [b.sentences for b in build_blocks(words, sents)] == [(0, 2)]
    for s, who in zip(sents, ("a", "b", "b")):
        s["speaker"] = who
    assert [b.sentences for b in build_blocks(words, sents)] == [(0, 0), (1, 2)]


def test_a_question_and_its_answer_make_a_qa_arc():
    words = transcript([("Why did you go there?", 0.4), ("I went for work.", 0.4)])
    found = build_blocks(words)
    assert len(found) == 1 and found[0].arc.kind == "qa" and found[0].arc.setup_end < found[0].arc.punchline_at


def test_an_answer_that_starts_over_the_question_still_makes_an_arc():
    words = transcript([("Why did you go there?", 0.4), ("I went for work.", 0.4)])
    sents = sentences(words)
    sents[1]["start"] = sents[0]["end"] - 0.3
    found = build_blocks(words, sents)
    assert found[0].arc.kind == "qa" and found[0].arc.punchline_at == found[0].arc.setup_end


def test_a_very_long_run_of_sentences_is_cut_into_blocks():
    words = transcript([("We keep on talking about the same thing here today.", 0.3) for _ in range(40)])
    found = build_blocks(words)
    assert len(found) > 1 and all(b.duration < blocks.MAX_BLOCK + 12 for b in found)
    assert "split_long" in found[1].issues
    assert [x.word_first for x in found[1:]] == [x.word_last + 1 for x in found[:-1]]


def test_an_unfinished_ending_is_an_open_block():
    words = transcript([("We talked about it and then the", 0.4)])
    found = build_blocks(words)[0]
    assert not found.closed and found.closedness < blocks.CLOSED_AT and "hanging_end" in found.issues


def test_laughing_words_make_a_funny_block_and_an_empty_transcript_no_blocks():
    found = build_blocks(transcript([("Haha that was so funny.", 0.4)]))
    assert found[0].tone == "funny"
    assert build_blocks([]) == []


class Namer:
    backend = "fake"
    local = True
    parallel = 1

    def __init__(self, reply=None, fail=False):
        self.reply, self.fail, self.asked = reply, fail, []

    def describe(self):
        return "fake:model"

    def chat_json(self, system, user, think=False, schema=None):
        assert schema is BLOCKS_SCHEMA and user.startswith("BLOCKS:")
        self.asked.append(user)
        if self.fail:
            raise ClippyError(key="error.llm")
        return self.reply(user) if callable(self.reply) else self.reply


def two_blocks():
    words = transcript([(s, 0.4) for s in ANECDOTE] + [("Anyway, new topic now.", 2.5), ("It is about money.", 0.4)])
    return words, build_blocks(words)


def label(block_id, **arc):
    return {"id": block_id, "topic": "a dog on the road", "tone": "reflective",
            "arc": {"kind": "story", "setup_end": None, "punchline_at": None, **arc}}


def test_a_valid_reply_labels_topic_tone_and_arc():
    words, found = two_blocks()
    first = found[0]
    reply = {"blocks": [label(0, setup_end=first.start + 3, punchline_at=first.end - 2),
                        {"id": 1, "topic": "money talk", "tone": "serious", "arc": {"kind": "claim"}}]}
    model = Namer(reply)
    labelled = label_blocks(model, found, words, "English")
    assert [b.source for b in labelled] == ["llm", "llm"]
    assert labelled[0].topic == "a dog on the road" and labelled[0].tone == "reflective"
    assert labelled[0].arc.kind == "story" and labelled[1].arc.kind == "claim"
    assert labelled[0].standalone == first.standalone and labelled[0].word_last == first.word_last
    assert len(model.asked) == 1 and "id=0" in model.asked[0] and "id=1" in model.asked[0]


def test_labels_come_from_the_cache_the_second_time(tmp_path):
    words, found = two_blocks()
    reply = {"blocks": [label(0), {"id": 1, "topic": "money talk", "tone": "serious", "arc": {"kind": "claim"}}]}
    cache, model = PickCache(tmp_path, "video"), Namer(reply)
    first = label_blocks(model, found, words, "English", cache)
    again = label_blocks(model, found, words, "English", cache)
    assert first == again and len(model.asked) == 1 and first[0].source == "llm"


@pytest.mark.parametrize("reply", [
    {"blocks": [{"id": 0, "topic": "x", "tone": "angry", "arc": {"kind": "story"}}]},
    {"blocks": [{"id": 0, "topic": "x", "tone": "funny", "arc": {"kind": "saga"}}]},
    {"blocks": [{"id": 0, "topic": "", "tone": "funny", "arc": {"kind": "story"}}]},
    {"blocks": [{"id": 0, "topic": "x", "tone": "funny"}]},
    {"blocks": [{"id": 9, "topic": "x", "tone": "funny", "arc": {"kind": "story"}}]},
    {"blocks": [label(0), label(0)]},
    {"blocks": [label(0, setup_end=999.0)]},
    {"blocks": [label(0, setup_end=6.0, punchline_at=3.0)]},
    {"blocks": []},
    {"topics": []},
    ["not", "an", "object"],
])
def test_a_reply_that_fails_the_schema_is_dropped_and_the_rule_labels_stay(reply):
    words, found = two_blocks()
    assert label_blocks(Namer(reply), found, words, "English") == found


def test_a_failing_or_missing_model_leaves_the_rule_labels():
    words, found = two_blocks()
    assert label_blocks(Namer(fail=True), found, words, "English") == found
    assert label_blocks(None, found, words, "English") == found
    none = Namer({"blocks": [label(0)]})
    none.backend = "none"
    assert label_blocks(none, found, words, "English") == found and not none.asked


def test_one_bad_batch_does_not_cost_the_good_ones():
    words = transcript([(f"This is sentence number {n} of the talk.", 2.5) for n in range(blocks.BATCH + 3)])
    found = build_blocks(words)
    assert len(found) == blocks.BATCH + 3

    def reply(user):
        ids = [int(x.split("[")[0]) for x in user.split("id=")[1:]]
        if ids[0] == 0:
            return {"blocks": [{"id": i, "topic": "x", "tone": "angry", "arc": {"kind": "none"}} for i in ids]}
        return {"blocks": [{"id": i, "topic": "x", "tone": "funny", "arc": {"kind": "none"}} for i in ids]}

    labelled = label_blocks(Namer(reply), found, words, "English")
    assert [b.source for b in labelled] == ["rule"] * blocks.BATCH + ["llm"] * 3


def test_a_block_is_validated():
    _, found = two_blocks()
    good = found[0].model_dump()
    assert ContextBlock.model_validate(good) == found[0]
    with pytest.raises(ValidationError):
        ContextBlock.model_validate({**good, "closedness": 1.5})
    with pytest.raises(ValidationError):
        ContextBlock.model_validate({**good, "end": good["start"]})
    with pytest.raises(ValidationError):
        ContextBlock.model_validate({**good, "source": "guess"})
    with pytest.raises(ValidationError):
        Arc(kind="story", setup_end=5.0, punchline_at=2.0)

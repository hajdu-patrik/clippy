import re

from clippy import highlights, topics
from clippy.boundaries import Boundaries
from clippy.highlights import Clip, PickCache, sentences
from clippy.topics import TOPICS_SCHEMA, Topic, Topics, find_topics

SENTENCE = ("We", "talk", "about", "the", "show.")


def talk(seconds):
    return [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
            for i, w in enumerate(SENTENCE * int(seconds / 2.5))]


def sents_of(seconds):
    return sentences(talk(seconds))


class Reader:
    """A model that finds a new topic at the given seconds, in whichever window it is asked about."""

    backend = "fake"
    local = True
    parallel = 1

    def __init__(self, borders, fail=False):
        self.borders, self.fail, self.calls = borders, fail, []

    def describe(self):
        return "fake:model"

    def chat_json(self, system, user, think=False, schema=None):
        assert schema is TOPICS_SCHEMA and user.startswith("SENTENCES:")
        self.calls.append(user)
        if self.fail:
            raise topics.ClippyError(key="error.llm")
        lines = [(int(m[1]), float(m[2]) * 60 + float(m[3])) for m in re.finditer(r"^\[(\d+)\] (\d+):(\d+\.\d+)", user,
                                                                                    re.M)]
        found = [{"first": lines[0][0], "label": "start"}]
        found += [{"first": i, "label": f"at {int(t)}"} for i, t in lines[1:]
                  if any(abs(t - b) < 1.3 for b in self.borders)]
        return {"topics": found}


def test_every_sentence_belongs_to_exactly_one_window_to_answer_for():
    sents = sents_of(3000)
    wins = topics._windows(sents)
    assert len(wins) > 2 and wins[0][2] == 0 and wins[-1][3] == len(sents)
    assert all(a[3] == b[2] for a, b in zip(wins, wins[1:]))
    assert all(i0 <= own <= own_end <= i1 for i0, i1, own, own_end in wins)
    assert all(b[0] < a[3] for a, b in zip(wins, wins[1:]))


def test_borders_come_from_the_window_that_owns_them_even_when_the_windows_overlap():
    sents = sents_of(2000)
    reader = Reader([300, 600, 900, 1200, 1500, 1800])
    found = find_topics(reader, sents, "Show", "English")
    assert len(reader.calls) > 2
    assert [round(b / 300) for b in [t.start for t in found.items[1:]]] == [1, 2, 3, 4, 5, 6]
    assert found.items[0].start == 0.0 and found.items[-1].end == sents[-1]["end"]
    assert all(a.end == b.start for a, b in zip(found.items, found.items[1:]))


def test_a_topic_under_a_minute_joins_a_neighbour_and_one_over_eight_minutes_is_cut():
    sents = sents_of(1500)
    found = find_topics(Reader([200, 220, 230, 1000]), sents, "Show", "English")
    lengths = [t.end - t.start for t in found.items]
    assert min(lengths) >= topics.MIN_TOPIC and max(lengths) <= topics.MAX_TOPIC
    assert len(found.items) == 5 and 1000 in [round(b) for b in [t.start for t in found.items[1:]]]
    whole = find_topics(Reader([]), sents, "Show", "English")
    assert max(t.end - t.start for t in whole.items) <= topics.MAX_TOPIC and len(whole.items) >= 3
    assert all(round(b) in {sents[i]["start"] and round(sents[i]["start"]) for i in range(len(sents))}
               for b in [t.start for t in whole.items[1:]])


def test_the_answers_are_cached_and_a_short_video_or_a_failing_model_has_no_topics(tmp_path):
    sents, cache = sents_of(1500), PickCache(tmp_path, "vid")
    first = Reader([500])
    made = find_topics(first, sents, "Show", "English", cache)
    again = Reader([500])
    found = find_topics(again, sents, "Show", "English", cache)
    assert first.calls and not again.calls and found.items == made.items and len(found) >= 2
    assert not find_topics(Reader([100]), sents_of(200), "Show", "English")
    assert not find_topics(Reader([], fail=True), sents, "Show", "English")


def test_a_clip_across_a_border_keeps_the_side_with_most_of_it_and_ends_on_a_whole_sentence():
    words = talk(300)
    bounds, found = Boundaries(words), Topics([Topic(0.0, 100.0, "a"), Topic(100.0, 300.0, "b")])
    clip = Clip(80.0, 125.0, 80)
    kept = found.confine(clip, bounds, 10, 40)
    assert kept is clip and clip.start >= 99.9 and 110.0 < clip.end <= 125.0
    assert bounds.opens[bounds.index_at_start(clip.start)] and not found.crosses(clip.start, clip.end)
    before = Clip(60.0, 105.0, 80)
    assert found.confine(before, bounds, 10, 60) is before and 59.0 <= before.start and before.end <= 100.1
    assert found.label_of(60.0, 105.0) == "a" and found.label_of(90.0, 140.0) == "b"


def test_a_side_that_is_too_short_grows_inside_its_topic_and_a_clip_that_cannot_fit_goes():
    words = talk(300)
    bounds, found = Boundaries(words), Topics([Topic(0.0, 100.0, "a"), Topic(100.0, 300.0, "b")])
    clip = Clip(90.0, 112.0, 80)
    assert found.confine(clip, bounds, 25, 60) is clip
    assert clip.start >= 99.9 and clip.end - clip.start >= 25
    tiny = Topics([Topic(0.0, 30.0, "a"), Topic(30.0, 60.0, "b"), Topic(60.0, 300.0, "c")])
    assert tiny.confine(Clip(20.0, 70.0, 80), bounds, 400, 500) is None
    assert Topics().confine(Clip(20.0, 70.0, 80), bounds, 10, 40).end == 70.0


def test_a_little_over_a_border_is_not_a_crossing():
    found = Topics([Topic(0.0, 100.0, "a"), Topic(100.0, 300.0, "b")])
    assert not found.crosses(60.0, 100.6) and found.crosses(60.0, 102.5) and not found.crosses(110.0, 150.0)


def test_candidates_stay_inside_their_topic_and_their_topic_reaches_the_comparison():
    words = talk(400)
    found = Topics([Topic(0.0, 200.0, "the first subject"), Topic(200.0, 400.0, "the second subject")])
    raw = [Clip(170.0, 230.0, 90, hook="a"), Clip(300.0, 330.0, 60, hook="b")]
    plain = highlights._fresh(raw, words, 10, 60, [])
    kept = highlights._fresh(raw, words, 10, 60, [], topics=found)
    assert any(c.start < 200.0 < c.end for c in plain)
    assert kept and not any(found.crosses(c.start, c.end) for c in kept)

    class Judge:
        def __init__(self):
            self.prompts = []

        def describe(self):
            return "fake"

        def chat_json(self, system, user, think=False, schema=None):
            self.prompts.append(user)
            return {}

    judge, cands = Judge(), [Clip(10.0 * i, 10.0 * i + 8, 50 + i, hook=f"h{i}") for i in range(20)]
    highlights._rerank(judge, cands, words, 3, "t", "English", "English", topics=found)
    assert any("topic: the first subject" in p for p in judge.prompts)

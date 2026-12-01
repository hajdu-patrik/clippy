import pytest

from clippy import highlights
from clippy.highlights import Clip, find_highlights, host_of


def said(who, n, questions, start=0.0):
    return [{"start": start + 2 * i, "end": start + 2 * i + 2, "speaker": who,
             "text": "Miért?" if i < questions else "Ezért."} for i in range(n)]


@pytest.mark.parametrize("voices, host", [
    ({"A": (453, 29), "B": (246, 68)}, "B"),
    ({"A": (311, 18), "B": (300, 96)}, "B"),
    ({"A": (220, 14), "B": (196, 64), "C": (110, 3)}, "B"),
    ({"A": (43, 22), "B": (51, 7), "C": (16, 2)}, "A"),
    ({"A": (100, 30), "B": (100, 20)}, ""),
    ({"A": (100, 15), "B": (100, 2)}, ""),
    ({"A": (20, 9), "B": (100, 2)}, ""),
    ({"A": (100, 40)}, ""),
    ({"": (100, 40), "A": (50, 2)}, ""),
    ({}, ""),
])
def test_the_host_is_the_one_who_clearly_asks_the_most(voices, host):
    assert host_of([s for who, (n, questions) in voices.items() for s in said(who, n, questions)]) == host


def test_how_much_of_a_clip_the_host_speaks():
    sents = said("B", 7, 0) + said("A", 3, 0, start=14.0)
    assert highlights._mostly("B", Clip(0.0, 20.0, 1), sents)
    assert not highlights._mostly("B", Clip(1.0, 20.0, 1), sents)
    assert not highlights._mostly("", Clip(0.0, 20.0, 1), sents)
    assert not highlights._mostly("B", Clip(50.0, 60.0, 1), sents)


class Picker:
    backend, parallel = "ollama", 1

    def __init__(self, spans):
        self.spans = spans

    def describe(self):
        return "picker"

    def chat_json(self, system, user, think=False, schema=None):
        if schema is highlights.CLIPS_SCHEMA:
            return {"clips": [{"start": a, "end": b, "score": score, "title": "t", "description": "d"}
                              for a, b, score in self.spans]}
        return {"clips": []}


def interview():
    """Twelve short questions, then the host talks for 24 s, the guest for 24 s and the guest for 8 s."""
    lines = [("B", "Miért volt ez jó?")] * 12 + [("B", "Szerintem ez egy nagyon jó este volt.")] * 6
    lines += [("A", "Nekünk az a régi koncert volt fontos.")] * 6 + [("A", "Ott sírtam először igazán a színpadon.")] * 2
    words, marks, t = [], [], 0.0
    for who, text in lines:
        start = t
        for word in text.split():
            words.append({"word": word, "start": round(t, 2), "end": round(t + 0.5, 2), "p": 1.0})
            t += 4.0 / len(text.split()) - 0.15
        t += 0.9
        marks.append((who, start, words[-1]["end"]))
    return words, marks


def pick(n, speakers=True, min_len=20):
    words, marks = interview()
    host, guest, short = (12, 17), (18, 23), (24, 25)
    spans = [(marks[a][1], marks[b][2], score) for (a, b), score in ((host, 95), (short, 90), (guest, 60))]
    transcript = {"language": "hu", "segments": [{"words": words}], "duration": words[-1]["end"]}
    turns = (lambda sents: [who for who, _, _ in marks]) if speakers else None
    clips = find_highlights(transcript, Picker(spans), max_clips=n, min_len=min_len, max_len=30, speakers=turns)
    return spans, clips


def test_a_clip_of_mostly_the_host_is_only_picked_when_nothing_better_is_left():
    (host, _, guest), clips = pick(1)
    assert abs(clips[0].start - guest[0]) < 1.0


def test_next_to_each_other_the_answer_stays_and_not_the_hosts_part():
    (_, _, guest), clips = pick(2)
    assert any(abs(c.start - guest[0]) < 1.0 for c in clips)
    host, answer = Clip(0.0, 24.0, 95), Clip(24.5, 48.0, 60)
    assert highlights.join_touching([host, answer], 30) == [host]
    assert highlights.join_touching([host, answer], 30, lambda c: c is host) == [answer]
    [joined] = highlights.join_touching([Clip(0.0, 9.0, 95), Clip(9.5, 18.0, 60)], 30, lambda c: c.score == 95)
    assert (joined.start, joined.end, joined.score) == (0.0, 18.0, 60)


def test_without_speakers_the_score_alone_decides():
    (host, _, _), clips = pick(1, speakers=False)
    assert abs(clips[0].start - host[0]) < 1.0


def short_and_long(min_len):
    lines = ["Ez az este lett a legszebb emlékünk."] * 4
    words, starts, t = [], [], 0.0
    for text in [*lines, *["Aztán jött a következő nagy koncertünk."] * 6]:
        starts.append(t)
        for word in text.split():
            words.append({"word": word, "start": round(t, 2), "end": round(t + 0.45, 2), "p": 1.0})
            t += 0.5
        t += 1.2
        if len(starts) == 4:
            t += 90.0
    ends = [w["end"] for w in words if w["word"].endswith(".")]
    spans = [(starts[0], ends[3], 95), (starts[4], ends[9], 60)]
    transcript = {"language": "hu", "segments": [{"words": words}], "duration": words[-1]["end"]}
    return spans, find_highlights(transcript, Picker(spans), max_clips=1, min_len=min_len, max_len=40)


def test_a_clip_under_the_minimum_length_comes_last():
    (short, long), [clip] = short_and_long(20)
    assert 12 <= short[1] - short[0] < 19 and long[1] - long[0] > 20
    assert abs(clip.start - long[0]) < 1.0 and clip.duration >= 20


def test_a_clip_that_is_long_enough_keeps_its_place():
    (short, _), [clip] = short_and_long(12)
    assert abs(clip.start - short[0]) < 1.0

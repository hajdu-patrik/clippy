import dataclasses

from clippy.boundaries import COMPLETE_SENTENCE, END_OVERFLOW, OPEN_SENTENCE, Boundaries, ceiling, end_time, room
from clippy.highlights import Clip, _check_starts, _snap


def speech(text: str, start: float = 0.0, step: float = 0.5, pause_after: dict | None = None) -> list[dict]:
    """Words of `text`, one every `step` seconds; pause_after {index: seconds} inserts silences."""
    words, t = [], start
    for i, word in enumerate(text.split()):
        words.append({"word": word, "start": round(t, 3), "end": round(t + step * 0.8, 3)})
        t += step + (pause_after or {}).get(i, 0.0)
    return words


def ending(clip: Clip, words: list[dict]) -> tuple[str, str]:
    inside = [w["word"] for w in words if clip.start - 0.01 <= w["start"] <= clip.end]
    after = [w["word"] for w in words if w["start"] > clip.end]
    return " ".join(inside[-3:]), (after[0] if after else "")


GTA = ("Tropical storms are confirmed. The map floods during heists. Honestly, that might be the most GTA sentence "
       "in this whole video. Here is the rest of the rumor. ") * 3


def test_a_short_pick_runs_on_to_the_end_of_its_sentence_not_to_the_minimum():
    words = speech(GTA)
    cut = next(w for w in words if w["word"] == "might")
    clip = _snap(Clip(0.0, cut["end"], 50), words, min_len=8, max_len=40)
    assert ending(clip, words)[0].endswith("whole video.")
    assert clip.end - clip.start > 8


def test_questions_get_their_answer_and_connectors_carry_the_thought():
    words = speech("Why did he quit? Because the money was gone. And then he moved abroad. New topic starts here.")
    bounds = Boundaries(words)
    level = {w["word"]: bounds.level[i] for i, w in enumerate(words)}
    assert level["quit?"] == OPEN_SENTENCE and level["gone."] == OPEN_SENTENCE
    assert level["abroad."] == COMPLETE_SENTENCE
    clip = _snap(Clip(0.0, words[3]["end"], 50), words, min_len=1, max_len=20)
    assert ending(clip, words)[0].endswith("moved abroad.")
    hu = speech("Ez a legjobb rész. De ezt senki nem tudja. Másik téma jön.")
    assert ending(_snap(Clip(0.0, hu[3]["end"], 50), hu, 1, 20), hu)[0].endswith("nem tudja.")


def test_without_punctuation_a_clear_pause_is_the_end():
    words = speech("we push in from the left flank now and grab the car they never saw it coming "
                   "next round we try the bridge", pause_after={16: 1.2})
    clip = _snap(Clip(0.0, 5.0, 50), words, min_len=4, max_len=30)
    assert ending(clip, words) == ("saw it coming", "next")


def test_finishing_the_thought_may_pass_the_maximum_only_a_little():
    words = speech("This is one very long sentence " + "that keeps going " * 20 + "and finally ends here. Next.")
    clip = _snap(Clip(0.0, 10.0, 50), words, min_len=5, max_len=20)
    assert clip.end - clip.start <= 20 + END_OVERFLOW + 0.5
    last, _ = ending(clip, words)
    assert last.split()[-1] in {w["word"] for w in words}


def test_a_start_on_a_connector_takes_the_sentence_before_it():
    words = speech("The car is fast. And it can mark weak points on enemies. Then it ends.")
    i = next(i for i, w in enumerate(words) if w["word"] == "And")
    clip = _snap(Clip(words[i]["start"], words[-1]["end"], 50), words, min_len=3, max_len=30)
    assert clip.start <= words[0]["start"] + 0.01


def test_trim_lands_on_whole_sentences(timeline, ctx):
    from clippy.editing.operations.structure import Trim

    words = speech("Intro words here. " * 30, start=80.0, step=0.7)
    ctx = dataclasses.replace(ctx, source_words=tuple(words))
    tl, _ = Trim(start_shift=-2.0, end_shift=1.0).apply(timeline, ctx)
    start = next(w for w in words if abs(w["start"] - tl.cut.source.start) < 0.25)
    end = next(w for w in words if abs(w["end"] - tl.cut.source.end) < 0.45)
    assert start["word"] == "Intro" and end["word"] == "here."
    assert tl.cut.source.start <= 98.0 and tl.cut.source.end >= 121.0


class Reply:
    def __init__(self, reply):
        self.reply = reply

    def chat_json(self, *args, **kwargs):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply




class WindowLLM:
    """Answers every transcript window with the same moments; counts the window calls."""

    backend = "ollama"

    def __init__(self, spans):
        self.spans, self.windows, self.systems = spans, 0, []

    def describe(self):
        return "fake"

    def chat_json(self, system, prompt, **kwargs):
        if not prompt.startswith("TRANSCRIPT:"):
            return {}
        self.windows += 1
        self.systems.append(system)
        return {"clips": [{"start": a, "end": b, "score": 90 - i, "hook": "h", "hook_type": "question",
                           "title": f"t{i}", "hashtags": [], "risks": [], "reason": "r"}
                          for i, (a, b) in enumerate(self.spans)]}


def test_more_clips_reuse_the_window_answers_until_they_run_out(tmp_path):
    from clippy.highlights import PickCache, find_highlights

    words = speech(GTA * 4)
    transcript = {"segments": [{"words": words}], "language": "en"}
    llm = WindowLLM([(0.0, 9.0), (20.0, 29.0), (40.0, 49.0)])
    cache = PickCache(tmp_path, "vid")
    first = find_highlights(transcript, llm, max_clips=1, min_len=5, max_len=15, cache=cache)
    asked = llm.windows
    second = find_highlights(transcript, llm, max_clips=1, min_len=5, max_len=15, exclude=first, cache=cache)
    assert llm.windows == asked and second and second[0].start != first[0].start
    assert sorted(p.name.split(".")[0] for p in tmp_path.iterdir()) == ["vid"] * asked
    find_highlights(transcript, llm, max_clips=2, min_len=5, max_len=15, exclude=first + second, cache=cache)
    assert llm.windows == 2 * asked and "already clips" in llm.systems[-1]


def test_all_clips_of_a_video_share_the_shortest_topic():
    from clippy.highlights import one_topic

    clips = [Clip(0, 1, 1, topic="GTA 6 character design"), Clip(0, 1, 1, topic="GTA 6"), Clip(0, 1, 1)]
    one_topic(clips)
    assert [c.topic for c in clips] == ["GTA 6"] * 3


def test_texts_for_existing_clips_take_only_valid_answers():
    from clippy.highlights import write_texts

    words = speech(GTA)
    clips = [Clip(0.0, 8.0, 50, title="old"), Clip(10.0, 18.0, 50, title="old 2")]
    llm = Reply({"clips": [{"id": 1, "title": "Senki nem számított erre", "description": "A vihar mindent  átír."},
                           {"id": 9, "title": "x", "description": "y"}, {"title": "no id"}]})
    assert write_texts(llm, clips, words, "GTA", "Hungarian") == 1
    assert (clips[0].title, clips[1].title, clips[1].description) == (
        "old", "Senki nem számított erre", "A vihar mindent átír.")




RANT = ("this is a joke you guys are all going into five man groups getting to level sixty in one week and you farm "
        "four thousand gold after that playing a class everybody can play it makes me sick ")


def test_a_rant_without_punctuation_never_sends_a_trim_far_away():
    words = speech(RANT * 3, step=0.3)
    bounds = Boundaries(words)
    t = words[60]["end"]
    for later in (False, True):
        end = bounds.end_at(t, later=later)
        start = bounds.start_at(t, later=later)
        assert end is not None and abs(end - t) <= 6.5
        assert start is not None and abs(start - t) <= 6.5


def test_a_clip_that_drops_into_a_story_moves_its_start_to_where_the_story_begins():
    words = speech(GTA)
    bounds = Boundaries(words)
    clip = _snap(Clip(14.0, 22.0, 50), words, 2, 40, bounds)
    first_word = next(w["word"] for w in words if w["start"] >= clip.start - 0.01)
    _check_starts(Reply({"clips": [{"id": 0, "verdict": "extend", "sentences": 2}]}), [clip], words, bounds, 2, 40,
                  "English")
    moved = next(w for w in words if w["start"] >= clip.start - 0.01)
    assert moved["word"] != first_word and moved["word"][0].isupper()
    assert clip.end - clip.start <= 40 + END_OVERFLOW
    start = clip.start
    _check_starts(Reply({"clips": [{"id": 0, "verdict": "extend", "sentences": 4}]}), [clip], words, bounds, 2,
                  clip.end - clip.start - END_OVERFLOW, "English")
    assert clip.start == start






def test_the_end_gets_its_air_when_the_next_word_swallowed_a_silence():
    words = [{"word": "lie", "start": 10.0, "end": 10.3}, {"word": "makes", "start": 10.3, "end": 11.3}]
    assert end_time(words, 0) == 10.7
    words[1]["end"] = 10.6
    assert end_time(words, 0) == 10.3




def test_a_pause_inside_a_sentence_is_no_place_to_end_or_start():
    from clippy.boundaries import NONE

    words = speech("So I went to the shop. And then I saw the biggest dog of my life. It was huge.",
                   pause_after={4: 1.2, 13: 1.0})
    bounds = Boundaries(words)
    the = next(i for i, w in enumerate(words) if w["word"] == "the")
    biggest = next(i for i, w in enumerate(words) if w["word"] == "biggest")
    assert bounds.level[the] == NONE and not bounds.opens[the + 1]
    assert bounds.level[biggest - 1] == NONE
    plain = speech("we waited for hours and nobody came we just sat there", pause_after={3: 1.0})
    assert Boundaries(plain).level[3] >= 0


def test_a_lower_case_word_after_a_dramatic_pause_carries_the_sentence_on():
    from clippy.boundaries import NONE

    words = speech("He told me. I could not believe it. And the winner is you. Wow.", pause_after={9: 1.4})
    i = next(i for i, w in enumerate(words) if w["word"] == "is")
    words[i + 1]["word"] = "you."
    bounds = Boundaries(words)
    assert bounds.cased and bounds.level[i] == NONE
    long_pause = speech("He told me. I could not believe it. And the winner is you. Wow.", pause_after={9: 2.5})
    assert Boundaries(long_pause).level[9] == NONE


def test_a_clip_stays_open_until_the_laugh_has_died_down():
    import numpy as np

    from clippy.boundaries import BEAT, MAX_LANDING, landing

    hop, speech_s = 0.01, 2.0
    talk = np.full(int(speech_s / hop), -20.0)
    laugh = np.concatenate([np.full(120, -22.0), np.full(200, -60.0)])
    assert 1.2 <= landing(np.concatenate([talk, laugh]), hop, speech_s, room=5.0) <= 1.6
    quiet = np.concatenate([talk, np.full(300, -60.0)])
    assert landing(quiet, hop, speech_s, room=5.0) == BEAT
    assert landing(np.concatenate([talk, np.full(400, -21.0)]), hop, speech_s, room=5.0) == MAX_LANDING
    assert landing(np.concatenate([talk, laugh]), hop, speech_s, room=0.3) == 0.3




def test_an_abbreviation_or_an_initial_is_no_sentence_end():
    from clippy.text import ends_sentence
    assert not ends_sentence("dr.") and not ends_sentence("Mrs.") and not ends_sentence("J.")
    assert not ends_sentence("2026.", "november") and ends_sentence("2026.", "Then")
    assert ends_sentence("King.") and ends_sentence("thesis.") and ends_sentence("ID?")
    words = speech("they came to hear dr. King speak that day. Nobody sent invitations.", pause_after={4: 0.8})
    bounds = Boundaries(words)
    assert bounds.level[4] < OPEN_SENTENCE and bounds.level[8] == COMPLETE_SENTENCE


def test_a_comma_before_a_pause_keeps_the_clause_open():
    words = speech("Keep it an absolute bean with you bro. Next, we are taking a classic map back.",
                   pause_after={8: 2.5})
    bounds = Boundaries(words)
    assert bounds.level[8] < OPEN_SENTENCE and not bounds.opens[9]


def test_a_list_of_parallel_lines_is_not_over_after_its_first_line():
    words = speech("Her room was full of people like me. People who could not sit still. People who had to move "
                   "to think. That was the day she found her calling.")
    bounds = Boundaries(words)
    still = next(i for i, w in enumerate(words) if w["word"] == "still.")
    think = next(i for i, w in enumerate(words) if w["word"] == "think.")
    assert bounds.level[still] == OPEN_SENTENCE and bounds.level[think] == COMPLETE_SENTENCE


def test_two_picks_of_one_thought_become_one_clip_or_the_stronger_one():
    from clippy.highlights import join_touching
    first, second, apart = Clip(398.2, 435.9, 95), Clip(435.7, 463.8, 90), Clip(561.1, 588.4, 93)
    kept = join_touching([first, apart, second], 60)
    assert kept == [first, apart] and (first.start, first.end) == (398.2, 463.8)
    long_a, long_b = Clip(0.0, 30.0, 80), Clip(30.5, 58.0, 92)
    assert join_touching([long_a, long_b], 30) == [long_b] and long_b.start == 30.5


def test_joined_clips_never_run_past_the_allowed_length():
    from clippy.highlights import join_touching
    a, b = Clip(0.0, 20.0, 80), Clip(19.5, 40.0, 90)
    assert join_touching([a, b], 30) == [b] and (b.start, b.end) == (19.5, 40.0)
    c, d = Clip(0.0, 20.0, 80), Clip(19.5, 36.0, 70)
    assert join_touching([c, d], 30) == [c] and (c.start, c.end) == (0.0, 36.0)
    e, f = Clip(0.0, 20.0, 80), Clip(19.5, 36.0, 70)
    assert join_touching([e, f], 30, strict=True) == [e] and (e.start, e.end) == (0.0, 20.0)


def test_a_clip_may_run_past_the_maximum_only_by_a_quarter():
    from clippy.boundaries import overflow
    assert overflow(10) == 3.0 and overflow(30) == 7.5 and overflow(90) == 12.0


def test_a_stammer_or_a_long_pause_inside_a_sentence_is_no_end():
    from clippy.text import ends_sentence
    assert not ends_sentence("I...", "I") and not ends_sentence("I...", "would") and ends_sentence("fight...", "Hey")
    words = speech("We tried. It failed. I think the answer is just do it. It is really not hard.", pause_after={5: 2.6})
    bounds = Boundaries(words)
    assert bounds.cased and bounds.level[5] < OPEN_SENTENCE
    plain = speech("are you ready find a better job immediately or stay here forever and ever", pause_after={3: 2.6})
    assert Boundaries(plain).level[3] >= 0


def test_the_default_still_finishes_the_thought_past_the_maximum_as_before():
    words = speech("This is one very long sentence " + "that keeps going " * 20 + "and finally ends here. Next.")
    bounds = Boundaries(words)
    found = []
    for limit in (10, 20, 30, 45):
        end = bounds.end_near(0, limit + 3.0, 5, limit)
        found.append((limit, end, round(bounds.duration(0, end), 1), bounds.end_candidates(0, end, 5, limit)))
    assert found == [(10, 6, 3.4, [6]), (20, 32, 16.4, [32]), (30, 69, 34.9, [69, 70]), (45, 70, 35.4, [69, 70])]


def test_a_strict_maximum_is_never_passed():
    words = speech("This is one very long sentence " + "that keeps going " * 20 + "and finally ends here. Next.")
    strict = Boundaries(words, strict=True)
    for limit in (10, 20, 30, 45):
        end = strict.end_near(0, limit + 3.0, 5, limit)
        assert end_time(words, end) - words[0]["start"] <= limit
        assert all(strict.duration(0, j) <= room(limit) for j in strict.end_candidates(0, end, 5, limit) if j != end)
    clip = _snap(Clip(0.0, 10.0, 50), words, 5, 20, strict)
    assert clip.end - clip.start <= 20


def test_a_strict_end_takes_a_complete_thought_inside_the_limit_not_one_past_it():
    words = speech("Short opening here. " + "Then a middle thought goes on. " * 2 + "And a long final thought "
                   "that only ends well after the limit has long gone by now. Next.")
    strict = Boundaries(words, strict=True)
    for limit in (10, 15, 20, 30):
        clip = _snap(Clip(0.0, limit + 5.0, 50), words, 4, limit, strict)
        assert clip is not None and clip.end - clip.start <= limit


def test_every_end_inside_a_strict_limit_on_a_story():
    words = speech(GTA)
    strict = Boundaries(words, strict=True)
    for limit in (12, 20, 30, 45):
        for start in range(0, 28, 7):
            i0 = strict.start_near(float(start))
            i1 = strict.end_near(i0, start + limit + 5.0, 5, limit)
            assert end_time(words, i1) - words[i0]["start"] <= limit


def test_the_start_check_extends_backwards_only_inside_the_ceiling():
    words = speech(GTA)
    for strict in (False, True):
        bounds = Boundaries(words, strict)
        clip = _snap(Clip(14.0, 22.0, 50), words, 2, 12, bounds)
        _check_starts(Reply({"clips": [{"id": 0, "verdict": "extend", "sentences": 4}]}), [clip], words, bounds, 2,
                      12, "English")
        assert clip.end - clip.start <= (12 if strict else ceiling(12)) + 0.01

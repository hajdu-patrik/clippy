import re

from clippy import claims, evaluation, highlights, playbook
from clippy.boundaries import Boundaries, is_sign_off
from clippy.highlights import Clip, PickCache, _check_endings, _snap, _turn_ends, write_texts


def speech(text: str, start: float = 0.0, step: float = 0.5, pause_after: dict | None = None) -> list[dict]:
    words, t = [], start
    for i, word in enumerate(text.split()):
        words.append({"word": word, "start": round(t, 3), "end": round(t + step * 0.8, 3)})
        t += step + (pause_after or {}).get(i, 0.0)
    return words


GTA = ("Tropical storms are confirmed. The map floods during heists. Honestly, that might be the most GTA sentence "
       "in this whole video. Here is the rest of the rumor. ") * 3


class Chooser:
    """Answers the ending choice like a model that picks by the words in front of the numbers: one plan per call,
    {clip id: (word picked, [words also accepted])}, or an exception or a raw reply."""

    backend = "ollama"

    def __init__(self, *plans):
        self.plans, self.calls = list(plans), []

    def chat_json(self, system, user, think=False, schema=None):
        assert schema is highlights.ENDINGS_SCHEMA
        self.calls.append(user)
        plan = self.plans[min(len(self.calls), len(self.plans)) - 1]
        if isinstance(plan, Exception):
            raise plan
        if not isinstance(plan, dict):
            return plan
        clips = []
        for block in user.split("\n\n"):
            k = int(re.match(r"id=(\d+)", block).group(1))
            letters = {w: n for w, n in re.findall(r"(\S+) \[([A-Z])\]", block)}
            best, ok = plan.get(k, (None, []))
            clips.append({"id": k, "best": letters.get(best, ""), "ok": [letters[w] for w in ok if w in letters]})
        return {"clips": clips}


def setup(min_len=1, max_len=40, end=4.4):
    words = speech(GTA)
    bounds = Boundaries(words)
    clip = _snap(Clip(0.0, end, 50), words, min_len, max_len, bounds)
    return words, bounds, clip


def ends_on(clip: Clip, words: list[dict]) -> str:
    return next(w["word"] for w in reversed(words) if w["end"] <= clip.end)


def test_the_ending_is_chosen_between_complete_ends_and_the_letters_are_swapped_in_the_second_run():
    words, bounds, clip = setup()
    assert ends_on(clip, words) == "heists."
    llm = Chooser({0: ("video.", [])})
    moved = _check_endings(llm, [clip], words, bounds, 1, 40, "English")
    assert moved == [clip] and ends_on(clip, words) == "video."
    assert len(llm.calls) == 2
    first, second = (dict(re.findall(r"(\S+) \[([A-Z])\]", call)) for call in llm.calls)
    assert first == {"confirmed.": "C", "heists.": "A", "video.": "B"}
    assert second == {"confirmed.": "B", "heists.": "A", "video.": "C"}


def test_an_end_only_moves_when_both_runs_choose_it_or_both_accept_it():
    for plans, expected in (
        ([{0: ("video.", [])}, {0: ("heists.", [])}], "heists."),
        ([{0: ("video.", ["heists."])}, {0: ("heists.", ["video."])}], "heists."),
        ([{0: ("confirmed.", ["video."])}, {0: ("video.", ["confirmed."])}], "confirmed."),
        ([{0: ("video.", [])}, {0: (None, [])}], "heists."),
        ([{0: ("confirmed.", [])}, {0: ("confirmed.", [])}], "confirmed."),
    ):
        words, bounds, clip = setup()
        _check_endings(Chooser(*plans), [clip], words, bounds, 1, 40, "English")
        assert ends_on(clip, words) == expected, plans


def test_a_broken_answer_or_a_failing_model_keeps_every_end():
    words, bounds, clip = setup()
    before = clip.end
    for plan in ({"clips": [{"id": 5, "best": 1, "ok": []}, {"id": "x"}, {"best": 1}]}, "nonsense",
                 RuntimeError("model gone"), {"clips": [{"id": 0, "best": 99, "ok": [7]}]}):
        _check_endings(Chooser(plan), [clip], words, bounds, 1, 40, "English")
    assert clip.end == before


def test_a_clip_without_another_complete_end_to_choose_asks_nothing():
    words = speech("we push in from the left flank now and grab the car they never saw it coming", step=0.4)
    clip = Clip(0.0, words[-1]["end"] + 0.4, 50)
    llm = Chooser(RuntimeError("never asked"))
    assert _check_endings(llm, [clip], words, Boundaries(words), 2, 60, "English") == []
    assert llm.calls == []


def test_an_ending_never_grows_into_another_picked_clip():
    words, bounds, first = setup()
    neighbour = Clip(first.end + 0.5, first.end + 20.0, 50)
    before = first.end
    _check_endings(Chooser({0: ("video.", [])}), [first, neighbour], words, bounds, 1, 40, "English")
    assert first.end == before


def test_a_later_round_never_takes_back_what_the_first_found_part_of_the_moment():
    words, bounds, clip = setup()
    floors = {}
    moved = _check_endings(Chooser({0: ("video.", [])}), [clip], words, bounds, 1, 40, "English", floors=floors)
    floors |= {id(c): c.end for c in moved}
    extended = clip.end
    _check_endings(Chooser({0: ("heists.", [])}), moved, words, bounds, 1, 40, "English", floors=floors)
    assert clip.end == extended


def test_a_question_is_never_an_end_that_both_runs_merely_accept():
    words = speech("He told me the whole story. Why did you quit? Honestly the money was gone and I was tired. "
                   "New topic starts here and goes on.", pause_after={9: 2.0})
    bounds = Boundaries(words)
    clip = Clip(0.0, words[9]["end"] + 0.4, 50)
    assert ends_on(clip, words) == "quit?"
    both = {0: ("quit?", ["tired."])}
    _check_endings(Chooser(both, {0: ("tired.", ["quit?"])}), [clip], words, bounds, 2, 60, "English")
    assert ends_on(clip, words) == "tired."
    again = Clip(0.0, words[9]["end"] + 0.4, 50)
    _check_endings(Chooser({0: ("quit?", [])}), [again], words, bounds, 2, 60, "English")
    assert ends_on(again, words) == "tired."
    last = speech("He told me the whole story. Why did you quit?")
    clip = Clip(0.0, last[-1]["end"] + 0.4, 50)
    _check_endings(Chooser({0: ("quit?", [])}), [clip], last, Boundaries(last), 2, 60, "English")
    assert ends_on(clip, last) == "quit?"


def test_a_recording_cut_off_mid_sentence_goes_back_to_its_last_finished_sentence():
    words = speech("you have got to be kidding me. it is going to start me from all the way", step=0.4)
    clip = Clip(0.0, words[-1]["end"] + 0.4, 50)
    _check_endings(Chooser({0: ("me.", [])}), [clip], words, Boundaries(words), 2, 60, "English")
    assert ends_on(clip, words) == "me."


def test_an_end_that_would_be_too_short_is_never_chosen():
    words = speech("You have got to be kidding me. It is going to start me from all the way back.", step=0.4)
    clip = Clip(0.0, words[-1]["end"] + 0.4, 50)
    before = clip.end
    _check_endings(Chooser({0: ("me.", [])}), [clip], words, Boundaries(words), 60, 90, "English")
    assert clip.end == before


def test_the_candidates_are_the_present_end_the_next_ones_and_the_one_before():
    words = speech(GTA)
    bounds = Boundaries(words)
    heists, video, confirmed = (next(i for i, w in enumerate(words) if w["word"] == t) for t in
                                ("heists.", "video.", "confirmed."))
    assert bounds.end_candidates(0, heists, 1, 40) == [confirmed, heists, video]
    assert bounds.end_candidates(0, heists, 5, 40) == [heists, video]
    assert len(bounds.end_candidates(0, len(words) - 1, 1, 40)) == 2
    assert bounds.end_candidates(0, heists, 1, 40, limit=2) == [heists, video]
    assert len(bounds.end_candidates(0, heists, 1, 40)) <= 3


def test_a_speaker_change_or_a_long_pause_after_the_next_sentence_is_a_candidate():
    words = speech(GTA, pause_after={27: 1.5})
    bounds = Boundaries(words)
    heists, video, rumor = (next(i for i, w in enumerate(words) if w["word"] == t) for t in
                            ("heists.", "video.", "rumor."))
    assert bounds.end_candidates(0, heists, 5, 40) == [heists, video, rumor]
    sents = [{"start": words[0]["start"], "end": words[27]["end"], "speaker": "A"},
             {"start": words[28]["start"], "end": words[35]["end"], "speaker": "B"},
             {"start": words[36]["start"], "end": words[40]["end"], "speaker": "B"}]
    assert _turn_ends(sents) == [words[27]["end"]]
    plain = speech(GTA)
    assert Boundaries(plain).end_candidates(0, 8, 5, 40, turns=_turn_ends(sents)) == [8, 20, 27]


def test_a_clip_that_ends_on_a_question_is_offered_the_end_before_it_first():
    text = ("He told me the whole story. Why did you quit. Because the money was gone and I was tired. "
            "Then I moved abroad.")
    words = speech(text)
    bounds = Boundaries(words)
    question = next(i for i, w in enumerate(words) if w["word"] == "quit.")
    words[question]["word"] = "quit?"
    bounds = Boundaries(words)
    story = next(i for i, w in enumerate(words) if w["word"] == "story.")
    abroad = next(i for i, w in enumerate(words) if w["word"] == "abroad.")
    assert bounds.end_candidates(0, question, 2, 60, limit=3) == [story, question, abroad]


def test_sign_off_lines_are_told_in_english_and_hungarian_and_nothing_else():
    for line in ("Thank you.", "Thanks so much for watching!", "That's it.", "That's all for today.",
                 "See you next time.", "Follow me for more.", "Like and subscribe.", "Bye bye.",
                 "Köszönöm szépen.", "Köszi, hogy megnéztétek!", "Ennyi volt.", "Ennyi volt a mai adás.",
                 "Sziasztok!", "Legközelebb találkozunk.", "Kövess minket!", "Iratkozz fel!", "Viszlát."):
        assert is_sign_off(line), line
    for line in ("Thank you for the question, here is what happened to the band in 2019.", "That's it, that is the whole "
                 "secret of the trick nobody told me.", "Ennyibe került.", "Köszönöm, hogy elmondtad ezt a történetet "
                 "nekem, nagyon sokat jelent.", "He did not follow me home.", "Like a rolling stone.", "", "A pa."):
        assert not is_sign_off(line), line


def test_a_clip_does_not_end_on_a_sign_off_line():
    words = speech("The map floods during heists. Honestly that was wild. Thanks for watching. See you next time.")
    bounds = Boundaries(words)
    i1 = len(words) - 1
    wild = next(i for i, w in enumerate(words) if w["word"] == "wild.")
    assert bounds.without_sign_off(0, i1, 1.0) == wild
    assert bounds.without_sign_off(0, i1, 100.0) == i1
    assert not bounds.signs_off(wild)
    clip = Clip(0.0, words[-1]["end"] + 0.4, 50)
    _check_endings(Chooser(RuntimeError("no model")), [clip], words, bounds, 2, 60, "English")
    assert ends_on(clip, words) == "wild."
    hu = speech("Ez volt a legnagyobb baj. Erről még sokáig beszélünk. Köszönöm szépen. Sziasztok!")
    assert Boundaries(hu).without_sign_off(0, len(hu) - 1, 1.0) == next(
        i for i, w in enumerate(hu) if w["word"] == "beszélünk.")
    candidates = bounds.end_candidates(0, wild, 1, 60)
    assert all(not bounds.signs_off(j) for j in candidates)


def test_the_rubric_keeps_its_hundred_points_and_asks_for_candour_and_no_sign_off():
    rules = playbook.selection_rules(20, 60)
    assert sum(int(n) for n in re.findall(r"^- [A-Z]+ \((\d+)\)", rules, re.M)) == 100
    assert "honestly telling something hard, vulnerable or surprising" in rules
    assert "sign-off" in rules and "ennyi volt" in rules


def test_a_changed_rubric_is_a_new_key_for_the_cached_window_answers(tmp_path):
    cache = PickCache(tmp_path, "video")
    llm = Chooser()
    llm.describe = lambda: "fake:model"
    old = playbook.selection_rules(20, 60).replace("a known person", "someone")
    assert cache._path(llm, old, "TRANSCRIPT", False) != cache._path(llm, playbook.selection_rules(20, 60), "TRANSCRIPT", False)


def test_llm_calls_of_the_new_steps_are_told_apart():
    assert evaluation.step_of(highlights.ENDINGS_PROMPT, highlights.ENDINGS_SCHEMA) == "ends"
    assert evaluation.step_of(highlights.STARTS_PROMPT, highlights.EDGES_SCHEMA) == "starts"
    assert evaluation.step_of(claims.CLAIMS_PROMPT, claims.CLAIMS_SCHEMA) == "claims"


TALK = ("Nagyon hiányzik valaki, aki mellettem van, mondta a zenész a beszélgetésben. Tavaly két koncertet adtunk "
        "egymás után, mindkettő tele volt. Az első emlékezés volt a barátunkra, utána szétszéledtünk mindannyian.")


class Checker:
    """A fact checker that supports what the speech holds: `plan` is {field: (claim, quote, supported, fixed)}."""

    backend = "ollama"

    def __init__(self, plan):
        self.plan, self.calls = plan, []

    def chat_json(self, system, user, think=False, schema=None):
        self.calls.append((user, think))
        assert schema is claims.CLAIMS_SCHEMA
        clips = []
        for block in user.split("\n\nid=") if False else re.split(r"(?:^|\n\n)(?=id=\d)", user):
            if not block.strip():
                continue
            k = int(re.match(r"id=(\d+)", block).group(1))
            fields = re.findall(r"^(title|alt_title|description|hook|alt_hook|question): ", block, re.M)
            clips.append({"id": k, "texts": [
                {"field": f, "claims": [                {"claim": self.plan[f][0], "factual": len(self.plan[f]) < 5 or self.plan[f][4], "quote": self.plan[f][1],
                                         "supported": self.plan[f][2]}] if f in self.plan else [],
                 "fixed": self.plan[f][3] if f in self.plan else ""} for f in fields]})
        return {"clips": clips}


def talk_clip(**texts) -> Clip:
    words = speech(TALK, step=0.3)
    return Clip(words[0]["start"], words[-1]["end"], 50, **texts)


def test_texts_whose_claims_the_speech_does_not_hold_are_rewritten_from_what_it_holds():
    words = speech(TALK, step=0.3)
    clip = talk_clip(title="Nem vágyik társra a zenész", description="Húszezer ember volt egyszerre.",
                     hook="Az utolsó koncertje volt", alt_hook="Két koncert, tele nézőtér",
                     question="Neked mi hiányzik?", alt_title="Aki mellett nincs senki")
    plan = {
        "title": ("nem vágyik társra", "Nagyon hiányzik valaki, aki mellettem van", False, "Hiányzik neki valaki"),
        "description": ("húszezer ember egyszerre", "húszezer ember", True, "Két koncert, mindkettő tele volt."),
        "hook": ("az utolsó koncert", "az utolsó koncertje", False, ""),
        "alt_hook": ("két koncert", "két koncertet adtunk egymás után", True, ""),
        "alt_title": ("magányos", "Aki mellettem van", True, ""),
    }
    llm = Checker(plan)
    changed = claims.check_claims(llm, [clip], words, "Interjú", "Hungarian", "Hungarian")
    assert changed == 2 and len(llm.calls) == 1 and llm.calls[0][1] is True
    assert clip.title == "Hiányzik neki valaki"
    assert clip.description == "Két koncert, mindkettő tele volt."
    assert clip.hook == "Az utolsó koncertje volt" and claims.UNPROVEN_RISK in clip.risks
    assert clip.alt_hook == "Két koncert, tele nézőtér" and clip.alt_title == "Aki mellett nincs senki"
    assert clip.question == "Neked mi hiányzik?"


def test_a_question_or_teaser_that_states_nothing_is_left_alone():
    words = speech(TALK, step=0.3)
    clip = talk_clip(title="Marad a cím", question="Neked mi hiányzik?", alt_hook="Ki hiányzik neki?")
    plan = {"question": ("Neked mi hiányzik?", "", False, "Valami más", False),
            "alt_hook": ("Ki hiányzik neki?", "", False, "Valami más")}
    assert claims.check_claims(Checker(plan), [clip], words, "x", "Hungarian") == 0
    assert clip.question == "Neked mi hiányzik?" and clip.alt_hook == "Ki hiányzik neki?"


def test_a_quote_has_to_be_in_the_clip_word_for_word():
    source = claims._tokens("Nagyon hiányzik valaki, aki mellettem van, mondta a zenész")
    assert claims.quoted("hiányzik valaki, aki mellettem van", source)
    assert claims.quoted("HIANYZIK valaki aki mellettem van", source)
    assert claims.quoted("hiányzik valaki, aki mellettünk van", source)
    assert not claims.quoted("nem hiányzik senki sem", source)
    assert not claims.quoted("zenész", source) and not claims.quoted("", source)


def test_a_rewrite_that_breaks_the_limits_or_adds_a_number_is_not_taken():
    words = speech(TALK, step=0.3)
    clip = talk_clip(title="Rossz cím", hook="Rossz hook", question="Rossz kérdés?", description="Rossz leírás.")
    plan = {
        "title": ("c", "nincs ilyen idézet itt", True, "Hiányzik neki valaki, 25 ezer emberrel"),
        "hook": ("c", "x y", True, "ez egy nagyon is hosszú hook ami sokkal több mint hét szó"),
        "question": ("c", "Nagyon hiányzik valaki", False, "Neked mi hiányzik?"),
        "description": ("c", "", False, "Az első emlékezés volt a barátunkra" + ", szó" * 80),
    }
    claims.check_claims(Checker(plan), [clip], words, "Interjú a zenésszel", "Hungarian")
    assert clip.title == "Rossz cím" and clip.hook == "Rossz hook"
    assert clip.description == "Rossz leírás." and clip.risks == [claims.UNPROVEN_RISK]
    assert clip.question == "Neked mi hiányzik?"


def test_a_clip_without_speech_is_not_checked_and_a_failing_call_changes_nothing():
    words = speech(TALK, step=0.3)
    silent = Clip(500.0, 520.0, 50, title="Nagy durranás")
    llm = Checker({})
    assert claims.check_claims(llm, [silent], words, "x", "Hungarian") == 0 and llm.calls == []

    class Broken:
        def chat_json(self, *a, **k):
            raise RuntimeError("model gone")

    clip = talk_clip(title="Marad")
    assert claims.check_claims(Broken(), [clip], words, "x", "Hungarian") == 0 and clip.title == "Marad"
    for garbage in ("nonsense", {"clips": [{"id": 9, "texts": []}, {"id": "x"}, {"id": 0, "texts": "no"}]}):
        class Garbage:
            def chat_json(self, *a, **k):
                return garbage

        assert claims.check_claims(Garbage(), [clip], words, "x", "Hungarian") == 0


def test_the_claim_check_is_one_call_for_up_to_three_clips_and_keeps_rough_words_out():
    words = speech(TALK, step=0.3)
    clips = [talk_clip(title=f"Cím {n}") for n in range(4)]
    llm = Checker({})
    claims.check_claims(llm, clips, words, "x", "Hungarian")
    assert len(llm.calls) == 2
    clip = talk_clip(title="Cím", hook="Szép hook")
    plan = {"hook": ("c", "x", False, "Rossz szó van benne")}
    claims.check_claims(Checker(plan), [clip], words, "x", "Hungarian", accept=lambda text: "rossz" not in text.lower())
    assert clip.hook == "Szép hook" and clip.risks == [claims.UNPROVEN_RISK]


class TextsAndClaims:
    backend = "ollama"

    def __init__(self):
        self.schemas = []

    def chat_json(self, system, user, think=False, schema=None):
        self.schemas.append(schema)
        if schema is highlights.TEXTS_SCHEMA:
            return {"clips": [{"id": 0, "title": "Nem vágyik társra a zenész", "alt_title": "", "description": "x",
                               "question": "Neked mi hiányzik?", "topic": "zene"}]}
        if schema is claims.CLAIMS_SCHEMA:
            return {"clips": [{"id": 0, "texts": [{"field": "title", "fixed": "Hiányzik neki valaki", "claims": [
                {"claim": "nem vágyik", "factual": True, "quote": "Nagyon hiányzik valaki", "supported": False}]}]}]}
        return {"texts": []}


def test_new_texts_are_checked_against_the_clip_before_they_are_proofread():
    words = speech(TALK, step=0.3)
    for check, title in ((True, "Hiányzik neki valaki"), (False, "Nem vágyik társra a zenész")):
        clip = talk_clip(title="old")
        llm = TextsAndClaims()
        assert write_texts(llm, [clip], words, "Interjú", "Hungarian", check=check) == 1
        assert clip.title == title
        assert (claims.CLAIMS_SCHEMA in llm.schemas) is check
        if check:
            assert llm.schemas.index(claims.CLAIMS_SCHEMA) < llm.schemas.index(highlights.PROOFREAD_SCHEMA)

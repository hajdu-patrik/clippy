import pytest

from clippy import content, highlights
from clippy.cli import build_parser, options_from_args
from clippy.content import AVOIDABLE, Screen
from clippy.highlights import Clip, find_highlights
from clippy.pipeline import Options

ALL = tuple(AVOIDABLE)


def talk(*sentences, start=0.0, gap=1.0):
    """Words half a second apart, with a pause after every sentence."""
    words, t = [], start
    for sentence in sentences:
        for word in sentence.split():
            words.append({"word": word, "start": round(t, 2), "end": round(t + 0.45, 2), "p": 1.0})
            t += 0.5
        t += gap
    return words


@pytest.mark.parametrize("wish, topics", [
    ("KKevin mondata; trágár rész nélkül. Politika és pártok nélkül; erős első mondattal.", ("profanity", "politics")),
    ("no politics or swearing", ("profanity", "politics")),
    ("without any curse words", ("profanity",)),
    ("the funniest parts, no swearing, no politics", ("profanity", "politics")),
    ("politikáról szóló részek nélkül", ("politics",)),
    ("függőségről szóló rész ne legyen", ("sensitive",)),
    ("a politikáról szóló részek reklám nélkül", ()),
    ("a politikáról szóló részek, reklám nélkül", ()),
    ("skip the intro, keep the political debate", ()),
    ("the political debate", ()),
    ("a legviccesebb részek", ()),
    ("", ()),
])
def test_a_request_says_what_to_leave_out(wish, topics):
    assert content.asked(wish) == topics


def test_options_and_the_request_add_up_once_and_unknown_topics_are_dropped():
    assert content.wanted(("politics", "weather"), "no politics, no swearing") == ("profanity", "politics")
    assert content.wanted((), "") == () and content.rule(()) == ""
    assert AVOIDABLE["politics"] in content.rule(("politics",))


@pytest.mark.parametrize("topic, words", [
    ("profanity", "faszom faszszopó picsába kurva kurvára baszd elbaszta bazmeg szar szarul "
     "szarja szarunk leszarom szarházi szarság anyjába seggfej fucking bullshit"),
    ("politics", "politikusokat Fidesz Orbánnak kormányváltás ellenzéki politics parliament Trump"),
    ("sensitive", "alkoholista függőség öngyilkos drogos addiction overdose"),
])
def test_plain_words_of_a_topic_are_found(topic, words):
    missed = [w for w in words.split() if Screen(talk(w), (topic,)).refused(0.0, 1.0) != topic]
    assert missed == []


def test_harmless_words_that_look_alike_are_kept():
    words = ("baszk baszter bazalt bazár faszlik szarvas származik leszármazott szarka szarkasztikus szardínia szárny "
             "száraz kiszáradt szár szárral szaruhártya anyjának piñata pince pinata shitake piac bástya "
             "kormány kormányos Orbánfű függőleges független függő drága kurzus part partra trumpet republic Tisza")
    screen = Screen(talk(words), ALL)
    found = {topic: [screen.words[i]["word"] for i in hits] for topic, hits in screen.hits.items() if hits}
    assert found == {}


def test_only_the_topics_to_leave_out_count_and_only_inside_the_clip():
    words = talk("Ez itt kurva jó volt.", "Ez pedig egy szép este volt.")
    assert Screen(words).refused(0.0, 3.0) == "" and Screen(words, ("politics",)).refused(0.0, 3.0) == ""
    screen = Screen(words, ("profanity",))
    assert screen.refused(0.0, 3.0) == "profanity" and screen.refused(words[5]["start"], 99.0) == ""


MOMENT = "soha nem felejtem el azt az estét amikor először léptünk fel a nagy színpadon tele közönséggel"


def filler(n, name):
    return [" ".join(f"{name}{i}x{k}" for k in range(8)) + "." for i in range(n)]


def test_a_teaser_is_refused_and_the_moment_itself_is_not():
    words = talk(MOMENT + ".", *filler(60, "a"), MOMENT + ".", *filler(70, "b"))
    later = next(w["start"] for i, w in enumerate(words) if w["word"] == "soha" and i)
    end = words[len(MOMENT.split()) - 1]["end"]
    assert later > content.TEASER_AGAIN and words[-1]["end"] > content.TEASER_VIDEO
    screen = Screen(words)
    assert screen.refused(0.0, end) == "teaser" and screen.refused(later, later + end) == ""
    assert screen.refused(words[30]["start"], words[60]["end"]) == ""
    inside = next(w["start"] for w in words if w["word"] == "színpadon")
    assert screen.refused(words[2]["start"], words[60]["end"]) == "teaser" and inside > screen.teaser_end


def test_a_clip_that_starts_in_a_teaser_is_refused_however_little_of_it_it_holds():
    words = talk(MOMENT + ".", *filler(60, "a"), MOMENT + ".", *filler(70, "b"))
    screen = Screen(words)
    assert screen.refused(screen.teaser_end - 0.1, 60.0) == "teaser"
    assert screen.refused(screen.teaser_end, 60.0) == ""


def test_written_texts_lose_rough_words_only_on_request():
    assert Screen([], ("profanity",)).rough("Nem akarom elbaszni magam")
    assert not Screen([], ("profanity",)).rough("A származásom és a szárnyaim")
    assert not Screen([], ("politics",)).rough("Nem akarom elbaszni magam")


def test_a_repeat_soon_after_or_a_single_phrase_is_no_teaser():
    soon = talk(MOMENT + ".", *filler(5, "a"), MOMENT + ".", *filler(130, "b"))
    assert soon[-1]["end"] > content.TEASER_VIDEO and Screen(soon).teaser == []
    phrase = talk("köszönjük szépen hogy itt vagytok velünk ma", *filler(130, "a"),
                  "köszönjük szépen hogy itt vagytok velünk ma")
    screen = Screen(phrase)
    assert 0 < len(screen.teaser) < content.TEASER_MIN and screen.refused(0.0, 4.0) == ""
    assert Screen([]).refused(0.0, 5.0) == "" and Screen(talk("csak négy szó van")).teaser == []


def test_a_short_video_that_repeats_itself_has_no_teaser():
    song = talk(*[MOMENT + "."] * 30)
    assert content.TEASER_AGAIN < song[-1]["end"] < content.TEASER_VIDEO
    assert Screen(song).teaser == [] and Screen(song).refused(0.0, 20.0) == ""


class Judge:
    """Finds politics in clips that talk about the Tisza and proves it with `proof`; every call is kept, the second
    looks apart."""

    backend = "ollama"
    parallel = 1

    def __init__(self, fail=(), proof=None):
        self.calls, self.proofs, self.fail = [], [], set(fail)
        self.proof = proof or {"quote": "a tisza", "contains": True}

    def describe(self):
        return "judge"

    def chat_json(self, system, user, think=False, schema=None):
        if schema is content.PROOF_SCHEMA:
            self.proofs.append((system, user, think))
            if isinstance(self.proof, Exception):
                raise self.proof
            return self.proof
        self.calls.append((system, user))
        if len(self.calls) in self.fail:
            raise RuntimeError("down")
        out = []
        for block in user.split("id=")[1:]:
            number, text = block.split("\n", 1)
            out.append({"id": int(number), "topics": ["politics", "sensitive"] if "Tisza" in text else []})
        return {"clips": out + [{"id": 99, "topics": ["politics"]}, {"id": "x"}, {"topics": ["politics"]}]}


def test_the_model_judges_the_context_only_for_the_topics_asked():
    words = talk("A Tisza még a kanyarban sem volt akkor.", "Az első koncertünk nagyon jó volt.")
    spans = {0: (0.0, 4.4), 1: (words[8]["start"], 99.0), 2: (500.0, 520.0)}
    judge = Judge()
    assert Screen(words, ("politics",)).unwanted(judge, spans, "Hungarian") == {0: ["politics"]}
    [(system, user)] = judge.calls
    assert AVOIDABLE["politics"] in system and AVOIDABLE["sensitive"] not in system and "id=2" not in user
    assert Screen(words).unwanted(judge, spans, "Hungarian") == {} and len(judge.calls) == 1


@pytest.mark.parametrize("proof, kept", [
    ({"quote": "A Tisza, még a kanyarban", "contains": True}, False),
    ({"quote": "Karácsony mondta ki", "contains": True}, True),
    ({"quote": "", "contains": True}, True),
    ({"quote": "A Tisza", "contains": False}, True),
    ({"contains": True}, False),
    (RuntimeError("down"), False),
])
def test_marked_politics_has_to_be_proven_with_words_of_the_clip(proof, kept):
    judge = Judge(proof=proof)
    found = Screen(talk("A Tisza még a kanyarban sem volt akkor."), ("politics",)).unwanted(
        judge, {0: (0.0, 5.0)}, "Hungarian")
    assert found == ({} if kept else {0: ["politics"]})
    [(system, user, think)] = judge.proofs
    assert AVOIDABLE["politics"] in system and user.startswith("A Tisza") and think


def test_other_topics_need_no_second_look():
    judge = Judge(proof={"quote": "", "contains": False})
    words = talk("A Tisza még a kanyarban sem volt akkor.")
    found = Screen(words, ("politics", "sensitive")).unwanted(judge, {0: (0.0, 5.0)}, "Hungarian")
    assert found == {0: ["sensitive"]} and len(judge.proofs) == 1


def test_plain_political_words_count_around_a_clip_and_rough_ones_only_inside():
    near = int(content.NEAR["politics"])
    words = [{"word": w, "start": t, "end": t + 0.4} for w, t in
             (("kormányváltás", 10.0), ("kurva", 11.0), ("szép", 10.0 + near), ("este", 12.0 + near + 1))]
    screen = Screen(words, ("profanity", "politics"))
    assert screen.refused(10.0 + near, 11.0 + near) == "politics"
    assert screen.refused(12.0 + near, 14.0 + near) == ""
    assert Screen(words, ("profanity",)).refused(10.0 + near, 11.0 + near) == ""


def test_a_failed_part_of_the_check_lets_only_its_clips_through():
    words = talk(*["A Tisza hozta ezt."] * (content.BATCH + 2))
    spans = {k: (words[4 * k]["start"], words[4 * k + 3]["end"]) for k in range(content.BATCH + 2)}
    judge = Judge(fail={1})
    found = Screen(words, ("politics",)).unwanted(judge, spans, "Hungarian")
    assert set(found) == {content.BATCH, content.BATCH + 1} and len(judge.calls) == 2


def test_a_refused_candidate_does_not_push_out_the_good_one_it_overlaps():
    words = talk("Ez az este tényleg kurva jó volt nekünk.", *["Utána jött a legszebb koncertünk egy nagy téren."] * 8)
    bad, good = Clip(0.0, 20.0, 95), Clip(words[8]["start"], words[8]["start"] + 20.0, 60)
    screen = Screen(words, ("profanity",))
    picks = highlights._fresh([bad, good], words, 10, 40, [], screen=screen)
    assert picks and all(not screen.refused(c.start, c.end) for c in picks)
    assert highlights._fresh([bad], words, 10, 40, [])[0].score == 95


def test_moved_edges_that_take_in_something_unwanted_go_back():
    words = talk("Ez egy szép este volt.", "Ez kurva jó volt.", "Aztán hazamentünk mind együtt.",
                 "A Tisza jött szóba.")
    starts = [words[i]["start"] for i in (0, 5, 9, 13)]
    ends = [words[i]["end"] for i in (4, 8, 12, 16)]
    rough, politics, fine, still = (Clip(starts[0], ends[0], 1), Clip(starts[2], ends[2], 2),
                                    Clip(starts[0], ends[0], 3), Clip(starts[3], ends[3], 4))
    clips = [rough, politics, fine, still]
    checked = {id(c): (c.start, c.end) for c in clips}
    rough.end, politics.end, fine.start = ends[1], ends[3], starts[0] + 0.5
    judge = Judge()
    highlights._undo_unwanted(Screen(words, ("profanity", "politics")), judge, clips, checked, "Hungarian")
    assert rough.end == ends[0] and politics.end == ends[2] and fine.start == starts[0] + 0.5
    [(_, user)] = judge.calls
    assert "id=1\n" in user and "id=2\n" in user and "id=0\n" not in user and "id=3\n" not in user


class Picker(Judge):
    """Proposes both halves of the video; every other step finds nothing to change."""

    def __init__(self, spans):
        super().__init__()
        self.spans, self.systems = spans, []

    def chat_json(self, system, user, think=False, schema=None):
        self.systems.append(system)
        if schema in (content.CHECK_SCHEMA, content.PROOF_SCHEMA):
            return super().chat_json(system, user, think, schema)
        if schema is highlights.CLIPS_SCHEMA:
            return {"clips": [{"start": a, "end": b, "score": s, "title": "t", "description": "d"}
                              for a, b, s in self.spans]}
        return {"clips": []}


def pick(wish="", avoid=()):
    first = ["A Tisza még a kanyarban sem volt akkor."] * 5
    second = ["Az első koncertünk egy kis téren volt régen."] * 5
    words = talk(*first, *second)
    half = words[40]["start"]
    picker = Picker([(0.0, words[39]["end"], 95), (half, words[-1]["end"], 70)])
    transcript = {"language": "hu", "segments": [{"words": words}], "duration": words[-1]["end"]}
    clips = find_highlights(transcript, picker, max_clips=2, min_len=10, max_len=40, instructions=wish, avoid=avoid)
    return half, picker, clips


def test_rough_titles_and_tags_are_not_kept():
    words = talk(*["Az első koncertünk egy kis téren volt régen."] * 5)

    class Rough(Picker):
        def chat_json(self, system, user, think=False, schema=None):
            reply = super().chat_json(system, user, think, schema)
            if schema is highlights.CLIPS_SCHEMA:
                reply["clips"][0].update(title="Elbasztam az egészet", description="Jó este", hashtags=["#szar", "#zene"])
            return reply

    def run(wish):
        transcript = {"language": "hu", "segments": [{"words": words}], "duration": words[-1]["end"]}
        return find_highlights(transcript, Rough([(0.0, words[-1]["end"], 90)]), max_clips=1, min_len=10, max_len=40,
                               title="A nagy koncert", instructions=wish)[0]

    clean, free = run("trágár rész nélkül"), run("")
    assert (clean.title, clean.hashtags, clean.description) == ("A nagy koncert", ["#zene"], "Jó este")
    assert (free.title, free.hashtags) == ("Elbasztam az egészet", ["#szar", "#zene"])


@pytest.mark.parametrize("wish, avoid", [("Politika nélkül.", ()), ("", ("politics",))])
def test_the_picker_leaves_out_what_the_request_or_the_option_says(wish, avoid):
    half, picker, clips = pick(wish, avoid)
    assert clips and all(c.start >= half - 1 for c in clips)
    windows = [s for s in picker.systems if s.startswith("You are a senior short-form")]
    assert windows and all(AVOIDABLE["politics"] in s for s in windows)


def test_without_a_request_nothing_is_checked_or_left_out():
    half, picker, clips = pick("the best parts")
    assert any(c.start < half - 1 for c in clips)
    assert not any("check short video clips (" in s or "Never pick a moment that contains" in s for s in picker.systems)


def test_the_option_comes_from_the_command_line_and_survives_storage():
    args = build_parser().parse_args(["v.mp4", "--avoid", "politics", "profanity"])
    assert options_from_args(args).avoid == ("politics", "profanity")
    assert options_from_args(build_parser().parse_args(["v.mp4"])).avoid == ()
    stored = Options(avoid=("politics",)).to_dict() | {"avoid": ["politics", "weather"]}
    assert Options.from_dict(stored).avoid == ("politics",)
    assert Options.from_dict({}).avoid == ()


def test_the_double_s_forms_of_the_rough_verb_are_rough_and_the_bass_is_not():
    words = [{"word": w, "start": i, "end": i + 0.5} for i, w in enumerate("nem basszák otthon egymást".split())]
    screen = content.Screen(words, ("profanity",))
    assert screen.refused(0, 4) == "profanity"
    assert all(screen.rough(w) for w in ("basszák", "bassza", "basszátok", "kibasszák", "megbasszuk"))
    assert not any(screen.rough(w) for w in ("basszus", "basszusgitár", "basszista", "basszgitáros", "baszk"))

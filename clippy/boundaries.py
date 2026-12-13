"""Where a clip may start and end. A clip starts where a sentence starts and ends where a thought is complete: the
sentence is over and the next one does not carry it on (a connector such as "and" / "de", the answer to a question
it just asked, what a colon announces). Streams and music often come without punctuation, so a clear pause counts
too, a little lower, unless it is a pause inside a sentence: the word before it cannot end one ("the", "and", "a")
or, in a cased transcript, the words after it go on in lower case. Nothing here guesses with an LLM; the clip
picker's payoff check only moves between these. After the last word the moment may still sound (laughter, a shout,
the reaction to a punchline): `landing` keeps the clip open until it has died down. A sign-off line (thanks, "follow
me", "that's it", goodbye) is never where a clip ends, and the candidate ends for the picker's ending choice come
from here too."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from typing import Sequence

import numpy as np

from .playbook import CONNECTORS
from .text import ends_sentence, fold

PAUSE = 0.7
HELD_PAUSE = 2.0
CASED_SHARE = 0.6
BEAT = 0.5
MAX_LANDING = 2.5
QUIET_DROP_DB = 12.0
QUIET_HOLD = 0.3
SPEECH_WINDOW = 2.0
HANGING = frozenset({
    "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "from", "by", "into", "about", "my", "your", "his",
    "her", "our", "their", "its", "this", "these", "those", "is", "are", "was", "were", "be", "been", "am", "i", "you",
    "we", "they", "he", "she", "if", "than", "like", "um", "uh", "just", "very", "really", "gonna", "wanna", "kind",
    "therefore", "however", "whether", "whereas", "while", "before", "after", "during", "between", "through",
    "without", "although", "though", "unless", "until", "which", "that", "where", "when", "because", "cause",
    "az", "egy", "hogy", "ha", "mint", "is", "sem", "csak", "már", "még", "nagyon", "olyan", "ilyen", "ez", "ezt",
    "azt", "én", "te", "ő", "mi", "ti", "ők", "volt", "van", "lesz", "ööö", "öö", "hát", "tehát", "szóval", "viszont",
    "ugyanis", "például", "amikor", "mielőtt", "miközben", "hogyan", "miért", "melyik", "amelyik", "vagyis", "azaz",
    "hiszen", "mivel", "ezért", "illetve", "valamint", "pedig", "akkor", "hanem", "amint", "ahol", "aki", "ami", "amit",
}) | {w for w in ("and", "but", "or", "so", "because", "és", "de", "mert", "vagy", "meg")}
ANSWER_GAP = 1.5
CLAUSE_PAUSE = 4.0
LIST_REACH = 40
START_REACH = 3.0
LEAN_BACK = 10.0
END_OVERFLOW = 12.0
OVERFLOW_SHARE, MIN_OVERFLOW = 0.25, 3.0
AIR = 0.6
SNAP_REACH = 6.0
STRETCHED = 0.8
LONG_PAUSE = 1.0
SIGN_OFF_WORDS = 12
SIGN_OFFS = re.compile("|".join((
    r"(?:(?:ok|okay|so|well|and|right) )*thank(?: you|s)(?: (?:so|very))?(?: much)?"
    r"(?: (?:everyone|everybody|guys|all|again|for (?:watching|listening|having me|coming|joining us|your time|tuning in)))*",
    r"(?:(?:ok|okay|so|well|and|right) )*that(?: is| s|s) (?:it|all)(?: for (?:today|now|this one|this video|this episode))?",
    r"(?:see|catch) you (?:all )?(?:next time|in the next (?:one|video|episode)|soon|later|tomorrow)",
    r"(?:please )?(?:like and subscribe|like and follow|subscribe|follow (?:me|us|the channel|for more)(?: \w+){0,4})",
    r"don t forget to (?:like|subscribe|follow)(?: \w+){0,6}",
    r"(?:bye|goodbye|take care|see you|until next time|stay tuned|cheers)(?: (?:bye|everyone|guys|all))*",
    r"(?:(?:szoval|hat|na|akkor) )*(?:nagyon )?(?:koszonom|koszi|koszonjuk)"
    r"(?: (?:szepen|nagyon|mindenkinek|hogy (?:megneztetek|megnezted|itt voltatok|itt voltal|meghallgattatok|velem voltatok|"
    r"velunk voltatok|meghivtatok)|a figyelmet|a meghivast|a beszelgetest))*",
    r"(?:(?:szoval|hat|na|akkor) )*ennyi (?:volt|lett volna|mara)(?: (?:a|ez a) (?:mai )?(?:video|adas|resz|beszelgetes))?",
    r"(?:szia|szevasz|sziasztok|szervusztok|viszlat|viszontlatasra|pa|csao)(?: (?:mindenkinek|sziasztok|szia|pa|csao))*",
    r"(?:legkozelebb )?(?:talalkozunk|latjuk egymast|folytatjuk)(?: (?:legkozelebb|jovo heten|hamarosan|holnap))?",
    r"(?:kovess|kovessetek|iratkozz fel|iratkozzatok fel|nyomj egy lajkot|nyomjatok egy lajkot)(?: (?:engem|minket|ha tetszett))*",
    r"ha tetszett(?: \w+){0,8}",
    r"(?:jo ejszakat|szep napot|jo szorakozast|vigyazzatok magatokra|vigyazz magadra)(?: \w+){0,3}",
)))

COMPLETE_SENTENCE, COMPLETE_PAUSE, OPEN_SENTENCE, OPEN_PAUSE, NONE = 3, 2, 1, 0, -1
_CLOSERS = "\"”»)'"


def overflow(max_len: float) -> float:
    """How far past the asked maximum a clip may run to finish its thought: a quarter of it, 3 to 12 seconds."""
    return min(END_OVERFLOW, max(MIN_OVERFLOW, OVERFLOW_SHARE * max_len))


def room(max_len: float) -> float:
    """The longest stretch of speech (first word's start to last word's end) that, with the air a clip keeps around
    it, still fits the maximum."""
    return max(0.0, max_len - AIR)


def ceiling(max_len: float, strict: bool = False) -> float:
    """The longest a finished clip may be: the maximum itself when it is a ceiling the user stated (`strict`), else
    the maximum and the overflow a clip may take to finish its thought."""
    return max_len if strict else max_len + overflow(max_len)


def start_time(words: Sequence[dict], i: int) -> float:
    """A clip's start just before word i, with a little air that never reaches into the word before."""
    prev_end = words[i - 1]["end"] + 0.04 if i > 0 else 0.0
    return round(max(0.0, min(words[i]["start"], max(words[i]["start"] - 0.2, prev_end))), 3)


def end_time(words: Sequence[dict], i: int) -> float:
    """A clip's end just after word i, with a little air that never reaches into the word after. A next word
    stretched over most of a second is a timing that swallowed a silence (its sound comes at its end), so the air
    may go into its start then."""
    if i + 1 >= len(words):
        return round(words[i]["end"] + 0.4, 3)
    after = words[i + 1]
    begins = after["start"]
    if after["end"] - after["start"] > STRETCHED:
        begins = max(begins, after["end"] - 0.4)
    return round(max(words[i]["end"], min(words[i]["end"] + 0.4, begins - 0.06)), 3)


def _plain(word: str) -> str:
    return re.sub(r"[^\wáéíóöőúüű]", "", word.lower())


def is_sign_off(sentence: str) -> bool:
    """Whether a whole sentence is a farewell, a thank-you or a "follow me" line, in English or Hungarian."""
    plain = " ".join(re.sub(r"[^a-z0-9]+", " ", fold(sentence)).split())
    return 0 < len(plain.split()) <= SIGN_OFF_WORDS and SIGN_OFFS.fullmatch(plain) is not None


def _cased(words: Sequence[dict]) -> bool:
    """Whether the transcript writes sentence starts in capitals (then a lower-case word after a pause goes on)."""
    firsts = [words[i + 1]["word"].lstrip("\"“„'(¿¡") for i in range(len(words) - 1) if ends_sentence(words[i]["word"])]
    letters = [w[0] for w in firsts if w and w[0].isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) >= CASED_SHARE * len(letters)


def landing(env_db: np.ndarray, hop: float, speech_s: float, room: float) -> float:
    """How long after the last word a clip stays open: at least a beat, and while the sound right after it (laughter,
    a shout, the reaction to the punchline) is still about as loud as the speech before it, until it has stayed quiet
    for a moment, never past `room` (the next words) or MAX_LANDING. `env_db` starts `speech_s` before the last
    word's end."""
    room = max(0.0, room)
    lead = int(round(speech_s / hop))
    if len(env_db) <= lead + 1:
        return min(BEAT, room)
    k = max(1, int(round(0.1 / hop)))
    smooth = np.convolve(env_db, np.ones(k) / k, mode="same")
    speech = smooth[:lead] if lead else smooth[:1]
    quiet = float(np.percentile(speech, 80)) - QUIET_DROP_DB
    tail = smooth[lead:]
    hold = max(1, int(round(QUIET_HOLD / hop)))
    loud = tail >= quiet
    settled = len(tail)
    for j in range(len(tail) - hold + 1):
        if not loud[j:j + hold].any():
            settled = j
            break
    return round(min(room, MAX_LANDING, max(BEAT, settled * hop + 0.2)), 3)


class Boundaries:
    """Every lookup is a binary search over the word times (a long podcast has tens of thousands of words). `strict`:
    the maximum length is a ceiling that no end passes (else a clip may run past it to finish its thought)."""

    def __init__(self, words: Sequence[dict], strict: bool = False):
        self.words = list(words)
        self.strict = strict
        self.cased = _cased(self.words)
        self.starts = [w["start"] for w in self.words]
        self.ends = [w["end"] for w in self.words]
        self.level = [self._end_level(i) for i in range(len(self.words))]
        self.opens = [self._starts(i) for i in range(len(self.words))]
        self.open_at = [i for i, ok in enumerate(self.opens) if ok]
        self.end_at_list = ([j for j, level in enumerate(self.level) if level >= COMPLETE_PAUSE]
                            or [j for j, level in enumerate(self.level) if level >= OPEN_PAUSE])

    def _gap_after(self, i: int) -> float:
        return self.words[i + 1]["start"] - self.words[i]["end"] if i + 1 < len(self.words) else 99.0

    def _ends(self, i: int) -> bool:
        following = self.words[i + 1]["word"] if i + 1 < len(self.words) else None
        return ends_sentence(self.words[i]["word"], following)

    def _held(self, i: int) -> bool:
        """A pause inside a sentence: the word before it cannot end one, it ends on a comma or semicolon (the clause
        goes on), or (in a cased transcript, where the stretch before it has punctuation) the next word goes on in
        lower case without a long silence in between."""
        if _plain(self.words[i]["word"]) in HANGING:
            return True
        bare = self.words[i]["word"].rstrip(_CLOSERS)
        if bare.endswith((",", ";")) and self._gap_after(i) < CLAUSE_PAUSE:
            return True
        if bare.endswith(".") and not self._ends(i):
            return True
        if (i + 1 >= len(self.words) or not self.cased or self._gap_after(i) >= CLAUSE_PAUSE
                or not any(self._ends(k) for k in range(max(0, i - LIST_REACH), i))):
            return False
        nxt = self.words[i + 1]["word"].lstrip("\"“„'(¿¡")
        return bool(nxt) and nxt[0].isalpha() and nxt[0].islower()

    def _list_goes_on(self, i: int) -> bool:
        """The next sentence opens like this one ("People who couldn't sit still. People who had to move."): a list
        or a run of parallel lines that is not over yet."""
        if i + 2 >= len(self.words) or self._gap_after(i) >= HELD_PAUSE:
            return False
        s = i
        while s > 0 and i - s < LIST_REACH and not self._ends(s - 1):
            s -= 1
        if i - s < 1:
            return False
        head = [_plain(self.words[k]["word"]) for k in (s, s + 1)]
        return all(head) and head == [_plain(self.words[k]["word"]) for k in (i + 1, i + 2)]

    def _end_level(self, i: int) -> int:
        word = self.words[i]["word"]
        sentence, pause = self._ends(i), self._gap_after(i) >= PAUSE
        if not sentence and not pause:
            return NONE
        if not sentence and self._held(i):
            return NONE
        if i + 1 >= len(self.words):
            return COMPLETE_SENTENCE if sentence else COMPLETE_PAUSE
        bare = word.rstrip(_CLOSERS)
        carried = (_plain(self.words[i + 1]["word"]) in CONNECTORS or bare.endswith(":")
                   or (bare.endswith("?") and self._gap_after(i) < ANSWER_GAP) or (sentence and self._list_goes_on(i)))
        if sentence:
            return OPEN_SENTENCE if carried else COMPLETE_SENTENCE
        return OPEN_PAUSE if carried else COMPLETE_PAUSE

    def _starts(self, i: int) -> bool:
        return i == 0 or self._ends(i - 1) or (self._gap_after(i - 1) >= PAUSE and not self._held(i - 1))

    def duration(self, i0: int, i1: int) -> float:
        return self.ends[i1] - self.starts[i0]

    def reach(self, max_len: float) -> float:
        """The longest stretch of speech from a first word to an end word that a clip of this maximum may hold."""
        return room(max_len) if self.strict else max_len + overflow(max_len)

    def _upto(self, i0: int, max_dur: float) -> range:
        """Word indices from i0 whose end is within max_dur of word i0's start."""
        return range(i0, bisect_right(self.ends, self.starts[i0] + max_dur))

    def index_at_start(self, t: float) -> int | None:
        """The first word that starts at or after `t`."""
        i = bisect_left(self.starts, t)
        return i if i < len(self.words) else None

    def start_near(self, t: float, reach: float = START_REACH) -> int | None:
        """The sentence start at or shortly before `t`, else the next one after it. A sentence that opens with a
        connector ("and…", "mert…") leans on the one before it, so that one is taken too when it is short."""
        first = self.index_at_start(t - 0.35)
        if first is None:
            return None
        back = next((i for i in range(first, -1, -1) if self.opens[i]), None)
        if back is not None and self.words[back]["start"] >= t - reach:
            start = back
        else:
            start = next((i for i in range(first, len(self.words)) if self.opens[i]), first)
        if _plain(self.words[start]["word"]) in CONNECTORS:
            earlier = next((i for i in range(start - 1, -1, -1) if self.opens[i]), None)
            if earlier is not None and self.words[start]["start"] - self.words[earlier]["start"] <= LEAN_BACK:
                return earlier
        return start

    def end_near(self, i0: int, t: float, min_len: float, max_len: float) -> int | None:
        """The end for a clip from word i0 whose picker wanted it to end near `t`: a complete thought inside the
        length limits (the one nearest `t`), else the first complete one a little past the maximum (up to 12 s past
        it when nothing nearer is complete), else a sentence end that the next sentence carries on, else the clearest
        pause. Never inside a run of words. A strict maximum is never passed: the nearest complete thought inside it,
        else a looser end inside it."""
        extra = 0.0 if self.strict else overflow(max_len)
        high = room(max_len) if self.strict else max_len
        span = self._upto(i0, high + extra)
        if not span:
            return None

        def near(level: int, lo: float, hi: float) -> int | None:
            js = [j for j in span if self.level[j] == level and lo <= self.duration(i0, j) <= hi]
            return min(js, key=lambda j: abs(self.words[j]["end"] - t)) if js else None

        def first(level: int, lo: float, hi: float) -> int | None:
            return next((j for j in span if self.level[j] == level and lo < self.duration(i0, j) <= hi), None)

        inside = [near(COMPLETE_SENTENCE, min_len, high), near(COMPLETE_PAUSE, min_len, high)]
        past = [] if self.strict else [first(COMPLETE_SENTENCE, max_len, max_len + extra),
                                       first(COMPLETE_PAUSE, max_len, max_len + extra)]
        for found in (*inside, *past):
            if found is not None:
                return found
        wider = self._upto(i0, max_len + END_OVERFLOW)
        for level in (COMPLETE_SENTENCE, COMPLETE_PAUSE) if not self.strict else ():
            found = next((j for j in wider if self.level[j] == level and self.duration(i0, j) > max_len), None)
            if found is not None:
                return found
        loose = [j for j in span if self.level[j] >= OPEN_PAUSE and self.duration(i0, j) >= 0.6 * min_len]
        if loose:
            return min(loose, key=lambda j: (-self.level[j], abs(self.words[j]["end"] - t)))
        tail = [j for j in span if self.duration(i0, j) >= 0.6 * min_len]
        return max(tail, key=self._gap_after) if tail else None

    def asks(self, j: int) -> bool:
        """Whether word j ends a question."""
        return self.words[j]["word"].rstrip(_CLOSERS).endswith("?")

    def sentence_start(self, j: int) -> int:
        """The first word of the sentence that ends at word j."""
        k = bisect_right(self.open_at, j) - 1
        return self.open_at[k] if k >= 0 else 0

    def signs_off(self, j: int) -> bool:
        """Whether the sentence ending at word j is a farewell or a "follow me" line."""
        first = self.sentence_start(j)
        return j - first < SIGN_OFF_WORDS and is_sign_off(" ".join(w["word"] for w in self.words[first:j + 1]))

    def without_sign_off(self, i0: int, i1: int, min_dur: float) -> int:
        """The end of a clip (word i1) moved back over the sign-off sentences it ends on, as long as `min_dur` of
        the clip is left."""
        while i1 > i0 and self.level[i1] >= OPEN_SENTENCE and self.signs_off(i1):
            first = self.sentence_start(i1)
            if first <= i0 or self.duration(i0, first - 1) < min_dur:
                break
            i1 = first - 1
        return i1

    def end_candidates(self, i0: int, i1: int, min_len: float, max_len: float, turns: Sequence[float] = (),
                       limit: int = 3) -> list[int]:
        """Up to `limit` words where the clip from word i0 could end, in time order: its present end (word i1), the
        next complete end after it, the end of the speaker's turn or the next long pause after it, and the last
        complete end before it (first when the clip ends on a question or in somebody else's turn). Complete
        ends only, within the length limits, never a sign-off. `turns` are the times where a speaker's sentence is
        followed by another voice."""
        ends = [j for j in self.complete_ends(i0, self.reach(max_len)) if not self.signs_off(j)]
        later = [j for j in ends if j > i1]
        turn_ends = {self.index_at_end(t) for t in turns}
        structural = next((j for j in later[1:] if j in turn_ends or (
            j + 1 < len(self.words) and self._gap_after(j) >= LONG_PAUSE)), None)
        before = [j for j in ends if j < i1 and self.duration(i0, j) >= min_len]
        back = before[-1] if before else None
        tail = self.asks(i1) or any(
            i1 - 15 <= j < i1 for j in turn_ends if j is not None and j >= i0)
        nxt = later[0] if later else None
        wanted = [i1, nxt, back, structural] if tail else [i1, nxt, structural, back]
        return sorted(list(dict.fromkeys(j for j in wanted if j is not None))[:limit])

    def complete_ends(self, i0: int, max_dur: float) -> list[int]:
        """Every complete end after word i0 up to a duration, in order (for moving an end by whole sentences)."""
        return [j for j in self._upto(i0, max_dur) if self.level[j] >= COMPLETE_PAUSE]

    @staticmethod
    def _toward(times: list[float], t: float, later: bool, reach: float) -> int | None:
        """Index of the first time at or after `t` (or the last at or before it) no further than `reach` away."""
        k = bisect_left(times, t - 0.05) if later else bisect_right(times, t + 0.05) - 1
        return k if 0 <= k < len(times) and abs(times[k] - t) <= reach else None

    def start_at(self, t: float, later: bool, reach: float = SNAP_REACH) -> float | None:
        """A start time moved to a sentence start: the first at or after `t`, or the last at or before it, within
        `reach`; past that (fast speech without punctuation or pauses) the start of the nearest word that way."""
        k = self._toward([self.starts[i] for i in self.open_at], t, later, reach)
        if k is not None:
            return start_time(self.words, self.open_at[k])
        k = self._toward(self.starts, t, later, reach)
        return start_time(self.words, k) if k is not None else None

    def end_at(self, t: float, later: bool, reach: float = SNAP_REACH) -> float | None:
        """An end time moved to a complete end: the first at or after `t`, or the last at or before it, within
        `reach`; else a sentence end or pause that the next words carry on, else the end of the nearest word. A
        rant without punctuation never sends the end tens of seconds away from where it was asked to be."""
        for found in (self.end_at_list, [j for j, level in enumerate(self.level) if level >= OPEN_PAUSE]):
            k = self._toward([self.ends[j] for j in found], t, later, reach)
            if k is not None:
                return end_time(self.words, found[k])
        k = self._toward(self.ends, t, later, reach)
        return end_time(self.words, k) if k is not None else None

    def sentence_at(self, t: float) -> tuple[int, int] | None:
        """First and last word of the sentence being spoken at `t`; None in a pause or outside the speech."""
        inside = bisect_right(self.starts, t) - 1
        if inside < 0 or (t > self.ends[inside] and (inside + 1 >= len(self.words) or self.level[inside] >= OPEN_PAUSE)):
            return None
        first = next(i for i in range(inside, -1, -1) if self.opens[i])
        last = next((j for j in range(inside, len(self.words)) if self.level[j] >= OPEN_PAUSE), len(self.words) - 1)
        return first, last

    def cut_point(self, t: float) -> float:
        """A cut at `t` moved out of the sentence it falls in, to whichever edge of that sentence is nearer, so the
        sentence goes or stays whole; a cut in a pause stays where it is."""
        sentence = self.sentence_at(t)
        if sentence is None:
            return t
        first, last = sentence
        if t - self.words[first]["start"] <= self.words[last]["end"] - t:
            return start_time(self.words, first)
        return self.after(last)

    def after(self, i: int) -> float:
        """Just after word i, before the next word starts."""
        later = self.words[i]["end"] + 0.06
        return round(min(later, self.words[i + 1]["start"]) if i + 1 < len(self.words) else later, 3)

    def index_at_end(self, t: float) -> int | None:
        """The last word that ends by `t`."""
        i = bisect_right(self.ends, t + 0.05) - 1
        return i if i >= 0 else None

    def span_issues(self, i0: int, i1: int) -> list[str]:
        """Structural transcript issues on the word slice i0..i1 (mid-sentence cuts, dangling words, loops)."""
        if i0 < 0 or i1 >= len(self.words) or i1 < i0:
            return ["empty_span"]
        issues: list[str] = []
        if not self.opens[i0]:
            issues.append("start_mid_sentence")
        if _plain(self.words[i0]["word"]) in CONNECTORS and i0 > 0:
            issues.append("dangling_start")
        last_raw = self.words[i1]["word"].strip()
        if self.level[i1] == NONE:
            issues.append("end_mid_sentence")
        if (not self._ends(i1) and _plain(last_raw) in HANGING) or last_raw.rstrip(_CLOSERS).endswith((",", ";", ":", "-", "—", "–")):
            issues.append("hanging_end")
        if self.asks(i1) and i1 + 1 < len(self.words):
            issues.append("unanswered_question")
        if self.signs_off(i1):
            issues.append("sign_off_end")
        text = " ".join(w["word"] for w in self.words[i0:i1 + 1])
        if text.count('"') % 2 == 1 or text.count("„") != text.count("”"):
            issues.append("unclosed_quote")
        tokens = [_plain(w["word"]) for w in self.words[i0:i1 + 1] if _plain(w["word"])]
        if len(tokens) >= 8:
            for n in (1, 2, 3):
                run = 1
                for k in range(n, len(tokens) - n + 1, n):
                    if tokens[k:k + n] == tokens[k - n:k]:
                        run += 1
                        if run >= 4:
                            issues.append("hallucination_loop")
                            break
                    else:
                        run = 1
                if "hallucination_loop" in issues:
                    break
        return issues

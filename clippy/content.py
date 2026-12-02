"""What a clip must not contain. Two checks of its words need no model: a video's opening teaser (cut together from
moments that come again later, where they are whole) is never a clip, and rough words, and the plainest words of
politics and sensitive topics, keep a clip out when the request says so. What only the context tells (a party named
like a river) the LLM judges clip by clip, and only for the topics that were asked to be left out. Politics it
marks too easily (a musician who shares a name with a politician), so there it has to quote the words that show it."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from typing import Sequence

from .text import fold
from .tools import log

AVOIDABLE = {
    "profanity": "swear words, vulgar or obscene language, slurs, insults in rough words",
    "politics": "politics: parties, politicians, governments, elections, voting or political opinions and protest, "
                "also when a party or a politician is only named",
    "sensitive": "addiction, alcoholism, drugs, suicide, self-harm, sexual abuse, violence against a person, serious "
                 "illness or a death in the family",
}
PLAIN = {
    "profanity": re.compile(
        r"fasz(?!l|agyulladas)|(?:le|meg|ki|el|be|szet|at|fel|ossze|ra)?ba(?:s?sz(?!k|t(?:er|ion)|us|ist|gitar)|zd|zm)|"
        r"pics[aa]|geci|kurv|pina(?:$|k$|ja|t$|ba)|seggfej|buzi|(?:le|be|el|meg|ki|fel|ossze)?szar(?!v|m|k|d|ac|ny|az|ad|it|u(?!l|nk))|any(?:jaba|adba)$|"
        r"(?:mother)?fuck|(?:bull)?shit(?!ak)|bitch|asshole|cunt"),
    "politics": re.compile(
        r"politik|politic|fidesz|orban(?:$|ek|t$|nak|rol|viktor)|gyurcsany|kormany(?:part|valt|fo)|parlament|"
        r"ellenzek|parliament|republicans?$|democrats?$|trump$"),
    "sensitive": re.compile(
        r"ongyilk|alkoholi[sz]|fuggoseg|drog|kabitoszer|suicid|alcoholi[sc]|addict|overdos|heroin|cocaine|kokain"),
}
NAMED = {
    "profanity": r"tragar\w*|karomkod\w*|csunya\s+(?:szo|besz)\w*|profan\w*|swear\w*|curs(?:e|ing)\w*|vulgar\w*",
    "politics": r"politik\w*|politic\w*|part(?:ok|politika)",
    "sensitive": r"erzekeny\s+tema\w*|fuggoseg\w*|alkohol\w*|drog\w*|sensitive\s+topic\w*|addiction\w*|drugs?",
}
NOT_BEFORE = r"\b(?:no|without|avoid|skip|never|exclude|kerul\w*|mellozd?)(?:\s+\w+){0,3}?\s+(?:%s)\b"
NOT_AFTER = r"\b(?:%s)(?:\s+\w+){0,2}?\s+(?:nelkul|mentes\w*|ne\s+legyen|kihagy\w*|kerul\w*|free)\b"

TEASER_VIDEO = 600.0
TEASER_WITHIN = 180.0
TEASER_AGAIN = 120.0
TEASER_RUN = 5
TEASER_MIN = 8
NEAR = {"politics": 30.0}
PROVE = ("politics",)
BATCH = 6
CHECK_CHARS = 2500

CHECK_PROMPT = """You check short video clips ({language}) before they are posted. The owner does not want these topics:
{topics}
Each clip comes with everything that is said in it. The words come from speech recognition: names and words may be
misspelled, and a name may mean something else here than usual (a party can be named like a river), so judge by what
the clip is about. For each clip list the unwanted topics it contains, even in one sentence. A clip that only mentions
work, music, money, fame, stage fright, tiredness or an ordinary argument contains none of them.
Return ONLY JSON with every id: {{"clips": [{{"id": <id>, "topics": [<topic keys>]}}]}}"""
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"},
                       "topics": {"type": "array", "items": {"type": "string", "enum": list(AVOIDABLE)}}},
        "required": ["id", "topics"]}}},
    "required": ["clips"],
}

PROOF_PROMPT = """A quick first reader marked this short video clip ({language}) as containing:
{topic}
First readers are often wrong. Names of musicians, bands, shows, towns and countries, the music business, lawsuits,
borders, travel and the history of a band are not politics, and a person may only share a name with a politician. The words come from speech recognition: names and
words may be misspelled. Read the whole clip, decide what its words really mean, and copy the words that show the
topic exactly as they stand in the clip. When no words show it, the clip does not contain it.
Return ONLY JSON: {{"quote": "<3 to 15 words copied from the clip, or empty>", "contains": true | false}}"""
PROOF_SCHEMA = {
    "type": "object",
    "properties": {"quote": {"type": "string"}, "contains": {"type": "boolean"}},
    "required": ["quote", "contains"],
}


def asked(wishes: str) -> tuple[str, ...]:
    """The topics a request says to leave out: "politika nélkül", "trágár rész nélkül", "no politics or swearing".
    The two have to stand close together: "the parts about politics, without ads" asks for politics."""
    text = fold(wishes)
    return tuple(topic for topic, names in NAMED.items()
                 if re.search(NOT_BEFORE % names, text) or re.search(NOT_AFTER % names, text))


def wanted(avoid: Sequence[str], wishes: str) -> tuple[str, ...]:
    """Every topic to leave out, set as an option or said in the request, each once."""
    named = {*(avoid or ()), *asked(wishes or "")}
    return tuple(topic for topic in AVOIDABLE if topic in named)


def rule(avoid: Sequence[str]) -> str:
    """The picker's own rule, so its few candidates per window are not spent on clips that fall out later."""
    if not avoid:
        return ""
    return ("\n\nNever pick a moment that contains any of these, not even in one sentence, however strong it is:\n"
            + "\n".join(f"- {AVOIDABLE[topic]}" for topic in avoid))


def _plain(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", fold(word))


def teaser_words(words: Sequence[dict], plain: Sequence[str]) -> list[int]:
    """The words of the first minutes that start a run of TEASER_RUN words which is said again, word for word, at
    least TEASER_AGAIN seconds later. A video under TEASER_VIDEO seconds has no teaser: there a repeat is a chorus."""
    if not words or words[-1]["end"] < TEASER_VIDEO:
        return []
    runs: dict[tuple[str, ...], float] = {}
    for i in range(len(words) - TEASER_RUN + 1):
        runs[tuple(plain[i:i + TEASER_RUN])] = words[i]["start"]
    return [i for i in range(len(words) - TEASER_RUN + 1) if words[i]["start"] < TEASER_WITHIN
            and runs[tuple(plain[i:i + TEASER_RUN])] - words[i]["start"] >= TEASER_AGAIN]


class Screen:
    """The checks of one video's clips, for the topics to leave out (none: only the teaser check)."""

    def __init__(self, words: Sequence[dict], avoid: Sequence[str] = ()):
        self.words, self.avoid = words, tuple(avoid)
        plain = [_plain(w["word"]) for w in words]
        self.starts = [w["start"] for w in words]
        self.teaser = teaser_words(words, plain)
        self.teaser_end = words[self.teaser[-1]]["end"] if len(self.teaser) >= TEASER_MIN else 0.0
        self.hits = {topic: [i for i, word in enumerate(plain) if PLAIN[topic].match(word)
                             and "szár" not in words[i]["word"].lower()] for topic in self.avoid}

    def _span(self, start: float, end: float) -> tuple[int, int]:
        return bisect_left(self.starts, start - 0.05), bisect_right(self.starts, end)

    @staticmethod
    def _within(found: list[int], a: int, b: int) -> int:
        return bisect_left(found, b) - bisect_left(found, a)

    def refused(self, start: float, end: float) -> str:
        """Why the words alone rule a clip out ("teaser" or a topic), or "". A political passage goes on around its
        plain words, so for politics the words said shortly before and after the clip count too."""
        a, b = self._span(start, end)
        if start < self.teaser_end:
            return "teaser"
        for topic, found in self.hits.items():
            near = NEAR.get(topic, 0.0)
            if self._within(found, *(self._span(start - near, end + near) if near else (a, b))):
                return topic
        return ""

    def rough(self, text: str) -> bool:
        """Whether a written text (a title, a description) has rough words that were asked to be left out."""
        return "profanity" in self.avoid and any(
            PLAIN["profanity"].match(_plain(word)) and "szár" not in word.lower() for word in text.split())

    def text(self, start: float, end: float) -> str:
        a, b = self._span(start, end)
        return " ".join(w["word"].strip() for w in self.words[a:b])[:CHECK_CHARS]

    def unwanted(self, llm, spans: dict[int, tuple[float, float]], language: str) -> dict[int, list[str]]:
        """Which of the clips (id: start, end) the LLM finds an unwanted topic in (PROVE: and can prove it). A part of
        the check that fails is logged and lets its clips through: the words were checked already."""
        texts = {k: text for k, span in spans.items() if (text := self.text(*span))}
        if not self.avoid or not texts:
            return {}
        prompt = CHECK_PROMPT.format(language=language,
                                     topics="\n".join(f"- {topic}: {AVOIDABLE[topic]}" for topic in self.avoid))
        ids, found = list(texts), {}
        for n in range(0, len(ids), BATCH):
            part = ids[n:n + BATCH]
            try:
                reply = llm.chat_json(prompt, "\n\n".join(f"id={k}\n{texts[k]}" for k in part), think=False,
                                      schema=CHECK_SCHEMA)
            except Exception as exc:
                log(f"[hook] WARNING: {len(part)} clips were only checked by their words ({type(exc).__name__})")
                continue
            for item in reply.get("clips", []) if isinstance(reply, dict) else []:
                try:
                    k, topics = int(item["id"]), [topic for topic in self.avoid if topic in item["topics"]]
                except (KeyError, ValueError, TypeError):
                    continue
                if k in part and topics:
                    found[k] = topics
        proven = {k: [topic for topic in topics
                      if topic not in PROVE or self._proven(llm, texts[k], topic, language)]
                  for k, topics in found.items()}
        return {k: topics for k, topics in proven.items() if topics}

    @staticmethod
    def _proven(llm, text: str, topic: str, language: str) -> bool:
        """The second look at one marked clip. When it fails, the first answer stands: the topic was asked to be left
        out."""
        try:
            reply = llm.chat_json(PROOF_PROMPT.format(language=language, topic=AVOIDABLE[topic]), text, think=True,
                                  schema=PROOF_SCHEMA)
            quote = " ".join(filter(None, map(_plain, str(reply["quote"]).split())))
            contains = reply["contains"] is True
        except Exception as exc:
            log(f"[hook] WARNING: a marked clip was not read again ({type(exc).__name__})")
            return True
        return contains and bool(quote) and quote in " ".join(filter(None, map(_plain, text.split())))

# Short-form playbook

What works for clips on TikTok, YouTube Shorts and Instagram / Facebook Reels, and where Clippy applies it. The rules
live in one module, [`clippy/playbook.py`](../clippy/playbook.py): clip picking, hook writing, the chat editor and the
chat assistant all read them from there.

Platforms publish no thresholds. Most numbers below come from vendor blogs and single studies (research from
November 2026); treat them as starting points to test, and let your own retention graph decide.

## The first three seconds

Most viewers who leave, leave before the third second (Instagram measures it as *skip rate*). Strong openings:

| Hook type | What it is | Shape |
| --- | --- | --- |
| cold open | starts mid-thought on the strongest, most specific sentence | *[guest] on why [counterintuitive claim]* |
| tension | a position viewers want to argue with (not rage bait) | *most [group] get [X] wrong* |
| open loop | a surprising act and its stake, resolved later | *he did [X] and it cost him [Y]* |
| payoff first | the result before its cause; clips under 20 s | *what happened after [X]* |
| benefit | a direct benefit for a specific viewer | *if you [situation], do this instead* |
| question | a specific question the clip answers, never "did you know" | *why did [name] stop [X]?* |
| reaction | the peak of a reaction or surprise | *nobody expected this* |
| contrarian | the speaker contradicts the common belief | *everyone says [X]; [name] says the opposite* |

Weak openings: title cards, logos, slow zooms, filler and bridge words ("so", "anyway", "szóval", "hát").

The hook is the clip itself: what is said or shown in its first seconds. Clippy starts each clip on that moment.

**Opening text** (the box over the first 3 s) only supports it and adds a layer the speech does not (the captions already repeat it): the why-you-should-care or the open
question, at most 7 words, honestly paid off with the speaker's own words. No quotes the speaker did not say.

**Clippy:** the picker scores the opening (HOOK 25 of 100), rejects windows that start with filler, writes the
opening text with the hook's type, keeps it to 7 words, and writes a **B opening text** for an A/B test. A short video
(a TikTok, a Reel) is kept whole and gets no opening text: its own first seconds are already its hook.

## Picking the moment

Score 0-100: hook 25, standalone 20 (no unresolved "he / that / it"), payoff 20 (setup → tension → payoff, ends right
after it), emotion 15, quotable 10, relevance 10. Emotion scores highest for a known person (an artist, a guest) honestly
telling something hard, vulnerable or surprising: on the owner's own channels such interview clips had a median of 3507
TikTok views against 740 for the account's other posts (one account, so a hint and not a law). Risks lower the score: needs context (−10), could be misquoted
(−20), claims about a real person or company (−30), spoiler (−10), copyrighted music in the background (−10).

**Length:** the shortest cut that delivers one complete idea. Test 20-45 s; a story may run 60-90 s. One study of
108 000 Shorts found median views peaking at 11-20 s. Under 20 s the payoff may come first; longer narrative clips
open on the tension and stop about 2 s after the payoff.

**Left out on request:** "no politics", "trágár rész nélkül" in the request, or `--avoid`, is a rule and not a
wish (`clippy/content.py`). Clips with rough words or the plainest words of a topic fall out before the comparison;
the model then reads every other candidate for the topics that only the context shows. Politics is marked too
easily (a musician who shares a name with a politician), so there the model reads a marked clip again, with
reasoning, and has to quote the words that show it; plain political words within 30 seconds of a clip count too,
because the passage goes on around them. When a start or end moves
later, the longer clip is checked again, and goes back if it took in something unwanted. Without such a request
nothing is left out, so a stream keeps its language.

**Last in line:** a clip under the asked minimum length, and in an interview one where the host speaks at least 70% of
the time, only goes out when nothing better is left. The host is the speaker whose sentences are clearly more often
questions than anybody else's; when nobody stands out, only the length counts.

**Opening teasers:** podcasts often open with moments cut together from later on. In a video of at least ten
minutes, words of the first three minutes that come back word for word at least two minutes later mark such a teaser, and it never becomes a clip: the moment
is found where it is whole, so no clip starts before the teaser's end.

**Where a clip ends:** a clip ends on a complete thought, never on a sign-off line (thanks, "follow me", "that's it",
goodbye; in Hungarian "köszönöm", "ennyi volt", "sziasztok", "kövess"). Sign-offs at the end are cut off without the
model (`clippy/boundaries.py`). For every ending the model then chooses, it does not answer yes or no: up to three
complete ends are numbered with letters (the present end, the next sentence end, the end of the speaker's turn or the
next long pause, the one before) and the model picks the one where the thought or payoff is complete. It is asked twice
with the letters the other way round, because small models lean on the first or the "A". Both runs choosing the same end
moves it there; when they differ the end both accept stays or is taken (never a question), else the clip keeps its end.
An end on a question gives way to the next end that is not one: the answer follows. Pause length comes free from the
word timings; a pitch-fall feature was not added (no labelled endings to show it helps). Pipecat's Smart Turn model does
not list Hungarian among its 23 languages, so it is not used.

**Post texts must not claim more than the clip says** (`clippy/claims.py`). After the texts are written, one batched
step per video (three clips a call, with reasoning) lists the factual claims of every title, B title, description,
opening text, B opening text and question, and for each claim has to quote the supporting words of the clip, word for
word. A claim whose quote is missing or not in the clip is unsupported, and its text is rewritten from the supported
content only (changed as little as possible, within the same limits, adding no new number). When no usable rewrite
comes the text stays as it was and the clip is marked *check before posting* (nothing is left out or replaced: the
model also flags true claims whose quote it copies loosely). It exists for the failures measured on every model: a
statement turned round, a line given to the wrong person, two events added into one number, an invented record or
"last time". Questions that state nothing are left alone, and a clip with hardly any speech is not checked.

**Topic borders (`CLIPPY_PICK_TOPICS=on`, off by default):** a clip is one complete idea, so it should not run across a
change of subject. Clippy can have the model mark
where a new topic starts in the transcript (a minute to eight minutes each, with a short label), and a candidate that
crosses such a border keeps the side that holds most of it and starts and ends on a whole thought again. The topic's
label goes into the comparison as context.

**A steadier choice (`CLIPPY_PICK_COMPARE=on` and `CLIPPY_PICK_SPLITS=2`, off by default):** the model scores each
transcript window once, so a moment that a window border cuts in two may be
missed, and one long list of candidates is read with a bias for its first and last entries. Clippy reads the windows
twice (the second split's borders half a window away; moments both find count for more) and compares the candidates
in small groups of 3-4, each group twice in opposite orders, and fits one strength per candidate from those answers
(Bradley-Terry). The risk penalty is applied to that strength, and the best few are then read side by side once to
drop duplicates and polish the hooks. Measured on five podcasts (two picks each, against the old picker): the picks were no closer to the creator's own and picking took about 50% longer, so both stay switches. Off, the window scores lead
into the one side-by-side list as before.

**Clippy:** the rubric above, sentence-aligned cuts, a global re-rank that avoids duplicates and risky picks, and the
risks shown on the card (*check before posting*).

## Inside the clip

- Captions on (many watch muted), word by word, readable; do not highlight every word. Minimal styles are replacing
  the loud neon look.
- Safe zone: platform buttons cover the bottom ~20% and the right edge. **Clippy** keeps captions 120 px from the sides
  and above the bottom fifth, the hook at the top.
- Pacing: cut dead air and fillers, a visual change every 3-6 s. **Clippy** removes silences and fillers, punches in
  on jump cuts and on new sentences every few seconds, and keeps the face centred.
- Music: talking clips rarely need it; if added, quiet (−18 to −24 dB), ducked under speech, royalty-free.
  **Clippy** adds music at −20 dB with ducking by default.

## The end and the post

- CTA after the payoff, short and low-friction: a comment question or "part 2 on my profile"; the full-episode link
  goes in the pinned comment, not a spoken ad. A last line that flows back into the first can make the clip loop.
- Title: max 70 characters, the guest or topic keyword early (TikTok counts search value). 2-5 specific hashtags.
- Posting: consistency wins; 2-5 posts a week gave a strong lift in a Buffer study of 100 000+ creators, clip
  channels post 1-3 a day. Pick times from your own analytics.

**Clippy:** every clip gets a **comment question**; *Copy text* puts the title, the question and the hashtags on the
clipboard, and the `.txt` next to the video adds the pinned comment with the source link, both hooks, the risks and a
credit reminder. In the chat, "use the B hook" or "put the question at the end" is enough.

## Originality and rights

- Clip your own content, or with permission, or inside an official clipping campaign. YouTube ("inauthentic
  content"), Instagram (aggregator demotion) and TikTok (Creator Rewards: original videos over 1 minute) all reward
  added value: your own edit, commentary, credit to the source.
- Never post another app's watermark to Reels; your own small logo is fine.
- Popular songs may be muted on business accounts and trigger Content ID: copy a trend's format, not its audio.
- Game footage (e.g. GTA VI): Rockstar allows only non-commercial fan use; avoid story spoilers, isolated cutscenes and
  the in-game radio.

## Measuring

A drop before 5 s is a hook problem; a steady drop at 10-30 s is a weak middle. Post the same moment with the two hooks
about a week apart and compare. Watch viewed-vs-swiped (Shorts: Analytics → Content → Shorts), skip rate (Instagram)
and completion (TikTok). For trends, spend 15 minutes a week in TikTok Creative Center (Hungary plus a bigger market)
and YouTube Studio Trends.

Ask the chat any of this ("how long should TikTok clips be?"): the assistant answers from the same playbook.

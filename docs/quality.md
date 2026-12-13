# Output quality

What each stage of the pipeline does for the picture, the sound and the captions.

## Stage by stage

| Area | What it does |
|---|---|
| **Source** | Downloads the best SDR quality up to 4K: a 9:16 crop of 4K is downscaled, so it stays sharp. Skips AV1 and HDR (slow decode, washed-out colours). Takes the best Opus audio. |
| **Voice isolation** | Demucs (htdemucs, GPU) splits the soundtrack into voice and music/noise. Transcription and alignment run on the clean voice, so a music bed does not confuse them. `--duck 6` lowers the music by 6 dB under speech in the final mix. |
| **Word alignment** | Forced alignment (torchaudio MMS_FA, as WhisperX does) puts every word on 20 ms acoustic frames. Highlights land on the syllable and cuts land on real word boundaries. |
| **Transcription** | On the GPU the whole video is heard with `large-v3-turbo` (quick, and it leaves out fewer 30 s windows than `large-v3`), then the picked clips again with `large-v3` for their words, a stretch it leaves out heard again alone (`CLIPPY_WHISPER_DRAFT=off`: `large-v3` for all). The video title and the `--vocab` names are re-applied as hotwords to every 30 s window. A guard stops repetition loops and invented text in silence, and the VAD keeps 400 ms of padding so word onsets are not clipped. |
| **Clip selection** | The LLM reads the transcript sentence by sentence. On long videos it compares the candidates against each other and polishes the hooks. Cuts snap to word boundaries and never touch the neighbouring word or breath. |
| **Tight edit** | Removes silences longer than 0.45 s and filler words (um, öö). It cuts only where it is actually quiet, so laughter, applause and music after a punchline stay. Cut points are refined on the audio envelope and snapped to the frame grid, and every join has a click-free 6 ms fade. |
| **Camera** | The virtual camera cuts where the source cuts (shot detection). YuNet faces with eye and mouth landmarks give the active speaker from mouth motion (minus head motion), with hysteresis. Two faces share the frame when they fit. Inside a dead zone the camera holds still; beyond it a critically damped spring follows (no shake, no overshoot), with a hard cut on a speaker change. |
| **Layout per shot** | Speaking faces get a tracking crop; B-roll, screens, crowds and gameplay show the full frame on a blurred backdrop. Flash shots never switch the layout. |
| **Zoom** | Tightens wide shots and adds a ~10 % punch-in on every jump cut and every few sentences. The zoom is limited by the source resolution, so the picture never gets soft. |
| **Image** | Sub-pixel Lanczos sampling (smooth pans, no pixel stepping), the correct BT.709 matrix in and out, a light sharpen when upscaling, NVENC p7 HQ with AQ at CQ 17 (or x264 slow CRF 16). |
| **Sound** | Rumble cut below 75 Hz, less mud, more presence (for phone speakers), a 2.5:1 compressor, two-pass linear loudnorm to −14 LUFS / −1 dBTP, 48 kHz AAC 256k. |
| **Captions** | Appear ~2 frames before the voice, so they feel in sync. No blinking on short pauses, a minimum on-screen time, soft outline and a "pop" on the highlighted word. |

## Hook scoring

The LLM scores every candidate from 0 to 100 (the rules are in `clippy/playbook.py`, explained in
[playbook.md](playbook.md)):
- **Hook, 25 pts:** the first sentence grabs attention within 2-3 s: a specific claim, a question, tension, or it
  starts mid-action. It never starts with a filler or bridge word.
- **Standalone, 20 pts:** it makes sense without the rest of the video.
- **Payoff, 20 pts:** a complete mini-arc that ends once the punchline has landed and the laugh or reaction after it is over.
- **Emotion, 15 pts:** humour, conflict or surprise.
- **Quotable, 10 pts:** it has a line people would share.
- **Relevance, 10 pts:** one sharp idea that matters to this audience.

Risks (needs context, misquote, claims about a real person, spoiler, background music) lower the score. The hook
text never repeats the first spoken line; it adds curiosity instead, and the clip must deliver what it promises
(ethical clickbait). Each clip also gets a B hook of another type and a comment question.

## Reactions: peaks without words

In gameplay and streams the best moment is often not something said: a clutch kill, a scream, the chat going wild.
Before picking, Clippy reads the whole video for reactions (`clippy/signals.py`):

| Signal | How it is read | Cost |
| --- | --- | --- |
| **Loud** | the sound's level every 0.5 s against its own surroundings (median and median deviation over 90 s), so a stream that gets louder over hours does not count as one long peak; silence never does | a few seconds per hour |
| **Laughter** | heard in the voice stem by the YAMNet sound event model (below), and laughing words in the transcript (haha, lol, xd, *(laughs)*, nevet) | ~45 CPU s per hour of audio; the words are free |
| **Applause, cheering** | heard in the music/noise stem by YAMNet (clapping, applause, cheering) | ~50 CPU s per hour of audio |
| **Action** | how much the picture changes between keyframes (only keyframes are decoded, tiny and grey); skipped for videos with a keyframe in nearly every frame, where it would be slow | seconds for a Twitch VOD |
| **Chat** | a YouTube stream replay's chat (downloaded with the video): messages per 5 s against the stream's usual rate, and what the chat wrote; messages from before the stream are left out | seconds |
| **Replayed** | YouTube's Most Replayed curve (about 100 parts per video, read with the page): a part rewatched far more than its surroundings (median and median deviation over 15 parts). The opening never counts, a lone spike where a chapter starts is a jump to it, and spikes on an even beat (automatic mid-roll ads) drop the curve | free |

The picture is read when the video is already here, or when little is said (less than a third of the time), since
then it is worth waiting for the download. Twitch keeps its VOD chat from downloaders, so Twitch VODs are read by
their sound and picture. The result is cached per video in `data/cache/signals`. The Most Replayed curve and the
chapters are saved next to the video (`<id>.meta.json` in `data/cache/downloads`) every time the page is read, also for
a video already downloaded, and laid on the cached reactions fresh, so they never go stale in the cache.

Laughter, applause and cheering are heard in the sound itself by [YAMNet](https://www.kaggle.com/models/google/yamnet)
(Google's AudioSet tagger, a MobileNet with 3.7 M weights, Apache-2.0), run as ONNX on the CPU through onnxruntime,
which faster-whisper installs anyway, so it never waits for the GPU (4 threads, ~12 s per hour of audio per stem).
The model (~16 MB) is downloaded on first use into `models/` and only loaded when its SHA-256 matches the pinned one;
without it or onnxruntime the laughing words stay the only laughter. When the voice was separated, YAMNet listens to
both stems and keeps the surer one per 0.48 s frame: Demucs puts laughter into the voice stem, and applause under
speech is only heard in the music/noise stem (on a live podcast 0.45 there against 0.03 in the whole mix); otherwise
it listens to the whole mix. A score from 0.1 counts, from 0.4 fully: laughter that overlaps speech scores low.
PANNs CNN14 (torch) tags AudioSet better, but its ~300 MB checkpoint needs over ten times the compute, belongs on
the GPU and needs the ML extras.

Measured on three cached Hungarian podcasts (3.5 hours): the laughing words found 8 laughs, none of them laughter
(*nevetséges* is "ridiculous", *nevet* also "name", *nevettünk* "we laughed at it"), and YAMNet heard nothing at
any of them. YAMNet found 6 laughs, 3 applause and 1 cheer at 0.2 or more; by the transcript around them (not by ear)
they sit after a punchline or a story's turn, at "come up on stage" and at the closing thanks of a live recording.
The strongest laugh (0.57) became a reaction peak; the others mark their transcript lines.

How the picker uses them:
- Transcript lines get a mark like `⟪loud, chat x6⟫`, and the picker is told to start a few seconds before such a
  reaction and end after it lands.
- The strongest reactions that no transcript window proposed become candidates of their own: the build-up first
  (60 %), then the reaction. They compete with the spoken moments in the global re-rank, which sees the reactions and
  the chat's words of every candidate.
- A clip with little or no speech gets its title, description and question written from its reactions and the
  video's title, and its ending is not moved by sentences.
- A long video without any speech no longer stops: its moments come from the reactions alone.
- The video's own chapters are topic boundaries: a chapter start in the second half of a transcript window ends the
  window there, and the next window opens with that chapter, so the picker reads a topic whole.

## Who speaks when

Interviews and podcasts are picked and cut by who speaks (`clippy/speakers.py`): the picker sees `A:` / `B:` in front of
the sentences, a clip where the host speaks at least 70% of the time is only taken when nothing better is left, and the
turns say where one person's answer ends and the next question starts. Every sentence of 0.6 s or more gets a voice
print: the [WeSpeaker](https://github.com/wenet-e2e/wespeaker) ResNet34 speaker embedding (VoxCeleb2, 256 numbers, code
Apache-2.0, the weights on Hugging Face under CC-BY-4.0) run as ONNX on the CPU through onnxruntime on the voice stem
(8 threads, the middle 8 s of a longer sentence). The model (~26 MB) is downloaded on first use into `models/` and only
loaded when its SHA-256 matches the pinned one; without it or onnxruntime the earlier MFCC prints decide.

The prints of the sentences of 1.5 s or more are centred on the video's mean voice and grouped by average-linkage
clustering on cosine distance, stopped at 1.0; groups under 5% of the speech are dropped and at most four voices
are kept. It says nothing unless the groups are clearly apart (cosine silhouette of at least 0.3; the real splits
below measured 0.38 to 0.71, one person cut into pieces at most 0.17). Each sentence then gets the closest voice by a
Viterbi pass: the score of a sentence counts for its length (up to 4 s) and every change of speaker costs, so a lone
unsure sentence takes its neighbours' voice while a clear short question or answer keeps its own; sentences too short
for a print carry on the speaker before.

Five podcasts of 56 to 158 minutes (Hungarian, voice stem), MFCC against the voice model. "Host" is `highlights.host_of`
with the share of the host's sentences that are questions; "changes" are the handovers between speakers. CPU seconds
are process time of the whole speaker step on a 32-thread desktop CPU (the MFCC step is one thread, the model step
runs 8 threads, which is why its CPU seconds are about 8 times its wall time):

| Podcast (min) | MFCC: voices, host, changes, CPU | Voice model: voices, host, changes, CPU / wall |
| --- | --- | --- |
| 1 (71) | 2, B 28%, 195, 13 s | 2, B 27%, 163, 1092 s / 140 s |
| 2 (83) | 2, B 32%, 175, 16 s | 2, B 34%, 159, 1083 s / 139 s |
| 3 (77, host and a band) | 3, B 33%, 141, 14 s | 3, A 34%, 117, 990 s / 135 s |
| 4 (158, a guest who talks) | 2, none, 114, 28 s | 2, none, 102, 1842 s / 237 s |
| 5 (56) | none, none, 0, 11 s | 2, B 46%, 102, 790 s / 104 s |

Both label every sentence once they find voices (a short one takes the speaker before). The voice model finds the voices
in the podcast where MFCC found none, and its hand-overs are fewer and cleaner: reading about 20 handovers of each
podcast, nearly all fall where a question ends and an answer starts, or the other way round, while most of the
hand-overs only the MFCC path makes (67 of 175 on podcast 2; most of those read) are flips inside one person's talk or in a sponsor's read. Costs: the model's
hand-overs miss some one-word replies (a lone sentence shorter than about 0.6 s has no print), and it needs about two
minutes of CPU per ten minutes of audio against two seconds. Hosts and guests were not labelled by hand, so there is no
diarisation error rate here, only these readings.

## Choosing among the candidates

- **A second window split (optional):** with `CLIPPY_PICK_SPLITS=2` the transcript is read twice, the second time
  with its window borders half a window away (1 to 3, default 1: the window calls are the slowest step, and a second
  split more than doubled the picking time of a podcast; the steadiness comes mostly from the tournament below; a
  transcript of one window is read once). A moment both splits find is one
  candidate: the better-scored one's span and texts, the mean of both scores plus 5 points. Only the window answers
  are asked again: the cache holds them like the first split's.
- **Tournament instead of one long list** (`clippy/tournament.py`, `CLIPPY_PICK_COMPARE=on`; off by default): a pool of candidates (at least 12, six times the
  number of clips asked: the best of each topic first, then the second best of each, since the window scores of a long
  video crowd near the top) meets in groups of 3-4, in two rounds (the second round deals them out across the first
  round's groups, so all of them are connected). Every group is shown twice, in opposite orders, because a model
  prefers what it reads first or last; each answer is a ranking, and a Bradley-Terry fit (a small MM iteration with
  numpy, the window score as one imaginary game against an average rival) turns them into one strength per
  candidate. The playbook's risk penalty lowers that strength; the best `n + 2` are then read side by side once (the
  old list prompt) to drop two clips that tell the same thing, to take the creator's lessons into account and to
  improve the hooks and titles. A group the model cannot rank is left out; without any, the window scores stay. The
  group questions are short and many, so they do not reason by default (`CLIPPY_LLM_THINK=all` makes them).
- **Calls:** the topic windows (cached per transcript), one call per window and split (cached), two per group, one for the
  final list. `clippy eval` counts them per step (`topics`, `windows`, `compare`, `rerank`). On a 71-minute podcast (5 clips) the old picker made 16 calls (10 windows, 1 re-rank, 5 edge checks and texts); the new one 65 the first time (6 topic windows, 21 windows in two splits, 32 group questions, 6 as before), and every one of the first three kinds is read from the cache when the same video is picked again. `CLIPPY_PICK_SPLITS=1` and `CLIPPY_PICK_TOPICS=off` take away the topic and second-split calls. Ranking the same 63 candidates twice, the old list kept 2 of its 5 picks and the tournament 4 of 5.

## Where a clip starts and ends

A clip starts where a sentence starts and ends where a thought is complete (`clippy/boundaries.py`):
- **The end is a sentence end:** a sentence end that the next sentence does not carry on. If the next sentence
  starts with a connector ("and", "but", "because", "és", "de", "mert"…), or the clip ends on a question answered
  right away or on a colon, the clip runs on.
- **Without punctuation:** in streams and music without punctuation, a pause of at least 0.7 s counts as an end.
- **Starts:** a clip never starts on a connector without the sentence before it.
- **Length:** if no complete ending fits the length setting, the clip may run up to 12 s longer rather than stop
  mid-sentence.
- **The topic sets the length:** inside the length limits (default 20-90 s) a clip runs from where its topic,
  story or rant starts to where it is finished; 30 s is not a target.
- **Start check:** an LLM check reads the sentences said before each chosen clip. When the clip drops into the
  middle of a story or a rant, its start moves back by whole sentences (up to 4) to where that topic starts, as
  long as the clip stays within the limit and off the other clips; a start on filler moves forward.
- **Topic borders:** the transcript is split into topics (`clippy/topics.py`: the model reads about 14 minutes of
  numbered sentences at a time and marks where the subject changes; each window answers only for its own part, so the
  answers need no matching; topics under a minute join a neighbour, topics over eight minutes are cut at their longest
  pause). A candidate that runs across a border (by more than a second) keeps the side that holds most of it, then
  starts at a sentence start and ends on a complete thought again, grown back to the minimum length inside its topic
  when it can; when no side holds a clip it is dropped. The answers are cached per transcript (`data/cache/picks`).
  Off by default, `CLIPPY_PICK_TOPICS=on` turns it on. Measured on five podcasts (two picks each, against the old picker): the picks were no closer to the creator's own and picking took about 50% longer, so topics and the tournament
  are switches.
- **Payoff check:** an LLM check then looks at each chosen clip's last sentences and what follows. While the same
  topic still goes on, the end moves on by whole sentences (up to 4, in two rounds), never into the middle of one.
  When the recording itself is cut off mid-sentence, the unfinished words at the end are dropped.
- **Chat edits:** moving a clip's start or end in the chat lands on whole sentences too, but never further than
  6 s from where it was asked to be: in fast speech without punctuation or pauses it lands on the nearest word
  instead. A cut given in seconds that falls inside a sentence moves to that sentence's nearer edge, so the
  sentence goes or stays whole. A cut that falls in a pause stays where it is, and a cut given by words stays
  word-exact.
- **Stretched timings:** a word whose timing swallowed a silence (most of a second) does not take away the air
  after the word before it, so a clip never ends on a clipped last word.
- **Joins without a cutoff:** where an intro, an outro or a joined clip is crossfaded in, the crossfade starts at or
  after the end of the sound it leaves (`clippy/cutting.py`): the clip's last word, or where the sound of the attached
  file or the joined clip has settled to its noise floor. The crossfade is shortened for it, picture and sound
  together, never below 0.04 s; a sound that cannot be told (a steady tone or music that runs to the end) leaves the
  join as it was.
- **J-cut and L-cut:** a joined clip can set its sound against its picture by up to half a second (`audio_lead` or
  `audio_lag` of the join, one of them, default 0; the edit planner can set them). The sound of the join is always the
  plain join's, so both clips keep their lip sync; only the picture cut moves. With a lead the outgoing clip's last frame
  is held while the next clip is already heard, and the next clip's picture joins in at the moment its sound has reached
  (a J-cut); with a lag the next clip's first frame comes in early, under the outgoing sound (an L-cut). Neither goes
  past half of the clip whose picture gives the time up, the length of the whole stays as it was, and a join without
  either is built exactly as before.

On the cached GTA stream transcript, 200 random picks ended mid-thought 60% of the time before this and 0% after.

## Quality gate (off by default)

`Options.quality_gate` judges the clips the picker has chosen by what is said and how it sounds, and drops the ones that
do not reach the bar. `clippy/blocks.py` groups the transcript into closed context blocks (a long pause or a speaker change
ends one, a connector or an unfinished sentence keeps two together; a model may then name each block's topic, tone and
arc, and a reply that does not fit the schema is thrown away whole), `clippy/acoustics.py` labels the stretch of each
block (loudness, reactions, dramatic and dead pauses, where the last word's sound settles), and `clippy/fusion.py` fuses
the semantic score, the acoustic score and the model's own score (weights 0.40, 0.25, 0.35, a 0.05 step for every risk the
check finds). A clip passes with a fused score of 0.50 or more, a semantic score of 0.35 or more, a finished ending and
(as a standalone clip) no lean on an earlier block and no jump of topic; when none passes, the job stops with a message instead of making weak
clips. `fusion.dramatic_order` lays montage elements out as an opener, a build, a peak and a closer. The weights and
thresholds are first guesses, not measured. On the command line it is `--quality-gate`; in a job it is the option
`quality_gate`.

A clip that joins two talks is not one block's clip, however well its larger block scores. The judgement therefore
also looks for jumps inside the clip: a pause of 5 s or more between two words, a change to other voices only (where
speaker turns exist, with a pause of 3 s or more) or a chapter start of the video, with at least 3 s of the clip on both
sides (jumps within 5 s of each other are one). Each jump (two at most count) takes 0.40 from the semantic score and adds
the risk `spans_topics`, which fails a standalone clip (`reasons` of a stopped job) and is only a risk for a montage
element. The 5 s, the 3 s and the 0.40 are first guesses, tried on one interview transcript only.

## Active speaker (off by default)

`--active-speaker` (the job option `active_speaker`) lets the camera follow who is talking by picture and sound
together (`clippy/speaking.py`). Each face track's mouth motion is correlated with the voice's energy over a sliding
window of one second, damped by how much of the window the face is in view; the face that leads the current speaker by
0.15 for 0.8 s without a break takes over, so a short noise never moves the camera, and a track below 0.3 never counts as
speaking. The camera's own choice between faces still runs as before; the voice only adds a switch to the speaking face
(after the 1 s hold a switch brings). In the auto layout, a stretch of at least 3 s in which two faces that are both in
view (and tall enough to split) each speak in a share of the last 4 s becomes a split-screen shot, as the `split`
layout would make it; a fixed layout is never changed. A steady voice (under 6 dB of range) gives no cue. With the
option off, nothing is computed and the camera path is exactly what it was. The limits are first guesses, not
calibrated on real footage.

## Hiding a part of the picture

The edit operation `hide_region` blurs or pixelates a region over a span: a fixed box (`x`, `y`, `w`, `h` as fractions
of the frame) or a face track, which the box then follows. The base render keeps the tracks of the faces the analysis
found, as boxes of the 9:16 frame every 0.1 s, in the shots where the camera crops (a fitted, split or stream shot has
none), and the edit planner is told which tracks there are and where, so "the face on the left" can be told. A track
region follows the face with the camera's own smoothing, is a patch of the face and a 30 % margin, lasts while the face
is on screen (plus 0.3 s) and is refused when the face is lost for more than a second inside the span, in the 16:9
format, and for a track the clip no longer has. A region that follows a face stops being valid when the clip is cut or
reframed afterwards: it is refused at render time and has to be removed and made again. Blur and block sizes are
shares of the patch's short side (blur 10 to 30 %, blocks 8 to 20 %, by the strength) and are first guesses, not
calibrated on real footage. A clip whose base was rendered before this change has no tracks until its base is rendered
again (a box works at once).

A box can follow what it holds as it moves: `follow` true, with the box where the thing is at the span's start. At render
time the base's frames of the span are read at a quarter of the frame's size and go through a tracker
(`clippy/tracking.py`: a `Tracker` starts from a box on one frame, and for each next frame gives a box, a confidence and
the area it searched). A box that holds a face on the first frame (a detected face overlapping it by 0.3 or more) is
followed by detecting faces with the analysis' own detector (YuNet where its model is there): on each frame the face
nearest the last box, within a reach of one face width that grows by 0.15 for every frame lost, and only one that still
looks like it (a colour histogram of the face against the first frame's, Bhattacharyya similarity of 0.63 or more), so a
cut to another person is not followed. A frame without a detection is bridged by template matching for up to 10 frames.
Anything else is followed by template matching with OpenCV in a window around the last box (the window grows while the
target is lost, and the template is the last sure patch); a match is sure from a normalised correlation of 0.6, a flat
patch never is. OpenCV's own `TrackerMIL` reports no confidence and keeps answering "found" after the target has left
the frame, so it is not used. No optional tracker package is needed.

A loss is never silent. The patch holds the last place for 0.4 s; if the thing is still lost it becomes a patch over the
area being searched (the last box widened by the reach), in steps of 0.5 s that grow until the thing is found again, and
at most twelve patches are made for one region (what comes after is one patch over everything they covered). The render
result then carries `notices` (`note.follow_lost` when it was found again, `note.follow_gone` when not before the span
ended), which the edit job says in the chat like its other notes. Measured on one handheld 9:16 clip of several people
(a laughing face, 6 s, 150 frames, the face in the picture on 61 of them, a cut to another person in between): the
template tracker alone was sure on 16 frames (11 %) and the path ended after 4; adapting to every sure patch makes it
sure on 25 (17 %, none on another person); the face follower on 60 (40 %, 60 of the 61 frames with the face and none on
the others), then covers the 3.2 s without the face and takes it up again when it comes back. Matching at several scales and a template kept from
the first frame were tried too and left out: they locked on other things in 57 to 80 of the frames without the target;
colour matching gained nothing. The thresholds are first guesses from this one clip.

Two optional trackers are chosen only by the `tracker` option (`--tracker mediapipe` or `sam2` with `--tracker-model`, the
path of the model file; default `auto`, which is everything above) and need their package, installed by the extra of the
same name (`pip install "clippy-clipper[mediapipe]"` or `[sam2]`, which bring torch for SAM 2); a missing package or model
file is an error that says so, and neither is imported before it is asked for (`clippy/optional_trackers.py`). The MediaPipe
package has no tracker in its Python interface, so `mediapipe` replaces only the face detector of the face follower
(BlazeFace, the short-range `.tflite` model from Google's MediaPipe model storage): a box that holds a face is followed as
above, any other box still by template matching. `sam2` prompts SAM 2's image predictor on every frame with a box around the
last place (the start box's size, 15 % wider, 15 % wider again for every frame lost), takes the centre of the mask inside it as
the new place and counts it sure only when the mask fills at least 2 % of the prompt and the box still looks like the first
frame's (the same colour check); it runs on the CPU with the checkpoint of the smallest model (`sam2.1_hiera_tiny.pt`, the
config is taken from the file name) and needs about 0.9 s a frame there, so a 6 s span takes some minutes. Measured on the
same 6 s clip as above, through the region follower: MediaPipe sure on 58 of 150 frames (39 %, 58 of them on the face, none on
others, 4.6 ms a frame), against 60 for YuNet; SAM 2 tiny sure on 40 of 150 (27 %) in 141 s, and three of its five runs
(from 24.6 s to 26.6 s) lie where the face was not in the picture, so it followed something else there and the colour check
did not stop it. Neither beats the automatic choice on this clip. The thresholds of `sam2` are first guesses from this one clip.

## Planning an edit with the picture (off by default)

The edit planner (the LLM that turns "blur the face on the left" into operations) normally works from the layers, the
transcript and the face tracks, not from the picture. With the option `edit_vision` it is also shown a few frames of the
clip, when the AI chosen for it can read pictures. The option is a chat setting (`Options.edit_vision`; the chat
assistant sets it when the user asks, for new clips and for an edit) and an edit job's payload may carry
`"options": {"edit_vision": true}` for that edit alone; there is no command line flag.

The frames come from the clip's base video the editor already has: at most 6, about one a second, in the middle of equal
parts of the clip, as JPEG with a long side of at most 512 pixels (a smaller picture is not enlarged). The question tells
the model that the pictures are frames of the clip in order, at which seconds, and that the layers of the state (texts,
captions, stickers, effects) are not drawn on them. The answer is validated as for any edit, and the one correction
round shows the same pictures. The frames are taken only when the option is on and some step of the chain sees; a
frame that cannot be taken leaves the pictures out and the edit goes on.

Which model sees is read from the provider's own listing, never guessed: Ollama's `capabilities` for the model
(`vision`), OpenRouter's `architecture.input_modalities` (`image`), Anthropic's `capabilities.image_input` (used with
your own key, in a chain that lists it). The catalogue shows it as the capability `vision`. OpenAI's and Gemini's model
lists carry no such field, any other OpenAI-compatible API has no list at all, and the Claude and Codex tools are not
sent pictures, so none of them is ever shown one. A step that cannot see is asked the plain question, so a chain keeps
answering and a failing step still hands over to the next. The sizes live in one place (`MAX_IMAGES`,
`MAX_IMAGE_BYTES` in `clippy/llm.py`: six pictures, 1 MB each, JPEG only). The cut-off values (one frame a second, six
frames, 512 pixels) are first choices, not measured on real clips.

## Modes of a generate job

A generate job takes an optional `mode` (`clippy/modes.py`); without one it is `podcast_clip`, the picker as it always
was, and a mode the app does not know is refused before any work.

| Mode | Finds | Puts together |
|---|---|---|
| `podcast_clip` (default) | the picker's moments | one clip per moment |
| `funny_montage` | twice as many moments as asked, in the quick length class (15 to 25 seconds, no tight edit); the ones that suit a montage best are kept: a funny block, a reaction at the end, energy, a peak, a quick clip | one clip that plays them as an opener, a build, a peak and a closer (`fusion.dramatic_order`) instead of by score |
| `custom_edit` | nothing: the source, or a `span` of it (`[start, end]` in seconds, 1 to 900 seconds long; a source over 900 seconds needs one), becomes one clip | the edit planner reads the job's `prompt` and changes that clip, as if it had been asked for in the chat |

The preferences of `funny_montage` are first guesses, not measured.

The option `dramatic_order` (off by default; a job option, and the chat assistant sets it when asked) gives the
story order to any montage, also the montage button's, which otherwise plays the moments by score: the new clips are
judged as montage elements and laid out as an opener, a build, a peak and a closer. When the judging does not cover every
clip (no transcript) the order by score stays.

A source can be a still image. A JPEG, PNG or WebP file (found by its first bytes, not its name; at most 30 MB and 40
million pixels, read from the header before anything is decoded) or an address that ends in `.jpg`, `.jpeg`, `.png` or
`.webp` becomes a video of `still_seconds` seconds (1 to 60, default 5) with a silent sound track, at most 3840 pixels on
the long side and with even sides, made once per image and length in the cache. Nothing is downloaded with the video
downloader, transcribed or voice-isolated for it, so the whole source is the span of a `custom_edit` and every operation
the editor has (a zoom or a slow zoom, text, colour, music, hiding a part) works on it. An address is fetched directly:
it must be public like every source, every redirect is checked the same way, at most three are followed, and what is not
an image within the limits is thrown away. A job has one source, so an image is not mixed with video sources in one job;
the sources of a job are the next ones to try when the quality gate stops the first.

The chat assistant knows `mode`, `quality_gate`, `active_speaker`, `dramatic_order`, `edit_vision` and `still_seconds` and sets them only when the
user asks; a value it cannot read (`"quality_gate": "maybe"`) is dropped with a note, an unknown mode is refused. A J-cut
or an L-cut asked for in the chat goes to the edit planner like any other edit, which sets `audio_lead` or `audio_lag` on
the join.

### Jobs through the API and their states

`POST /api/jobs` starts a generate job in a chat of its own and `GET /api/jobs/<id>` reads it, by the id of the job's
progress card (kept in the database, so a finished job and a job from before a restart can be read too). Both work only
on the computer that runs Clippy, and a state-changing request needs the `X-Clippy-Request` header like every other.

```json
{"mode": "funny_montage", "source": "https://...", "prompt": "the funniest bits", "options": {"n": 5, "quality_gate": true}}
```

`source` is one public link, `sources` a list of up to 10 (tried in order); `prompt` is what to look for, or for
`custom_edit` what to change; `span` is `[start, end]` for `custom_edit`; `options` are the options of the chat (an
option the chat does not know is dropped). A mode that does not exist, a `custom_edit` without a prompt, a bad span or a
source that is not a public address is refused before anything is made.

A job is in one of these states, kept and published with its progress card (`state`): `queued`, `running`, `retrying`
(an attempt failed and another starts), `needs_source`, `done`, `failed` and `cancelled` (the chat was deleted). Only
the moves of the table in `clippy/web/jobstate.py` are made; any other is refused. When the quality gate finds no clip
good enough the job ends as `needs_source` with the gate's `reasons` (`fused_below_threshold`, `semantic_below_floor`,
`open_end`, `needs_context`, `spans_topics`) instead of a plain failure, and is not retried; when the caller gave several `sources` the
next one is tried at once (no retry is used up) and `tried` lists every source put aside with its reasons. The answer of
`GET` holds `state`, `reasons`, `tried`, `percent`, `stage` and, once clips exist, `results` (number, version, title, hook,
score, start, end and the clip's `mp4` and `jpg` addresses). A job that asks for an edit of its own clips (`custom_edit`)
is `running` until that edit has ended: it is `done` when its clips carry the edit, and `failed` with the edit's message
when the edit could not be made.

## Measuring the picks: `clippy eval`

A faster picker is only better when it still finds the moments worth posting. `clippy eval` runs the picker
(`find_highlights`, with the AI set by `clippy llm`) on the cached transcripts of a **golden set**, scores the picks
against the moments labelled good in it and times every step, so two picker versions can be compared on the same
videos. No video is downloaded or transcribed: a video whose transcript is not in `data/cache/transcripts` is skipped.

```bat
clippy eval --bootstrap                       :: first golden set from the clips you kept (data/projects/*/clips.json)
clippy eval                                   :: run it: a table, and a report in data/eval/reports/<time>.json
clippy eval --video Pbho1EO5ou8 --llm none    :: one video, with the heuristic picker
clippy eval --compare before.json after.json  :: two reports side by side
```

### The golden set

`data/eval/golden.json` (per user, not in the repository; `--golden` picks another file). Cache file names are
relative to `data/cache/transcripts` and `data/cache/signals` (an absolute path works too):

```json
{
  "format": 1,
  "videos": [
    {
      "id": "Pbho1EO5ou8",
      "title": "The video's title, as the picker sees it",
      "transcript": "Pbho1EO5ou8.e9f5abd279.aligned.json",
      "signals": "Pbho1EO5ou8.v.json",
      "speakers": "Pbho1EO5ou8.speakers.498.json",
      "clips": 5, "min_len": 20, "max_len": 90,
      "moments": [
        {"start": 5.7, "end": 46.06, "grade": 3, "note": "the only-child story"}
      ]
    }
  ]
}
```

- `transcript` is required; `signals` (reactions) and `speakers` (speaker turns) are optional, `null` leaves them out.
- `clips`, `min_len`, `max_len`: what the picker is asked for (defaults 5, 20, 90).
- `moments`: the good moments, in seconds. `grade` is optional: 3 = must find, 2 = good (the default), 1 = fine.
  The list does not have to be complete, but a pick that matches no label counts against precision.
- `clippy results golden` adds the clips you posted yourself (see [cli.md](cli.md#clips-you-post-yourself-clippy-results)):
  a new video when its transcript is cached, and to a video already in the set only the moments it does not have
  yet. A clip that did clearly better than your usual becomes a must-find (grade 3), the rest grade 2.
- `--bootstrap` adds every video of `data/projects/*/clips.json` that has a cached transcript (its newest aligned
  one), with its clips as moments of grade 2. Videos already in the file are never changed, so run it again after
  new projects. Then edit the file: delete the weak moments, grade the rest and add the ones the picker missed.

The tests use a tiny synthetic set in `tests/fixtures/eval/`.

### What it measures

| Metric | Meaning |
|---|---|
| **R@1, R@3, R@5, recall** | share of the labelled moments found among the first 1, 3, 5 or all picks (in the picker's order) |
| **graded recall** | the same over all picks, each moment weighed by its grade |
| **precision** | share of the picks that match a labelled moment (videos with labels only) |
| **start ok** | share of the picks that start where a sentence starts (`boundaries.py`) |
| **end ok** | share of the picks that end where a thought is complete (a complete sentence or a clear pause) |
| **mid-cut** | share of the picks with an edge inside a sentence or inside a word |
| **steps** | LLM calls, seconds and failed calls of the topic borders, the window picks, the group comparisons, the re-rank, the start and end checks, the post texts, the claim check, the hook polish and the proofreading, and the seconds spent without the LLM |

A pick matches a moment when they share at least half of the shorter of the two (`--overlap` changes it). The
total row pools every video, so each label and each pick weighs the same. The rates leave out the landing after the
last word, which the full pipeline adds when it has the sound.

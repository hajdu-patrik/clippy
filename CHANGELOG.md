# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/); one line per
change, what changed rather than how; dates are ISO 8601.

## [Unreleased]

### Added
- Multi-take voice assembly (`clippy/takes.py`): normalises takes to 48 kHz mono WAV, drops silent recordings below
  -50 dBFS before transcription, ranks complete takes per script line (preferring the latest take on ties), trims long
  pauses to 0.20 s with 10 ms fades, inserts intentional silences and keeps exact script words for captions.
- Music analysis and instrumental stems (`clippy/music.py`, `clippy/separation.py`): onset-based BPM estimation
  (70-181 BPM), bar-aligned chorus detection (>= 8 bars), 20 ms beat-grid stitching and cached Demucs vocal removal.
- Caption exclusion zones and dedicated bands (`clippy/captions.py`, `CaptionLayer`): avoids arbitrary timed rectangles
  (device frames, buttons, headers), supports named bands (`above_device`), short groups and panel suppression spans.
- Clean chat-first web UI, strict media-only domain scope and centralized content safety moderation
  (`clippy/safety.py`, `clippy/web/agent.py`, `clippy/web/chats.py`, `clippy/web/promo_web.py`): removed the start
  screen template chips and manual promo form so every workflow (clipping, editing, narrated promos, covers, voice
  previews) works directly from any plain chat; added strict domain-scope enforcement refusing non-media requests
  and defense-in-depth blocking of pornography, CSAM, abuse, violence and self-harm across URLs, prompts, filenames,
  metadata, transcripts, promo plans, API jobs and CLI.
- Narrated promo scene compositor, optional Playwright capture (`[capture]` extra) and `narrated_promo` mode
  (`clippy/editing/render/scenes.py`, `clippy/editing/render/promo_gfx.py`, `clippy/capture.py`, `clippy/promo.py`,
  `--plan`): supersampled titanium phone rig with browser chrome and social-app mockups, beat-synced footage reels,
  branded Neo-brutalist panels, diagonal stripe wipes, animated closing cards, word-highlighted Pillow captions,
  procedural UI SFX, 5-band multi-take tone matching, mobile webpage capture with fixed clock and version checks,
  multi-platform variants, branded covers and compliance warnings.
- Post-render self-check (`clippy/validation.py`): contact sheet and tap close-up generation, audio LUFS/peak/clipping
  and pre-mix per-track balance checks, plus back-transcription verification against the script.
- Music layers can start at a given second inside the track (`start_at`) and tune their sidechain ducking
  (`duck_threshold`, `duck_ratio`), with legacy defaults preserved.
- Audio-only clip edits (music, sound effects, speech volume or sound preset changes when the picture is unchanged)
  stream-copy the previous version's video with `-c:v copy` instead of re-encoding it, keeping the video bitstream
  identical.
- A `clean` natural speech preset (`--audio clean`, `set_sound` mode `"clean"`) with light denoise, subtle EQ,
  level-adaptive compression, measured fixed-gain normalisation and a limiter, plus 5-second equal-loudness A/B/C
  voice previews in the chat (`audio_preview` / `audio_preset`) to audition and apply a preset directly.
- `clippy clip` can ask for a mode of the running app (`--mode custom_edit` with `--prompt` and `--span`, or
  `funny_montage`), checked by the same code as the job endpoint, and takes a still image as the source with its length
  in `--still-seconds`.
- Two optional trackers for a followed region, chosen only by `--tracker mediapipe` or `--tracker sam2` with `--tracker-model`
  (the `tracker` and `tracker_model` options; extras `mediapipe` and `sam2`): MediaPipe's face detector in place of YuNet,
  and SAM 2 on the CPU. Neither package is imported until asked for, and a missing package or model file is said in
  plain words; without the option nothing changes.
- A followed region holds on real video: a box that holds a face is followed by face detection (the nearest face that
  still looks like it, so a cut to another person is not followed, with template matching bridging a few frames), any
  other box by a template tracker that adapts to every sure match. A thing that stays lost no longer leaves the patch
  standing still: after 0.4 s the patch grows over the area being searched until the thing is found again, and the
  edit job tells in the chat that it was lost.
- The quality gate sees a clip that jumps topics: a pause of 5 s or more inside the clip, a change to other voices
  only or a chapter start, with enough of the clip on both sides, lowers its semantic score and adds the risk
  `spans_topics`, which fails a standalone clip. Before, a clip of the end of one talk and the start of another was
  judged by its larger block alone and scored as perfect.
- A quality gate for the picked clips, off by default (`Options.quality_gate`): the transcript is grouped into closed
  context blocks, each block is labelled by its sound (energy, reactions, dramatic and dead pauses), and every clip gets
  a fused score from what is said, how it sounds and the model's own score; clips below the bar are dropped and the job
  stops with a message when none reaches it. Montage elements can be laid out as an opener, a build, a peak and a closer.
- Modes of a generate job: `podcast_clip` (the default and the picker as it was), `funny_montage` (funny, quick moments
  that sound like a peak, played as an opener, a build, a peak and a closer) and `custom_edit` (no picking: the source
  or a span of it goes to the edit planner with a prompt). An unknown mode is refused. The quality gate is
  `--quality-gate` on the command line and the option `quality_gate` in a job.
- Jobs have named states (`queued`, `running`, `retrying`, `needs_source`, `done`, `failed`, `cancelled`) with a table of
  the moves between them, kept and published with the progress card. A quality gate that finds no clip good enough ends
  the job as `needs_source` with its reasons instead of failing, and the next of several sources is tried at once.
  `POST /api/jobs` starts a generate job from a mode, one or several sources, a prompt and options, and
  `GET /api/jobs/<id>` returns its state, reasons and results; both only on the computer that runs Clippy.
- Active speaker from picture and sound together, off by default (`--active-speaker`): the face whose mouth motion
  follows the voice's energy over a sliding window leads the camera, a short noise does not switch it, and in the auto
  layout an exchange between two faces becomes a split-screen shot.
- The chat assistant knows the new options: `mode`, `quality_gate`, `active_speaker` and J-cuts and L-cuts (which go to
  the edit planner). `dramatic_order`, off by default, lays any montage out as a story, also the montage button's.
- Hiding a part of the picture: the edit operation `hide_region` blurs or pixelates a fixed box of the frame or a
  face track over a span, with ffmpeg filters (crop, blur or pixelate, overlay) and the camera's own smoothing for a
  moving face. The base render now keeps the face tracks as the viewer sees them; a timeline without the operation
  builds the same filter graph as before.
- A still image (JPEG, PNG or WebP, found by its bytes, with size and pixel limits) can be the source of a job, also a
  `custom_edit` one, as a file or as a public address that names an image: it becomes a silent video of `still_seconds`
  seconds that the editor treats like any source, with no download, transcript or voice isolation.
- A hidden box can follow a moving thing (`follow` on `hide_region`): a small `Tracker` interface (start from a box on
  one frame, update on the next, give a box and a confidence) with a template-matching baseline that needs no extra
  package; the thing is lost under a confidence of 0.6 and the patch then holds its last place.
- J-cut and L-cut: a joined clip can be heard before it is seen (`audio_lead`) or seen while the outgoing clip is still
  heard (`audio_lag`), up to 0.5 s, set by the edit planner. Only the picture cut moves, on a held frame, so the sound
  of both clips stays in sync with their picture; a join without either is built as before.
- A link whose video is already on the disk no longer needs its page: when the site cannot be read (a sign-in wall, no
  network), a chat goes on working with the video it fetched before.
- A model catalogue behind `GET /api/llm/providers`, `GET /api/llm/catalog` and `POST /api/llm/catalog/refresh`: per
  provider (Ollama, OpenRouter) its models with cost, size and usability, its readiness, plan and cooldown, kept for a
  while and shown as stale when a refresh fails.
- The catalogue lists the Claude and Codex subscription models Clippy offers and each tool's readiness; the Claude plan
  is read from `claude auth status` when it reports one, Codex's tier is never verified.
- A step of an AI chain can set an effort (`low`, `medium`, `high`): Claude gets it as `--effort`, Ollama as how much
  it reasons, Anthropic as `output_config.effort`; a provider without a confirmed effort setting (Codex, OpenAI,
  Gemini) refuses one when the chain is saved.
- An OpenRouter step can set an effort too, sent as `reasoning.effort`, but only for a model whose OpenRouter listing
  advertises it (the catalogue shows each model's efforts and default); for any other model it is refused when the
  chain is saved and dropped when a hand-edited chain is built.
- Anthropic, OpenAI and Google Gemini with your own API key, as an explicit opt-in: no default chain or preset holds
  them and nothing is called, not even their model list, until the key is stored and a chain lists the provider; the
  catalogue then lists their own models as `metered`, and no key appears in a response, a log line or an error.
- A chain step whose model a fresh listing of its provider no longer has (a removed Ollama model, a withdrawn free
  OpenRouter model) is skipped when the chain is built and the next step is used; the provider's status carries a notice
  for the settings page. A listing that cannot be read never drops a step.
- The catalogue knows which models take pictures: the capability `vision`, read only from the provider's own listing
  (Ollama's `capabilities` from `/api/show`, OpenRouter's `architecture.input_modalities`, Anthropic's
  `capabilities.image_input`). The OpenAI and Gemini lists and the Claude and Codex tools say nothing about it, so those
  never claim it.
- A request to the AI can carry pictures: `chat_json` takes an optional list of JPEG images (at most 6, 1 MB each) and a
  note about them, through the guard and the failover chain. Ollama, OpenRouter and Anthropic steps whose model sees get
  them in the shape their API documents; any other step, and any model without the capability, is asked the plain
  question, so a chain still answers and failover works as before. A request without pictures is unchanged.
- The edit planner can look at the clip: with the option `edit_vision`, off by default (a chat setting, or `options` in an
  edit job's payload), a step that sees is shown up to 6 evenly spread frames of the clip, long side at most 512
  pixels, with their times in the question. The answer is validated as before.
- The catalogue also lists the models found in the local Hugging Face cache, as information only (`GET /api/llm/local/hf`).
- The tools that record the demo are in the repository (`dev/demo`): a recorder that captures the real app frame by
  frame in 4K at 60 a second, the scenes, the cut, the soundtrack and the export of the page's videos and pictures;
  `dev/site_versions.py` sets the version of every file the project page asks for.
- The project page has its own page for an address that does not exist: a 404 in the site's look with one button
  back to the home page, working at any depth of the address and kept out of search results, instead of the
  host's bare error text.
- Two-step transcription on the GPU: the whole video is heard with large-v3-turbo and the picked clips (with room
  around them for the start and end checks) again with large-v3, before their edges and texts are settled; every clip
  that is rendered later, the editor's too, is heard again first. On five podcasts large-v3 alone had left out 0-25%
  of the words (whole 30-second windows), turbo far less, and the clips got about 7% more of what was said; a stretch
  the second take leaves out is heard again alone and otherwise keeps the first take's words. Two to four times
  faster for the whole video, about 1-7 minutes saved per podcast; `CLIPPY_WHISPER_DRAFT=off` goes back to large-v3 for all.
- `clippy results import` reads the clip log and the post log of clips posted outside Clippy (read-only), keeps every
  snapshot of the numbers, compares each clip at two days against the usual of your clips on the same platform (pulled
  toward usual while there are few) and gives the clearest winners and losers to the picker; `clippy results golden`
  adds the posted clips to the golden set of `clippy eval`.
- Who speaks when is told by a voice model (WeSpeaker ResNet34 on the CPU, ~26 MB, downloaded once with a pinned
  SHA-256) instead of a light spectrum print: on podcasts the hosts and guests are found reliably, the turns change
  where a question ends and an answer starts, and the picker's host check and speaker labels in the transcript
  follow; without the model or onnxruntime the earlier MFCC voices are used, and nothing is labelled when the
  voices do not clearly differ.
- Better endings: for each clip the model chooses between up to three complete ends (the present one, the next sentence
  end, the end of the speaker's turn or the next long pause, the one before) instead of answering yes or no, twice with
  the letters swapped; the end both runs agree on is taken, else the one both accept, else the clip keeps its end. An
  end on a question moves on to its answer, and a sign-off line (thanks, "follow me", "ennyi volt") is cut off.
- A claim check for the post texts: every factual claim of a title, description, opening text or question needs a word
  for word quote from the clip; unsupported ones are rewritten from the supported content, or kept and marked
  *check before posting* when no usable rewrite comes.
- The picking rubric (still 100 points) rewards a known person honestly telling something hard, vulnerable or
  surprising, and rules out a sign-off or outro line as an ending.
- Topic borders: the model splits the transcript into topics (a minute to eight minutes, with a short label), cached per transcript; a candidate clip never runs across a border, it keeps the side that holds most of it and starts and ends on a whole thought again, and the topic's label goes into the comparison; off by default, `CLIPPY_PICK_TOPICS=on`.
- Steadier picks: on request (`CLIPPY_PICK_SPLITS=2` or 3; one by default, since it doubles the slowest step) the transcript is read in more window splits (their borders half a window apart) and a moment both find counts for more; the candidates meet in small groups that are each ranked twice in opposite orders and fitted into one strength per candidate (Bradley-Terry), instead of one long list (`CLIPPY_PICK_COMPARE=on`, off by default: no better picks in a measurement, and slower); `clippy eval` counts the topic and group calls as steps of their own.
- Topics can be kept out of the clips: profanity, politics and sensitive topics, with `--avoid` or in the request
  ("no politics", "trágár rész nélkül"). Rough and plain words are checked in the transcript, the rest by the model
  clip by clip, and again when a clip's start or end moves; marked politics has to be proven with words of the clip,
  and rough titles, descriptions and hashtags are left out too.
- Clips under the minimum length, and interview clips where mostly the host speaks (told by how often each voice asks
  a question), are only picked when nothing better is left.
- No clip starts in the opening teaser of a podcast (moments that come again later, word for word; videos of at least
  ten minutes).
- `clippy eval`: scores the clip picker on a golden set of good moments from cached transcripts (recall@k, precision,
  sentence-start and complete-ending rates, mid-sentence cuts) and times every picking step with its LLM calls;
  `--bootstrap` makes the first set from the kept clips, `--compare` puts two reports side by side.
- Link post on a clip card ties a Short or Reel you posted yourself to its clip; Clippy reads its numbers back, and
  for YouTube the retention curve and the viewers still watching at 3 s, which *What works* compares by opening.
- An optional visual check: with `CLIPPY_VISION_MODEL` (a local Ollama vision model such as qwen2.5vl:7b) the
  strongest quiet reaction peaks get a look at their frames, and the clip picker reads what happens on screen next to
  the sound, motion and chat marks; off by default, and a failing model only leaves the marks out.
- YouTube's Most Replayed curve picks moments too: parts viewers rewatch far more than the rest of the video mark
  their transcript lines (`⟪replayed⟫`) and become candidates of their own; the video's chapters keep each topic
  in one window of the picker.
- Laughter, applause and cheering are heard in the sound itself (YAMNet on the CPU, downloaded once with a pinned
  SHA-256), in the voice and music/noise stems or the whole mix; without the model only laughing words count.
- Campaigns (sidebar): clipping campaigns for a streamer, a podcast or a brand, with a brief, a rate per 1,000 views,
  a cap per post and the moments to clip; Clippy clips every source with the brief, collects the clippers' post links,
  reads their public views and works out the payout.
- Stream clips cut to the streamer's camera full screen for a moment at the biggest reactions.
- An optional title bar: the clip's title in a black box at the top for the whole clip (only when asked).
- ✂️ Edit my video, a fifth ready-made prompt: attach your own video (or give a link) with pictures, a logo, an intro,
  an outro or music, write how to edit it, and Clippy cuts the clip and then puts your edits on it as a new version.
- A video attached to a message is clipped when the message has no link; the other attachments and an edit prompt's
  wishes go on the new clips once they are made.
- 🤣 Funny montage, a sixth ready-made prompt: five complete jokes of 5-10 s, then joined into one montage, the strongest first, the rest building up and the second strongest last.
- Every ready-made prompt ends with what you get.
- Each finished job keeps how long each of its steps took (on the progress card's data and as a `[timing]` line in the
  server log).
- A chat's editor base, its largest file, is removed after a week without use; its next edit makes it again.
- The Scheduler (sidebar): every planned post by day with its cover, chat, platforms and time, scheduling a clip from
  one place (chat, clip, platforms, date and time, your posting times and the next free slot), moving or removing the
  posts that wait in Clippy, and a link to YouTube Studio for videos YouTube holds, which Clippy's upload access cannot
  change; your posting times are set in Settings, General.
- The AI is chosen at the first start, in Settings, AI, or with `clippy llm <mode>`: Ollama on this computer
  (default), OpenRouter with your key, your Claude subscription through Claude Code, your ChatGPT subscription
  through Codex, or none; it applies from the next request.
- A cover YouTube turns down at posting (its thumbnail rate limit) is tried again in the background, less and less
  often, until it is set or eight tries run out.
- Accounts for seven platforms in Settings, as a grid of cards: YouTube, Instagram, TikTok and now Facebook (Page
  Reels) and X (chunked video upload) can be connected and posted to, planned posts included; Twitch and Kick can be
  connected, but neither has an upload API, so their cards say "Connect only" and Clippy never posts there. Each
  platform is one class behind a shared sign-in base (`clippy/publish/`).
- Daily picks: "minden nap 3 GTA VI klipet" (or Settings, Daily picks) clips the most watched streamer moments of a
  game's Twitch and Kick category every morning, one per streamer, in the audience's language, and gives each a time
  to post it for a US audience with its post text; Settings lists the day's picks with their times and texts.
- A one-minute product demo in 4K (`docs/assets/demo.mp4`): an animated preview at the top of the README links to it,
  and the project page plays it under the introduction.
- Every video is transcribed and captioned in its own language (English stays English, Hungarian
  Hungarian, other languages their own); captions change language only when the user asks for it, never because
  of the language they write to the chat in.
- Deleting a chat stops its running job at once (download, transcript or render), so nothing keeps working
  for a chat that is gone.
- Streamers by name: "klippeld N3on legújabb streamjét" or "clip the latest stream of Kai Cenat" finds the newest
  finished stream of one of fifty well-known streamers (or of a `twitch.tv/name`, `kick.com/name` or `@name`) across
  YouTube, Twitch and Kick, skips one that is live now, and clips it with the gameplay and stream kind.
- Comfort: voice input in the chat (local Whisper on the CPU), browser notifications when a job is done, one-step
  installers (`install.ps1`, `install.sh`) and macOS / Linux support (bin/clippy, browser and Ollama start, system
  fonts, bash completion, CI on Windows, Ubuntu and macOS).
- Quality: a native proofreading pass and Hungarian quotation marks for Hungarian texts; speakers told apart by
  voice for picking exchanges; covers with the title written on them plus a B cover and a B title for A/B tests
  (choose A or B when posting); a saved style kit (caption font, colour, capitals, logo, outro) for every new clip;
  streams use the facecam-on-top layout by default.
- Learning from results: views, likes, comments, shares and the share watched are read back from YouTube (with
  YouTube Analytics) and Instagram onto each post; *What works* in Settings compares clips with the creator's usual
  by opening, length, kind of moment and posting time, and the clear patterns steer the picker and the chat.
- Watched channels: a YouTube channel (uploads and past streams), a Twitch channel or a playlist is checked for new
  videos on a schedule, from Settings or the chat ("figyeld ezt a csatornát"); every new video becomes its own chat
  with clips of the chosen kind.
- Planned posts: a clip can be posted at a set time (and cancelled from its card), and a watched channel can post its
  new clips by itself into daily time slots, once the user sets the platforms and the times.
- Gameplay and stream peaks without words: loud moments, laughter, sudden action on screen and the chat of YouTube
  stream replays mark the transcript for the picker and add moments of their own, with titles written from the
  reactions and what the chat wrote. A long video without speech is now clipped by its reactions instead of
  stopping (docs/quality.md).
- Posting to YouTube, Instagram and TikTok from the app: a Post button on every clip (platforms, YouTube visibility,
  TikTok drafts or private) and from the chat in your own words. Accounts are connected once in Settings with your
  own developer apps (docs/publishing.md); the clip card links each post or says what went wrong, one platform
  failing never stops the others, and a retry or a restart never posts twice.
- Post text for every clip: a curiosity title (honest clickbait), a 1-2 sentence teaser description, the comment
  question, the full video's link, your own profile links and the hashtags, in the clip's language. Profile
  links (TikTok, Instagram…) are set once under Settings and stay on this computer (data/web/settings.json).
- Clips made before get the new post texts on request ("írj címet és leírást a klipeknek"): new titles and
  descriptions are written from what is said in each clip; the card, the .txt file and the library copy follow,
  the video stays as it is.
- Live in every window: chats, messages, progress, clips, renames and deletions show up at once in all open
  windows and on paired phones; a browser keeps one live connection that its windows share.
- Four ready-made prompts on the start screen (podcast, gameplay & stream, video & promo, quick shorts) in Hungarian
  and English: a button fills the message box, the link goes after "Videó:", and the same preset always gives the
  same settings and picking rules.
- The stream layout falls back to the blurred full frame when the video has no facecam, instead of stopping.
- Full editing from the chat: speed (slow motion or faster, whole clip or a part, pitch kept), aspect ratios (9:16,
  1:1, 4:5, and 16:9 built from the whole source frame), effects at a word or a second (punch-in zoom, shake, flash,
  dip to black, black and white, blur, vignette), colour emoji stickers with motion, built-in sound effects or your
  own file at a moment, B-roll from an attached video, joining other clips of the chat with a transition, animated
  texts (fade, pop, slide, typewriter) and a transition to hide a cut.
- Chat-driven editor: every clip version has a timeline (cut, camera, captions, hook and CTA texts, overlays, colour,
  music, intro / outro), and the chat edits it with validated operations in Hungarian or English, asking back when
  a request is unclear.
- Attachments: images, music, video and `.cube` LUTs through the paperclip button, drag and drop or paste, with
  upload progress; files are checked by content, images are re-encoded and sizes are capped.
- A change card for every edit with the list of changes and one-click undo; undo is a new version, so nothing is lost.
- API: chat assets (upload, list, delete, media), a clip's timeline and undo.
- Short-form playbook ([docs/playbook.md](docs/playbook.md)) built into the app: the clip picker scores relevance
  and risks (misquote, defamation, spoiler, needs context, background music) besides the hook, and labels each hook
  with its type; every clip gets a B hook for A/B tests and a comment question; the chat editor follows the craft
  rules and the assistant answers strategy questions from the playbook.
- Post text ready to paste, in the clip's language: *Copy text* gives title, comment question and hashtags; the
  `.txt` adds the pinned comment with the source link, both hooks, risks and a credit reminder.

- Any public video link, not just YouTube: TikTok, Instagram Reels and posts, Facebook Reels, Twitch clips and VODs,
  Kick and the other sites yt-dlp supports. Browser impersonation (`curl_cffi`) gets past TikTok's bot check;
  `CLIPPY_COOKIES_FROM_BROWSER` (Firefox) or `CLIPPY_COOKIES_FILE` (a `cookies.txt` from any browser) lets the
  web app open videos that need a sign-in; the file is only read, each download works on a private copy.
- Phone and tablet access on the same Wi-Fi: `clippy restart --lan` (or `CLIPPY_LAN=1`) and `clippy pair`, a
  one-time link with a QR code; only paired devices on private addresses get in.
- Caption fixes in the chat editor: a misheard word or phrase is corrected with `fix_caption` ("not X but Y"), kept
  in the timeline, so later edits and undo keep it too.
- Texts quoted in an edit request go on the video letter for letter, even when the model copies them with a typo.
- Short videos (a TikTok, a Reel) become one clip of nearly all of it; a short one without speech becomes one
  clip of all of it.
- Clear download errors in both languages: sign-in needed, deleted or region-locked, rate-limited, live stream,
  profile / channel / playlist link, no video in the post, no sound, each with what helps.

### Changed
- A join into an intro, an outro or a joined clip no longer starts its crossfade before the sound it leaves has
  ended: the last word of the clip, or where the sound of the attached file or the joined clip settles; the picture
  and the sound are shortened together, and a sound that cannot be told is left as it was.
- The Projects page is gone from the app: the sidebar's chat list already shows every chat with its clips and its
  filter finds them. The project page, `llms.txt` and the brand notes no longer name it, the demo's tour script no
  longer visits it, and a site test now checks that the docs name exactly the pages the app has.
- The demo, its poster, the README preview and the four step images are recorded again from the app as it is now: the
  three-way theme switch, the even button grids and the sidebar without Projects, from a real run on a fresh Clippy.
  The recorder waits up to five minutes for a slow model to start the job and takes a job as finished only after
  15 seconds without work, so a short pause between two steps no longer ends a recording early.
- Text fields, selects and the time and number fields have an outline that stands out from the page at least 3:1 in
  both themes, so where to type is clear at a glance.
- The theme has three choices, Match system, Light and Dark, in the app's sidebar and in the project page's bar: Match
  system is the default and follows the computer live, the choice is set before the first paint so no page flashes the
  wrong theme, and the switch cross-fades unless reduced motion is asked for. The project page takes its colours for
  both themes from one place, and its green tick is readable in light.
- The app is checked at 320 px and on the desktop in both themes and made uniform: every control is at least 44 px on a
  touch screen and no field makes a phone zoom in; the Automate pages share one header with the tabs in the same place,
  tabs show a fade only when more of them are hidden and bring the open one into view; clip card buttons, home presets,
  project cards, posting times, AI provider tiles, ready-made setups (a real single choice for keyboards and screen
  readers) and custom-order rows sit in even grids; Test and Save are one pair; the Brand kit's letters, colours and logo
  corner are framed choices and its preview stays a dark video frame in light theme; the sidebar drops the empty
  "Recent chats" heading, its filter is a full field and the closed phone drawer is out of the Tab order; the Post
  dialog fills a phone screen with its buttons at the bottom; the first-run AI line and the Instagram connect link no
  longer look like errors.
- The one-minute demo is recorded again in the app as it is now, in 4K at 60 frames a second with every frame captured
  instead of interpolated: a real run from a pasted link to three clips, a clip edited by asking and played in its
  card, the Brand kit, the Calendar, daily picks, Projects and the phone layout, with a new original soundtrack under
  the clips' own voices. The poster, the README preview, the hero clip, the social preview and the four step images
  (now also 1920 px wide) come from the same recording.
- On the project page a step image opens large on a click, a command block has a bar with the shell's name and its
  Copy button and wraps long commands instead of scrolling sideways, and the demo, the poster and the images carry a
  version in their address, so a returning visitor never sees an old one.
- A watched channel's automatic posts no longer go out at the exact daily times on every platform at once: each
  platform posts each clip at its own random minute of the time's window (between the first and the last time of the
  day, 30 minutes or more apart), in the same clip order on every platform; a slot counts as taken when any post falls
  in its window.
- Less CI: a pre-push hook runs lint and tests unless pre-commit already passed on the pushed tree; GitHub CI runs
  only when code, tests, the site or the dependencies change, on 4 runners instead of 6; Vercel rebuilds the site
  only when `docs/` changes.
- yt-dlp 2026.11.23 or newer; Demucs 4.1.0 for voice isolation (its model now comes from the Hugging Face Hub, once).
- Accounts sign in from their card: Set up shows the developer page, the redirect address to copy and the app's key fields, then Save and sign in opens the platform's sign-in; no `.env` editing or restart, and Instagram signs in with Instagram instead of a pasted token (pasting stays as a fallback).
- The account cards keep their own height and show one clear action: Set up, Sign in with the platform, or Disconnect.
- Clips are whole moments: a pause inside a sentence is no longer a place to start or end, the clip stays open after the last word while the laugh or reaction still sounds (up to 2.5 s), and the clip picker treats the quick reaction after the last line as part of the moment.
- Tightening keeps a natural pause (about 0.3 s inside a sentence, 0.5 s after one) instead of cutting it away.
- Settings, AI: the model is a drop-down of what the mode can use (the models installed in Ollama, OpenRouter's free
  models, Claude's sonnet, opus and haiku), with the default first and "Other model…" for any name.
- Settings, accounts: each card shows a Connected / Not connected badge and one clear button (Connect, Paste token or
  Disconnect); pasting the Instagram token opens inside its card with Cancel and Connect.
- The interface is built from shared pieces (`js/ui.js`: buttons, action rows, list rows, empty states and one
  platform picker) instead of markup copied across modules, with one CSS definition per component; checked from 320 to
  1440 px with no overflow and no overlapping elements.
- The look follows the form language of the big AI apps (Claude, ChatGPT, Gemini) in Clippy's black and wine
  colours: the platform's own interface font in sentence case, neutral graphite or white surfaces, soft radii, hairline
  borders, a floating pill composer, unframed assistant replies with user bubbles, wine only for the main button,
  the selection and focus; WCAG 2.2 focus rings and touch targets. The bundled web fonts are gone.
- New look built like makoncert.hu but in Clippy's own black and wine colours: Archivo Black titles in capitals, Space
  Grotesk text (both bundled, no network), graphite (dark) or fog (light) surfaces, wine for the filled button, the
  selected item and focus, square 2 px ink lines, hard offset shadows and buttons
  that sink when pressed; boxed platform choices, proper file buttons and disclosures, responsive down to 320 px. The
  stylesheet is split into one file per area under `css/`.
- The app is organised like the big clipping platforms: a sidebar grouped into Clip (Projects), Post (Calendar,
  Results), Automate (Daily picks, Watched channels, Campaigns) and Brand (Brand kit), with Settings at the bottom; every
  screen is a page of its own instead of a dialog over the chat, with one title, one line on what it is for and at most
  one filled button. Settings keeps only the AI, connected accounts and notifications; the caption look, logo, intro,
  outro and profile links are the Brand kit.
- New Projects page: every chat as a card, with search.
- A face in the middle of a stream is a full-screen camera, not a facecam overlay: the clip follows that face instead
  of showing the same person twice.
- Your posting times live in the Scheduler, where they are used, and are edited there in place; Settings, General
  keeps the profile links and notifications, and no panel sends you to another one to change them.
- Every field has an example and says what it is for; the posting times of daily picks and watched channels say they
  apply only there.
- A stream clip shows the whole frame while the camera's spot stays empty for 2 seconds, also without a cut.
- A stream clip follows the stream's scene switches: when the camera is not where it was found, the shot follows the
  face or shows the whole frame; without any facecam the whole frame sits on a blurred copy of itself.
- Captions already burned into a video are found, and Clippy leaves its own out instead of doubling them.
- 🎮 Facecam stream (was Gameplay & stream): 15-60 s clips with the reaction on screen in the first second, the
  camera on the top two fifths and English captions on the line above the game.
- 🎙️ Podcast clips follow the short-form podcast style: 4 clips of 20-45 s, the first sentence as the hook, the
  opening text in a black box, zooms on cuts, captions with the key word in yellow, no watermark.
- The post text of a clip made from your own file names the file instead of linking a local path.
- Stream layout: the streamer's camera takes the top two fifths and the gameplay the three fifths below, with a thin
  black line between them, and the captions sit on that line.
- Final clips are capped at 18 Mbit/s: about half the size and upload time, with no visible loss after the platforms'
  own re-encode.
- The daily picks ask Twitch and Kick again after a timeout before skipping them for the day, and downloads wait longer
  and retry more on slow connections.
- The server log no longer fills with tracebacks for browser tabs that close their connection, nor with yt-dlp's
  warning about a missing ffprobe.
- Twitch clips are downloaded in their landscape version, not the portrait one Twitch also offers, so the streamer's
  camera is found and the stream layout works.
- Open pages pick up a new version of the app by themselves after a restart (once no dialog is open and nothing
  is typed), and the Scheduler follows changes made in any other tab or by a job as they happen.
- The web app follows the project page's look (shared type scale, radii, pill buttons with one filled button per view)
  and works better on a phone: Settings, Scheduler and Post fill the screen with their buttons pinned, every control is
  at least 44 px, and the sidebar lists the Scheduler and Settings by name.
- A clip posted at a set time to YouTube no longer offers a visibility choice: YouTube makes it public at that time.
- A clip's planned YouTube time is remembered (`posts.publish_at`), and free posting times skip it.
- A streamer's camera is found even when the game shows faces of its own: the face that stays put the longest is the
  camera, so GTA clips keep the stream layout.
- Stream clips give the game more room: the streamer's camera takes the top third (a 16:9 box), the gameplay the rest.
- Gameplay and stream clips (the preset, watched channels and daily picks) get English captions of what the streamer
  says; other languages are translated.
- A stream clip's cover shows the game across the whole picture with the streamer as a framed card on it, under a
  title whose first line is white and the rest yellow.
- Daily picks only make clips; nothing is posted until the owner approves it.
- The web job module is split by responsibility (`texts`, `progress`, `handlers`, `jobs`), routes share two error
  handlers and one upload reader, the platform adapters share one wait loop, and the command line's errors (LLM,
  ffmpeg, files) come from the text catalogue.
- The project page is served with a strict Content-Security-Policy and the usual security headers.
- Clip media is revalidated on every load, so a cover rewritten after a title change shows at once.
- Dependency floors moved past known-vulnerable releases (requests, pillow, starlette); CI runs on the current
  `actions/checkout` and `actions/setup-python`.
- The topic sets a clip's length (default limit 20-90 s): a start check moves a clip that drops into a story or a
  rant back to where it starts, the ending check follows the topic by up to four sentences, and a recording cut off
  mid-sentence loses its unfinished words.
- A planned YouTube post is uploaded at once with its publish time, so YouTube makes it public on time even while
  the computer is off; daily picks can post each clip at its time by themselves (Settings, Automation).
- Brand logos for the seven platforms on the account cards, the connect buttons, the post dialog and the watch form.
- Settings is split into pages (General, Accounts, Style, Automation, Results) with a tab bar, and the style kit
  takes an optional intro (an image stays 1.5 s) next to the logo and the outro.
- The project page plays a 1080p demo on demand (4K behind a link), shares one stylesheet and type scale with the
  legal pages, serves half-size images to phones and has cache rules for its assets.
- English only: the web app, the chat replies and the command line are in English, and the language switch and
  `clippy lang` are gone. Videos still keep their own language for the transcript, the captions and the post text
  (a Hungarian video gets a Hungarian post), and captions can still be translated between English and Hungarian.
- The demo video has a new, original soundtrack with the clips' own voices kept.
- Post text in the style creators post: a teaser ending with an emoji, the comment question with "drop it in the
  comments", the original video, a follow line per profile (YouTube, Instagram, TikTok) and hashtags; the title
  for YouTube Shorts is listed under it. Copy text uses the same text as the .txt file, and changing the profile
  links rewrites every clip's post text. Every clip of a video shares one follow topic ("GTA 6").
- Copy text works on phones too: where the browser has no clipboard API (a phone on the Wi-Fi is not a secure
  page), the text is copied by selection, and if even that is blocked a window shows it selected to copy by hand.
- No long dashes (em / en dash) in anything Clippy writes: the picker, the editor and the post texts are told
  not to use them and a filter replaces any that slip through; the interface and the docs use none either.
- Nicer layout without a facecam: the stream layout follows the action like the automatic one, and a wide shot
  with no face to follow shows its centre square (twice as large on a phone) on the blurred frame instead of a
  small strip.
- A facecam must stay put: faces that move around (game characters, cutscenes) no longer pass as one, so
  such videos get the whole frame instead of an empty crop on top.
- Clips end on a complete thought: they start at a sentence start and end where the sentence is over and the
  next one does not carry it on (or at a clear pause without punctuation), may run a little past the length
  setting to finish, and an LLM payoff check can move the end by whole sentences. Before, a pick shorter than the
  minimum was stretched word by word and could stop mid-sentence. Trim edits in the chat land on whole sentences, and a cut given in seconds never splits a
  sentence: an edge inside one moves to that sentence's nearer edge.
- Self-repair: a failed job is diagnosed and tried again on the same card, up to three times, with the setting
  that caused it changed (GPU out of memory: no voice isolation, then the CPU; hardware encoder: x264; no moment
  fitting the length: looser lengths; network or model hiccups: a pause). Hopeless cases (private video, no
  sound) stop at once with the reason. A clip that fails is tried once more and otherwise skipped, the others
  are delivered; an edit of several clips keeps the ones that worked.
- Jobs survive a restart: a job cut off by a restart or a crash starts again by itself, and `clippy restart`
  waits for running jobs (`--force` restarts at once).
- A media link the site refuses mid-download (HTTP 403, YouTube does it now and then) is resolved again and the
  download retried, up to three times; downloads go in 10 MB chunks.
- Deleting a chat also deletes its clips from the video library (an emptied folder goes too); clips made
  with the command line or by other chats stay.
- A new clip is only the moment, framed vertically, with captions: the opening text and punch-in zooms are off by
  default (`--hook`, `--punch` or a chat request turn them on); the suggested opening texts stay on the card as ideas.
- The hook is the clip's own first seconds (a funny, bold or surprising moment the clip starts on); the text
  over them is now called the opening text. Short videos kept whole (a TikTok, a Reel) get no opening text.
- Edits render in two passes: the camera-framed base is cached per cut, so caption, colour, overlay and music edits
  take about 7 s instead of a full re-render.
- The separate restyle action is gone; style changes are ordinary edits.
- Captions keep 120 px from the sides, clear of the platform buttons on the right.
- Clips rendered side by side no longer log "font skipped" when another render copied the caption font first.
- Undo twice steps back two versions instead of bringing back the undone edit.
- The opening text and the call to action can be moved by asking ("move the opening text to the center").
- Moving a clip's start or end in fast speech without punctuation lands within 6 s of where it was asked, not tens
  of seconds away.

### Performance
- The app starts faster, most of all on a phone: the pages and dialogs that are used now and then (Settings, Brand
  kit, Results, Calendar, Daily picks, Watched channels, Campaigns, the Post and Link dialogs) load when they are first
  opened, so the first visit fetches 36 files (122 KB) instead of 55 (164 KB), the style sheets and the first lists load
  side by side, the page is not sent again when it has not changed, and opening a chat with clips no longer makes
  the browser lay the page out again for every progress card; clip previews fetch their video only when played.
- Face-following and split-screen shots are composed with about a fifth of the processor time, with the same frames
  bit for bit: a 1080x1920 face-following frame takes about 0.1 s of one core instead of 0.5 s. Decoding and composing
  a 32 s 60 fps clip with the automatic layout took about 41 s instead of 50 s; the whole NVENC render is now limited
  by the encoder's own filters. A render holds about 60 MB more memory per composing thread while it runs.
- Frames are composed on up to 16 threads instead of 8, with the same frames bit for bit: a whole NVENC render of a
  32 s clip with the automatic layout took 49 s instead of 63 s on 32 logical processors, and three at once are not
  slower. The frames kept in memory follow the thread count: with 16 threads a render holds about twice as many
  (0.3 GB for 1080p, 1.2 GB for 4K), with fewer processors fewer.
- The face and shot analysis of a clip is kept in `data/cache/analysis`, so a new cut or camera of the same span
  reads it (0.06 s) instead of analysing again; it goes with its source, and a job of a deleted chat stores nothing.
- Faster around each render, with the same analysis and the same video frames: OpenCV runs on one thread inside
  Clippy's own pools and up to 16 threads look for faces (a 32 s clip: 15.6 s -> 10.3 s), the check for burned-in
  captions reads its frames 5 at a time (4.4 s -> 1.3 s), and the facecam search and the camera smoothing use NumPy.
- Raw frames move through 1 MB pipes in whole frames (Windows gave 4 KB pipes, ffmpeg wrote 32 KB pieces: a 30 s
  4K strip read in 5 s instead of 15 s) and one thread feeds the encoder while the decoder is read; NVDEC decodes
  a 4K source that is shrunk to half its height or less (a fitted clip: 62 s -> 41 s for 30 s) with the same
  frames bit for bit, and the CPU takes over on a busy GPU, another format or a decode error.
- On the GPU Whisper can hear several speech windows at once (`CLIPPY_WHISPER_BATCH=8`, off by default until it is
  measured on an idle GPU; halved by itself when VRAM runs out, then one at a time as before), and the stretches without punctuation are heard again in one batch; a window the
  batched decoder got wrong, wrote too little of or left silent is heard again unbatched or dropped, as before.
- Clip picking asks two transcript windows at once under one hold of the GPU (`CLIPPY_LLM_PARALLEL`, default 2;
  `clippy start` gives Ollama two slots) and reasons only in the re-ranking by default (`CLIPPY_LLM_THINK=rerank`;
  also `windows`, `all`, `off`): on 3 real videos of 14, 30 and 45 minutes picking took 192-202 s, 288-376 s and
  508 s instead of 268, 514 and 684 s with a cap on the reasoning (`CLIPPY_LLM_THINK_BUDGET`), and a new lesson from the posted
  clips weighs in at the re-ranking, so the cached window answers stay valid.
- Rendering a clip from a 4K source is about 2.7x faster (45 s -> 16 s for a 28 s clip): the stream layout is
  built by the decoder, so the full 4K frames never pass through Python, and other layouts decode only at the
  resolution the output uses.
- "More clips" reuses the clip picker's earlier answers for the same video, prompt and model (kept with the
  video's cache and removed with it); only when those are used up are the windows asked again, told which
  moments are taken. On a 26-minute video the picking for "3 more clips" went from 231 s to 51 s.
- The sentence boundary model uses binary search: 36,000 words in 24 ms.
- Jobs of different chats run in parallel (three workers); one chat's jobs keep their order, so versions never
  clash. A quick undo no longer waits behind another chat's long generation.
- Up to three clips render side by side and are stored in order. Edits of several clips run side by side too.
- Face detection runs on eight threads with one detector each (same results, a 20 s 4K clip's analysis 11 s → 4 s),
  and when the camera stays in one area only that strip of the 4K frame is sent from the decoder (the pipe, not
  the decoder, was the limit).
- A new clip's render also writes the editor's base in the same pass (pixel-identical to a separate base render),
  so the first edit of every clip skips a ~20-40 s base render.
- Together: 3 clips of a 4K video in 46.9 s instead of 73.3 s, with the edit bases included; final clips are
  bit-identical to before.
- A new video's sound is downloaded first: voice isolation, the transcript and clip picking run while the video
  itself keeps downloading in the background; rendering waits for it only when it starts.
- Downloads resolve the link again in the same session (TikTok ties its media URLs to the session's cookies), and
  the sound is fetched first only when it is the video's own separate stream (TikTok's "audio" is the song used).
- Consistency: every cache file, download and clip version is written under a temporary name and renamed when
  complete (a crash can no longer leave a half-written file that looks finished); a version number can be stored
  only once; shared resources (one video's cache, render slots, the GPU) are locked in one fixed order, checked
  at runtime, so parallel jobs cannot deadlock; the GPU runs Demucs, Whisper and the LLM one at a time.

### Fixed
- A `custom_edit` job read through `GET /api/jobs/<id>` (and so `clippy clip --mode custom_edit`) is no longer `done`
  before its edit is on the clip: it stays `running` until the edit has ended and is `failed` when the edit could not be
  made. Before, the answer came with the clip as it was before the edit.
- The chat answers through the chain saved for the chat role in the AI settings; before, that chain was saved but never
  read and the chat used the bulk chain.
- "Make the captions bigger" in a chat edit now makes them bigger: the editor changes the caption size relative to the
  clip's current size (and is told that size and its allowed range) instead of inventing a small number; a size you
  name still sets exactly that size.
- A maximum stated as a ceiling ("3 clips under 30 seconds", `--strict-max` on the command line) is now kept
  exactly: no clip is longer, where it used to come out at 42-59 seconds. Without a ceiling a clip may still run a
  little past the maximum to finish its thought, but joined or extended clips no longer run past the allowed length.
- The number of clips you asked for comes back when two picks touch and are joined: the next best moment takes the
  place of the one that was merged away.
- Whisper no longer leaves whole windows of speech out of a transcript: a stretch where the voice filter hears five
  seconds or more of speech and no word was written is heard again on its own, with any model and also when
  `CLIPPY_WHISPER_DRAFT=off`. On three cached large-v3 podcasts every such stretch came back: 7-32% more words
  (2295 on a one-hour episode that had 30 empty windows), in 30-150 s. Cached transcripts are made again once.
- The web app works again on a fresh install: opentelemetry-api 1.46 broke every request through FastAPI's
  telemetry, so it is held below 1.46.
- "No rough words" also leaves out the double-s forms of the rough verb ("basszák", "bassza"), which slipped
  through; the bass ("basszus", "basszista", "basszusgitár") stays.
- `clippy eval` counts the LLM calls a picking step makes side by side too (the window picks were not counted).
- The claim check reads the hooks after they are polished, so a polished hook cannot bring back a claim the clip
  does not make.
- A clip is not posted twice when the connection is lost or Clippy stops after the platform may already have it
  (YouTube, Instagram, Facebook, TikTok and X): the post is marked as not confirmed, to be checked on the platform,
  and only a failure before the last step is tried again.
- The same version of a clip does not go to the same platform twice within 10 minutes.
- A YouTube time less than 10 minutes ahead no longer makes the video public early: it waits in Clippy's plan.
- Planned posts more than an hour late (the computer was off) go out an hour apart instead of all at once.
- A watched channel's YouTube posts use YouTube's own schedule, so they go out while the computer is off.
- The risk penalty of a clip's score is kept when the candidates are re-ranked.
- How posted clips did is kept when their chat is deleted (numbers and clip features only), and YouTube clips are
  compared by engaged views when every compared video has them.
- The biggest stream reaction is picked the same way on every system when several moments are equally loud.
- Pages no longer scroll past the window: a stray closing tag had moved the chat composer below it.

## [1.0.0] - 2026-11-13

First public release.

### Added
- Pipeline: yt-dlp download (≤4K SDR, Opus), Demucs voice isolation, faster-whisper large-v3 with hotwords,
  MMS_FA word alignment, LLM hook scoring with a global re-rank, tight edit, virtual camera, animated captions,
  NVENC encoding and two-pass −14 LUFS mastering.
- Web app: a local, ChatGPT-style chat that generates, edits, restyles and deletes clips, with versions and a
  video library copy of every finished clip.
- Live progress card: queue position, step bar, percentage, current detail and a self-calibrating time-left
  estimate; the tab title and the sidebar show the percentage too.
- Hungarian and English everywhere: spoken-language detection between the two, a chat that answers in the user's
  language, a `HU` / `EN` switch in the web app and `clippy lang hu|en` for the command line.
- Captions in the other language: an English video can get Hungarian captions and hook (and the other way round),
  translated line by line by the LLM and kept in sync with the speech (`captions` option, `--captions`).
- `clippy` command: start, down, restart, status, open, logs, clip, install, lang, with tab completion in
  PowerShell and cmd (Clink).
- Responsive layout down to 320 px, swipe drawer, keyboard shortcuts, reduced-motion support and a new logo.
- Security hardening: host allow-list, CSRF checks, strict Content-Security-Policy, safe media lookup, SSRF
  filtering, pinned model hash and prompt-injection guards.

### Performance
- Rendering a 4K clip takes about half the time: frames are read from ffmpeg straight into reused buffers (the
  pipe copy was the bottleneck), and the next clip's face analysis runs while the current one encodes. The output
  is bit-identical.
- The local LLM is loaded when the server starts, so the first chat answer takes seconds instead of a minute.
- Static files are served from content-hashed URLs with a one-year immutable cache, the page preloads its modules,
  and text responses are gzip-compressed.

### Web presence
- A full favicon set (ICO, PNG, Apple touch icon) and a web app manifest.
- Project page with search and social metadata (Open Graph, JSON-LD software + FAQ), robots.txt, sitemap and
  `llms.txt` for AI search engines.

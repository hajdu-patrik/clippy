# Command line

## The `clippy` command

The `clippy` command works from any terminal (PowerShell or cmd) and from any folder:

```bat
clippy start          :: start the web app in the background and open it in the browser (Opera GX if installed)
clippy down           :: stop it completely (running renders too) and free the GPU   (--all: Ollama too)
clippy status         :: is it running, what is it doing, how much VRAM the model holds
clippy restart | open | logs
clippy restart --lan  :: phones and tablets on the same Wi-Fi too (after pairing)
clippy restart --force  :: now, even while jobs run (they start again after the restart)
clippy pair           :: one-time pairing link + QR code   (--reset: forget every device)
clippy clip <link>    :: make clips from the command line (clippy clip -h: every option)
clippy llm            :: the AI in use and whether each mode is ready
clippy llm claude     :: use your Claude subscription (also: ollama, openrouter, codex, none)
clippy eval           :: score the clip picks on your golden set of good moments (--bootstrap, --compare A B)
clippy results        :: how the clips you posted yourself did (import --clips DIR --posts FILE, golden)
clippy install        :: set up the command and tab completion (PATH, PowerShell profile, Clink)
```

Bare `clippy` shows the banner, the live status and the command list.
**Tab completion** works in PowerShell and in cmd through [Clink](https://chrisant996.github.io/clink/):
`clippy st<Tab>` → `start` / `status`, `clippy clip --layout <Tab>` → `auto face center blur stream`.
The completion scripts are generated from one command spec (`clippy/shell.py`), so they never drift from the
help text.

## The AI: `clippy llm`

`clippy llm` lists the modes (`ollama`, `openrouter`, `claude`, `codex`, `none`), marks the one in use and says whether
each can answer (installed, signed in, key set). `clippy llm <mode>` switches (`--model <name>` sets that mode's model,
`--test` asks the AI one tiny question). OpenRouter asks for its API key without showing it; `claude` and `codex` need
the Claude Code and Codex apps installed and signed in (`claude`, `codex login`). `clippy install` asks once when no
AI was ever chosen. The same choice is in the web app under *Settings*; it applies from the next request.

The command picks one AI. Chains of several steps, a step's `effort`, and the providers that bill every call (Anthropic,
OpenAI, Google Gemini with your own key; never chosen by `clippy llm`, never in a default chain or preset, and not
called until the key is stored and a chain lists them) are set in *Settings* or over the web app's
`GET /api/llm/providers`, `GET /api/llm/catalog` and `PUT /api/llm/chains` (see the README). The catalogue lists each
provider's models with cost, size, efforts, capabilities (`vision` for a model that reads pictures) and readiness; a chain step whose model the provider no longer lists is
skipped and reported in the provider's `notices`.

## Measuring the picks: `clippy eval`

`clippy eval` runs the clip picker on the cached transcripts of your golden set (`data/eval/golden.json`), prints
recall, precision, how the clips start and end and the time of every picking step, and writes a JSON report to
`data/eval/reports/`. `clippy eval --bootstrap` makes the first golden set from the clips you kept in
`data/projects/`; `clippy eval --compare A.json B.json` puts two reports side by side. `--video <id>` runs one video,
`--llm`/`--model` pick the AI, `--data` reads another data folder's cache. The golden set format and the metrics are in
[quality.md](quality.md#measuring-the-picks-clippy-eval).

## Clips you post yourself: `clippy results`

When the clips go out by hand or through your own scripts, Clippy cannot read the numbers from a connected account.
Keep two logs instead and let Clippy read them (it never writes them):

```bat
clippy results import --clips <clip folder> --clips <clips.json> --posts <posts.json>
clippy results          :: every clip against your usual, and the lessons the picker gets
clippy results golden   :: add the posted clips to the golden set of clippy eval
```

- `--clips`: a folder with a `klip.json` per clip (searched in subfolders), or one JSON list of clips. A clip needs the
  source link (`source.url` or `forras`) and, for the golden set, `start` and `end` in seconds; `caption`, `ytTitle`,
  `artist`, `seconds` and a date (`datum`, or a `YYYY-MM-DD` folder) help matching. Repeatable.
- `--posts`: one JSON list of posts, one snapshot each: `id` (`platform:id`), `platform`, `ts` (posting time, Unix),
  `szoveg` (the post text), `nezes` (views), `like`, `komment`, `mert` (when it was measured), `podcast` (false leaves a
  post out) and `eloado` (the acts). A post belongs to the clip whose caption or title its text matches (a shortened
  caption is fine); a log line without texts matches the only clip of that day with one of the post's acts.
- Clippy keeps every snapshot it reads in `data/results/outside.json` and remembers the paths: before each pick the
  logs are read again when they changed, so a post log that only holds the latest numbers still builds a history.
- Each clip is compared at two days after posting (between two snapshots on a log scale; with only later snapshots the
  first one stands in and is marked `~`) against the median of your clips on the same platform. With few clips the
  effect is pulled toward "usual" (`n / (n + 4)` of it), so one lucky post does not set the rules. From four clips on,
  the clearest winners and losers go to the picker's comparison of candidates as a soft preference.

## Clipping: `clippy clip`

```bat
clippy clip "https://www.youtube.com/watch?v=..."                    :: 5 clips, everything automatic
clippy clip "https://..." -n 8 --lang hu --cta "Follow for part 2!"  :: Hungarian podcast, CTA at the end
clippy clip "https://..." --vocab "DESH, Young Fly"                  :: spell names right
clippy clip "https://twitch.tv/videos/..." --layout stream           :: streamer: facecam on top, game below
clippy clip gameplay.mp4 --layout blur --no-tighten --audio natural  :: gameplay / music
```

Finished clips go to the video library, `<CLIPPY_LIBRARY>\<video title>\` (`--out` picks another library):
- `clip_01_....mp4`: the finished 1080×1920 video, ready to post
- `clip_01_....jpg`: cover image with the clip's title
- `clip_01_....txt`: post text, title, B title, opening text idea, timestamps, length, score and the reasoning

The plan (`clips.json`) and `render_report.json` are kept in `data\projects\<video title>\`.
To pick first and render later, after editing by hand:

```bat
clippy clip "https://..." --only-select                          :: pick only, no render
:: edit data\projects\...\clips.json: change hooks or titles, adjust times, delete clips
clippy clip --from-json "data\projects\...\clips.json"           :: render the edited plan
```

Every stage is cached, so re-runs are fast.

### Modes, edits and still images

A source can also be a still image (a `.jpg`, `.png` or `.webp` file or address): it plays as a silent video for
`--still-seconds` seconds (1 to 60, default 5; a number outside is held to them). A plain `clippy clip` run
picks moments by what is said, so an image is useful with an edit, which is a **mode**: `--mode` hands the request to the
running app's job runner (`clippy start` first; it is the same request as `POST /api/jobs`, checked first by the same
code, and the command waits for the job and lists the clips it made with their addresses):

```bat
clippy clip "https://example.com/poster.png" --mode custom_edit --prompt "add a title at the top" --still-seconds 8
clippy clip "https://youtu.be/..." --mode custom_edit --span 120 175 --prompt "blur the face on the left"
clippy clip "https://youtu.be/..." --mode funny_montage --wish "the best bits" -n 6
```

`custom_edit` needs `--prompt` (what to change) and, for a source longer than 15 minutes, `--span START END` in seconds of the
source (a span lasts 1 to 900 seconds); `--prompt` is the wish of the other modes. As on the endpoint, a source in a mode
must be a public address, and only the options changed from their defaults are sent. `--prompt` and `--span` without `--mode`,
and `--span` with another mode than `custom_edit`, are refused. Without `--mode` nothing changes.

## Main options

| Option | What it does |
|---|---|
| `-n 5` | number of clips |
| `--min 20 --max 90` | clip length limits in seconds before the tight edit; inside them the topic sets the length (a clip ends where its story or rant is finished; TikTok Creator Rewards needs 60+) |
| `--mode custom_edit`, `--prompt "..."`, `--span 120 175`, `--still-seconds 8` | a mode of the running app instead of the plain run, the edit it applies, the part of the source it applies to, the length of a still image as the source ([below](#modes-edits-and-still-images)) |
| `--mode narrated_promo --plan promo.json` | renders a narrated promo plan (multi-take voice assembly, chorus-aligned music, mobile device capture, word-driven events and per-platform variants) |
| `--wish "..."` | what kind of moments to pick, e.g. "the funniest parts" |
| `--avoid TOPIC...` | topics no clip may contain: `profanity`, `politics`, `sensitive` (addiction, suicide, illness…). A wish such as "no politics" or "trágár rész nélkül" does the same |
| `--lang hu` | spoken language (default: detected, the video's own language) |
| `--captions en` | language of the captions and the opening text; one different from the spoken language is translated |
| `--vocab "DESH, Young Fly"` | names and slang to spell right; the video title is added automatically (`--no-title-vocab` leaves it out) |
| `--whisper large-v3-turbo`, `--device cpu` | faster transcription (default: `auto` = on the GPU large-v3-turbo for the whole video and large-v3 for the picked clips); the device to transcribe on (`auto`, `cuda`, `cpu`) |
| `--llm ollama/openrouter/claude/codex/openai/none`, `--model <name>` | hook picker and its model for this run (the default is the AI set with `clippy llm`) |
| `--layout auto/face/center/blur/stream` | `auto`: decides per shot (speaking face → tracking, otherwise blur) |
| `--facecam x,y,w,h` | facecam for the stream layout (estimated automatically otherwise) |
| `--no-tighten` | keep dead air and filler words |
| `--strict-max` | `--max` is a ceiling: no clip is longer than it, even to finish its thought (default: a clip may run a little past it, up to a quarter of the maximum, 3 to 12 seconds) |
| `--quality-gate` | judge the picked clips by what is said and how they sound, drop the ones below the bar and stop with a message when none reaches it (off by default; [quality.md](quality.md#quality-gate-off-by-default)) |
| `--active-speaker` | follow the face whose mouth moves with the voice, and in the auto layout show an exchange between two people as a split screen (off by default; [quality.md](quality.md#active-speaker-off-by-default)) |
| `--hook` / `--punch` | burn the suggested opening text / punch-in zoom on cuts (both off by default: a clip is the moment, framed, with captions) |
| `--audio clean/natural` | `clean`: natural speech with light denoise, subtle EQ, level-adaptive compression and limiter; `natural`: loudness normalisation only (music, gameplay); default is `voice` |
| `--isolate auto/on/off`, `--no-align`, `--duck 6` | voice isolation, word alignment, music ducking (dB) |
| `--tracker mediapipe/sam2`, `--tracker-model <file>` | what follows a hidden region that moves: `auto` (default: a face by detection, anything else by template matching), `mediapipe` (MediaPipe's face detector instead of YuNet) or `sam2` (SAM 2 on the CPU); the last two need their optional package (`pip install "clippy-clipper[mediapipe]"` or `[sam2]`) and the model file in `--tracker-model`; [quality.md](quality.md#hiding-a-part-of-the-picture) |
| `--encoder x264` | CPU x264 slow CRF 16 instead of NVENC |
| `--cta "..."`, `--highlight green`, `--no-upper`, `--font "Impact"` | CTA and caption style |
| `--cookies-from-browser firefox` | when YouTube asks for a sign-in |

## Where files go

| Folder | Holds | Removed |
|---|---|---|
| `<CLIPPY_LIBRARY>\<video title>\` | finished clips: mp4 + cover jpg + post text | never automatically |
| `data/cache/downloads`, `audio`, `transcripts` | the source video, voice/music stems, transcripts (shared by chats) | when the last chat using that video is deleted |
| `data/chats/<id>/` | every version of a chat's clips and its scratch files | when the chat is deleted |
| `data/work/` | render scratch of the command line | after every render |
| `data/projects/<video title>/` | `clips.json` plans and render reports of the command line | by hand |
| `data/eval/` | the golden set of good moments and the `clippy eval` reports | by hand |
| `data/results/` | the snapshots of your posted clips' numbers (`clippy results`) | by hand |
| `data/web/` | chat database, server log | by hand |

Web clips are named `chat<id>_clip_<nn>_<title>.mp4` in the library, so two chats on the same video never collide.

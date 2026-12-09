# Recording the demo

The tools that make the one-minute demo, the poster, the README preview and the step images of the project page from
the real app. Every frame is captured on its own (4K, 60 a second), so nothing is interpolated; a wait is shown faster
and marked with how much.

## What it needs

- A second, clean Clippy that the recording drives, so your own chats never show: a `git worktree` of this repository
  with the files of `models/` copied in and a `.env` holding only the `CLIPPY_LLM_*` lines, started there with
  `python -m clippy.web --port 7871 --no-browser`.
- Node.js with `playwright-core` and its `chromium-headless-shell` (`npx playwright install chromium-headless-shell`).
- The Python environment of Clippy (OpenCV, Pillow, NumPy, ffmpeg).

| Setting | Meaning | Default |
|---|---|---|
| `CLIPPY_DEMO_WORK` | where recordings and working files go | `data/demo` |
| `CLIPPY_DEMO_URL` | the clean Clippy | `http://127.0.0.1:7871` |
| `CLIPPY_DEMO_PLAYWRIGHT` | path of `playwright-core` when Node does not find it | |
| `CLIPPY_DEMO_SHELL` | path of `chrome-headless-shell` when Playwright does not find it | |

## Steps

Run from `dev/demo`; `<chat>` is the number in the chat's address after the first scene.

```bat
python stage.py backdrop
node card.js title 3.2
node card.js ready 11
node card.js mobile 6.5
node card.js end 4.2
node scene_paste.js
node scene_clips.js <chat>
node scene_edit.js <chat>
node scene_phone.js <chat>
node scene_tour.js <chat>
```

`scene_paste.js` sends a real request and waits for the clips (about a quarter of an hour); `scene_edit.js` sends a real
edit. Record the tour last: it changes the Brand kit.

Then choose what plays in the phone and in the edited clip's card, and cut those stretches from the clips in
`data/chats/<chat>/clips` of the clean Clippy:

```bat
python mix.py cut c3 <clip_03_v1.mp4> 2.25 5.75
python mix.py cut c1 <clip_01_v1.mp4> 35.36 3.62
python mix.py cut e1 <clip_01_v2.mp4> 0 3.4
```

and name them in `clips/picks.json` of the working folder:

```json
{"phone": [{"name": "c3", "frames": 342}, {"name": "c1", "frames": 214}], "edited": {"name": "e1"}}
```

Put it together:

```bat
python plan.py
set DEMO_STEP=10
python build.py
set DEMO_STEP=
python build.py
python mix.py sound
```

`plan.py` prints the timeline, the first `build.py` writes `preview.mp4` with every tenth frame, the second the
near-lossless `master.mp4`. Pick the moments of the stills from the timeline into `stills.json`:

```json
{"poster": 28.7, "steps": {"paste": 6.75, "progress": 11.6, "clips": 19.2, "edit": 44.3},
 "gif": [[3.6, 7.5], [9.5, 12.0], [16.3, 19.0], [24.6, 28.2], [40.4, 44.8]]}
```

```bat
python finalize.py
python ..\site_versions.py ..\..
python -m pytest -q ..\..\tests\test_site.py
```

`finalize.py` writes the videos, the poster, the GIF and the step images into `docs/assets`; `site_versions.py` makes
the page ask for the new files.

## Why it is built this way

- The browser draws a frame only when told to (`HeadlessExperimental.beginFrame`) and its clock moves a sixtieth of a
  second per frame, so animations are exact however long a frame takes to capture. The frame time has to be on the
  browser's own time base and equal to the page's `performance.now()`, or CSS animations freeze; the recorder finds the
  base at the start and keeps the two together.
- During a wait the page's clock runs at real speed and one frame is taken every 0.6 s, so the progress card's elapsed
  time and percentages are true. The badge shows the real speed-up.
- The capturing browser does not play the clips; their own frames are laid over the video's place afterwards, so a
  clip in the demo is the clip itself.
- The cards are recorded on a backdrop without dither (noise makes capture three times slower) and get it in
  `build.py`, where the app scenes get the same backdrop, so the two match in a dissolve.
- The soundtrack is synthesized in `audio.py` and lowered under the clips' own voices.

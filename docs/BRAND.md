# Clippy brand

## Mark

`clippy/web/static/brand/mark.svg`: a wine-red rounded tile with a white **C** whose two ends are cut at an angle (the cut), holding a
play triangle (the clip). It is also the favicon, the chat avatar and the sidebar logo (inlined as the `#mark`
symbol in `index.html`).

- `logo.svg`: mark + wordmark for dark backgrounds
- `logo-light.svg`: mark + wordmark for light backgrounds
- Clear space: at least a quarter of the tile width on every side. Smallest size: 16 px.
- Do not recolour, rotate, outline or add effects to the mark; keep it on the tile.

## Colour

| Token | Hex | Use |
|---|---|---|
| wine-900 | `#3d0a17` | deepest shade |
| wine-800 | `#5c1023` | tile gradient end (dark) |
| wine-700 | `#7d1631` | accent on light theme |
| wine-600 | `#9e1d3e` | **primary accent** (buttons, badges) |
| wine-500 | `#bf2c52` | hover, tile gradient start |
| wine-400 | `#d9577a` | progress fills, CLI accent |
| wine-300 | `#eb8da6` | accent text on dark |
| wine-200 | `#f6c3d1` | tints |
| graphite | `#121113` `#1b1a1d` `#262428` / `#5c5762` `#322f35` | dark theme page, surfaces, lines |
| fog | `#f4f3f5` `#ffffff` `#ece9ed` / `#1d1b1f` `#dad6db` | light theme page, surfaces, lines |
| ok / danger | `#4fc58f` / `#ff6b6b` (dark), `#1b7a50` / `#c0293a` (light) | status only |

## Type

- One family, the platform's interface font (Segoe UI Variable on Windows, SF Pro on macOS, system-ui elsewhere), so
  nothing is fetched from the network. Titles 600 weight in sentence case; never all capitals. Logs: Cascadia Mono.

## Components

The app looks like a cutting room, not a chat toy: neutral graphite (dark) or white and fog (light) surfaces, wine only
for the one filled button, the selection and focus; 1 px hairlines (`--line`, `--line-strong`), flat surfaces with
`--shadow-float` only on floating layers, numbers in tabular figures. The stylesheet `clippy/web/static/style.css`
imports `css/base.css` (tokens, controls), `shell.css` (sidebar, page frame), `chat.css`, `pages.css` and
`overlays.css` (dialogs, toast).

- Shape: everything you can press or type into has the control radius `--r-ctl` (10 px; 8 px for the small size), cards
  and groups `--r-md` (12 px), dialogs `--r-lg` (16 px). Full pills are only for status badges and the chat composer
  with its round send button.
- Size: a button and the field beside it have the same height (40 px, 32 px for `.sm`, 44 px on touch) and sit on one
  line (`.token-row`). One filled wine `.btn.primary` per view at most; `.ghost` has no border, `.danger` removes.
- Surfaces (cards, rows, fields) are `--surface` with a 1 px `--line`; lists are one rounded group with hairline rows,
  every row the same height. A note that applies to several rows is written once under the group, not in each row.
- A list the user fills in (posting times, names, profile links, profiles to read) is a `ListEditor`
  (`js/listedit.js`): one field with Add, each entry checked before it is taken, shown as a chip or a row with its
  own remove button, saved the moment it changes. No free text that has to be parsed, no separate Save button.
- A number on a scale is a slider with its value beside it (`.range-row`, `bindRange`); a choice of two to five is a
  segmented row of buttons, more than five a select.
- A setting whose effect can be shown is shown in a live preview instead of explained in a tooltip; a page has no
  help icons.
- Theme: three choices, Match system, Light and Dark, as one group of three icon buttons (`.theme-switch`, `aria-pressed`)
  in the sidebar footer of the app and in the bar of the project page; Match system is the default and follows the
  operating system live. A small synchronous script in `<head>` sets the theme before the first paint, so a page
  never flashes the wrong one; the switch cross-fades (View Transitions) unless reduced motion is asked for.
- Section tabs (`.settings-tabs`, `.sub-tabs`) stay on one line and scroll sideways on a phone. Options most people
  never touch sit behind a closed disclosure (`.watch-add`) under a ready-made choice; it opens by itself only when the
  saved state matches no ready-made choice. Nothing scrolls sideways at 320 px.
- Every screen is a page in the main area (Projects, Calendar, Results, Daily picks, Watched channels, Campaigns, Brand
  kit, Settings): a title, one line on what it is for, at most one filled button, then one column of content. Only the
  quick Post and Copy steps are dialogs; on a phone (up to 560 px) the Post dialog fills the screen with its buttons
  pinned at the bottom, and every control is at least 44 px.

## Motion

Ease-out `cubic-bezier(.2,.8,.2,1)` for movement and a light spring `cubic-bezier(.34,1.4,.64,1)` for pops.
Durations stay between 150 and 450 ms. Everything respects `prefers-reduced-motion`.

## Voice

Short, direct, friendly. Say what is happening and what comes next ("Transcript 42% · ≈ 6 min left"), never
blame the user, and keep every label under a few words.

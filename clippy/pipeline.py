"""Options + Project: prepare (download, voice isolation, transcript, alignment) -> select -> render.
Used by the CLI and the web app; every stage is cached in Storage."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from urllib.parse import urlsplit

from . import align, audio, audio_events, content, covers, feedback, fusion, i18n, safety, separation, signals, speakers, stills, vision
from .boundaries import MAX_LANDING, SPEECH_WINDOW, Boundaries, landing
from .analysis import ClipAnalysis
from .analysis_cache import cached_analysis, keep, prepare
from .captions import PLAY_H, CaptionStyle, caption_position, caption_size
from .concurrency import GPU, SOURCE, GuardedLLM
from .download import (Remote, cached_video, fetch, fetch_audio, fetch_chat, fetch_video, is_url, keep_meta, probe,
                       read_meta)
from .highlights import LANG_NAMES, Clip, PickCache, find_highlights, sentences, write_texts
from .settings import URL, Settings, site_of
from .llm import create_llm, create_smart_llm
from .render import RenderSettings, prepare_fonts, render_clip
from .storage import Storage
from .text import hint_words, looks_hungarian
from .tools import (ClippyError, ThreadContext, atomic_write_text, current_stop, fmt_ts, log, move_atomic, probe_media,
                    read_json, report_span, write_json)
from .translate import CaptionTranslator
from .transcribe import (all_words, draft_model, fill, glossary_words, merge_spans, missing, polish_clip_words,
                         resolve_model, retake, snap, splice, transcribe)


def require_sound(media: Path, source: str) -> None:
    """Clips are picked and captioned by what is said, so a video without any sound track stops here, clearly."""
    if not probe_media(media).get("audio"):
        raise ClippyError(key="error.no_sound", host=urlsplit(source).hostname or Path(source).name)


SHORT_SOURCE_MARGIN = 10.0
SHORT_SOURCE_FACTOR = 1.5
CHAT_WAIT = 180.0
SPARSE_SPEECH = 0.35


@dataclass
class Options:
    n: int = 5
    min_len: float = 20
    max_len: float = 90
    strict_len: bool = False
    instructions: str = ""
    avoid: tuple[str, ...] = ()
    llm: str | None = None
    model: str | None = None
    lang: str | None = None
    captions: str | None = None
    whisper: str = "auto"
    vocab: str = ""
    title_vocab: bool = True
    device: str = "auto"
    isolate: str = "auto"
    align: bool = True
    layout: str = "auto"
    facecam: tuple[int, int, int, int] | None = None
    cta: str = ""
    hook: bool = False
    title_bar: bool = False
    highlight: str = "yellow"
    uppercase: bool = True
    font: str = "Arial Black"
    caption_size: int | None = None
    caption_position: float | None = None
    tighten: bool = True
    punch: bool = False
    audio: str = "voice"
    duck: float = 0.0
    whole: bool = False
    quality_gate: bool = False
    active_speaker: bool = False
    edit_vision: bool = False
    still_seconds: float = stills.DEFAULT_SECONDS
    encoder: str = "auto"
    tracker: str = "auto"
    tracker_model: str = ""
    cookies_from_browser: str | None = field(default_factory=lambda: os.environ.get("CLIPPY_COOKIES_FROM_BROWSER") or None)

    def merged(self, overrides: dict | None) -> "Options":
        names = {f.name for f in fields(self)}
        return replace(self, **{k: v for k, v in (overrides or {}).items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Options":
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in (d or {}).items() if k in names}
        if d.get("facecam"):
            d["facecam"] = tuple(d["facecam"])
        if "avoid" in d:
            d["avoid"] = content.wanted(d["avoid"], "")
        return cls(**d)

    def caption_style(self) -> CaptionStyle:
        """The caption look; a size or a height that is not chosen stays the renderer's own."""
        style = CaptionStyle(font=self.font, highlight=self.highlight, uppercase=self.uppercase)
        if (size := caption_size(self.caption_size)) is not None:
            style.size = size
        if (position := caption_position(self.caption_position)) is not None:
            style.margin_v = round((1 - position) * PLAY_H)
        return style

    def render_settings(self, hook: str, audio_src: Path | None, translate=None) -> RenderSettings:
        return RenderSettings(translate=translate,
            layout=self.layout, style=self.caption_style(),
            hook=hook if self.hook else "", cta=self.cta, facecam=self.facecam, tighten=self.tighten,
            punch=self.punch, audio_mode=self.audio, encoder=self.encoder, audio_src=audio_src,
            active_speaker=self.active_speaker)


LINK_LINES = {"YouTube": "post.youtube", "Instagram": "post.instagram", "TikTok": "post.tiktok"}
AUDIENCE_HU = {"post.comments": "Írd meg kommentben.", "post.original": "Eredeti videó: {url}",
               "post.subscribe": "Iratkozz fel további {topic} klipekért: {url}",
               "post.subscribe_plain": "Iratkozz fel további klipekért: {url}", "post.full_video": "A teljes videó: {url}"}


def link_lines(links, topic: str, tr) -> list[str]:
    """The creator's own profiles, one line each: a follow line for YouTube, the platform's name for the others."""
    out = []
    for line in links:
        found = URL.search(line)
        if not found:
            continue
        url, site = found.group(), site_of(found.group())
        if site == "YouTube":
            out.append(tr("post.subscribe", topic=topic, url=url) if topic else tr("post.subscribe_plain", url=url))
        else:
            label = line[:found.start()].strip(" :") or site
            out.append(tr(LINK_LINES.get(site, "post.link"), label=label, url=url))
    return out


def post_text(clip: Clip, source: str, info: dict, links: list[str] | tuple = ()) -> str:
    """Ready to paste: the post caption (the teaser, the comment question, the original video, the creator's own
    profiles, hashtags), then the title, the pinned comment and the notes."""
    hungarian = looks_hungarian(f"{clip.title} {clip.description} {clip.hook}")

    def tr(key: str, **params) -> str:
        return (AUDIENCE_HU[key].format(**params) if hungarian and key in AUDIENCE_HU
                else i18n.t(key, **params))

    question = f"{clip.question} {tr('post.comments')}" if clip.question else ""
    quote = f"„{clip.quote}”" if clip.quote and hungarian else f'"{clip.quote}"' if clip.quote else ""
    link = source if is_url(source) else ""
    blocks = (clip.description or clip.title, quote, question, tr("post.original", url=link) if link else "",
              "\n".join(link_lines(links, clip.topic, tr)), " ".join(clip.hashtags))
    caption = "\n\n".join(x for x in blocks if x)
    hook_key = f"hooktype.{clip.hook_type}" if clip.hook_type else ""
    kind = f" ({tr(hook_key)})" if hook_key and hook_key in i18n.CATALOG else ""
    notes = [f"{tr('post.title')}: {clip.title}"]
    if clip.alt_title:
        notes.append(f"{tr('post.alt_title')}: {clip.alt_title}")
    if link:
        notes.append(f"{tr('post.pinned')}: {tr('post.full_video', url=link)}")
    if clip.hook:
        notes.append(f"{tr('post.hook')}{kind}: {clip.hook}")
    if clip.alt_hook:
        notes.append(f"{tr('post.alt_hook')}: {clip.alt_hook}")
    for plat, label in (("youtube", "YouTube Shorts"), ("tiktok", "TikTok"), ("instagram", "Instagram Reels")):
        text = (clip.platform_texts or {}).get(plat)
        if text:
            notes.append(f"{label}: {text}")
    notes += [f"{tr('post.source')}: {link or Path(source).name}  ({fmt_ts(clip.start)}-{fmt_ts(clip.end)})",
              tr("post.length", s=f"{info['duration_out']:.1f}", removed=f"{info['dead_air_removed']:.1f}"),
              f"{tr('post.score')}: {clip.score:.0f}", f"{tr('post.why')}: {clip.reason}"]
    if clip.risks:
        notes.append(f"{tr('post.check')}: " + "; ".join(tr("risk." + r) for r in clip.risks))
    notes.append(tr("post.credit"))
    return f"{caption}\n\n---\n" + "\n".join(notes) + "\n"


class Project:
    def __init__(self, source: str, opts: Options | None = None, storage: Storage | None = None,
                 scratch_root: Path | None = None):
        self.source = source
        self.opts = opts or Options()
        self.storage = storage or Storage()
        self.scratch_root = scratch_root
        self._video: Path | None = None
        self._video_task: Future | None = None
        self._downloader: ThreadPoolExecutor | None = None
        self._downloaded = 0.0
        self._stem: str | None = None
        self.sound: Path | None = None
        self._chat_task: Future | None = None
        self._side: ThreadPoolExecutor | None = None
        self.source_duration: float | None = None
        self.is_stream = False
        self.title = ""
        self.transcript: dict | None = None
        self.words: list[dict] = []
        self._second: dict | None = None
        self.stems: dict | None = None
        self._analyses: dict[tuple[float, float], Future] = {}
        self._analyzer: ThreadPoolExecutor | None = None
        self.llm_desc = ""
        self.meta: dict = {"heatmap": [], "chapters": []}
        self.on_stem = None
        self.known_stem: str | None = None
        self._remote: Remote | None = None
        self._heard: signals.Signals | None = None

    def cancel(self) -> None:
        """Stops background download/chat/analysis executors immediately when a chat is deleted."""
        for attr in ("_downloader", "_side", "_analyzer"):
            pool = getattr(self, attr, None)
            if pool is not None:
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._analyses.clear()

    @property
    def video(self) -> Path | None:
        """The source video. A new one downloads in the background; the first reader that needs it waits for it."""
        task = self._video_task
        if task is not None:
            while not wait([task], timeout=3.0).done:
                log(f"[download] waiting for the video ({round(100 * self._downloaded)}%)…")
            self._video, self._video_task = task.result(), None
        return self._video

    @video.setter
    def video(self, path: Path | None) -> None:
        self._video, self._video_task = path, None

    @property
    def video_stem(self) -> str | None:
        return self._stem or (self._video.stem if self._video else None)

    def prepare(self) -> "Project":
        """Transcript and stems. For a new video only the sound is fetched first: voice isolation, the transcript
        and clip picking run while the (much larger) video keeps downloading."""
        if self.transcript is not None:
            return self
        if is_url(self.source):
            safety.require_safe_url(self.source)
        o, st = self.opts, self.storage
        downloads = st.cache("downloads")
        if (still := stills.resolve(self.source, st.cache("stills"), o.still_seconds)) is not None:
            return self.use_still(still)
        sound = None
        if not is_url(self.source):
            self.video, self.title = fetch(self.source, downloads)
            key = self.video
            self._stem = key.stem
            if self.on_stem is not None:
                self.on_stem(self._stem, self.source)
            if key.parent.resolve() == downloads.resolve():
                self.meta = read_meta(downloads, key.stem)
        elif (key := self._kept_without_its_page(downloads)) is not None:
            self.video, self.title = key, self.title or key.stem
            self.meta = read_meta(downloads, key.stem)
            if self.on_stem is not None:
                self.on_stem(key.stem, self.source)
        else:
            remote = self._remote
            self.title, self.source_duration = remote.title, remote.duration
            self.is_stream = remote.is_stream
            self._stem = remote.vid
            if self.on_stem is not None:
                self.on_stem(remote.vid, self.source)
            try:
                self.meta = keep_meta(remote, downloads)
            except OSError as exc:
                log(f"[download] most replayed and chapters not kept ({type(exc).__name__})")
            if remote.has_chat:
                self._side = self._side or ThreadPoolExecutor(max_workers=1, thread_name_prefix="clippy-chat")
                self._chat_task = self._side.submit(
                    ThreadContext(stop=current_stop()).wrap(fetch_chat), remote, downloads, o.cookies_from_browser)
            key = cached_video(downloads, remote.vid)
            if key is not None:
                log(f"[download] already here: {key.name}")
                self.video = key
            else:
                self._download_in_background(remote)
                key = downloads / f"{remote.vid}.mkv"
                if remote.sound_track:
                    try:
                        sound = fetch_audio(remote, downloads, o.cookies_from_browser)
                    except Exception as exc:
                        log(f"[download] the sound alone failed ({type(exc).__name__}); waiting for the video")
                        key = self.video
                else:
                    key = self.video
        self._stem = key.stem
        safety.require_safe_metadata(self.title)
        self.sound = sound or key
        require_sound(sound or key, self.source)
        with SOURCE.hold(key.stem):
            stems = None
            want_sep = o.isolate == "on" or (o.isolate == "auto" and separation.available())
            smart_demucs = os.environ.get("CLIPPY_SMART_DEMUCS", "off").strip().lower() in ("1", "on", "yes", "true")
            if want_sep:
                if not separation.available():
                    raise ClippyError("Voice isolation needs the studio extras: pip install -r requirements-ml.txt")
                if o.isolate == "on" or not smart_demucs or separation.needs_separation(sound or key):
                    stems = separation.separate(key, st.cache("audio"), gpu=self._gpu, sound=sound)
                else:
                    log("[audio] clean speech detected, skipping full voice separation")
            chapter_hints = " ".join(str(c.get("title") or "") for c in self.meta.get("chapters") or [] if isinstance(c, dict))
            glossary = glossary_words(st)
            vocab = ", ".join(v for v in (o.vocab, glossary, hint_words(f"{self.title} {chapter_hints}") if o.title_vocab else "") if v)
            voice = stems["vocals"] if stems else None
            final, device = resolve_model(o.whisper, o.device)
            draft = draft_model() if final == "large-v3" and device == "cuda" else ""
            tr = transcribe(key, st.cache("transcripts"), model_name=draft or o.whisper, language=o.lang,
                            device=o.device, vocab=vocab, audio_source=voice, gpu=self._gpu, sound=sound)
            if o.align and align.available():
                digest = hashlib.sha1(json.dumps(tr, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
                tr = align.align(tr, voice or sound or key,
                                 st.cache("transcripts") / f"{key.stem}.{digest}.aligned.json", gpu=self._gpu)
            elif o.align:
                tr = align.refine_onsets(tr, voice or sound or key)
            heard = tr
            if draft:
                digest = hashlib.sha1(json.dumps(tr, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
                path = st.cache("transcripts") / f"{key.stem}.{digest}.{final}.json"
                self._second = {"path": path, "src": voice or sound or key, "model": final, "device": device,
                                "language": tr["language"], "vocab": vocab}
                heard = read_json(path) if path.exists() else {**tr, "refined": []}
                self._second["done"] = heard["refined"]
        self.stems, self.transcript, self.words = stems, tr, all_words(heard)
        safety.require_safe_transcript(" ".join(str(w.get("word") or "") for w in self.words))
        return self

    def _kept_without_its_page(self, downloads: Path) -> Path | None:
        """The video of a link whose page cannot be read now (a sign-in wall, no network), when this source was
        fetched before and is still here: work on a video that is on the disk does not depend on its site."""
        try:
            self._remote = probe(self.source, downloads, cookies_from_browser=self.opts.cookies_from_browser)
        except ClippyError as exc:
            kept = cached_video(downloads, self.known_stem) if self.known_stem else None
            if kept is None:
                raise
            log(f"[download] the page cannot be read now ({str(exc)[:80]}); using the video already here: {kept.name}")
            return kept
        return None

    def use_still(self, still: stills.Still) -> "Project":
        self.video, self.title = still.video, still.title
        self._stem, self.sound = self.video.stem, self.video
        if self.on_stem is not None:
            self.on_stem(self._stem, self.source)
        self.stems, self.words = None, []
        self.transcript = stills.silence(still.seconds, self.opts.lang)
        return self

    def refine(self, spans: list[tuple[float, float]]) -> list[dict] | None:
        """With a draft transcript (transcribe.draft_model) the words of `spans` are heard again with large-v3, once
        per stretch of the video (kept in the cache). Returns the words then, None without a draft."""
        second = self._second
        if second is None:
            return None
        duration = float(self.transcript.get("duration") or 0.0)
        if not any(missing(second["done"], max(0.0, lo), min(hi, duration or hi)) for lo, hi in spans):
            return self.words
        with SOURCE.hold(self.video_stem):
            heard = read_json(second["path"]) if second["path"].exists() else {**self.transcript, "refined": []}
            todo = merge_spans([cut for lo, hi in spans for a, b in missing(heard["refined"], max(0.0, lo),
                                                                              min(hi, duration or hi))
                                if (cut := snap(heard["segments"], a, b, duration)) is not None])
            if todo:
                try:
                    heard = self._hear_again(heard, todo)
                except ClippyError:
                    raise
                except Exception as exc:
                    log(f"[transcribe] second take skipped ({type(exc).__name__}: {str(exc)[:120]})")
                    return self.words
            second["done"] = heard["refined"]
        self.words = all_words(heard)
        return self.words

    def _hear_again(self, heard: dict, todo: list[tuple[float, float]]) -> dict:
        second = self._second
        first = [w for s in heard["segments"] for w in s["words"]]
        takes = retake(second["src"], todo, second["model"], second["device"], second["language"], second["vocab"],
                       gpu=self._gpu, reference=first)
        fresh = [s for take in takes for s in take]
        if fresh and self.opts.align and align.available():
            fresh = align.align({"segments": fresh}, second["src"], None, gpu=self._gpu,
                                span=(todo[0][0], todo[-1][1]))["segments"]
        elif fresh and self.opts.align:
            fresh = align.refine_onsets({"segments": fresh}, second["src"])["segments"]
        segments = heard["segments"]
        for lo, hi in todo:
            segments = splice(segments, fill([s for s in fresh if lo <= s["start"] < hi], first, lo, hi), lo, hi)
        heard = {**heard, "segments": segments, "refined": [list(s) for s in merge_spans(
            [tuple(s) for s in heard["refined"]] + todo)]}
        write_json(second["path"], heard)
        return heard

    def _download_in_background(self, remote: Remote) -> None:
        if self._downloader is None:
            self._downloader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clippy-download")
        self._downloaded = 0.0
        track = ThreadContext(reporter=lambda f: setattr(self, "_downloaded", f), stop=current_stop())
        self._video, self._video_task = None, self._downloader.submit(
            track.wrap(fetch_video), remote, self.storage.cache("downloads"),
            cookies_from_browser=self.opts.cookies_from_browser)

    @contextmanager
    def _gpu(self):
        """GPU work (Demucs, Whisper, alignment) runs alone on the GPU, with the LLM moved out of VRAM first."""
        with GPU.hold():
            create_llm(self.opts.llm, self.opts.model, self.storage).unload()
            yield

    def select(self, n: int | None = None, exclude: list[Clip] | tuple = (), instructions: str | None = None,
               opts: Options | None = None, lessons: str = "") -> list[Clip]:
        """The best moments. A short source (a TikTok, a Reel, or with `whole` any source up to the longest clip, such
        as a streamer moment of the daily picks) becomes one clip of all of it, the LLM only writes its texts; without
        speech it gets no texts, since moments and hooks come from what is said. A short video's own first seconds are
        its hook, so it gets no opening text over them."""
        self.prepare()
        o = opts or self.opts
        duration = float((self.transcript or {}).get("duration") or (self.words[-1]["end"] if self.words else 0.0))
        if self.source_duration and (not duration or duration > self.source_duration + 1.0):
            duration = self.source_duration
        min_len, max_len, n = o.min_len, o.max_len, n or o.n
        if not self.words and duration and duration <= SHORT_SOURCE_FACTOR * max_len:
            if exclude:
                raise ClippyError(key="error.empty_transcript")
            log("[hook] no speech: the whole video becomes one clip")
            return [Clip(0.0, min(duration, max_len), 50.0, title=self.title[:70], reason="no speech in the video")]
        if not self.words:
            log("[hook] no speech: the moments come from the reactions (sound, picture, chat)")
        short = bool(duration) and (duration < min_len + SHORT_SOURCE_MARGIN
                                    or (o.whole and duration <= max_len + SHORT_SOURCE_MARGIN))
        if short and exclude:
            raise ClippyError(key="error.no_suitable_clip")
        if short:
            min_len, max_len, n = min(min_len, max(3.0, 0.6 * duration)), min(max_len, duration), 1
            log(f"[hook] short video ({duration:.0f} s): one clip of all of it")
        with report_span(0.0, 0.05):
            with report_span(0.0, 0.5):
                reactions = None if short else self.reactions(duration)
            with report_span(0.5, 1.0):
                ready = self._video_task is None or self._video_task.done()
                reactions = vision.look(reactions, self.video if ready else None, self.words, self.title)
        self._heard = reactions
        base_llm = create_llm(o.llm, o.model, self.storage)
        llm = GuardedLLM(base_llm)
        smart_raw = create_smart_llm(base_llm, self.storage) if o.llm is None and o.model is None else base_llm
        smart_llm = llm if smart_raw is base_llm else GuardedLLM(smart_raw)
        self.llm_desc = (llm.describe() if smart_llm is llm else f"{llm.describe()} + {smart_llm.describe()}")
        wishes = o.instructions if instructions is None else instructions
        avoid = content.wanted(o.avoid, wishes)
        feedback.refresh(self.storage)
        lessons = "\n".join(x for x in (lessons, feedback.lessons(self.storage)) if x)
        spoken_lang = LANG_NAMES.get((self.transcript or {}).get("language") or "", "English")
        glossary = glossary_words(self.storage)

        def _polish_and_persist(model_llm, chosen_clips, clip_words):
            fixed = polish_clip_words(model_llm, chosen_clips, clip_words, self.title, spoken_lang, glossary)
            if fixed:
                self.words = list(clip_words)
                self._persist_polished_words(clip_words)
            return clip_words

        clips = find_highlights(self.transcript, llm, max_clips=n, min_len=min_len, max_len=max_len,
                                title=self.title, exclude=list(exclude), text_language=o.captions,
                                instructions=wishes, avoid=avoid,
                                cache=PickCache(self.storage.cache("picks"), self.video_stem) if self.video_stem else None,
                                signals=reactions, lessons=lessons, speakers=self.speaker_turns,
                                chapters=self.meta["chapters"], refine=self.refine, smart_llm=smart_llm,
                                video=self.video if ready else None, on_polish=_polish_and_persist,
                                strict_len=o.strict_len)
        if not clips and short and o.whole and not avoid:
            log("[hook] the picker found nothing: the whole moment becomes the clip")
            clips = [self.whole_moment(llm, duration, o, re.findall(r"#\w+", wishes or "")[:5])]
        if not clips:
            raise ClippyError(key="error.no_suitable_clip")
        if short:
            clips[0].start, clips[0].end = 0.0, min(duration, o.max_len)
            clips[0].hook = clips[0].alt_hook = ""
            clips = clips[:1]
        else:
            clips = self.land(clips, duration, max_len if o.strict_len else None)
            if o.quality_gate:
                clips = fusion.screen(clips, self.words, self._voice(), reactions, **self._joins())
        return clips

    def fuse(self, clips: list[Clip], role: str = "standalone") -> list[fusion.FusedCandidate]:
        """The picked clips judged by what is said and how it sounds, with what the last selection heard."""
        return fusion.candidates(clips, self.words, self._voice(), self._heard, role, **self._joins())

    def _joins(self) -> dict:
        """What shows where a clip would jump topics: who speaks each sentence and the video's own chapters."""
        return {"turns": self.speaker_turns(sentences(self.words)) if self.words else [],
                "chapters": self.meta.get("chapters") or []}

    def _persist_polished_words(self, polished: list[dict]) -> None:
        """Persists LLM-proofread clip words into the refined cache so EditJob and render() never revert them."""
        second = self._second
        if second is None or not second.get("path"):
            return
        try:
            base = read_json(second["path"]) if second["path"].exists() else {**(self.transcript or {}), "refined": []}
            segments = [{"start": polished[0]["start"], "end": polished[-1]["end"],
                         "text": " ".join(w["word"] for w in polished), "words": polished}] if polished else []
            write_json(second["path"], {**base, "segments": segments})
        except OSError:
            pass

    def _voice(self) -> Path | None:
        """The separated voice track when there is one, else the whole sound."""
        return Path(self.stems["vocals"]) if self.stems and self.stems.get("vocals") else self.sound

    def land(self, clips: list[Clip], duration: float, limit: float | None = None) -> list[Clip]:
        """Each clip stays open after its last word until the moment has landed: a beat at least, and the laughter,
        shout or reaction that follows, as long as it sounds (heard on the voice track when there is one), never into
        the next words and never past `limit` seconds of clip."""
        if not self.words:
            return clips
        bounds = Boundaries(self.words)
        voice = self._voice()
        for clip in clips:
            i = bounds.index_at_end(clip.end)
            if i is None or voice is None:
                continue
            last = self.words[i]["end"]
            following = self.words[i + 1]["start"] - 0.06 if i + 1 < len(self.words) else duration or last + MAX_LANDING
            t0 = max(0.0, last - SPEECH_WINDOW)
            try:
                env = audio.envelope(voice, t0, (last - t0) + MAX_LANDING)
            except Exception as exc:
                log(f"[hook] landing skipped: {type(exc).__name__}")
                return clips
            end = round(last + landing(env, audio.HOP, last - t0, following - last), 3)
            if limit is not None:
                end = min(end, round(clip.start + limit, 3))
            if end > clip.end + 0.05:
                log(f"[hook] end lands: {clip.end:.1f} s -> {end:.1f} s (the moment finishes)")
                clip.end = end
        return clips

    def whole_moment(self, llm, duration: float, o: Options, hashtags: list[str]) -> Clip:
        """All of a short source as the clip, with its title, description and question written from what is said and
        the hashtags the request named."""
        clip = Clip(0.0, min(duration, o.max_len), 50.0, title=self.title[:70], reason="the whole moment",
                    hashtags=hashtags)
        spoken = (self.transcript or {}).get("language") or ""
        if self.words and llm.backend != "none":
            try:
                write_texts(llm, [clip], self.words, self.title, LANG_NAMES.get(o.captions or spoken, "English"))
            except ClippyError as exc:
                log(f"[hook] texts of the whole moment skipped: {exc}")
        return clip

    def reactions(self, duration: float) -> signals.Signals | None:
        """The video's reactions: its sound always, the stream chat when the site keeps it, the picture when the video
        is here already or when little is said (gameplay, a stream without commentary), so it is worth waiting for."""
        stem = self.video_stem
        if not stem:
            return None
        try:
            chat = self._chat_ready()
            speech = sum(w["end"] - w["start"] for w in self.words)
            sparse = bool(duration) and speech < SPARSE_SPEECH * duration
            task = self._video_task
            if task is not None and (task.done() or sparse):
                while not wait([task], timeout=5.0).done:
                    log(f"[hook] waiting for the video to read the action on screen ({round(100 * self._downloaded)}%)")
            video = self.video if self._video_task is None or self._video_task.done() else None
            sound = self.sound if self.sound and self.sound.is_file() else video
            parts = tuple(Path(self.stems[k]) for k in ("vocals", "music") if self.stems and self.stems.get(k))
            whole = len(parts) == 2 and all(p.is_file() for p in parts)
            heard = (parts if whole else (sound,)) if sound and audio_events.ready() else ()
            name = f"{stem}.{signals.VERSION}{'h' if heard else ''}{'v' if video else ''}{'c' if chat else ''}.json"
            replayed = signals.replays(self.meta["heatmap"], self.meta["chapters"], duration)
            return signals.cached(self.storage.cache("signals") / name,
                                  lambda: signals.build(sound, self.words, video, chat, heard=heard), replayed)
        except Exception as exc:
            log(f"[hook] reactions skipped ({type(exc).__name__}: {str(exc)[:120]})")
            return None

    def speaker_turns(self, sentences: list[dict]) -> list[str]:
        """Who speaks each sentence, from the clean voice when it was separated; nothing when it cannot tell."""
        voice = self._voice()
        if not self.video_stem or voice is None or not Path(voice).is_file():
            return []
        try:
            tag = speakers.method()
            name = f"{self.video_stem}.speakers.{len(sentences)}{'.' + tag if tag else ''}.json"
            path = self.storage.cache("signals") / name
            turns = speakers.cached(path, lambda: speakers.speaker_turns(Path(voice), sentences))
            return turns if len(turns) == len(sentences) else []
        except Exception as exc:
            log(f"[hook] voices skipped ({type(exc).__name__}: {str(exc)[:120]})")
            return []

    def _chat_ready(self) -> Path | None:
        task = self._chat_task
        if task is None:
            return None
        if not wait([task], timeout=CHAT_WAIT).done:
            log("[hook] the chat replay is still downloading: picking without it")
            return None
        try:
            return task.result()
        except Exception as exc:
            log(f"[hook] chat replay skipped ({type(exc).__name__})")
            return None

    def audio_source(self, duck: float) -> Path | None:
        if duck <= 0:
            return None
        if not self.stems:
            raise ClippyError("Music ducking needs voice/music separation (requirements-ml.txt).")
        with SOURCE.hold(self.video.stem):
            return separation.ducked_mix(self.stems, self.storage.cache("audio"), self.video, duck)

    @property
    def spoken_language(self) -> str | None:
        return (self.transcript or {}).get("language")

    def caption_translator(self, target: str | None, o: Options | None = None) -> CaptionTranslator | None:
        """Captions in another language than the spoken one need the LLM; without one they stay as spoken."""
        o = o or self.opts
        if not target or target == self.spoken_language:
            return None
        llm = create_llm(o.llm, o.model, self.storage)
        if llm.backend == "none":
            log("[render] caption translation needs an LLM backend; captions stay in the spoken language")
            return None
        return CaptionTranslator(GuardedLLM(llm), target)

    def analyze(self, video: Path, start: float, duration: float) -> ClipAnalysis:
        return cached_analysis(self.storage, video, start, duration)

    def prefetch(self, clip: Clip) -> None:
        """Start the face/shot analysis of the next clip while the current one encodes (same result, less waiting).
        The render that uses it stores it: this thread may outlive the job."""
        key = (round(clip.start, 3), round(clip.end, 3))
        if self.video is None or key in self._analyses:
            return
        if self._analyzer is None:
            self._analyzer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clippy-analysis")
        self._analyses[key] = self._analyzer.submit(
            ThreadContext(stop=current_stop()).wrap(prepare), self.storage, self.video, clip.start,
            clip.end - clip.start)

    def _prefetched(self, clip: Clip) -> ClipAnalysis | None:
        future = self._analyses.pop((round(clip.start, 3), round(clip.end, 3)), None)
        if future is None:
            return None
        try:
            prepared = future.result()
        except Exception as exc:
            log(f"[render] prefetched analysis failed ({type(exc).__name__}); analysing again")
            return None
        return keep(prepared, self.video)

    def render(self, clip: Clip, dest: Path, name: str, overrides: dict | None = None, keep_base: bool = False) -> dict:
        """dest/name.mp4 + .jpg cover + .txt post text; scratch files are removed afterwards. `keep_base`: the same
        pass also writes the editor's base (the frames without captions) as dest/.name.base.mkv, see info["base"]."""
        self.prepare()
        o = self.opts.merged(overrides)
        dest.mkdir(parents=True, exist_ok=True)
        settings = o.render_settings(clip.hook, self.audio_source(o.duck), self.caption_translator(o.captions, o))
        settings = replace(settings, analyzer=self.analyze)
        if o.title_bar:
            settings = replace(settings, title_bar=clip.title)
        self.refine([(clip.start, clip.end)])
        render_words = self.words
        sp_changes: tuple[float, ...] = ()
        sents = sentences(self.words)
        turns = self.speaker_turns(sents)
        if len(set(t for t in turns if t)) >= 2:
            sp_changes = tuple(speakers.changes(sents, turns))
            labeled = []
            si = 0
            for w in self.words:
                while si + 1 < len(sents) and sents[si]["end"] < w["start"]:
                    si += 1
                who = turns[si] if si < len(turns) else ""
                labeled.append({**w, "speaker": who} if who else w)
            render_words = labeled
        preserve = ((max(clip.start, clip.punchline_at - 1.5), min(clip.end, clip.punchline_at + 0.5)),) if clip.punchline_at else ()
        cold_open = None
        want_cold = os.environ.get("CLIPPY_AUTO_COLD_OPEN", "off").strip().lower() in ("1", "on", "yes", "true")
        if clip.punchline_at and clip.duration >= 30.0 and (want_cold or clip.hook_type == "payoff_first"):
            ca = max(clip.start + 3.0, clip.punchline_at - 0.8)
            cb = min(clip.end, ca + 2.0)
            if cb - ca >= 1.2:
                cold_open = (ca, cb)
        settings = replace(settings, punchline_at=clip.punchline_at, speaker_changes=sp_changes,
                           preserve_spans=preserve, cold_open=cold_open)
        analysis = self._prefetched(clip)
        out_file = dest / f"{name}.mp4"
        work = self.storage.scratch(self.scratch_root)
        try:
            if keep_base:
                settings = replace(settings, base_out=work / "base.mkv")
            draft = work / out_file.name
            info = render_clip(self.video, render_words, clip.start, clip.end, draft, work,
                               prepare_fonts(self.storage.cache("fonts")), settings, analysis)
            if info.get("hook"):
                clip.hook = info["hook"]
            atomic_write_text(out_file.with_suffix(".txt"),
                              post_text(clip, self.source, info, Settings(self.storage).profile_links()))
            move_atomic(draft.with_suffix(".jpg"), out_file.with_suffix(".jpg"))
            covers.make(out_file.with_suffix(".jpg"), clip.title, clip.alt_title,
                        prepare_fonts(self.storage.cache("fonts")))
            move_atomic(draft, out_file)
            if keep_base and settings.base_out.is_file():
                info["base"].update(video=str(move_atomic(settings.base_out, dest / f".{name}.base.mkv")),
                                    layout=o.layout, punch=o.punch, tighten=o.tighten, audio=o.audio, duck=o.duck)
            else:
                info.pop("base", None)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        log(f"         {info['duration_out']:.1f} s, {info['jump_cuts']} jump cuts, {info['dead_air_removed']:.1f} s "
            f"dead air removed, {info['shots']} shots, layout: {info['layout_frames']}")
        return {**info, "mp4": str(out_file), "jpg": str(out_file.with_suffix(".jpg")),
                "txt": str(out_file.with_suffix(".txt"))}

    def transcript_text(self, start: float, end: float) -> str:
        return " ".join(w["word"] for w in self.words if start - 0.05 <= w["start"] < end)

    def save_plan(self, clips: list[Clip]) -> Path:
        path = self.storage.project(self.title) / "clips.json"
        write_json(path, {"source": self.source, "title": self.title, "llm": self.llm_desc,
                          "language": (self.transcript or {}).get("language"), "clips": [c.to_dict() for c in clips]})
        return path

    @staticmethod
    def load_plan(path: Path) -> tuple[str, list[Clip], dict]:
        plan = read_json(path)
        return plan["source"], [Clip.from_dict(c) for c in plan["clips"]], plan

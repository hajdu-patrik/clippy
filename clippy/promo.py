"""Narrated promo pipeline (`narrated_promo` mode): one JSON plan in -> platform-specific videos, covers,
post texts and timing manifests out, driven by spoken word timings."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import audio, captions, covers, music, render, safety, takes, validation
from .capture import CaptureManifest
from .editing.render import promo_gfx as gfx
from .editing.render import scenes as sc
from .storage import Storage
from .tools import atomic_path, atomic_write_text, ffmpeg_failed, ffmpeg_path, read_json, write_json

PLATFORMS = ("tiktok", "instagram", "youtube")
OUT_W, OUT_H = 1080, 1920
YOUTUBE_GIVEAWAY_RE = re.compile(r"\b(subscrib\w*|iratkoz\w*|feliratkoz\w*|like\w*|lájk\w*|lajk\w*)\b", re.I)
GIVEAWAY_RE = re.compile(r"\b(giveaway|nyeremény\w*|nyeremeny\w*|win\b|nyerj\w*|sorsol\w*|prize)\b", re.I)
RGB = tuple[int, int, int]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TakeSliceSpec(_Strict):
    take: str
    cut: tuple[float, float] | None = None
    insert_silence: float = Field(0.0, ge=0.0, le=5.0)
    gap_before: float = Field(0.0, ge=0.0, le=5.0)
    cuts: tuple[tuple[float, float, float], ...] = ()


class PromoVoice(_Strict):
    takes: tuple[str, ...] = Field(min_length=1)
    preset: Literal["voice", "clean", "studio", "natural"] = "clean"
    target_lufs: float = Field(-16.0, ge=-24.0, le=-10.0)
    language: str | None = None
    max_pause: float = Field(0.20, ge=0.05, le=1.0)
    match_tone: bool = True
    isolate_vocals: bool = False
    words_cache: str = ""


class PromoDuck(_Strict):
    threshold: float = Field(0.05, ge=0.001, le=1.0)
    ratio: float = Field(3.0, ge=1.0, le=20.0)


class PromoMusic(_Strict):
    asset: str
    instrumental: bool = True
    start: Literal["chorus"] | float = "chorus"
    spans: tuple[tuple[float, float], ...] = ()
    lufs: float = Field(-14.0, ge=-30.0, le=-6.0)
    duck: PromoDuck = PromoDuck()
    voice_carve_db: float = Field(0.0, ge=-12.0, le=0.0)
    credit: str = ""
    fade_out: float = Field(1.5, ge=0.0, le=5.0)
    limiter: float = Field(0.76, ge=0.5, le=0.95)


class PromoCaptions(_Strict):
    band: str = "above_device"
    max_chars: int = Field(16, ge=8, le=40)
    gap: float = Field(0.4, ge=0.1, le=2.0)
    max_hold: float = Field(0.35, ge=0.1, le=2.0)
    size: int = Field(68, ge=28, le=140)
    highlight: str = "yellow"
    font: str = "Arial Black"
    renderer: Literal["ass", "pil"] = "ass"
    y: int = Field(330, ge=120, le=1800)


class BrandStyle(_Strict):
    ink: RGB = (21, 19, 19)
    accent: RGB = (242, 193, 78)
    paper: RGB = (243, 237, 226)
    white: RGB = (255, 255, 255)
    danger: RGB = (235, 40, 62)
    font_path: str = ""
    ui_font_path: str = ""
    logo_path: str = ""
    progress_bar: bool = False
    vignette: bool = True


class FootageClipSpec(_Strict):
    asset: str
    start: float = Field(ge=0.0)
    duration: float = Field(gt=0.0)
    cx: float = Field(0.5, ge=0.0, le=1.0)
    zoom: float = Field(1.0, ge=1.0, le=2.0)
    beats: int | None = Field(None, ge=1, le=8)


class FootageConfig(_Strict):
    outer: tuple[FootageClipSpec, ...] = ()
    inner: tuple[FootageClipSpec, ...] = ()
    bpm: float | Literal["auto"] = "auto"


class PanelBeatSpec(_Strict):
    top_lines: tuple[str, ...]
    bottom_lines: tuple[str, ...] = ()
    top_size: int = Field(124, ge=36, le=220)
    bottom_size: int = Field(138, ge=36, le=220)
    top_y: int = Field(1180, ge=100, le=1820)
    bottom_y: int = Field(1375, ge=100, le=1820)
    rot: float = -2.0
    on_word: str = ""
    word_nth: int = Field(0, ge=0)
    use_word_end: bool = False
    offset: float = -0.05
    at: float | None = None


class StepHeaderCue(_Strict):
    label: str
    on_word: str = ""
    word_nth: int = Field(0, ge=0)
    use_word_end: bool = False
    offset: float = 0.0
    at: float | None = None
    slide: bool = True


class AppSubSceneSpec(_Strict):
    name: str
    overlays: tuple[str, ...] = ()
    tap_keys: tuple[str, ...] = ("follow", "like", "share", "kontakt")
    tap_positions: dict[str, tuple[float, float]] = Field(default_factory=dict)
    tap_ratios: tuple[float, ...] = (0.22, 0.42, 0.60, 0.80)
    heart_color: RGB = (254, 44, 85)
    inner_badge: tuple[str, str] | None = None
    header_labels: tuple[str, ...] = ()


class SafariStepSpec(_Strict):
    frames: tuple[str, ...] = Field(min_length=1)
    url: str = ""
    bg_rgb: RGB | None = None
    tap_xy: tuple[float, float] | None = None
    tap_lead: float = Field(0.14, ge=0.0, le=0.5)
    until_word: str = ""
    until_word_nth: int = Field(0, ge=0)
    until_word_end: bool = False
    until_offset: float = 0.0
    duration: float | None = Field(None, gt=0.0)
    crossfade: float = Field(0.16, ge=0.0, le=0.5)
    keystroke_sfx: bool = False
    tap_sfx: bool = True


class ClosingCardSpec(_Strict):
    headline_lines: tuple[str, ...] = ()
    url_text: str = ""
    cta_panel: str = ""
    cta_lines: tuple[str, ...] = ()
    legal_lines: tuple[str, ...] = ()


class PromoVisual(_Strict):
    type: Literal["footage", "device", "still", "solid", "app_mockup", "safari_flow", "closing_card"] = "solid"
    asset: str = ""
    capture: str = ""
    third_party_photo: bool = False
    backdrop: Literal["none", "footage", "blurred_footage"] = "none"
    darken: float = Field(0.45, ge=0.0, le=0.9)
    slide_in_from: Literal["none", "bottom", "right"] = "none"
    overlays: tuple[str, ...] = ()
    tap_keys: tuple[str, ...] = ("follow", "like", "share", "kontakt")
    tap_positions: dict[str, tuple[float, float]] = Field(default_factory=dict)
    heart_color: RGB = (254, 44, 85)
    inner_badge: tuple[str, str] | None = None
    sub_apps: tuple[AppSubSceneSpec, ...] = ()
    sub_app_split_word: str = ""
    entry_still: str = ""
    entry_url: str = ""
    safari_steps: tuple[SafariStepSpec, ...] = ()
    status_dark: str = ""
    status_light: str = ""
    closing: ClosingCardSpec | None = None


class PromoOverlay(_Strict):
    type: Literal["notification", "panel"] = "notification"
    title: str = ""
    text: str = ""
    image: str = ""
    delay: float = Field(0.28, ge=0.0, le=3.0)


class PromoEvent(_Strict):
    on_word: str = ""
    word_nth: int = Field(0, ge=0)
    use_word_end: bool = False
    offset: float = 0.25
    at: float | None = None
    do: Literal["tap", "confetti", "notification", "wipe", "like", "success"] = "tap"
    target: str = ""
    text: str = ""


class PromoCamera(_Strict):
    target: str = ""
    target_xy: tuple[float, float] | None = None
    zoom: float = Field(1.16, ge=1.0, le=sc.MAX_ZOOM)
    ramp: float = Field(sc.DEFAULT_RAMP, ge=0.1, le=2.5)
    enter_word: str = ""
    enter_word_end: bool = False
    enter_offset: float = 0.75
    exit_word: str = ""
    exit_word_end: bool = False
    exit_offset: float = -0.1
    enter_at: float | None = None
    exit_at: float | None = None


class PromoScene(_Strict):
    id: str = Field(min_length=1, max_length=60)
    say: str = Field("", max_length=600)
    duration: float | None = Field(None, gt=0.0, le=30.0)
    pad_before: float = Field(0.0, ge=0.0, le=5.0)
    pad_after: float = Field(0.0, ge=0.0, le=5.0)
    takes: tuple[TakeSliceSpec, ...] = ()
    visual: PromoVisual = PromoVisual()
    overlay: PromoOverlay | None = None
    panels: tuple[PanelBeatSpec, ...] = ()
    step_badge: str = ""
    step_headers: tuple[StepHeaderCue, ...] = ()
    wipe_in: bool = False
    events: tuple[PromoEvent, ...] = ()
    camera: PromoCamera | None = None
    suppress_captions: bool = False


class SceneOverride(_Strict):
    say: str | None = None
    duration: float | None = Field(None, gt=0.0, le=30.0)
    pad_before: float | None = Field(None, ge=0.0, le=5.0)
    pad_after: float | None = Field(None, ge=0.0, le=5.0)
    takes: tuple[TakeSliceSpec, ...] | None = None
    visual: PromoVisual | None = None
    overlay: PromoOverlay | None = None
    panels: tuple[PanelBeatSpec, ...] | None = None
    step_headers: tuple[StepHeaderCue, ...] | None = None


class PromoVariant(_Strict):
    takes: tuple[str, ...] | None = None
    title: str | None = None
    description: str | None = None
    scenes: dict[str, SceneOverride] = Field(default_factory=dict)


class CoverSpec(_Strict):
    asset: str
    at: float = Field(0.0, ge=0.0)
    cx: float = Field(0.5, ge=0.0, le=1.0)
    top_lines: tuple[str, ...] = ()
    bottom_lines: tuple[str, ...] = ()
    sub_line: str = ""


class PromoPlan(_Strict):
    fps: int = Field(50, ge=24, le=60)
    brand: str = "default"
    brand_style: BrandStyle | None = None
    footage: FootageConfig | None = None
    title: str = "Promo"
    description: str = ""
    hashtags: tuple[str, ...] = ()
    platforms: tuple[Literal["tiktok", "instagram", "youtube"], ...] = PLATFORMS
    voice: PromoVoice
    music: PromoMusic | None = None
    captions: PromoCaptions = PromoCaptions()
    scenes: tuple[PromoScene, ...] = Field(min_length=1)
    variants: dict[str, PromoVariant] = Field(default_factory=dict)
    cover: CoverSpec | None = None
    crf: int = Field(16, ge=10, le=28)
    preset: str = "veryfast"
    maxrate: str = ""
    validate_output: bool = False
    rules_url: str = ""
    deadline: str = ""
    min_age: int | None = Field(None, ge=13, le=25)
    not_affiliated_note: str = ""

    @classmethod
    def load(cls, path: Path) -> "PromoPlan":
        return cls.model_validate(read_json(path))


@dataclass(frozen=True)
class PlatformOutput:
    platform: str
    mp4: Path
    jpg: Path
    txt: Path
    timings: Path
    duration: float
    warnings: tuple[dict, ...]


def resolve_platform_plan(plan: PromoPlan, platform: str) -> PromoPlan:
    """Applies a platform variant's scene/voice/copy overrides onto the base `PromoPlan`."""
    variant = plan.variants.get(platform)
    if variant is None:
        return plan
    new_scenes = []
    for scene in plan.scenes:
        patch = variant.scenes.get(scene.id)
        if patch is None:
            new_scenes.append(scene)
            continue
        updates = {k: v for k, v in patch.model_dump(exclude_none=True).items()}
        new_scenes.append(scene.model_copy(update=updates))
    voice = plan.voice.model_copy(update={"takes": variant.takes}) if variant.takes else plan.voice
    return plan.model_copy(update={
        "scenes": tuple(new_scenes),
        "voice": voice,
        "title": variant.title or plan.title,
        "description": variant.description if variant.description is not None else plan.description,
    })


def required_platform_recordings(plan: PromoPlan) -> dict[str, dict[str, str]]:
    """Lists scenes whose spoken line varies by platform so each variant is recorded separately."""
    scenes_raw = [{"id": s.id, "say": s.say} for s in plan.scenes]
    variants_raw = {p: {"scenes": {sid: ov.model_dump(exclude_none=True) for sid, ov in v.scenes.items()}}
                    for p, v in plan.variants.items()}
    return takes.platform_varying_lines(scenes_raw, variants_raw)


def compliance_warnings(plan: PromoPlan) -> list[dict]:
    """Flags music licensing, third-party artist likeness, giveaway disclosure and YouTube policy risks."""
    warnings: list[dict] = []
    if plan.music is not None:
        warnings.append({"code": "music_license",
                         "message": "Confirm per-track and publisher license before publishing with this music."})
        if not plan.music.credit.strip():
            warnings.append({"code": "music_credit_missing",
                             "message": "Add a music credit for the closing card and post description."})

    if any(s.visual.third_party_photo for s in plan.scenes):
        warnings.append({"code": "third_party_likeness",
                         "message": "Third-party artist photo detected; use a monogram by default unless cleared."})

    all_text = " ".join([plan.title, plan.description, *(s.say for s in plan.scenes)])
    is_giveaway = bool(GIVEAWAY_RE.search(all_text))
    if is_giveaway:
        missing = [name for name, val in (("rules_url", plan.rules_url), ("deadline", plan.deadline),
                                          ("min_age", plan.min_age), ("not_affiliated_note", plan.not_affiliated_note))
                   if not val]
        if missing:
            warnings.append({"code": "giveaway_disclosures",
                             "message": f"Giveaway promo is missing required disclosures: {', '.join(missing)}."})
        if "youtube" in plan.platforms:
            yt_plan = resolve_platform_plan(plan, "youtube")
            yt_text = " ".join(s.say for s in yt_plan.scenes)
            if YOUTUBE_GIVEAWAY_RE.search(yt_text):
                warnings.append({"code": "youtube_giveaway_policy",
                                 "message": "YouTube prohibits requiring likes or subscriptions as giveaway entries."})
    return warnings


def build_post_text(plan: PromoPlan, platform: str) -> str:
    """Generates the ready-to-paste post description from the exact same `PromoPlan` that renders the video."""
    lines = [plan.title]
    if plan.description:
        lines.append(plan.description)
    spoken = " ".join(s.say for s in plan.scenes if s.say.strip())
    if spoken:
        lines.append(spoken)
    meta = []
    if plan.deadline:
        meta.append(f"Deadline: {plan.deadline}")
    if plan.min_age:
        meta.append(f"Age limit: {plan.min_age}+")
    if plan.rules_url:
        meta.append(f"Rules: {plan.rules_url}")
    if plan.not_affiliated_note:
        meta.append(plan.not_affiliated_note)
    if plan.music and plan.music.credit:
        meta.append(f"Music: {plan.music.credit}")
    if meta:
        lines.append("\n".join(meta))
    if plan.hashtags:
        lines.append(" ".join(plan.hashtags))
    lines.append(f"Platform: {platform}")
    return "\n\n".join(x for x in lines if x).strip() + "\n"


def _resolve_path(raw: str, base_dir: Path | None) -> Path:
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        return (base_dir / p).resolve()
    return p


def _find_word_time(words: Sequence[dict], needle: str, nth: int = 0, use_end: bool = False,
                    default: float = 0.0) -> float:
    folded = sc._fold(needle)
    if not folded:
        return default
    matches = [w for w in words if (fw := sc._fold(str(w.get("word") or ""))) == folded
               or fw.startswith(folded) or (len(folded) >= 4 and folded in fw)]
    if not matches:
        return default
    pick = matches[min(nth, len(matches) - 1)]
    return float(pick["end"] if use_end else pick["start"])


def _needs_rich_renderer(plan: PromoPlan) -> bool:
    if plan.brand_style is not None or plan.footage is not None or plan.captions.renderer == "pil":
        return True
    return any(
        s.visual.type in ("app_mockup", "safari_flow", "closing_card")
        or bool(s.panels or s.step_badge or s.step_headers or s.wipe_in)
        or (s.overlay is not None and bool(s.overlay.image))
        for s in plan.scenes
    )


def _load_words_cache(path_str: str, base_dir: Path | None) -> dict[str, list[dict]] | None:
    if not path_str:
        return None
    p = _resolve_path(path_str, base_dir)
    if not p.is_file():
        return None
    raw = read_json(p)
    out: dict[str, list[dict]] = {}
    for k, items in raw.items():
        normed = []
        for w in items:
            word = str(w.get("word") if "word" in w else w.get("w") or "").strip()
            s = float(w.get("start") if "start" in w else w.get("s") or 0.0)
            e = float(w.get("end") if "end" in w else w.get("e") or s + 0.05)
            if word:
                normed.append({"word": word, "start": s, "end": e})
        out[k] = normed
        out[Path(k).stem] = normed
    return out


def _prepare_music_bed(plan: PromoPlan, duration: float, work_dir: Path, base_dir: Path | None) -> tuple[Path | None, float]:
    if plan.music is None:
        return None, 96.0
    music_path = _resolve_path(plan.music.asset, base_dir)
    if plan.music.instrumental and music.separation.available():
        music_path = music.prepare_instrumental(music_path, work_dir / "stems")

    bpm = 96.0
    an = None
    if plan.music.spans:
        spans = list(plan.music.spans)
        if plan.footage is not None and plan.footage.bpm == "auto":
            an = music.analyze_track(music_path)
            bpm = an.bpm
    elif plan.music.start == "chorus":
        an = music.analyze_track(music_path)
        bpm = an.bpm
        spans = [(c.start, c.end) for c in an.choruses[:2]] or [(0.0, max(0.5, an.duration))]
    else:
        start_s = float(plan.music.start)
        spans = [(start_s, max(start_s + 1.0, duration))]
        if plan.footage is not None and plan.footage.bpm == "auto":
            an = music.analyze_track(music_path)
            bpm = an.bpm

    bed = music.render_music_bed(music_path, spans, duration, work_dir / "music_bed.flac",
                                 target_lufs=plan.music.lufs, fade_out=plan.music.fade_out)
    return bed, bpm


def _mix_promo_audio(voice_wav: Path, duration: float, plan: PromoPlan, work_dir: Path, out_wav: Path,
                     base_dir: Path | None, *, sfx_wav: Path | None = None,
                     music_bed: Path | None = None) -> tuple[Path, Path, Path | None]:
    work_dir.mkdir(parents=True, exist_ok=True)
    voice_in = voice_wav
    if plan.voice.isolate_vocals and music.separation.available():
        voice_in = music.separation.separate(voice_wav, work_dir / "voice_stems")["vocals"]
    voice_processed = work_dir / "voice_processed.flac"
    audio.render_speech(voice_in, [(0.0, duration)], plan.voice.preset, voice_processed,
                        target_i=plan.voice.target_lufs)
    bed = music_bed
    if bed is None and plan.music is not None:
        bed, _ = _prepare_music_bed(plan, duration, work_dir, base_dir)

    if bed is None and sfx_wav is None:
        return voice_processed, voice_processed, None

    limiter = plan.music.limiter if plan.music is not None else 0.76
    inputs = ["-i", str(voice_processed)]
    chains = [f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,apad=whole_dur={duration:.4f},"
              f"atrim=duration={duration:.4f},asetpts=PTS-STARTPTS,asplit=2[v_mix][v_sc]"]
    mix_labels = ["[v_mix]"]
    idx = 1
    if bed is not None:
        duck = plan.music.duck if plan.music is not None else PromoDuck()
        carve = ""
        if plan.music is not None and plan.music.voice_carve_db < -0.1:
            carve = f",equalizer=f=2200:t=q:w=1.2:g={plan.music.voice_carve_db:g}"
        inputs.extend(["-i", str(bed)])
        chains.append(f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo{carve}[m_in]")
        chains.append(f"[m_in][v_sc]sidechaincompress=threshold={duck.threshold:g}:ratio={duck.ratio:g}:"
                      f"attack=25:release=350[m_duck]")
        mix_labels.append("[m_duck]")
        idx += 1
    if sfx_wav is not None and sfx_wav.is_file():
        inputs.extend(["-i", str(sfx_wav)])
        chains.append(f"[{idx}:a]volume=0.8,aformat=sample_rates=48000:channel_layouts=stereo[sfx_s]")
        mix_labels.append("[sfx_s]")
    graph = (";".join(chains) + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:normalize=0:duration=first,"
             f"alimiter=limit={limiter:g}:attack=2:release=80:level=false:asc=false,"
             f"aresample=48000,asetnsamples=n=4096:p=0[out]")
    with atomic_path(out_wav) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", *inputs,
               "-filter_complex", graph, "-map", "[out]", "-c:a", "flac", "-ar", "48000", "-f", "flac", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("mixing the promo audio", proc.stderr)
    return out_wav, voice_processed, bed


def _load_capture(capture_ref: str, base_dir: Path | None) -> tuple[list[np.ndarray], dict[str, tuple[float, float]]]:
    folder = _resolve_path(capture_ref, base_dir)
    manifest_file = folder / "capture.json" if folder.is_dir() else folder
    if not manifest_file.is_file():
        return [], {}
    manifest = CaptureManifest.load(manifest_file)
    root = manifest_file.parent
    imgs = [img for name in manifest.frames if (img := cv2.imread(str(root / name))) is not None]
    return imgs, manifest.targets


def _resolve_scene_plan(scene: PromoScene, line: takes.AssembledLine, base_dir: Path | None) -> dict:
    """Computes concrete local timestamps for panels, headers, safari steps, app taps, camera windows and SFX."""
    dur = max(0.05, line.end - line.start)
    rel_words = [{"word": w["word"], "start": float(w["start"]) - line.start, "end": float(w["end"]) - line.start}
                 for w in line.words]
    sfx_cues: list[gfx.SfxCue] = []
    if scene.wipe_in:
        sfx_cues.append(gfx.SfxCue("whoosh", line.start))
    if scene.overlay is not None and scene.overlay.type == "notification":
        sfx_cues.append(gfx.SfxCue("notification", line.start + scene.overlay.delay))

    panel_beats: list[tuple[float, PanelBeatSpec]] = []
    for idx, pb in enumerate(scene.panels):
        if pb.at is not None:
            t_in = pb.at
        elif pb.on_word:
            t_in = _find_word_time(rel_words, pb.on_word, pb.word_nth, pb.use_word_end, default=0.0) + pb.offset
        else:
            t_in = 0.0 if idx == 0 else dur * idx / max(1, len(scene.panels))
        panel_beats.append((max(0.0, t_in), pb))

    header_cues: list[tuple[float, StepHeaderCue]] = []
    for idx, hc in enumerate(scene.step_headers):
        if hc.at is not None:
            t_in = hc.at
        elif hc.on_word:
            t_in = _find_word_time(rel_words, hc.on_word, hc.word_nth, hc.use_word_end, default=0.0) + hc.offset
        else:
            t_in = 0.0 if idx == 0 else dur * idx / max(1, len(scene.step_headers))
        header_cues.append((max(0.0, t_in), hc))

    events_resolved: list[tuple[float, PromoEvent]] = []
    for ev in scene.events:
        if ev.at is not None:
            t_ev = ev.at
        elif ev.on_word:
            t_ev = _find_word_time(rel_words, ev.on_word, ev.word_nth, ev.use_word_end,
                                   default=line.speech_start - line.start) + ev.offset
        else:
            t_ev = line.speech_start - line.start + ev.offset
        t_ev = max(0.0, t_ev)
        events_resolved.append((t_ev, ev))
        if ev.do == "tap":
            sfx_cues.append(gfx.SfxCue("tap", line.start + t_ev))
        elif ev.do == "like":
            sfx_cues.append(gfx.SfxCue("like", line.start + t_ev))
        elif ev.do in ("success", "confetti"):
            sfx_cues.append(gfx.SfxCue("success", line.start + t_ev))

    tap_times_by_key = {ev.target: t_ev for t_ev, ev in events_resolved if ev.do == "tap" and ev.target}
    app_tap_times = [tap_times_by_key.get(k, dur * (0.22 + 0.19 * idx))
                     for idx, k in enumerate(scene.visual.tap_keys)]
    if scene.visual.type == "app_mockup" and not scene.visual.sub_apps and not tap_times_by_key:
        for tt in app_tap_times:
            sfx_cues.append(gfx.SfxCue("tap", line.start + tt))
    sub_app_splits: list[float] = []
    if scene.visual.type == "app_mockup" and scene.visual.sub_apps:
        n_sub = len(scene.visual.sub_apps)
        if n_sub == 2 and scene.visual.sub_app_split_word:
            sp = _find_word_time(rel_words, scene.visual.sub_app_split_word, default=dur / 2.0) - 0.12
            sp = max(0.8, min(dur - 0.8, sp))
            sub_app_splits = [0.0, sp, dur]
        else:
            sub_app_splits = [dur * k / n_sub for k in range(n_sub + 1)]
        for j, sub in enumerate(scene.visual.sub_apps):
            s0, s1 = sub_app_splits[j], sub_app_splits[j + 1]
            for r in sub.tap_ratios:
                sfx_cues.append(gfx.SfxCue("tap", line.start + s0 + (s1 - s0) * r))

    safari_spans: list[tuple[float, float, SafariStepSpec, list[Path]]] = []
    if scene.visual.type == "safari_flow" and scene.visual.safari_steps:
        cur = 0.0
        n_steps = len(scene.visual.safari_steps)
        for idx, st in enumerate(scene.visual.safari_steps):
            if idx == n_steps - 1:
                end_t = dur
            elif st.duration is not None:
                end_t = min(dur, cur + st.duration)
            elif st.until_word:
                end_t = _find_word_time(rel_words, st.until_word, st.until_word_nth,
                                        st.until_word_end, default=cur + (dur - cur) / max(1, n_steps - idx)) + st.until_offset
                end_t = min(dur, max(cur + 0.08, end_t))
            else:
                end_t = min(dur, cur + (dur - cur) / max(1, n_steps - idx))
            frames = [_resolve_path(fp, base_dir) for fp in st.frames]
            safari_spans.append((cur, end_t, st, frames))
            if st.keystroke_sfx and len(frames) > 1:
                span = max(0.05, end_t - cur)
                for k in range(len(frames)):
                    sfx_cues.append(gfx.SfxCue("tap", line.start + cur + (k + 0.2) * span / len(frames), gain=0.7))
            if st.tap_xy is not None and st.tap_sfx:
                sfx_cues.append(gfx.SfxCue("tap", line.start + max(cur, end_t - st.tap_lead)))
            cur = end_t

    cam_windows: list[gfx.CameraWindow] = []
    if scene.camera is not None:
        cam = scene.camera
        if cam.enter_at is not None:
            c_in = cam.enter_at
        elif cam.enter_word:
            c_in = _find_word_time(rel_words, cam.enter_word, use_end=cam.enter_word_end, default=0.0) + cam.enter_offset
        else:
            c_in = max(0.0, line.speech_start - line.start + cam.enter_offset)
        if cam.exit_at is not None:
            c_out = cam.exit_at
        elif cam.exit_word:
            c_out = _find_word_time(rel_words, cam.exit_word, use_end=cam.exit_word_end, default=dur) + cam.exit_offset
        else:
            c_out = dur + 10.0
        txy = cam.target_xy
        if txy is None and cam.target and cam.target in scene.visual.tap_positions:
            px, py = scene.visual.tap_positions[cam.target]
            txy = (220.0, py - 40.0)
        cam_windows.append(gfx.CameraWindow(c_in, c_out, txy or (220.0, 478.0), cam.zoom, cam.ramp))

    return {
        "scene": scene,
        "line": line,
        "dur": dur,
        "panel_beats": panel_beats,
        "header_cues": header_cues,
        "events": events_resolved,
        "app_tap_times": app_tap_times,
        "sub_app_splits": sub_app_splits,
        "safari_spans": safari_spans,
        "cam_windows": cam_windows,
        "sfx_cues": sfx_cues,
    }


def _build_palette(plan: PromoPlan, base_dir: Path | None) -> gfx.BrandPalette:
    bs = plan.brand_style
    if bs is None:
        return gfx.BrandPalette()
    return gfx.BrandPalette(
        ink=bs.ink, accent=bs.accent, paper=bs.paper, white=bs.white, danger=bs.danger,
        font_path=_resolve_path(bs.font_path, base_dir) if bs.font_path else None,
        ui_font_path=_resolve_path(bs.ui_font_path, base_dir) if bs.ui_font_path else None,
        logo_path=_resolve_path(bs.logo_path, base_dir) if bs.logo_path else None,
        progress_bar=bs.progress_bar, vignette=bs.vignette,
    )


def _render_rich_video(plan: PromoPlan, assembly: takes.AssemblyResult, resolved_scenes: Sequence[dict],
                       mixed_audio: Path, out_mp4: Path, work_dir: Path, base_dir: Path | None,
                       fonts: Path, bpm: float) -> None:
    fps = plan.fps
    n_frames = max(1, int(round(assembly.duration * fps)))
    palette = _build_palette(plan, base_dir)
    canvas = gfx.PromoCanvas(palette, fonts_dir=fonts)
    rig = gfx.PhoneRig(canvas)

    reel_bpm = float(plan.footage.bpm) if (plan.footage and plan.footage.bpm != "auto") else bpm
    outer_clips = [gfx.FootageClip(_resolve_path(c.asset, base_dir), c.start, c.duration, c.cx, c.zoom, c.beats)
                   for c in (plan.footage.outer if plan.footage else ())]
    inner_clips = [gfx.FootageClip(_resolve_path(c.asset, base_dir), c.start, c.duration, c.cx, c.zoom, c.beats)
                   for c in (plan.footage.inner if plan.footage else ())]
    outer_reel = gfx.FootageReel(outer_clips, OUT_W, OUT_H, fps, bpm=reel_bpm) if outer_clips else None
    inner_reel = gfx.FootageReel(inner_clips, rig.sw, rig.sh, fps, bpm=reel_bpm) if inner_clips else None

    suppress_spans = [(sd["line"].start, sd["line"].end) for sd in resolved_scenes if sd["scene"].suppress_captions]
    caption_words = [w for w in assembly.words
                     if not any(a - 0.02 <= float(w["start"]) < b for a, b in suppress_spans)]
    caption_groups = gfx.group_caption_words(caption_words, max_chars=plan.captions.max_chars, gap=plan.captions.gap)
    wipe_times = [sd["line"].start for sd in resolved_scenes if sd["scene"].wipe_in]
    solid_bg = np.full((OUT_H, OUT_W, 3), palette.ink, dtype=np.uint8)

    v_filter = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    rate_args = ["-maxrate", plan.maxrate, "-bufsize", plan.maxrate] if plan.maxrate else []
    if plan.maxrate and plan.maxrate.upper().endswith("M"):
        try:
            rate_args = ["-maxrate", plan.maxrate, "-bufsize", f"{int(float(plan.maxrate[:-1]) * 2)}M"]
        except ValueError:
            pass

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_mp4) as tmp:
        cmd = [
            ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-framerate", str(fps), "-i", "-",
            "-i", str(mixed_audio), "-vf", v_filter, "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", plan.preset, "-crf", str(plan.crf), "-profile:v", "high",
            *rate_args, "-pix_fmt", "yuv420p", *render.VIDEO_TAGS,
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", "-shortest", "-f", "mp4", str(tmp),
        ]
        log_path = work_dir / "ffmpeg_promo.log"
        with open(log_path, "w", encoding="utf-8") as err_file:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_file, cwd=work_dir)
            assert proc.stdin is not None
            try:
                for f_idx in range(n_frames):
                    t = f_idx / fps
                    sd = next((item for item in resolved_scenes if item["line"].start <= t < item["line"].end),
                              resolved_scenes[-1])
                    scene: PromoScene = sd["scene"]
                    line: takes.AssembledLine = sd["line"]
                    u = max(0.0, t - line.start)
                    bg_rgb = outer_reel.next_frame() if outer_reel is not None else solid_bg
                    inn_rgb = inner_reel.next_frame() if (inner_reel is not None and scene.visual.type == "app_mockup") else None

                    if scene.visual.type == "closing_card" and scene.visual.closing is not None:
                        cl = scene.visual.closing
                        fr = canvas.draw_closing_card(u, t, headline_lines=cl.headline_lines, url_text=cl.url_text,
                                                      cta_panel=cl.cta_panel, cta_lines=cl.cta_lines,
                                                      legal_lines=cl.legal_lines)
                        canvas.draw_progress_bar(fr, t / max(0.1, assembly.duration))
                        proc.stdin.write(fr.convert("RGB").tobytes())
                        continue

                    if scene.visual.backdrop == "blurred_footage":
                        fr = gfx.blur_backdrop(bg_rgb, palette.ink, scene.visual.darken)
                    elif scene.visual.type == "still" and scene.visual.asset:
                        fr = canvas.load_image(_resolve_path(scene.visual.asset, base_dir), (OUT_W, OUT_H)).convert("RGBA")
                    else:
                        fr = Image.fromarray(bg_rgb).convert("RGBA")
                        if scene.visual.darken > 0.0 and scene.overlay is not None and scene.overlay.type == "notification":
                            d_amt = scene.visual.darken * gfx.clamp((u - 0.15) / 0.15)
                            fr = Image.blend(fr.convert("RGB"), Image.new("RGB", (OUT_W, OUT_H), palette.ink), d_amt).convert("RGBA")
                        canvas.draw_vignette(fr)

                    if scene.visual.type == "app_mockup":
                        inner_src = inn_rgb if inn_rgb is not None else np.full((rig.sh, rig.sw, 3), palette.ink, dtype=np.uint8)
                        cam = rig.evaluate_camera(u, sd["cam_windows"])
                        if scene.visual.sub_apps:
                            splits = sd["sub_app_splits"]
                            n_sub = len(scene.visual.sub_apps)
                            j = next((k for k in range(n_sub) if u < splits[k + 1]), n_sub - 1)
                            sub_d = max(0.05, splits[j + 1] - splits[j])
                            v = u - splits[j]
                            sub = scene.visual.sub_apps[j]
                            e = gfx.ease_out(gfx.clamp(v / 0.36))
                            sub_taps = [sub_d * r for r in sub.tap_ratios]
                            sub_overlays = [_resolve_path(p, base_dir) for p in sub.overlays]
                            scr = rig.app_screen(inner_src, sub_overlays, sub.tap_keys, sub.tap_positions, sub_taps, v,
                                                 inner_badge=sub.inner_badge, heart_color=sub.heart_color)
                            rig.composite(fr, scr, dx=1150.0 * (1.0 - e), cam=cam)
                            if v < 0.36:
                                if j == 0 and scene.visual.entry_still:
                                    s_dark = _resolve_path(scene.visual.status_dark, base_dir) if scene.visual.status_dark else None
                                    s_light = _resolve_path(scene.visual.status_light, base_dir) if scene.visual.status_light else None
                                    prev_scr = rig.safari_screen(_resolve_path(scene.visual.entry_still, base_dir),
                                                                 scene.visual.entry_url, palette.paper, s_dark, s_light)
                                else:
                                    prev_j = max(0, j - 1)
                                    prev_d = max(0.05, splits[prev_j + 1] - splits[prev_j])
                                    prev_sub = scene.visual.sub_apps[prev_j]
                                    prev_taps = [prev_d * r for r in prev_sub.tap_ratios]
                                    prev_ov = [_resolve_path(p, base_dir) for p in prev_sub.overlays]
                                    prev_scr = rig.app_screen(inner_src, prev_ov, prev_sub.tap_keys, prev_sub.tap_positions,
                                                              prev_taps, prev_d, inner_badge=prev_sub.inner_badge,
                                                              heart_color=prev_sub.heart_color)
                                rig.composite(fr, prev_scr, dx=-1150.0 * e)
                            if scene.step_badge and sub.header_labels:
                                cut_pts = [max(0.75, sub_taps[0] - 0.55)] + [tt + 0.20 for tt in sub_taps[:-1]] + [1e9]
                                k_h = next((idx for idx, x in enumerate(cut_pts) if v < x), len(sub.header_labels) - 1)
                                k_h = min(k_h, len(sub.header_labels) - 1)
                                t0_h = 0.0 if k_h == 0 else cut_pts[k_h - 1]
                                canvas.draw_step_header(fr, scene.step_badge, sub.header_labels[k_h],
                                                        v + 0.02, v - t0_h - (0.0 if k_h else 0.06), slide_label=False)
                        else:
                            overlays = [_resolve_path(p, base_dir) for p in scene.visual.overlays]
                            scr = rig.app_screen(inner_src, overlays, scene.visual.tap_keys, scene.visual.tap_positions,
                                                 sd["app_tap_times"], u, inner_badge=scene.visual.inner_badge,
                                                 heart_color=scene.visual.heart_color)
                            dy = 1700.0 * (1.0 - gfx.ease_out(gfx.clamp(u / 0.42))) if scene.visual.slide_in_from == "bottom" else 0.0
                            rig.composite(fr, scr, dy=dy, cam=cam)

                    elif scene.visual.type == "safari_flow" and sd["safari_spans"]:
                        s_dark = _resolve_path(scene.visual.status_dark, base_dir) if scene.visual.status_dark else None
                        s_light = _resolve_path(scene.visual.status_light, base_dir) if scene.visual.status_light else None
                        spans = sd["safari_spans"]
                        idx = next((i for i, sp in enumerate(spans) if u < sp[1]), len(spans) - 1)
                        sp_start, sp_end, st, frames = spans[idx]
                        span_len = max(0.05, sp_end - sp_start)
                        if len(frames) == 1:
                            scr = rig.safari_screen(frames[0], st.url, st.bg_rgb, s_dark, s_light)
                            if idx > 0 and st.crossfade > 0.0 and (u - sp_start) < st.crossfade:
                                prev_st, prev_fr = spans[idx - 1][2], spans[idx - 1][3][-1]
                                prev_scr = rig.safari_screen(prev_fr, prev_st.url, prev_st.bg_rgb, s_dark, s_light)
                                scr = Image.blend(prev_scr, scr, gfx.clamp((u - sp_start) / st.crossfade))
                            scr = scr.copy()
                        else:
                            eff_span = max(0.05, span_len - (0.35 if st.tap_xy is not None else 0.0))
                            fi = min(len(frames) - 1, max(0, int((u - sp_start) / eff_span * len(frames))))
                            scr = rig.safari_screen(frames[fi], st.url, st.bg_rgb, s_dark, s_light).copy()
                        if st.tap_xy is not None:
                            rig.draw_tap_dot(scr, (st.tap_xy[0], st.tap_xy[1] + gfx.SAFE_TOP), u, sp_end - st.tap_lead)
                        cam = rig.evaluate_camera(u, sd["cam_windows"])
                        rig.composite(fr, scr, cam=cam)

                    for t_ev, ev in sd["events"]:
                        if ev.do == "confetti" and u >= t_ev:
                            canvas.draw_confetti(fr, u - t_ev, count=140)

                    if sd["panel_beats"]:
                        active_pb = next((pb for pb in reversed(sd["panel_beats"]) if u >= pb[0]), sd["panel_beats"][0])
                        t_in, pb = active_pb
                        v = u - t_in
                        canvas.place_panel(fr, canvas.panel(pb.top_lines, pb.top_size), 540, pb.top_y, v + 0.02, pb.rot)
                        if pb.bottom_lines:
                            canvas.place_panel(fr, canvas.panel(pb.bottom_lines, pb.bottom_size, fill=palette.accent),
                                               540, pb.bottom_y, v - 0.12, pb.rot)

                    if scene.overlay is not None and scene.overlay.type == "notification":
                        img_p = _resolve_path(scene.overlay.image, base_dir) if scene.overlay.image else None
                        canvas.draw_notification_overlay(fr, u - scene.overlay.delay, image_path=img_p,
                                                         title=scene.overlay.title or plan.title, body=scene.overlay.text)

                    if scene.step_badge and sd["header_cues"]:
                        active_h = next((hc for hc in reversed(sd["header_cues"]) if u >= hc[0]), sd["header_cues"][0])
                        t_h, hc = active_h
                        canvas.draw_step_header(fr, scene.step_badge, hc.label, u + 0.02, u - t_h + (0.02 if t_h == 0 else 0.0),
                                                slide_label=hc.slide)

                    if not scene.suppress_captions:
                        canvas.draw_caption_pill(fr, caption_groups, t, y=plan.captions.y,
                                                 max_hold=plan.captions.max_hold, font_size=min(62, plan.captions.size))

                    for wt in wipe_times:
                        prog = (t - wt + 0.24) / 0.48
                        if 0.0 < prog < 1.0:
                            canvas.draw_stripe_wipe(fr, prog)

                    canvas.draw_progress_bar(fr, t / max(0.1, assembly.duration))
                    proc.stdin.write(fr.convert("RGB").tobytes())
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                proc.wait()
        if proc.returncode != 0:
            raise ffmpeg_failed("rendering the narrated promo", log_path.read_text(encoding="utf-8", errors="replace"))


def _render_platform_video(plan: PromoPlan, assembly: takes.AssemblyResult, mixed_audio: Path, out_mp4: Path,
                           work_dir: Path, base_dir: Path | None, fonts: Path) -> None:
    fps = plan.fps
    n_frames = max(1, int(round(assembly.duration * fps)))
    layout = sc.PhoneLayout()
    phone_rect = layout.forbidden_rect((OUT_W, OUT_H))
    forbidden: list[captions.ForbiddenZone] = []
    suppress: list[tuple[float, float]] = []

    scene_data = []
    for scene, line in zip(plan.scenes, assembly.lines):
        cap_imgs, targets = _load_capture(scene.visual.capture, base_dir) if scene.visual.capture else ([], {})
        still_img = None
        if scene.visual.type == "still" and scene.visual.asset:
            still_img = cv2.imread(str(_resolve_path(scene.visual.asset, base_dir)))
        if scene.visual.type == "device":
            forbidden.append(captions.ForbiddenZone(*phone_rect, start=line.start, end=line.end, label=scene.id))
        if scene.suppress_captions:
            suppress.append((line.start, line.end))
        ev_defs = [sc.SceneEvent(e.on_word, e.do, e.offset, e.target, e.text) for e in scene.events]
        resolved_ev = sc.resolve_events(ev_defs, line.words, targets=targets, default_time=line.speech_start)
        cam = None
        if scene.camera is not None:
            tx, ty = (0.5, 0.5)
            if scene.camera.target and scene.camera.target in targets:
                px, py = layout.screen_point(*targets[scene.camera.target])
                tx, ty = px / OUT_W, py / OUT_H
            cam = sc.CameraMove(enter=line.speech_start, exit=line.end, target_x=tx, target_y=ty,
                                zoom=scene.camera.zoom, ramp=scene.camera.ramp)
        scene_data.append((scene, line, cap_imgs, still_img, resolved_ev, cam))

    style = captions.CaptionStyle(
        font=plan.captions.font, size=plan.captions.size, highlight=plan.captions.highlight,
        max_chars=plan.captions.max_chars, gap=plan.captions.gap, max_hold=plan.captions.max_hold,
        band=plan.captions.band, forbidden_zones=tuple(forbidden), suppress_spans=tuple(suppress),
    )
    ass_path = work_dir / "captions.ass"
    captions.write_ass(ass_path, list(assembly.words), 0.0, assembly.duration, style, frame=(OUT_W, OUT_H))
    fonts_dir = render.fonts_dir_for(work_dir, fonts)

    v_filter = f"subtitles=captions.ass:fontsdir={fonts_dir},format=yuv420p" if render.ffmpeg_features()["subtitles"] else "format=yuv420p"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_mp4) as tmp:
        cmd = [
            ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-framerate", str(fps), "-i", "-",
            "-i", str(mixed_audio), "-vf", v_filter, "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", plan.preset, "-crf", str(plan.crf), "-pix_fmt", "yuv420p", *render.VIDEO_TAGS,
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", "-shortest", "-f", "mp4", str(tmp),
        ]
        log_path = work_dir / "ffmpeg_promo.log"
        bg = np.full((OUT_H, OUT_W, 3), (18, 20, 28), dtype=np.uint8)
        placeholder = np.full((layout.height, layout.width, 3), (36, 40, 54), dtype=np.uint8)
        with open(log_path, "w", encoding="utf-8") as err_file:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_file, cwd=work_dir)
            assert proc.stdin is not None
            try:
                for f_idx in range(n_frames):
                    t = f_idx / fps
                    active = next((sd for sd in scene_data if sd[1].start <= t < sd[1].end), scene_data[-1])
                    scene, line, cap_imgs, still_img, resolved_ev, cam = active
                    frame = bg.copy()
                    if still_img is not None:
                        frame = cv2.resize(still_img, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
                    if scene.visual.type == "device":
                        if cap_imgs:
                            rel_p = (t - line.start) / max(0.05, line.end - line.start)
                            screen = cap_imgs[min(len(cap_imgs) - 1, max(0, int(rel_p * len(cap_imgs))))]
                        else:
                            screen = placeholder
                        frame = sc.compose_phone(frame, screen, layout)
                    zoom, cx, cy = sc.camera_zoom(t, cam)
                    frame = sc.apply_camera(frame, zoom, cx, cy, header_band_height=180 if zoom > 1.001 else 0)
                    if scene.overlay is not None and scene.overlay.type == "notification":
                        prog = min(1.0, max(0.0, (t - line.start) / 0.55))
                        frame = sc.draw_notification(frame, scene.overlay.title or plan.title, scene.overlay.text, prog)
                    for ev in resolved_ev:
                        if ev.do == "tap" and ev.target_xy is not None:
                            px, py = sc.project_point(*layout.screen_point(*ev.target_xy), (OUT_W, OUT_H), zoom, cx, cy)
                            state = sc.tap_indicator_state(t, ev.at, (px, py))
                            if state is not None:
                                frame = sc.draw_tap(frame, state[0], state[1], state[2])
                        elif ev.do == "confetti" and t >= ev.at:
                            frame = sc.draw_confetti(frame, t - ev.at)
                    proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                proc.wait()
        if proc.returncode != 0:
            raise ffmpeg_failed("rendering the narrated promo", log_path.read_text(encoding="utf-8", errors="replace"))


def _render_branded_cover(plan: PromoPlan, jpg: Path, base_dir: Path | None, fonts: Path) -> bool:
    if plan.cover is None:
        return False
    cov = plan.cover
    src = _resolve_path(cov.asset, base_dir)
    if not src.is_file():
        return False
    reel = gfx.FootageReel([gfx.FootageClip(src, cov.at, 0.5, cov.cx, 1.0, beats=1)], OUT_W, OUT_H, 25, bpm=120.0)
    fr = Image.fromarray(reel.next_frame()).convert("RGBA")
    palette = _build_palette(plan, base_dir)
    canvas = gfx.PromoCanvas(palette, fonts_dir=fonts)
    canvas.draw_vignette(fr)
    if cov.top_lines:
        canvas.place_panel(fr, canvas.panel(cov.top_lines, 124), 540, 1130, 9.0, -2.0)
    if cov.bottom_lines:
        canvas.place_panel(fr, canvas.panel(cov.bottom_lines, 144, fill=palette.accent), 540, 1330, 9.0, -2.0)
    if cov.sub_line:
        canvas.place_panel(fr, canvas.panel([cov.sub_line], 62, fill=palette.ink, ink=palette.accent,
                                            pad=(34, 26), shadow=0), 540, 1490, 9.0, -2.0)
    with atomic_path(jpg) as tmp:
        fr.convert("RGB").save(tmp, format="JPEG", quality=95, subsampling=0)
    return True


def render_promo(plan: PromoPlan, out_dir: Path, work_root: Path | None = None, *, base_dir: Path | None = None,
                 storage: Storage | None = None,
                 transcriber: Callable[[Path, Path, str, str | None], list[dict]] | None = None) -> dict[str, PlatformOutput]:
    """Builds one complete narrated promo output (MP4 + JPG cover + TXT post text + timings JSON) per platform."""
    safety.require_safe_promo_plan(plan)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = storage or Storage()
    fonts = render.prepare_fonts(st.cache("fonts"))
    warnings = tuple(compliance_warnings(plan))
    results: dict[str, PlatformOutput] = {}

    for platform in plan.platforms:
        p_plan = resolve_platform_plan(plan, platform)
        work = (work_root / platform) if work_root is not None else st.scratch()
        work.mkdir(parents=True, exist_ok=True)
        try:
            lines = [
                takes.ScriptLine(
                    s.id, s.say, s.pad_before, s.pad_after, s.duration,
                    tuple(takes.TakeSlice(sl.take, sl.cut, sl.insert_silence, sl.gap_before, sl.cuts) for sl in s.takes),
                )
                for s in p_plan.scenes
            ]
            take_paths = [_resolve_path(t, base_dir) for t in p_plan.voice.takes]
            words_cache = _load_words_cache(p_plan.voice.words_cache, base_dir)
            effective_asr = transcriber
            if effective_asr is None and words_cache is not None:
                take_names = [p.name for p in take_paths]

                def cached_asr(wav: Path, wd: Path, vocab: str, lang: str | None) -> list[dict]:
                    m = re.match(r"take_(\d+)\.wav$", wav.name)
                    if m:
                        idx = int(m.group(1))
                        if idx < len(take_names):
                            nm = take_names[idx]
                            if nm in words_cache:
                                return list(words_cache[nm])
                            stem = Path(nm).stem
                            if stem in words_cache:
                                return list(words_cache[stem])
                    return takes._default_transcribe(wav, wd, vocab, lang)

                effective_asr = cached_asr

            assembly = takes.assemble_takes(lines, take_paths, work / "takes", work / "narration.wav",
                                            language=p_plan.voice.language, max_pause=p_plan.voice.max_pause,
                                            match_tone=p_plan.voice.match_tone, transcriber=effective_asr)
            safety.require_safe_transcript(" ".join(str(w.get("word") or "") for w in assembly.words))
            rich = _needs_rich_renderer(p_plan)
            resolved_scenes = [_resolve_scene_plan(s, ln, base_dir) for s, ln in zip(p_plan.scenes, assembly.lines)] if rich else []
            sfx_wav: Path | None = None
            if rich:
                all_cues = [cue for sd in resolved_scenes for cue in sd["sfx_cues"]]
                if all_cues:
                    sfx_wav = gfx.synthesize_promo_sfx(assembly.duration, all_cues, work / "audio" / "sfx.wav")

            bed, detected_bpm = _prepare_music_bed(p_plan, assembly.duration, work / "audio", base_dir)
            mixed, voice_track, music_track = _mix_promo_audio(
                assembly.wav, assembly.duration, p_plan, work / "audio", work / "mixed.flac", base_dir,
                sfx_wav=sfx_wav, music_bed=bed,
            )
            mp4 = out_dir / f"promo_{platform}.mp4"
            if rich:
                _render_rich_video(p_plan, assembly, resolved_scenes, mixed, mp4, work, base_dir, fonts, detected_bpm)
            else:
                _render_platform_video(p_plan, assembly, mixed, mp4, work, base_dir, fonts)

            jpg = mp4.with_suffix(".jpg")
            if not _render_branded_cover(p_plan, jpg, base_dir, fonts):
                render.write_cover(mp4, assembly.duration, list(assembly.words))
                covers.make(jpg, p_plan.title, "", fonts)

            txt = mp4.with_suffix(".txt")
            atomic_write_text(txt, build_post_text(p_plan, platform))
            timings_path = out_dir / f"promo_{platform}.timings.json"
            payload = {
                "platform": platform,
                "duration": assembly.duration,
                "bpm": round(detected_bpm, 2),
                "lines": [{"id": ln.id, "text": ln.text, "start": ln.start, "end": ln.end,
                           "speech_start": ln.speech_start, "speech_end": ln.speech_end,
                           "take_index": ln.take_index} for ln in assembly.lines],
                "words": list(assembly.words),
                "warnings": list(warnings),
            }
            if p_plan.validate_output:
                check = validation.verify_render(
                    mp4, expected_duration=assembly.duration,
                    voice_track=voice_track, music_track=music_track,
                    contact_sheet_path=out_dir / f"promo_{platform}_sheet.jpg",
                )
                payload["validation"] = {
                    "passed": check.passed,
                    "issues": list(check.issues),
                    "lufs": check.audio.lufs,
                    "peak_db": check.audio.peak_db,
                    "clipped_samples": check.audio.clipped_samples,
                    "video_duration": check.video_duration,
                    "contact_sheet": str(check.contact_sheet) if check.contact_sheet else None,
                }
            write_json(timings_path, payload)
            results[platform] = PlatformOutput(platform, mp4, jpg, txt, timings_path, assembly.duration, warnings)
        finally:
            if work_root is None:
                shutil.rmtree(work, ignore_errors=True)
    return results

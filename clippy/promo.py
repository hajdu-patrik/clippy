"""Narrated promo pipeline (`narrated_promo` mode): one JSON plan in -> platform-specific videos, covers,
post texts and timing manifests out, driven by spoken word timings."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import audio, captions, covers, music, render, takes
from .capture import CaptureManifest
from .editing.render import scenes as sc
from .storage import Storage
from .tools import atomic_path, atomic_write_text, ffmpeg_failed, ffmpeg_path, read_json, write_json

PLATFORMS = ("tiktok", "instagram", "youtube")
OUT_W, OUT_H = 1080, 1920
YOUTUBE_GIVEAWAY_RE = re.compile(r"\b(subscrib\w*|iratkoz\w*|feliratkoz\w*|like\w*|lájk\w*|lajk\w*)\b", re.I)
GIVEAWAY_RE = re.compile(r"\b(giveaway|nyeremény\w*|nyeremeny\w*|win\b|nyerj\w*|sorsol\w*|prize)\b", re.I)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PromoVoice(_Strict):
    takes: tuple[str, ...] = Field(min_length=1)
    preset: Literal["voice", "clean", "natural"] = "clean"
    target_lufs: float = Field(-16.0, ge=-24.0, le=-10.0)
    language: str | None = None
    max_pause: float = Field(0.20, ge=0.05, le=1.0)


class PromoDuck(_Strict):
    threshold: float = Field(0.05, ge=0.001, le=1.0)
    ratio: float = Field(3.0, ge=1.0, le=20.0)


class PromoMusic(_Strict):
    asset: str
    instrumental: bool = True
    start: Literal["chorus"] | float = "chorus"
    lufs: float = Field(-14.0, ge=-30.0, le=-6.0)
    duck: PromoDuck = PromoDuck()
    credit: str = ""


class PromoCaptions(_Strict):
    band: str = "above_device"
    max_chars: int = Field(16, ge=8, le=40)
    gap: float = Field(0.4, ge=0.1, le=2.0)
    max_hold: float = Field(0.35, ge=0.1, le=2.0)
    size: int = Field(68, ge=28, le=140)
    highlight: str = "yellow"
    font: str = "Arial Black"


class PromoVisual(_Strict):
    type: Literal["footage", "device", "still", "solid"] = "solid"
    asset: str = ""
    capture: str = ""
    third_party_photo: bool = False


class PromoOverlay(_Strict):
    type: Literal["notification", "panel"] = "notification"
    title: str = ""
    text: str = ""


class PromoEvent(_Strict):
    on_word: str
    offset: float = 0.25
    do: Literal["tap", "confetti", "notification", "wipe"] = "tap"
    target: str = ""
    text: str = ""


class PromoCamera(_Strict):
    target: str = ""
    zoom: float = Field(1.16, ge=1.0, le=sc.MAX_ZOOM)
    ramp: float = Field(sc.DEFAULT_RAMP, ge=0.1, le=2.5)


class PromoScene(_Strict):
    id: str = Field(min_length=1, max_length=60)
    say: str = Field(min_length=1, max_length=600)
    pad_before: float = Field(0.0, ge=0.0, le=5.0)
    pad_after: float = Field(0.0, ge=0.0, le=5.0)
    visual: PromoVisual = PromoVisual()
    overlay: PromoOverlay | None = None
    events: tuple[PromoEvent, ...] = ()
    camera: PromoCamera | None = None
    suppress_captions: bool = False


class SceneOverride(_Strict):
    say: str | None = None
    pad_before: float | None = Field(None, ge=0.0, le=5.0)
    pad_after: float | None = Field(None, ge=0.0, le=5.0)
    visual: PromoVisual | None = None
    overlay: PromoOverlay | None = None


class PromoVariant(_Strict):
    takes: tuple[str, ...] | None = None
    title: str | None = None
    description: str | None = None
    scenes: dict[str, SceneOverride] = Field(default_factory=dict)


class PromoPlan(_Strict):
    fps: int = Field(50, ge=24, le=60)
    brand: str = "default"
    title: str = "Promo"
    description: str = ""
    hashtags: tuple[str, ...] = ()
    platforms: tuple[Literal["tiktok", "instagram", "youtube"], ...] = PLATFORMS
    voice: PromoVoice
    music: PromoMusic | None = None
    captions: PromoCaptions = PromoCaptions()
    scenes: tuple[PromoScene, ...] = Field(min_length=1)
    variants: dict[str, PromoVariant] = Field(default_factory=dict)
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
    lines.append(" ".join(s.say for s in plan.scenes))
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


def _mix_promo_audio(voice_wav: Path, duration: float, plan: PromoPlan, work_dir: Path, out_wav: Path,
                     base_dir: Path | None) -> Path:
    voice_processed = work_dir / "voice_processed.flac"
    audio.render_speech(voice_wav, [(0.0, duration)], plan.voice.preset, voice_processed,
                        target_i=plan.voice.target_lufs)
    if plan.music is None:
        return voice_processed

    music_path = _resolve_path(plan.music.asset, base_dir)
    if plan.music.instrumental and music.separation.available():
        music_path = music.prepare_instrumental(music_path, work_dir / "stems")

    if plan.music.start == "chorus":
        an = music.analyze_track(music_path)
        spans = [(c.start, c.end) for c in an.choruses[:2]] or [(0.0, max(0.5, an.duration))]
    else:
        start_s = float(plan.music.start)
        an_dur = max(start_s + 1.0, duration)
        spans = [(start_s, an_dur)]
    bed = music.render_music_bed(music_path, spans, duration, work_dir / "music_bed.flac", target_lufs=plan.music.lufs)

    duck = plan.music.duck
    graph = (f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[v_mix][v_sc];"
             f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[m_in];"
             f"[m_in][v_sc]sidechaincompress=threshold={duck.threshold:g}:ratio={duck.ratio:g}:"
             f"attack=25:release=350[m_duck];"
             f"[v_mix][m_duck]amix=inputs=2:normalize=0:duration=first,"
             f"alimiter=limit=0.84:level=false,aresample=48000,asetnsamples=n=4096:p=0[out]")
    with atomic_path(out_wav) as tmp:
        cmd = [ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(voice_processed), "-i", str(bed),
               "-filter_complex", graph, "-map", "[out]", "-c:a", "flac", "-ar", "48000", "-f", "flac", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise ffmpeg_failed("mixing the promo audio", proc.stderr)
    return out_wav


def _load_capture(capture_ref: str, base_dir: Path | None) -> tuple[list[np.ndarray], dict[str, tuple[float, float]]]:
    folder = _resolve_path(capture_ref, base_dir)
    manifest_file = folder / "capture.json" if folder.is_dir() else folder
    if not manifest_file.is_file():
        return [], {}
    manifest = CaptureManifest.load(manifest_file)
    root = manifest_file.parent
    imgs = [img for name in manifest.frames if (img := cv2.imread(str(root / name))) is not None]
    return imgs, manifest.targets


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
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", *render.VIDEO_TAGS,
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


def render_promo(plan: PromoPlan, out_dir: Path, work_root: Path | None = None, *, base_dir: Path | None = None,
                 storage: Storage | None = None,
                 transcriber: Callable[[Path, Path, str, str | None], list[dict]] | None = None) -> dict[str, PlatformOutput]:
    """Builds one complete narrated promo output (MP4 + JPG cover + TXT post text + timings JSON) per platform."""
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
            lines = [takes.ScriptLine(s.id, s.say, s.pad_before, s.pad_after) for s in p_plan.scenes]
            take_paths = [_resolve_path(t, base_dir) for t in p_plan.voice.takes]
            assembly = takes.assemble_takes(lines, take_paths, work / "takes", work / "narration.wav",
                                            language=p_plan.voice.language, max_pause=p_plan.voice.max_pause,
                                            transcriber=transcriber)
            mixed = _mix_promo_audio(assembly.wav, assembly.duration, p_plan, work / "audio", work / "mixed.flac",
                                     base_dir)
            mp4 = out_dir / f"promo_{platform}.mp4"
            _render_platform_video(p_plan, assembly, mixed, mp4, work, base_dir, fonts)
            render.write_cover(mp4, assembly.duration, list(assembly.words))
            jpg = mp4.with_suffix(".jpg")
            covers.make(jpg, p_plan.title, "", fonts)
            txt = mp4.with_suffix(".txt")
            atomic_write_text(txt, build_post_text(p_plan, platform))
            timings_path = out_dir / f"promo_{platform}.timings.json"
            write_json(timings_path, {
                "platform": platform,
                "duration": assembly.duration,
                "lines": [{"id": ln.id, "text": ln.text, "start": ln.start, "end": ln.end,
                           "speech_start": ln.speech_start, "speech_end": ln.speech_end,
                           "take_index": ln.take_index} for ln in assembly.lines],
                "words": list(assembly.words),
                "warnings": list(warnings),
            })
            results[platform] = PlatformOutput(platform, mp4, jpg, txt, timings_path, assembly.duration, warnings)
        finally:
            if work_root is None:
                shutil.rmtree(work, ignore_errors=True)
    return results

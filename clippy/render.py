"""Render one vertical 1080x1920 clip: one frame-accurate decode, Python compositing, one encode."""

from __future__ import annotations

import os
import shutil
import sys
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .concurrency import RENDER
from . import burned
from . import audio as aud
from .analysis import ClipAnalysis, Decoder, analyze, use_nvdec
from .captions import CaptionStyle, TextEvent, face_safe_margin, write_ass
from .compositing import OUT_H, OUT_W, CropCompositor, LayoutCompositor, Prebuilt, StreamCompositor
from .director import guess_facecam, mostly_faces, plan_frames, reaction_windows
from .edit import EditPlan, build_edit
from .facetracks import output_tracks
from .tools import (ROOT, atomic_path, ffmpeg_failed, ffmpeg_features, ffmpeg_path, fps_rational, log,
                    probe_video, report, report_span, spawn_piped)

LAYOUTS = ("auto", "face", "center", "blur", "stream", "split")
COVER_PAUSE = 0.6
SYSTEM_FONTS = ("ariblk.ttf", "impact.ttf", "arialbd.ttf", "arial.ttf")
VIDEO_TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


WORKERS = min(16, os.cpu_count() or 4)
INFLIGHT = 2 * WORKERS


DECODE_HEADROOM = 1.25

@dataclass
class RenderSettings:
    layout: str = "auto"
    style: CaptionStyle | None = None
    hook: str = ""
    cta: str = ""
    facecam: tuple[int, int, int, int] | None = None
    tighten: bool = True
    punch: bool = True
    audio_mode: str = "voice"
    encoder: str = "auto"
    audio_src: Path | None = None
    translate: Callable[[list[dict], str], tuple[list[dict], str]] | None = None
    exclude: tuple[tuple[float, float], ...] = ()
    mezzanine: bool = False
    base_out: Path | None = None
    reactions: bool = True
    skip_burned: bool = True
    title_bar: str = ""
    analyzer: Callable[[Path, float, float], ClipAnalysis] | None = None
    punchline_at: float | None = None
    speaker_changes: tuple[float, ...] = ()
    preserve_spans: tuple[tuple[float, float], ...] = ()
    cold_open: tuple[float, float] | None = None
    active_speaker: bool = False


TITLE_BAR_Y, TITLE_BAR_STREAM_Y = 250, 120


def title_bar(text: str, duration: float, stream: bool) -> tuple[TextEvent, ...]:
    """The clip's title kept on screen for the whole clip, in a black box near the top (over the camera's top edge in
    the stream layout)."""
    if not text.strip():
        return ()
    return (TextEvent(text, 0.0, duration, OUT_W / 2, TITLE_BAR_STREAM_Y if stream else TITLE_BAR_Y, size=60,
                      box=True, uppercase=True, width=0.9, animation="none"),)


MAX_RATE, BUFFER = "18M", "36M"


@dataclass(frozen=True)
class Encoder:
    """Final clips are capped well above what the platforms keep after their own re-encode (YouTube: about 12 Mbit/s
    for 1080p60), so uploads stay small without a visible loss."""

    kind: str

    @classmethod
    def choose(cls, preference: str) -> "Encoder":
        if preference in ("nvenc", "x264"):
            return cls(preference)
        return cls("nvenc" if ffmpeg_features()["nvenc"] else "x264")

    def args(self, fps: float) -> list[str]:
        gop = str(int(round(fps * 2)))
        if self.kind == "nvenc":
            return ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0",
                    "-maxrate", MAX_RATE, "-bufsize", BUFFER, "-spatial-aq", "1", "-temporal-aq", "1",
                    "-rc-lookahead", "32", "-bf", "3", "-profile:v", "high", "-g", gop]
        return ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-maxrate", MAX_RATE, "-bufsize", BUFFER,
                "-tune", "film", "-profile:v", "high", "-g", gop]

    def mezzanine_args(self, fps: float) -> list[str]:
        """Near-lossless intermediate for the editor's base render: re-encoded once more by the finishing pass."""
        gop = str(int(round(fps)))
        if self.kind == "nvenc":
            return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "constqp", "-qp", "12",
                    "-profile:v", "high", "-bf", "0", "-g", gop]
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-profile:v", "high", "-g", gop]


FONT_DIRS = {"darwin": ("/System/Library/Fonts/Supplemental", "/Library/Fonts", "~/Library/Fonts"),
             "linux": ("/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")}
FONT_FILES = {"darwin": ("Arial Black.ttf", "Impact.ttf", "Arial Bold.ttf", "Arial.ttf"),
              "linux": ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")}


def system_fonts() -> list[Path]:
    """The caption fonts of this system: Arial Black and friends on Windows and macOS, DejaVu / Liberation on Linux
    (their own names stay; libass finds the closest family through fontconfig there)."""
    if sys.platform == "win32":
        return [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / n for n in SYSTEM_FONTS]
    kind = "darwin" if sys.platform == "darwin" else "linux"
    found = []
    for folder in FONT_DIRS[kind]:
        base = Path(folder).expanduser()
        for name in FONT_FILES[kind]:
            found += list(base.rglob(name)) if base.is_dir() else []
    return found


def usable_fonts() -> list[Path]:
    """Every font file the captions can use: this system's and the ones in the user's own fonts folder."""
    user = ROOT / "fonts"
    own = [p for p in sorted(user.iterdir()) if p.suffix.lower() in (".ttf", ".otf")] if user.is_dir() else []
    return [path for path in (*system_fonts(), *own) if path.is_file()]


def prepare_fonts(folder: Path) -> Path:
    """libass in static Windows builds has no font config, so it gets one folder with every usable font."""
    folder.mkdir(parents=True, exist_ok=True)
    for src in usable_fonts():
        if not (folder / src.name).exists():
            try:
                with atomic_path(folder / src.name) as tmp:
                    shutil.copyfile(src, tmp)
            except OSError as exc:
                if not (folder / src.name).exists():
                    log(f"[render] font {src.name} skipped: {exc}")
    return folder


class ClipRenderer:
    def __init__(self, video: Path, words: list[dict], start: float, end: float, settings: RenderSettings):
        self.video, self.words, self.start, self.end = video, words, start, end
        self.span = end - start
        self.s = settings
        self.meta = probe_video(video)
        self.rate, self.fps = fps_rational(self.meta["fps"])
        self._graph: str | None = None

    def render(self, out_file: Path, work: Path, fonts: Path, analysis: ClipAnalysis | None = None) -> dict:
        env = aud.envelope(self.video, self.start, self.span)
        edit = build_edit(self.words, self.start, self.end, self.fps, env=env, tighten=self.s.tighten,
                          exclude=self.s.exclude, preserve_spans=self.s.preserve_spans, cold_open=self.s.cold_open)
        with report_span(0.0, 0.3):
            an = analysis or (self.s.analyzer or analyze)(self.video, self.start, self.span)
        facecam = self._facecam(an) if self.s.layout == "stream" else None
        layout = self.s.layout if facecam or self.s.layout != "stream" else ("face" if mostly_faces(an) else "blur")
        reactions = reaction_windows(an, env, aud.HOP, facecam) if self.s.reactions else []
        sp_frames = tuple(int(round((t - self.start) * an.fps)) for t in self.s.speaker_changes
                          if self.start < t < self.end)
        pl_frame = (int(round((self.s.punchline_at - self.start) * an.fps))
                    if self.s.punchline_at is not None and self.start < self.s.punchline_at < self.end else None)
        plans, shots = plan_frames(an, layout, edit.join_frames, edit.sentence_frames, punch=self.s.punch,
                                   facecam=facecam, reactions=reactions, speaker_changes=sp_frames,
                                   punchline_frame=pl_frame, voice=(env, aud.HOP) if self.s.active_speaker else None)
        prebuilt = facecam is not None and bool(plans) and all(p.mode == "stream" for p in plans)
        compositor = Prebuilt() if prebuilt else LayoutCompositor(facecam)
        self._graph = StreamCompositor(facecam).graph(self.meta["width"], self.meta["height"]) if prebuilt else None
        words, hook = self.s.translate(edit.words, self.s.hook) if self.s.translate else (edit.words, self.s.hook)
        if not self.s.mezzanine and self.s.skip_burned and burned.has_captions(self.video, self.start, self.span):
            words = []
        if not self.s.mezzanine:
            style = self.s.style or CaptionStyle()
            if facecam is not None:
                style = replace(style, margin_v=StreamCompositor.caption_margin())
            elif layout != "split":
                style = replace(style, margin_v=face_safe_margin(an, style.margin_v))
            write_ass(work / "captions.ass", words, 0.0, edit.duration, style, hook=hook, cta=self.s.cta,
                      texts=title_bar(self.s.title_bar, edit.duration, facecam is not None))
        audio_src = self.s.audio_src or self.video
        thr = aud.estimate_threshold_db(env) if self.s.audio_mode == "clean" else None
        measured = aud.measure(audio_src, self.start, self.span, edit.intervals, self.s.audio_mode, threshold_db=thr)
        encoder = Encoder.choose(self.s.encoder)
        if prebuilt:
            dw, dh, upscale = OUT_W, OUT_H, OUT_H / min(self.meta["height"], 2160)
        else:
            need = self._needed_height(plans, facecam)
            dw, dh = self._decode_size(need)
            upscale = need / dh
        v_graph = self._video_graph(work, fonts, upscale)
        a_graph = aud.final_graph(edit.intervals, self.s.audio_mode, measured, src="1:a", threshold_db=thr)
        if self.s.base_out:
            v_graph = ("[0:v]split=2[vf][vb];" + self._video_graph(work, fonts, upscale, "[vf]") + ";"
                       + self._video_graph(work, fonts, upscale, "[vb]", "[vm]", captions=False))
            a_graph += ";[a]asplit=2[af][am]"
        cmd = self._encode_cmd(out_file, audio_src, encoder, v_graph, a_graph)
        with report_span(0.3, 1.0):
            written = self._pump(cmd, work, edit, plans, compositor, an.n_frames, dw, dh)
        if not self.s.mezzanine:
            clean = self.s.base_out if self.s.base_out and self.s.base_out.is_file() else None
            at = best_cover_time(an, edit, edit.duration, words, reactions, clean_source=clean is not None)
            write_cover(out_file, edit.duration, words, source=clean, at=at)
        modes: dict[str, int] = {}
        for s, e, m in shots:
            modes[m] = modes.get(m, 0) + (e - s)
        return {
            "duration_out": round(edit.duration, 2), "dead_air_removed": edit.removed,
            "jump_cuts": len(edit.join_frames), "shots": len(shots), "layout_frames": modes,
            "face_detector": an.detector, "loudness_in": measured.get("input_i") if measured else None,
            "encoder": encoder.kind, "source": f"{self.meta['width']}x{self.meta['height']}@{self.fps:.2f}",
            "frames": written, "hook": hook,
            **({**self._base_info(edit), "tracks": output_tracks(an, plans, edit.frames)} if self.s.mezzanine else {}),
            **({"base": {**self._base_info(edit), "fps": self.fps, "rate": self.rate,
                         "tracks": [t.to_dict() for t in output_tracks(an, plans, edit.frames)]}}
               if self.s.base_out else {}),
        }

    def _base_info(self, edit: EditPlan) -> dict:
        return {"words": edit.words,
                "intervals": [(round(self.start + a, 4), round(self.start + b, 4)) for a, b in edit.intervals]}

    def _facecam(self, an: ClipAnalysis) -> tuple[float, float, float, float] | None:
        """The streamer's camera: given, or found as a face that stays put at an edge. Without one the stream layout
        follows the face of a full-screen camera, or shows the whole frame on a blurred copy of itself."""
        if self.s.facecam:
            x, y, w, h = self.s.facecam
            W, H = self.meta["width"], self.meta["height"]
            return x / W, y / H, w / W, h / H
        cam = guess_facecam(an)
        if not cam:
            log("[render] no facecam overlay found: following the face, or the whole frame on a blurred background")
        return cam or None

    def _needed_height(self, plans, facecam) -> float:
        """The source height the output really uses: a crop shows H/zoom source rows on 1920 output rows, a fitted
        frame is 1080 wide, a facecam split mixed with other shots keeps every source pixel."""
        W, H = self.meta["width"], self.meta["height"]
        modes = {p.mode for p in plans}
        if "stream" in modes and facecam:
            return float(H)
        need = float(OUT_W) if "square" in modes and W > H else 0.0
        if "crop" in modes:
            need = max(need, OUT_H * max((p.zoom for p in plans if p.mode == "crop"), default=1.0))
        if "fit" in modes or "stream" in modes:
            need = max(need, OUT_W * H / W if W * OUT_H >= H * OUT_W else float(OUT_H))
        return need or float(H)

    def _decode_size(self, need: float) -> tuple[int, int]:
        """Decoding a 4K source at full size only to shrink it moves 25 MB per frame through the pipe; a little
        above what the output uses keeps the downscale sharp."""
        dh = int(min(self.meta["height"], 2160, need * DECODE_HEADROOM))
        dh -= dh % 2
        dw = int(round(self.meta["width"] * dh / self.meta["height"]))
        return dw - dw % 2, dh

    def _captions_filter(self, work: Path, fonts: Path) -> str:
        if ffmpeg_features()["subtitles"]:
            return f"subtitles=captions.ass:fontsdir={fonts_dir_for(work, fonts)},"
        log("[render] WARNING: this ffmpeg build cannot burn in captions (no libass).")
        return ""

    def _video_graph(self, work: Path, fonts: Path, upscale: float, src: str = "[0:v]", out: str = "[v]",
                     captions: bool = True) -> str:
        graph = src + ("unsharp=5:5:0.45:5:5:0.0," if upscale > 1.25 else "")
        if captions and not self.s.mezzanine:
            graph += self._captions_filter(work, fonts)
        return graph + ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                        f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv{out}")

    def _encode_cmd(self, out_file: Path, audio_src: Path, encoder: Encoder, v_graph: str, a_graph: str) -> list[str]:
        return [
            ffmpeg_path(), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-framerate", self.rate, "-i", "-",
            "-ss", f"{self.start:.3f}", "-t", f"{self.span:.3f}", "-i", str(audio_src),
            "-filter_complex", f"{v_graph};{a_graph}", "-map", "[v]", "-map", "[af]" if self.s.base_out else "[a]",
            *(encoder.mezzanine_args(self.fps) if self.s.mezzanine else encoder.args(self.fps)),
            "-pix_fmt", "yuv420p", *VIDEO_TAGS,
            *(["-c:a", "flac", "-ar", "48000"] if self.s.mezzanine else
              ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart"]),
            "-shortest", str(out_file),
            *(["-map", "[vm]", "-map", "[am]", *encoder.mezzanine_args(self.fps), "-pix_fmt", "yuv420p", *VIDEO_TAGS,
               "-c:a", "flac", "-ar", "48000", "-shortest", str(self.s.base_out)] if self.s.base_out else []),
        ]

    def _pump(self, cmd: list[str], work: Path, edit: EditPlan, plans, compositor: LayoutCompositor,
              n_frames: int, dw: int, dh: int) -> int:
        """Decode -> compose on a thread pool (OpenCV releases the GIL) -> encode, frames strictly in order. One
        thread writes to the encoder, so reading the decoder and writing the encoder no longer take turns."""
        lead_frames = edit.frames[0] if len(edit.frames) >= 2 and edit.frames[0][0] > edit.frames[1][0] else None
        main_frames = edit.frames[1:] if lead_frames is not None else edit.frames
        keep = np.zeros(n_frames + int(self.fps * 2), dtype=bool)
        for ka, kb in main_frames:
            keep[ka: min(kb, len(keep))] = True
        last_needed = max(kb for _, kb in main_frames)
        used = [plans[min(j, len(plans) - 1)] for j in range(min(last_needed, n_frames, len(keep))) if keep[j]]
        if lead_frames is not None:
            used += [plans[min(j, len(plans) - 1)] for j in range(lead_frames[0], min(lead_frames[1], n_frames))]
        strip = CropCompositor.columns(dw, dh, used)
        sw = strip[1] - strip[0] if strip else dw
        size = sw * dh * 3
        frames = [np.zeros((dh, dw, 3), np.uint8) for _ in range(INFLIGHT + WORKERS)]
        ring = [bytearray(size) for _ in frames] if strip else [f.data.cast("B") for f in frames]
        skipped = memoryview(bytearray(size))

        def compose(k: int, plan) -> np.ndarray:
            frame = frames[k]
            if strip:
                frame[:, strip[0]:strip[1]] = np.frombuffer(ring[k], np.uint8).reshape(dh, sw, 3)
            return np.ascontiguousarray(compositor.compose(frame, plan))

        log_path = work / "ffmpeg_encode.log"
        written = 0
        hw = use_nvdec(self.meta, dh)
        with open(log_path, "w", encoding="utf-8") as err:
            enc, sink = spawn_piped(cmd, out=False, stderr=err, cwd=work)
            dec = None
            inflight: deque = deque()
            submitted = 0

            def emit(job) -> None:
                sink.write(job.result())

            try:
                with ThreadPoolExecutor(max_workers=WORKERS) as pool, ThreadPoolExecutor(max_workers=1) as writer:
                    if lead_frames is not None:
                        la, lb = lead_frames
                        lead_dec = Decoder(self.video, self.start + la / self.fps, (lb - la) / self.fps + 0.1,
                                           dw, dh, self.rate, self.meta["matrix"], self.meta["range"], strip,
                                           self._graph, hw=hw)
                        try:
                            for j in range(la, lb):
                                k = submitted % len(ring)
                                if not lead_dec.read(memoryview(ring[k])):
                                    break
                                inflight.append(writer.submit(emit, pool.submit(compose, k,
                                                                                plans[min(j, len(plans) - 1)])))
                                submitted += 1
                                if len(inflight) >= INFLIGHT:
                                    inflight.popleft().result()
                                    written += 1
                        finally:
                            lead_dec.close()
                    dec = Decoder(self.video, self.start, self.span, dw, dh, self.rate, self.meta["matrix"],
                                  self.meta["range"], strip, self._graph, hw=hw)
                    for j in range(last_needed):
                        if j % 24 == 0:
                            report(j / last_needed)
                        if not keep[j]:
                            if not dec.read(skipped):
                                break
                            continue
                        k = submitted % len(ring)
                        if not dec.read(memoryview(ring[k])):
                            break
                        inflight.append(writer.submit(emit, pool.submit(compose, k, plans[min(j, len(plans) - 1)])))
                        submitted += 1
                        if len(inflight) >= INFLIGHT:
                            inflight.popleft().result()
                            written += 1
                    while inflight:
                        inflight.popleft().result()
                        written += 1
            except BrokenPipeError:
                pass
            finally:
                if dec is not None:
                    dec.close()
                try:
                    sink.close()
                except BrokenPipeError:
                    pass
                enc.wait()
        if enc.returncode != 0:
            raise ffmpeg_failed("rendering the clip", log_path.read_text(encoding="utf-8", errors="replace"))
        return written



def fonts_dir_for(work: Path, fonts: Path) -> str:
    """A relative path keeps ffmpeg's filter escaping trivial; across drives the fonts are copied next to the work."""
    try:
        return Path(os.path.relpath(fonts, work)).as_posix()
    except ValueError:
        shutil.copytree(fonts, work / "fonts", dirs_exist_ok=True)
        return "fonts"


def quiet_time(words, duration: float) -> float:
    """A moment for the cover where nobody speaks, so no caption is on the frame: the middle of the first clear pause
    in the first half, else early in the clip."""
    edges = [(0.0, float(words[0]["start"]))] if words else []
    edges += [(float(a["end"]), float(b["start"])) for a, b in zip(words, words[1:])]
    for a, b in edges:
        if b - a >= COVER_PAUSE and 0.3 <= (a + b) / 2 <= duration * 0.5:
            return round((a + b) / 2, 2)
    return round(min(1.0, duration / 3), 2)


def best_cover_time(an: ClipAnalysis | None, edit: EditPlan | None, duration: float, words=(),
                    reactions=(), clean_source: bool = False) -> float:
    """Most expressive, clear-faced moment for the cover thumbnail: uses any frame when reading from the caption-free
    base render, else stays inside quiet pauses so no caption sits behind the cover title."""
    if not clean_source or an is None or edit is None or not an.n_frames:
        return quiet_time(list(words), duration)
    out_t, best_t, best_score = 0.0, min(1.0, duration / 3), -1.0
    react_set = {i for a, b in reactions for i in range(a, b)}
    for (ka, kb), (a, b) in zip(edit.frames, edit.intervals):
        step = max(1, int(an.fps * 0.25))
        for j in range(ka, min(kb, an.n_frames), step):
            fl = an.faces[j]
            if not fl:
                continue
            top = max(fl, key=lambda f: f.w * f.h)
            score = top.score * (1.0 + 3.0 * min(0.35, top.h)) + 6.0 * min(0.08, top.mouth)
            if j in react_set:
                score += 1.5
            t = out_t + (j - ka) / an.fps
            if 0.2 <= t <= max(0.3, duration - 0.2) and score > best_score:
                best_score, best_t = score, t
        out_t += b - a
    return round(best_t, 2)


def write_cover(out_file: Path, duration: float, words=(), source: Path | None = None,
                at: float | None = None) -> None:
    """The cover image next to the video: expressive face from the clean base render when present, else a quiet frame."""
    when = quiet_time(list(words), duration) if at is None else at
    src = source if source is not None and source.is_file() else out_file
    subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{when:.2f}", "-i", str(src),
                    "-frames:v", "1", "-q:v", "2", str(out_file.with_suffix(".jpg"))], check=False)


def render_clip(video: Path, words: list[dict], start: float, end: float, out_file: Path, work: Path, fonts: Path,
                settings: RenderSettings, analysis: ClipAnalysis | None = None) -> dict:
    with RENDER.hold():
        return ClipRenderer(video, words, start, end, settings).render(out_file, work, fonts, analysis)

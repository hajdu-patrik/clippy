"""Renders plan.json to a near-lossless 4K master: python build.py [first last]; DEMO_STEP=10 renders every tenth frame as a quick preview."""
import json
import os
import subprocess
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import stage

STEP = int(os.environ.get("DEMO_STEP", "1"))
WORKERS = int(os.environ.get("DEMO_WORKERS", "10"))
WINDOW = (stage.WIN_X, stage.WIN_Y, stage.WIN_X + stage.WIN_W, stage.WIN_Y + stage.WIN_H)
BLACK = np.array((8, 7, 9), np.float32)
look = {}


def prepare() -> None:
    cv2.setNumThreads(2)
    look["base"] = stage.window_base(stage.backdrop())
    look["dither"] = stage.dither_residual()


@lru_cache(maxsize=None)
def meta(segment: str) -> dict:
    return json.loads((stage.WORK / "seg" / segment / "meta.json").read_text(encoding="utf-8"))


def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def picture(o: dict) -> np.ndarray:
    return read(Path(o["src"]) / f"{o.get('prefix', '')}{o['i']:05d}.png")


def app_frame(d: dict) -> np.ndarray:
    m = meta(d["seg"])
    cam = d["cam"]
    frame = look["base"].copy()
    stage.place_app(frame, read(stage.WORK / "seg" / d["seg"] / f"f{d['i']:05d}.png"), cam, m["scale"])
    for o in d.get("ov", ()):
        x0, y0 = stage.to_frame(o["rect"][0], o["rect"][1], cam)
        x1, y1 = stage.to_frame(o["rect"][0] + o["rect"][2], o["rect"][1] + o["rect"][3], cam)
        under = frame.copy() if o.get("keep") else None
        stage.overlay_video(frame, picture(o), x0, y0, x1 - x0, y1 - y0, o["radius"] * stage.WIN_W / cam[2], o["a"], WINDOW,
                            o.get("corners", (True, True, True, True)))
        for x, y, w, h in o.get("keep", ()):
            a0, b0 = (round(v) for v in stage.to_frame(x, y, cam))
            a1, b1 = (round(v) for v in stage.to_frame(x + w, y + h, cam))
            a0, b0, a1, b1 = max(WINDOW[0], a0), max(WINDOW[1], b0), min(WINDOW[2], a1), min(WINDOW[3], b1)
            if a1 > a0 and b1 > b0:
                frame[b0:b1, a0:a1] = under[b0:b1, a0:a1]
    cursor = m["frames"][d["i"]]
    if cursor["cur"][2]:
        fx, fy = stage.to_frame(cursor["cur"][0], cursor["cur"][1], cam)
        if WINDOW[0] - 40 < fx < WINDOW[2] + 10 and WINDOW[1] - 40 < fy < WINDOW[3] + 10:
            stage.draw_cursor(frame, fx, fy, cursor["click"])
    for cap, alpha, shift in d["caps"]:
        stage.draw_row(frame, tuple(cap), None, alpha, shift)
    if d["badge"]:
        stage.draw_row(frame, None, d["badge"])
    return frame


def card_frame(d: dict) -> np.ndarray:
    shot = read(stage.WORK / "seg" / d["seg"] / f"f{d['i']:05d}.png")
    frame = np.clip(shot.astype(np.int16) + look["dither"], 0, 255).astype(np.uint8)
    for o in d.get("ov", ()):
        stage.overlay_video(frame, picture(o), *o["rect"], o["radius"], o["a"])
    return frame


def one(d: dict) -> np.ndarray:
    return app_frame(d) if d["k"] == "app" else card_frame(d)


def render(d: dict) -> bytes:
    frame = one(d)
    if "mix" in d:
        other, share = d["mix"]
        frame = np.rint(frame * (1 - share) + one(other).astype(np.float32) * share).astype(np.uint8)
    if d.get("fade", 1.0) < 1.0:
        frame = np.rint(BLACK + (frame - BLACK) * d["fade"]).astype(np.uint8)
    return frame.tobytes()


def main() -> None:
    plan = json.loads((stage.WORK / "plan.json").read_text(encoding="utf-8"))
    first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(plan))
    frames = plan[first:last:STEP]
    out = stage.WORK / ("master.mp4" if STEP == 1 and len(frames) == len(plan) else "preview.mp4")
    encoder = subprocess.Popen(
        [stage.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{stage.W}x{stage.H}", "-r", str(stage.FPS / STEP), "-i", "-",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "libx264", "-preset", "fast", "-crf", "10" if STEP == 1 else "20", "-g", "120", "-colorspace", "bt709", "-color_range", "tv", str(out)],
        stdin=subprocess.PIPE)
    began = time.time()
    with Pool(WORKERS, initializer=prepare) as pool:
        for n, data in enumerate(pool.imap(render, frames, chunksize=2), 1):
            encoder.stdin.write(data)
            if n % 240 == 0:
                print(f"  {n}/{len(frames)}  {n / (time.time() - began):.1f} frames a second", flush=True)
    encoder.stdin.close()
    encoder.wait()
    print(out, f"{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()

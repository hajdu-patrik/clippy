"""From the master and the soundtrack to the page's files in docs/assets: python finalize.py.

Reads stills.json in the working folder: {"poster": seconds, "steps": {"paste": s, "progress": s, "clips": s, "edit": s},
"gif": [[from, to], ...]}; then run dev/site_versions.py so the page asks for the new files.
"""
import json
import subprocess

from PIL import Image

from stage import ROOT, WORK, ffmpeg

ASSETS = ROOT / "docs" / "assets"
MASTER, SOUND = str(WORK / "master.mp4"), str(WORK / "sound.wav")
SOUND_OUT = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac"]
BT709 = ["-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"]


def run(*args: str) -> None:
    subprocess.run([ffmpeg(), "-y", "-v", "error", *args], check=True)


def video(name: str, size: list[str], crf: str, sound_rate: str) -> None:
    run("-i", MASTER, "-i", SOUND, "-map", "0:v", "-map", "1:a", *size, "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-g", "120", *BT709, *SOUND_OUT, "-b:a", sound_rate, "-movflags", "+faststart", str(ASSETS / name))


def still(seconds: float) -> Image.Image:
    path = WORK / "still.png"
    run("-ss", f"{seconds:.3f}", "-i", MASTER, "-frames:v", "1", "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24", str(path))
    return Image.open(path).convert("RGB")


def main() -> None:
    stills = json.loads((WORK / "stills.json").read_text(encoding="utf-8"))
    video("demo.mp4", [], "20", "192k")
    video("demo-1080.mp4", ["-vf", "scale=1920:1080:flags=lanczos"], "21", "160k")
    poster = still(stills["poster"])
    poster.resize((1920, 1080), Image.LANCZOS).save(ASSETS / "demo-poster.jpg", quality=90, optimize=True, progressive=True)
    poster.resize((1280, 720), Image.LANCZOS).save(ASSETS / "demo-poster.webp", quality=84, method=6)
    for name, seconds in stills["steps"].items():
        image = still(seconds)
        for suffix, size, quality in (("-1920", (1920, 1080), 86), ("", (1280, 720), 86), ("-640", (640, 360), 84)):
            image.resize(size, Image.LANCZOS).save(ASSETS / f"step-{name}{suffix}.webp", quality=quality, method=6)
    shown = "+".join(f"between(t,{a},{b})" for a, b in stills["gif"])
    run("-i", MASTER, "-vf",
        f"select='{shown}',setpts=N/FRAME_RATE/TB/1.6,fps=10,scale=640:360:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", str(ASSETS / "demo.gif"))
    for name in ("demo.mp4", "demo-1080.mp4", "demo.gif", "demo-poster.jpg"):
        print(f"{name:16s} {(ASSETS / name).stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()

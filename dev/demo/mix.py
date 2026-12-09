"""Clip stretches for the cut, and the soundtrack.

python mix.py cut <name> <clip.mp4> <start-seconds> <seconds>   pictures in clips/<name>/ and the sound in clips/<name>.wav
python mix.py sound                                             sound.wav from sound.json (written by plan.py)
"""
import json
import subprocess
import sys
from pathlib import Path

from stage import FPS, WORK, ffmpeg

CLIPS = WORK / "clips"


def cut(name: str, clip: str, start: str, seconds: str) -> None:
    folder = CLIPS / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    take = [ffmpeg(), "-y", "-v", "error", "-ss", start, "-t", seconds, "-i", clip]
    subprocess.run([*take, "-vf", f"fps={FPS},scale=972:1728:flags=lanczos", "-start_number", "0", str(folder / "%05d.png")], check=True)
    subprocess.run([*take, "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(CLIPS / f"{name}.wav")], check=True)
    print(name, len(list(folder.glob("*.png"))), "frames")


def sound() -> None:
    notes = json.loads((WORK / "sound.json").read_text(encoding="utf-8"))
    seconds = notes["seconds"]
    args = [sys.executable, str(Path(__file__).with_name("audio.py")), str(WORK / "sound.wav"), f"{seconds:.3f}"]
    quiet: list[list[float]] = []
    for n, voice in enumerate(sorted(notes["voices"], key=lambda v: v["at"])):
        piece = CLIPS / f"voice{n}.wav"
        length = voice["frames"] / FPS
        subprocess.run([ffmpeg(), "-y", "-v", "error", "-t", f"{length:.3f}", "-i", str(CLIPS / f"{voice['clip']}.wav"), "-c:a", "pcm_s16le", str(piece)],
                       check=True)
        args.append(f"{piece}:{voice['at']:.3f}:{voice['gain']}")
        lo, hi = voice["at"] - 0.3, voice["at"] + length + 0.3
        if quiet and lo - quiet[-1][1] < 1.5:
            quiet[-1][1] = hi
        else:
            quiet.append([lo, hi])
    for lo, hi in quiet:
        args += ["--duck", f"{lo:.2f}-{hi:.2f}", "--quiet", f"{lo - 1:.2f}-{hi:.2f}"]
    subprocess.run([*args, "--drums", f"4.8-{seconds - 5.2:.2f}"], check=True)


if __name__ == "__main__":
    {"cut": cut, "sound": sound}[sys.argv[1]](*sys.argv[2:])

"""The demo's cut: python plan.py writes plan.json (one entry per frame) and sound.json (where the clips' voices go).

It reads the recorded segments and clips/picks.json: {"phone": [{"name", "frames"}...], "edited": {"name"}}, the clip
stretches cut with mix.py that play in the phone and in the edited clip's card.
"""
import json

import cv2
import numpy as np

from planlib import CLIPS, FULL, app, cam_around, cam_track, cap_in, cap_out, card, cross, fade, meta, overlay, resample, seconds_between
from stage import FPS, WORK

THREAD = cam_around(770, 330, 1.22)
timeline: list[tuple[str, float, float]] = []
voices: list[dict] = []


def scene_paste() -> tuple[list[dict], list[dict], list[dict]]:
    m = meta("paste")
    mark = m["marks"]
    composer = m["probes"]["composer"]
    close = cam_around(composer["x"] + composer["w"] / 2, composer["y"] + composer["h"] / 2 - 86, 1.5)
    start, sent, done = 46, mark["sent"], mark["done"]
    cams = cam_track([(start + 30, FULL), (mark["type"] - 8, close), (sent - 26, close), (sent + 2, cam_around(770, 420, 1.3))], sent + 3)
    typing = cap_in(app("paste", list(range(start, sent)), cams[start:sent], cap=("1", "Paste a video link", "YouTube, Twitch, Kick, TikTok, Instagram and more")))

    n = 360
    speed = round(seconds_between(m, sent, done) / (n / FPS))
    job_cams = cam_track([(0, cam_around(770, 420, 1.3)), (40, THREAD), (n - 1, THREAD)], n)
    job = cap_in(app("paste", resample(sent, done, n), job_cams, cap=("2", "It finds the best moments", "Download, voice, transcript, timing, picking, render"),
                     badge=f"{speed}× faster"))

    after = list(range(done, min(done + 150, len(m["frames"]))))
    arrived = cap_in(app("paste", after, cam_track([(0, THREAD), (50, FULL)], len(after)),
                         cap=("3", "Clips with captions and a post text", "Title, description, hashtags, covers")))
    return typing, job, arrived


def scene_clips() -> list[dict]:
    m = meta("clips")
    mark, probe = m["marks"], m["probes"]
    n = len(m["frames"]) - 44
    middle = (probe["first"]["x"] + probe["last"]["x"] + probe["last"]["w"]) / 2
    cards, texts = cam_around(middle, 330, 1.3), cam_around(middle, 300, 1.42)
    why = probe["why"]
    close = cam_around(probe["first"]["x"] + probe["first"]["w"] / 2 + 170, why["y"] + min(why["h"], 300) / 2 + 20, 1.6)
    cams = cam_track([(0, FULL), (36, cards), (mark["scroll"], cards), (mark["texts"], texts), (mark["why"] - 20, texts), (mark["why"] + 40, close),
                      (n - 1, close)], n)
    return app("clips", list(range(n)), cams, cap=("3", "Clips with captions and a post text", "Title, description, hashtags, covers"))


def scene_ready(picks: list[dict]) -> list[dict]:
    screen = meta("card-ready")["screen"]
    rect = [screen[key] * 3 for key in ("x", "y", "w", "h")]
    at = 58
    frames = card("card-ready", list(range(min(660, at + sum(pick["frames"] for pick in picks) + 16))))
    for j, pick in enumerate(picks):
        last = j == len(picks) - 1
        overlay(frames, str(CLIPS / pick["name"]), at, rect, 126, pick["frames"], fade_in=1 if j else 14, fade_out=16 if last else 1)
        voices.append({"clip": pick["name"], "scene": "ready", "frame": at, "frames": pick["frames"], "gain": 0.85})
        at += pick["frames"]
    return frames


def badge_rect(segment: str, frame: int, video: dict, scale: int) -> list[float]:
    """The wine version badge over a card's video, found by its colour in the captured frame (CSS px)."""
    image = cv2.imread(str(WORK / "seg" / segment / f"f{frame:05d}.png"))
    x0, y0 = int(video["x"] * scale), int(video["y"] * scale)
    area = image[y0:y0 + 34 * scale, x0:x0 + 64 * scale].astype(int)
    ys, xs = np.nonzero((abs(area[..., 2] - 158) < 26) & (abs(area[..., 1] - 29) < 26) & (abs(area[..., 0] - 62) < 30))
    if len(xs) < 50:
        return [video["x"] + 8, video["y"] + 8, 52, 22]
    return [float(video["x"] + xs.min() / scale - 0.5), float(video["y"] + ys.min() / scale - 0.5), float((xs.max() - xs.min()) / scale + 1),
            float((ys.max() - ys.min()) / scale + 1)]


def scene_edit(pick: dict) -> tuple[list[dict], list[dict], list[dict]]:
    m = meta("edit")
    mark, probe = m["marks"], m["probes"]
    composer, video = probe["composer"], probe["video"]
    sent, done, end = mark["sent"], mark["done"], len(m["frames"])
    close = cam_around(composer["x"] + composer["w"] / 2, composer["y"] + composer["h"] / 2 - 120, 1.45)
    cams = cam_track([(0, FULL), (mark["type"] - 6, close), (sent - 20, close), (sent + 2, THREAD)], sent + 3)
    cap = ("4", "Edit by asking", "Texts, captions, music, effects, format, cuts, undo")
    typing = cap_in(app("edit", list(range(10, sent)), cams[10:sent], cap=cap))

    n = 150
    speed = max(2, round(seconds_between(m, sent, done) / (n / FPS)))
    job = app("edit", resample(sent, done, n), [THREAD] * n, cap=cap, badge=f"{speed}× faster")

    first = done + 60
    shown = mark["show"] - first
    card_view = cam_around(video["x"] + video["w"] / 2 - 12, video["y"] + video["h"] / 2 + 30, 1.5)
    result = app("edit", list(range(first, end)), cam_track([(0, THREAD), (shown, THREAD), (shown + 80, card_view), (end - first - 1, card_view)], end - first),
                 cap=cap)
    play = shown + 84
    count = min(len(result) - play, len(list((CLIPS / pick["name"]).glob("*.png"))))
    overlay(result, str(CLIPS / pick["name"]), play, [video[key] for key in ("x", "y", "w", "h")], 15, count, fade_out=0,
            corners=(True, True, False, False), keep=[badge_rect("edit", end - 1, video, m["scale"])])
    voices.append({"clip": pick["name"], "scene": "edited", "frame": play, "frames": count, "gain": 0.7})
    return typing, job, result


def scene_tour() -> list[dict]:
    m = meta("tour")
    mark = m["marks"]
    n = len(m["frames"])
    kit = cam_around(790, 300, 1.24)
    cams = cam_track([(0, FULL), (mark["brand"] + 70, FULL), (mark["brand"] + 120, kit), (mark["calendar"] - 6, kit), (mark["calendar"] + 30, FULL),
                      (n - 1, FULL)], n)

    def part(lo: int, hi: int, speed: float, cap) -> list[dict]:
        frames = resample(lo, hi, round((hi - lo) / speed))
        return app("tour", frames, [cams[i] for i in frames], cap=cap)

    brand = cap_in(part(mark["brand"] + 10, mark["calendar"] + 36, 1.15, ("5", "Your look on every clip", "Brand kit: caption style, logo, intro and outro")))
    cap = ("6", "Plan and automate", "Calendar, daily picks, watched channels, campaigns, projects")
    rest = cross(cap_in(part(mark["calendar"] + 36, mark["results"], 1.25, cap)), part(mark["projects"], n, 1.25, cap), 8)
    return cap_out(brand, 10) + rest


def scene_phone() -> list[dict]:
    screen = meta("card-mobile")["screen"]
    frames = card("card-mobile", list(range(330)))
    overlay(frames, str(WORK / "seg" / "phone"), 50, [screen[key] * 3 for key in ("x", "y", "w", "h")], 120, len(meta("phone")["frames"]),
            fade_in=14, fade_out=0, prefix="f")
    return frames


def add(name: str, frames: list[dict], out: list[dict], mix: int = 24) -> list[dict]:
    start = len(out) - (min(mix, len(out), len(frames)) if out else 0)
    timeline.append((name, start / FPS, len(frames) / FPS))
    for voice in voices:
        if voice["scene"] == name and "at" not in voice:
            voice["at"] = (start + voice["frame"]) / FPS
    return cross(out, frames, mix) if out else frames


def main() -> None:
    picks = json.loads((CLIPS / "picks.json").read_text(encoding="utf-8"))
    out = add("title", card("card-title", list(range(156))), [])
    typing, job, arrived = scene_paste()
    out = add("paste", typing, out, 26)
    out = add("job", cap_out(job, 1), out, 10)
    out = add("arrive", arrived, out, 6)
    out = add("clips", cap_out(scene_clips()), out, 14)
    out = add("ready", scene_ready(picks["phone"]), out)
    typing, job, result = scene_edit(picks["edited"])
    out = add("ask", typing, out)
    out = add("edit", job, out, 8)
    out = add("edited", cap_out(result), out, 6)
    out = add("tour", cap_out(scene_tour()), out, 16)
    out = add("mobile", scene_phone(), out)
    out = add("end", card("card-end", list(range(240))), out)
    fade(out, head=12, tail=34)
    (WORK / "plan.json").write_text(json.dumps(out), encoding="utf-8")
    seconds = len(out) / FPS
    (WORK / "sound.json").write_text(json.dumps({"seconds": seconds, "voices": voices}), encoding="utf-8")
    print(f"{len(out)} frames, {seconds:.2f} s")
    for name, start, length in timeline:
        print(f"  {start:6.2f} s  {name:8s} {length:5.2f} s")


if __name__ == "__main__":
    main()

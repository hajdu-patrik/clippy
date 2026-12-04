"""Reactions over the whole video, read without the words: loud moments (a scream, an explosion, cheering), laughter,
applause and cheering heard in the sound, sudden action on screen, chat bursts of a stream replay and the parts
YouTube viewers replay most. They mark the peaks of gameplay and streams, where the best moment is often not
something said."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .tools import ffmpeg_path, json_cache, log, report, report_span

VERSION = 3
HOP = 0.5
RATE = 8000
BASELINE_SEC = 90.0
SILENT_DB = -50.0
LAUGH = re.compile(
    r"\b((h[aei]){2,}h?|lo+l|lmao|rofl|xd+|nevet(?:és\w*|ett\w*|ek|nek|ünk|ve|gél\w*)|röhög\w*|kacag\w*)\b"
    r"|\(laugh|\[laugh|laughs\b|laughter|\(nevet|\[nevet",
    re.I,
)
PEAK_LEVEL = 0.45
PEAK_GAP = 25.0
TAG_LEVEL = 0.35
CHAT_QUOTES = 3
KEY_SAMPLE_SEC, DENSE_KEYS = 30, 8
HEARD_FLOOR, HEARD_FULL = 0.1, 0.4
HEARD = (("laughter", "laughter"), ("applause", "applause"), ("cheer", "cheering"),
         ("shout", "shout"), ("gasp", "gasp"))
SPEECH_RATE_MIN_WORDS = 40
SPEECH_RATE_WINDOW = 3.0
PITCH_MIN_WORDS = 20
BANTER_WINDOW = 10.0
BANTER_SWITCHES = 3
REPLAY_BASELINE = 15
REPLAY_OPENING = 90.0
REPLAY_FLOOR, REPLAY_START, REPLAY_SPAN = 0.05, 2.0, 4.0
REPLAY_MERGE, REPLAY_BEATS, REPLAY_BEAT_SPREAD = 60.0, 8, 0.25
REPLAY_WEIGHT, REPLAY_TAPER = 0.8, 0.5


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """The local normal level around every point (a stream gets louder and quieter over hours)."""
    if len(values) == 0:
        return values
    half = max(1, window // 2)
    padded = np.pad(values, half, mode="reflect" if len(values) > half else "edge")
    step = max(1, window // 8)
    centres = np.arange(0, len(values), step)
    medians = np.array([np.median(padded[c:c + 2 * half + 1]) for c in centres])
    return np.interp(np.arange(len(values)), centres, medians)


def rises(values: np.ndarray, hop: float = HOP, floor: float = 3.0, start: float = 1.5, span: float = 2.5) -> np.ndarray:
    """0..1 for how far each point rises above its own surroundings (robust: median and median deviation)."""
    if len(values) == 0:
        return values
    base = rolling_median(values, int(BASELINE_SEC / hop))
    spread = max(floor, 1.4826 * float(np.median(np.abs(values - base))))
    return np.clip(((values - base) / spread - start) / span, 0.0, 1.0)


def loudness_db(path: Path, hop: float = HOP) -> np.ndarray:
    """RMS level in dBFS every `hop` seconds of a whole file, decoded as a stream (a long VOD never sits in memory)."""
    return audio_prosody(path, hop)[0]


def audio_prosody(path: Path, hop: float = HOP) -> tuple[np.ndarray, np.ndarray]:
    """(RMS dBFS, high-band vocal excitement ratio) every `hop` seconds in one streaming ffmpeg pass."""
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
           "-f", "s16le", "-"]
    block = int(RATE * hop)
    freqs = np.fft.rfftfreq(block, 1.0 / RATE)
    lo_mask = (freqs >= 80.0) & (freqs < 500.0)
    hi_mask = (freqs >= 500.0) & (freqs <= 3200.0)
    levels, excites, rest = [], [], b""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while chunk := proc.stdout.read(block * 2 * 240):
            data = rest + chunk
            usable = len(data) // (block * 2) * block * 2
            rest = data[usable:]
            samples = np.frombuffer(data[:usable], np.int16).astype(np.float32) / 32768.0
            frames = samples.reshape(-1, block)
            rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
            levels.append(20 * np.log10(rms + 1e-9))
            spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
            lo_e = spec[:, lo_mask].sum(axis=1) + 1e-12
            hi_e = spec[:, hi_mask].sum(axis=1) + 1e-12
            excites.append(10 * np.log10(hi_e / lo_e))
    if not levels:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(levels), np.concatenate(excites)


def speech_rate_rises(words: list[dict], length: int, hop: float = HOP) -> list[float]:
    """0..1 bursts where local speaking speed jumps above the speaker's own rolling baseline."""
    if len(words) < SPEECH_RATE_MIN_WORDS or length <= 0:
        return []
    starts = np.array([float(w["start"]) for w in words], dtype=float)
    idx = (starts / hop).astype(int)
    valid = (idx >= 0) & (idx < length)
    counts = np.bincount(idx[valid], minlength=length).astype(float)
    win = max(1, int(round(SPEECH_RATE_WINDOW / hop)))
    rate = np.convolve(counts, np.ones(win) / (win * hop), mode="same")
    spoken = rate > 0.5
    if not spoken.any():
        return []
    rised = rises(rate, hop, floor=0.8, start=1.8, span=2.5)
    rised[~spoken] = 0.0
    return np.round(rised, 3).tolist()


def banter_spans(sents: list[dict], window: float = BANTER_WINDOW,
                 min_switches: int = BANTER_SWITCHES) -> list[tuple[float, float]]:
    """Time ranges where speakers trade rapid back-and-forth lines (banter, jokes, heated exchange)."""
    switches = [b["start"] for a, b in zip(sents, sents[1:])
                if a.get("speaker") and b.get("speaker") and a["speaker"] != b["speaker"]]
    if len(switches) < min_switches:
        return []
    spans: list[tuple[float, float]] = []
    for i in range(len(switches) - min_switches + 1):
        if switches[i + min_switches - 1] - switches[i] <= window:
            a, b = switches[i] - 1.0, switches[i + min_switches - 1] + 2.0
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b))
            else:
                spans.append((max(0.0, a), b))
    return spans


def keyframe_motion(video: Path) -> list[tuple[float, float]]:
    """(time, change) between the video's keyframes, tiny and grey: only the keyframes are decoded, so a long VOD
    takes seconds. A sudden change is a cut, a flash, an explosion or a fast turn."""
    w, h = 64, 36

    def run(*limit: str) -> subprocess.CompletedProcess:
        return subprocess.run([ffmpeg_path(), "-hide_banner", "-skip_frame", "nokey", *limit, "-i", str(video), "-an",
                               "-vf", f"scale={w}:{h},format=gray,showinfo", "-fps_mode", "vfr", "-f", "rawvideo", "-"],
                              capture_output=True)

    sample = len(re.findall(rb"pts_time:", run("-t", str(KEY_SAMPLE_SEC)).stderr))
    if sample > KEY_SAMPLE_SEC * DENSE_KEYS:
        log("[hook] motion skipped: this video has a keyframe in nearly every frame (too slow to read)")
        return []
    proc = run()
    times = [float(m) for m in re.findall(rb"pts_time:([\d.]+)", proc.stderr)]
    frames = np.frombuffer(proc.stdout, np.uint8)
    count = min(len(times), len(frames) // (w * h))
    if count < 3:
        return []
    frames = frames[:count * w * h].reshape(count, h, w).astype(np.float32)
    change = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    return list(zip(times[1:count], change.tolist()))


def chat_messages(path: Path) -> list[tuple[float, str]]:
    """(seconds, text) of a YouTube live chat replay as yt-dlp saves it (one JSON action per line); what was written
    before the stream began (offset 0) is left out."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            action = json.loads(line)
            replay = action["replayChatItemAction"]
            offset = int(replay["videoOffsetTimeMsec"]) / 1000.0
        except (ValueError, KeyError, TypeError):
            continue
        if offset <= 0:
            continue
        for item in replay.get("actions") or []:
            renderer = ((item.get("addChatItemAction") or {}).get("item") or {}).get("liveChatTextMessageRenderer")
            if not renderer:
                continue
            runs = (renderer.get("message") or {}).get("runs") or []
            text = "".join(r.get("text") or ((r.get("emoji") or {}).get("shortcuts") or [""])[0] for r in runs)
            out.append((offset, " ".join(text.split())[:80]))
    return out


def curve(points: list[tuple[float, float]], length: int, hop: float = HOP) -> np.ndarray:
    """Point values spread onto the hop grid (the highest value in each hop)."""
    grid = np.zeros(length)
    for t, value in points:
        i = int(t / hop)
        if 0 <= i < length:
            grid[i] = max(grid[i], value)
    return grid


def replays(heatmap: list[dict], chapters: list[dict] = (), duration: float = 0.0) -> list[tuple[float, float, float]]:
    """(start, end, 0..1) of YouTube's Most Replayed parts, each against the video's own curve around it. The opening
    (everyone watches it) never counts, a lone spike where a chapter starts is a jump to it, and spikes on an even
    beat are where the ads break in, so the curve is dropped then."""
    keys = ("start_time", "end_time", "value")
    spans = [tuple(float(h[k]) for k in keys) for h in heatmap or []
             if isinstance(h, dict) and all(isinstance(h.get(k), (int, float)) for k in keys)]
    if len(spans) < REPLAY_BASELINE:
        return []
    values = np.array([v for _, _, v in spans])
    starts = [float(c["start_time"]) for c in chapters or [] if isinstance(c, dict)
              and isinstance(c.get("start_time"), (int, float)) and c["start_time"] > 0]
    for i in range(1, len(spans) - 1):
        if any(spans[i][0] <= t < spans[i][1] for t in starts):
            values[i] = min(values[i], 0.5 * (values[i - 1] + values[i + 1]))
    opening = min(REPLAY_OPENING, 0.05 * (duration or spans[-1][1]))
    values[np.array([a < opening for a, _, _ in spans])] = 0.0
    base = rolling_median(values, REPLAY_BASELINE)
    spread = max(REPLAY_FLOOR, 1.4826 * float(np.median(np.abs(values - base))))
    score = np.clip(((values - base) / spread - REPLAY_START) / REPLAY_SPAN, 0.0, 1.0)
    if _on_a_beat([a for (a, _, _), x in zip(spans, score) if x >= TAG_LEVEL]):
        return []
    return [(a, b, round(float(x), 3)) for (a, b, _), x in zip(spans, score) if x > 0]


def _on_a_beat(times: list[float]) -> bool:
    """Many spikes about evenly apart (YouTube's automatic mid-roll ads), not moments people come back to."""
    gaps = np.diff([t for i, t in enumerate(times) if i == 0 or t - times[i - 1] > REPLAY_MERGE])
    if len(gaps) < REPLAY_BEATS - 1:
        return False
    middle = float(np.median(gaps))
    return float(np.median(np.abs(gaps - middle))) < REPLAY_BEAT_SPREAD * middle


@dataclass(frozen=True)
class Peak:
    time: float
    strength: float
    kinds: tuple[str, ...]


@dataclass
class Signals:
    hop: float = HOP
    loud: list[float] = field(default_factory=list)
    motion: list[float] = field(default_factory=list)
    chat: list[float] = field(default_factory=list)
    chat_rate: list[float] = field(default_factory=list)
    laughs: list[float] = field(default_factory=list)
    laughter: list[float] = field(default_factory=list)
    applause: list[float] = field(default_factory=list)
    cheer: list[float] = field(default_factory=list)
    shout: list[float] = field(default_factory=list)
    gasp: list[float] = field(default_factory=list)
    fast: list[float] = field(default_factory=list)
    pitch: list[float] = field(default_factory=list)
    music: list[float] = field(default_factory=list)
    chat_lines: list[tuple[float, str]] = field(default_factory=list)
    replayed: list[float] = field(default_factory=list)

    @property
    def length(self) -> int:
        return max(len(self.loud), len(self.motion), len(self.chat), len(self.laughter), len(self.applause),
                   len(self.cheer), len(self.shout), len(self.gasp), len(self.fast), len(self.pitch),
                   len(self.replayed))

    def _arr(self, name: str) -> np.ndarray:
        values = np.zeros(self.length)
        got = np.asarray(getattr(self, name), dtype=float)
        values[:len(got)] = got
        return values

    def strength(self) -> np.ndarray:
        """How much happens at each hop, 0..1: the strongest reaction, a bit more when several come together."""
        loud, motion, chat = self._arr("loud"), self._arr("motion"), self._arr("chat")
        laugh = np.maximum(curve([(t, 1.0) for t in self.laughs], self.length, self.hop), self._arr("laughter"))
        crowd = np.maximum(self._arr("applause"), self._arr("cheer"))
        vocal = np.maximum(0.85 * self._arr("shout"), 0.65 * self._arr("gasp"))
        prosody = np.maximum(0.5 * self._arr("fast"), 0.55 * self._arr("pitch"))
        parts = np.vstack([loud, 0.6 * motion, chat, 0.75 * laugh, 0.8 * crowd, vocal, prosody,
                           REPLAY_WEIGHT * self._arr("replayed")])
        top = parts.max(axis=0)
        together = (parts > TAG_LEVEL).sum(axis=0)
        return np.clip(top + 0.12 * np.maximum(0, together - 1), 0.0, 1.0)

    def peaks(self, limit: int = 30, gap: float = PEAK_GAP) -> list[Peak]:
        """The strongest moments, at least `gap` seconds apart, strongest first."""
        if not self.length:
            return []
        smooth = np.convolve(self.strength(), np.array([0.25, 0.5, 0.25]), mode="same")
        out: list[Peak] = []
        for i in np.argsort(-smooth):
            if smooth[i] < PEAK_LEVEL or len(out) >= limit:
                break
            t = float(i * self.hop)
            if all(abs(t - p.time) >= gap for p in out):
                out.append(Peak(t, round(float(smooth[i]), 3), self.kinds(t - 2.0, t + 2.0)))
        return out

    def kinds(self, start: float, end: float) -> tuple[str, ...]:
        a, b = max(0, int(start / self.hop)), max(1, int(end / self.hop) + 1)
        found = []
        for name, values in (("loud", self.loud), ("action", self.motion), ("chat", self.chat),
                             ("replayed", self.replayed), ("fast", self.fast), ("excited", self.pitch)):
            if values and max(values[a:b] or [0.0]) >= TAG_LEVEL:
                found.append(name)
        for name, kind in HEARD:
            values = getattr(self, name)
            said = name == "laughter" and any(start <= t <= end for t in self.laughs)
            if said or (values and max(values[a:b] or [0.0]) >= TAG_LEVEL):
                found.append(kind)
        return tuple(found)

    def has(self, kind: str) -> bool:
        """Whether this video has a reaction of this kind anywhere."""
        values = {"loud": self.loud, "action": self.motion, "chat": self.chat, "replayed": self.replayed,
                  "shout": self.shout, "gasp": self.gasp, "fast": self.fast, "excited": self.pitch,
                  "music": self.music}[kind]
        return max(values or [0.0]) >= TAG_LEVEL

    def tags(self, start: float, end: float) -> str:
        """Short marks for one transcript line: "loud, chat x4"."""
        out = []
        for kind in self.kinds(start, end):
            if kind == "chat":
                a, b = max(0, int(start / self.hop)), int(end / self.hop) + 1
                rate = max(self.chat_rate[a:b] or [1.0])
                out.append(f"chat x{max(2, round(rate))}")
            else:
                out.append(kind)
        return ", ".join(out)

    def describe(self, start: float, end: float) -> str:
        """For the editor comparing clips: the reactions in a span and what the chat wrote then."""
        marks = self.tags(start, end)
        said = Counter(text for t, text in self.chat_lines if start <= t <= end + 5 and 0 < len(text) <= 40)
        quotes = ", ".join(f'"{text}"' for text, _ in said.most_common(CHAT_QUOTES))
        return "; ".join(x for x in (marks, f"chat wrote {quotes}" if quotes else "") if x)

    def to_json(self) -> dict:
        data = asdict(self)
        data["chat_lines"] = [list(x) for x in self.chat_lines]
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Signals":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        known["chat_lines"] = [tuple(x) for x in known.get("chat_lines") or []]
        return cls(**known)


def heard_levels(heard, length: int, hop: float = HOP) -> dict[str, list[float]]:
    """The sound event model's frames on the hop grid, 0..1: nothing below HEARD_FLOOR, sure from HEARD_FULL."""
    out = {}
    pairs = (("laughter", heard.laugh), ("applause", heard.applause), ("cheer", heard.cheer),
             ("shout", getattr(heard, "shout", ())), ("gasp", getattr(heard, "gasp", ())),
             ("music", getattr(heard, "music", ())))
    for name, values in pairs:
        arr = np.asarray(values, dtype=float)
        if not len(arr):
            out[name] = []
            continue
        level = np.clip((arr - HEARD_FLOOR) / (HEARD_FULL - HEARD_FLOOR), 0.0, 1.0)
        grid = curve(list(zip(np.asarray(heard.times).tolist(), level.tolist())), length, hop)
        out[name] = np.round(grid, 3).tolist()
    return out


def _hear(out: Signals, heard: tuple[Path, ...], length: int, hop: float) -> int:
    from . import audio_events

    listened = []
    try:
        for i, path in enumerate(heard):
            with report_span(0.15 + 0.35 * i / len(heard), 0.15 + 0.35 * (i + 1) / len(heard)):
                listened.append(audio_events.listen(path))
    except (OSError, RuntimeError, ValueError) as exc:
        log(f"[hook] sound events skipped ({type(exc).__name__}: {str(exc)[:120]})")
        return length
    found = audio_events.loudest(listened)
    if not length and len(found.times):
        length = int(found.times[-1] / hop) + 1
    for name, values in heard_levels(found, length, hop).items():
        setattr(out, name, values)
    return length


def build(sound: Path | None, words: list[dict], video: Path | None = None, chat: Path | None = None,
          hop: float = HOP, heard: tuple[Path, ...] = ()) -> Signals:
    """Every reaction this video has: the sound always, the picture and the chat when they are there, and the
    laughter, applause and cheering in `heard` (the voice and the music/noise stems, else the whole mix) when the sound
    event model is here."""
    out = Signals(hop=hop, laughs=[w["start"] for w in words if LAUGH.search(w.get("word") or "")])
    if sound is not None:
        report(0.1)
        db, excite = audio_prosody(sound, hop)
        loud = rises(db, hop)
        loud[db < SILENT_DB] = 0.0
        out.loud = np.round(loud, 3).tolist()
        if len(words) >= PITCH_MIN_WORDS and len(excite):
            pitch = rises(excite, hop, floor=2.5, start=2.0, span=2.5)
            pitch[db < SILENT_DB + 12.0] = 0.0
            out.pitch = np.round(pitch, 3).tolist()
    length = len(out.loud)
    if words:
        length = max(length, int(max(w["end"] for w in words) / hop) + 1)
        out.fast = speech_rate_rises(words, length, hop)
    if heard:
        length = _hear(out, heard, length, hop)
    if video is not None:
        report(0.5)
        moves = keyframe_motion(video)
        if len(moves) > 1:
            times, change = map(np.asarray, zip(*moves))
            length = length or int(times[-1] / hop) + 1
            filled = np.interp(np.arange(length) * hop, times, change)
            out.motion = np.round(rises(filled, hop, floor=1.0, start=2.0), 3).tolist()
    if chat is not None and chat.is_file():
        report(0.8)
        lines = chat_messages(chat)
        if lines:
            length = length or int(max(t for t, _ in lines) / hop) + 1
            index = (np.array([t for t, _ in lines]) / hop).astype(int)
            counts = np.bincount(index[(index >= 0) & (index < length)], minlength=length).astype(float)
            counts = np.convolve(counts, np.ones(max(1, int(5.0 / hop))), mode="same")
            base = np.maximum(rolling_median(counts, int(300 / hop)), 1.0)
            out.chat_rate = np.round(counts / base, 2).tolist()
            out.chat = np.round(np.clip((counts / base - 2.0) / 3.0, 0.0, 1.0), 3).tolist()
            out.chat_lines = lines
    report(1.0)
    return out


def replay_curve(spans: list[tuple[float, float, float]], length: int, hop: float = HOP) -> list[float]:
    """The replayed parts on the hop grid, highest in the middle of each part, so a peak lands there."""
    if not spans:
        return []
    grid = np.zeros(max(length, int(max(b for _, b, _ in spans) / hop) + 1))
    for a, b, value in spans:
        i0, i1 = int(a / hop), min(len(grid), int(b / hop) + 1)
        middle, half = 0.5 * (a + b), max(hop, 0.5 * (b - a))
        t = np.arange(i0, i1) * hop
        grid[i0:i1] = np.maximum(grid[i0:i1], value * (1.0 - REPLAY_TAPER * np.abs(t - middle) / half))
    return np.round(grid, 3).tolist()


def cached(path: Path, make, replayed: list[tuple[float, float, float]] = ()) -> Signals:
    """The reactions stored at `path` (else built there), with the replayed parts laid on: those come with every
    reading of the page, so they stay fresh and never sit in the cache."""
    signals, made = json_cache(path, make, Signals.from_json, Signals.to_json)
    signals.replayed = replay_curve(list(replayed), signals.length, signals.hop)
    if replayed:
        log(f"[hook] most replayed: {sum(x >= TAG_LEVEL for _, _, x in replayed)} parts stand out")
    if not made:
        return signals
    strongest = "; ".join(f"{p.time:.0f} s {'+'.join(p.kinds)}" for p in signals.peaks(5))
    log(f"[hook] reactions: {len(signals.peaks())} peaks" + (f", strongest: {strongest}" if strongest else ""))
    return signals

"""The demo's soundtrack, synthesized: python audio.py <out.wav> <seconds> [voice.wav:start:gain ...] [--duck a-b] [--quiet a-b] [--drums a-b]."""
import sys
import wave

import numpy as np

SR = 48000
BPM = 96
BEAT = 60 / BPM
BAR = BEAT * 4
CHORDS = [("A2", ["A3", "C4", "E4", "G4"]), ("F2", ["F3", "A3", "C4", "E4"]), ("C3", ["G3", "C4", "E4", "G4"]), ("G2", ["G3", "B3", "D4", "F#4"])]
NOTES = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def hz(name: str) -> float:
    return 440.0 * 2 ** ((NOTES[name[:-1]] + 12 * (int(name[-1]) - 4) - 9) / 12)


def tone(freq: float, seconds: float, harmonics: int, tilt: float, detune: float = 0.0) -> np.ndarray:
    """Band-limited saw-like tone: harmonics with a 1/n**tilt roll-off, two voices slightly apart."""
    t = np.arange(int(seconds * SR)) / SR
    out = np.zeros_like(t)
    for f in (freq * (1 - detune), freq * (1 + detune)):
        for n in range(1, harmonics + 1):
            if f * n > 9000:
                break
            out += np.sin(2 * np.pi * f * n * t + n * 0.7) / n ** tilt
    return out / 2


def env(n: int, attack: float, release: float, sustain: float = 1.0) -> np.ndarray:
    e = np.full(n, sustain)
    a, r = min(n, int(attack * SR)), min(n, int(release * SR))
    if a:
        e[:a] = np.linspace(0, sustain, a)
    if r:
        e[-r:] *= np.linspace(1, 0, r) ** 1.5
    return e


def put(mix: np.ndarray, sig: np.ndarray, at: float, gain: float = 1.0, pan: float = 0.0) -> None:
    i = int(at * SR)
    if i >= mix.shape[0]:
        return
    sig = sig[: mix.shape[0] - i]
    mix[i:i + len(sig), 0] += sig * gain * (1 - max(0, pan))
    mix[i:i + len(sig), 1] += sig * gain * (1 + min(0, pan))


def pluck(freq: float, seconds: float = 0.9) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    body = sum(np.sin(2 * np.pi * freq * n * t) * np.exp(-t * (5 + 3.2 * n)) / n for n in (1, 2, 3, 4))
    return body * np.minimum(1, t * 400)


def kick() -> np.ndarray:
    t = np.arange(int(0.34 * SR)) / SR
    f = 46 + 95 * np.exp(-t * 34)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11) * np.minimum(1, t * 900)


def noise_hit(seconds: float, decay: float, low: float, high: float, seed: int) -> np.ndarray:
    n = int(seconds * SR)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec *= np.exp(-((np.log(np.maximum(f, 1)) - np.log(np.sqrt(low * high))) / np.log(np.sqrt(high / low))) ** 2)
    sig = np.fft.irfft(spec, n)
    t = np.arange(n) / SR
    return sig / np.max(np.abs(sig)) * np.exp(-t * decay)


def music(seconds: float, sections: dict) -> np.ndarray:
    total = int((seconds + 4) * SR)
    mix = np.zeros((total, 2))
    bars = int(seconds / BAR) + 1
    hat, snare, k = noise_hit(0.09, 70, 6000, 12000, 1), noise_hit(0.22, 22, 900, 5000, 2), kick()
    drums_from, drums_to = sections["drums"]
    quiet = sections.get("quiet", [])
    for b in range(bars):
        t0 = b * BAR
        if t0 >= seconds:
            break
        root, notes = CHORDS[b % 4]
        last = t0 + BAR >= seconds - 0.01
        length = BAR * (2.2 if last else 1.04)
        pad = sum(tone(hz(n), length, 7, 1.7, 0.0035) for n in notes) / len(notes)
        put(mix, pad * env(len(pad), 0.5, 0.9 if not last else 3.5), t0, 0.26)
        put(mix, tone(hz(notes[1]) * 2, length, 3, 2.2, 0.006) * env(int(length * SR), 0.9, 1.2), t0, 0.07, 0.4)
        thin = any(a <= t0 < z for a, z in quiet)
        on = drums_from <= t0 < drums_to
        bass_pattern = [0, 1.5, 2, 3.5] if on and not thin else [0, 2]
        for beat in bass_pattern:
            dur = BEAT * (0.9 if beat % 1 == 0 else 0.45)
            bass = tone(hz(root), dur, 3, 2.4) * env(int(dur * SR), 0.008, 0.12)
            put(mix, np.tanh(bass * 1.6), t0 + beat * BEAT, 0.34)
        arp = [0, 1, 2, 3, 2, 1, 2, 3] if b % 2 == 0 else [0, 2, 1, 3, 2, 3, 1, 2]
        for step, idx in enumerate(arp):
            if last and step > 0:
                break
            if b == 0 and step < 2:
                continue
            at = t0 + step * BEAT / 2
            p = pluck(hz(notes[idx]) * 2)
            gain = 0.20 if not thin else 0.12
            put(mix, p, at, gain, -0.35 if step % 2 else 0.35)
            put(mix, p, at + BEAT * 0.75, gain * 0.32, 0.5 if step % 2 else -0.5)
            put(mix, p, at + BEAT * 1.5, gain * 0.12, -0.5 if step % 2 else 0.5)
        if on and not last:
            for beat in range(4):
                if not thin or beat in (0, 2):
                    put(mix, k, t0 + beat * BEAT, 0.5 if not thin else 0.3)
                if beat in (1, 3) and not thin:
                    put(mix, snare, t0 + beat * BEAT, 0.16, 0.1)
                put(mix, hat, t0 + (beat + 0.5) * BEAT, 0.07 if not thin else 0.04, -0.25)
                if not thin and b % 2 == 1 and beat == 3:
                    put(mix, hat, t0 + (beat + 0.75) * BEAT, 0.05, 0.25)
    return mix[: int(seconds * SR)]


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
        return data.reshape(-1, w.getnchannels())


def main() -> None:
    out, seconds = sys.argv[1], float(sys.argv[2])
    voices, ducks, drums, quiet = [], [], [5.0, seconds - 5.5], []
    args = sys.argv[3:]
    while args:
        a = args.pop(0)
        if a == "--duck":
            lo, hi = args.pop(0).split("-")
            ducks.append((float(lo), float(hi)))
        elif a == "--drums":
            lo, hi = args.pop(0).split("-")
            drums = [float(lo), float(hi)]
        elif a == "--quiet":
            lo, hi = args.pop(0).split("-")
            quiet.append((float(lo), float(hi)))
        else:
            path, start, gain = a.rsplit(":", 2)
            voices.append((path, float(start), float(gain)))
    mix = music(seconds, {"drums": drums, "quiet": quiet})
    mix /= np.max(np.abs(mix))
    t = np.arange(mix.shape[0]) / SR
    level = np.ones_like(t)
    for lo, hi in ducks:
        ramp = 0.45
        level = np.minimum(level, 1 - 0.74 * np.clip(np.minimum((t - lo) / ramp, (hi - t) / ramp), 0, 1))
    fade = np.clip(t / 0.6, 0, 1) * np.clip((seconds - t) / 2.6, 0, 1) ** 1.3
    mix = mix * (level * fade)[:, None] * 0.5
    for path, start, gain in voices:
        v = read_wav(path)
        if v.shape[1] == 1:
            v = np.repeat(v, 2, axis=1)
        e = env(len(v), 0.12, 0.25)
        i = int(start * SR)
        v = (v * e[:, None] * gain)[: mix.shape[0] - i]
        mix[i:i + len(v)] += v
    mix = np.tanh(mix * 1.15) / np.tanh(1.15) * 0.89
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())
    print(out, round(seconds, 2), "s, peak", round(float(np.max(np.abs(mix))), 3))


if __name__ == "__main__":
    main()

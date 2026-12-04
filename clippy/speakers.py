"""Who speaks when, from the voice alone: every sentence gets a voice print and the prints are grouped into speakers.
The prints are WeSpeaker embeddings (voiceprint.py, on the CPU); without that optional model they are the average
spectrum shape of the sentence, as MFCCs. It only labels the speakers when the voices clearly differ (a podcast host
and a guest), otherwise it says nothing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import voiceprint
from .tools import ffmpeg_path, json_cache, log

RATE = 16000
FFT = 512
HOP = 256
BANDS = 26
COEFFS = 13
MIN_SENTENCE = 1.0
MAX_SPEAKERS = 4
MIN_SILHOUETTE = 0.18
MIN_SHARE = 0.08
SAMPLE = 700
LABELS = "ABCD"
VOICED_DB = 30.0
MIN_VOICE = 0.6
ANCHOR = 1.5
MIN_ANCHORS = 12
STOP = 1.0
MIN_VOICE_SHARE = 0.05
MIN_COSINE_SILHOUETTE = 0.3
WEIGHT_CAP = 4.0
SWITCH = 0.4


def mel_filters(rate: int = RATE, fft: int = FFT, bands: int = BANDS) -> np.ndarray:
    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    def hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    points = hz(np.linspace(mel(80), mel(rate / 2 * 0.9), bands + 2))
    bins = np.floor((fft + 1) * points / rate).astype(int)
    out = np.zeros((bands, fft // 2 + 1))
    for b in range(bands):
        lo, mid, hi = bins[b], bins[b + 1], max(bins[b + 2], bins[b + 1] + 1)
        out[b, lo:mid] = np.linspace(0, 1, max(1, mid - lo), endpoint=False)
        out[b, mid:hi] = np.linspace(1, 0, max(1, hi - mid), endpoint=False)
    return out


def dct_matrix(n: int = BANDS, k: int = COEFFS) -> np.ndarray:
    i = np.arange(n)
    return np.array([np.cos(np.pi * q * (2 * i + 1) / (2 * n)) for q in range(1, k + 1)])


def frame_prints(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(times, MFCCs) of the voiced frames of a whole file, decoded as a stream."""
    window, filters, dct = np.hanning(FFT), mel_filters(), dct_matrix()
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
           "-f", "s16le", "-"]
    times, prints, offset, rest, odd = [], [], 0, np.zeros(0, np.float32), b""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while chunk := proc.stdout.read(RATE * 2 * 30):
            data = odd + chunk
            odd = data[len(data) // 2 * 2:]
            audio = np.concatenate([rest, np.frombuffer(data[:len(data) // 2 * 2], np.int16) / 32768.0])
            count = max(0, (len(audio) - FFT) // HOP + 1)
            if count:
                idx = np.arange(FFT)[None, :] + HOP * np.arange(count)[:, None]
                frames = audio[idx] * window
                power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
                energy = 10 * np.log10(power.sum(axis=1) + 1e-10)
                voiced = energy > np.percentile(energy, 95) - VOICED_DB
                logmel = np.log(power[voiced] @ filters.T + 1e-10)
                prints.append(logmel @ dct.T)
                times.append((offset + HOP * np.arange(count)[voiced] + FFT / 2) / RATE)
                offset += HOP * count
                rest = audio[HOP * count:]
            else:
                rest = audio
    if not prints:
        return np.zeros(0), np.zeros((0, COEFFS))
    return np.concatenate(times), np.concatenate(prints)


def sentence_prints(times: np.ndarray, prints: np.ndarray, sentences: list[dict]) -> tuple[list[int], np.ndarray]:
    """The mean and spread of the voice print over each long enough sentence."""
    keep, rows = [], []
    for i, s in enumerate(sentences):
        if s["end"] - s["start"] < MIN_SENTENCE:
            continue
        a, b = np.searchsorted(times, s["start"]), np.searchsorted(times, s["end"])
        if b - a < 20:
            continue
        part = prints[a:b]
        keep.append(i)
        rows.append(np.concatenate([part.mean(axis=0), part.std(axis=0)]))
    return keep, np.array(rows)


def kmeans(x: np.ndarray, k: int, rounds: int = 30, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.min([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(x))])
    centres = np.array(centres)
    labels = np.zeros(len(x), int)
    for _ in range(rounds):
        labels = np.argmin(((x[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
        moved = np.array([x[labels == j].mean(axis=0) if np.any(labels == j) else centres[j] for j in range(k)])
        if np.allclose(moved, centres):
            break
        centres = moved
    return labels


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    d = np.sqrt(((x[:, None, :] - x[None]) ** 2).sum(axis=2))
    scores = []
    for i in range(len(x)):
        own = labels == labels[i]
        if own.sum() < 2:
            scores.append(0.0)
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, labels == j].mean() for j in set(labels.tolist()) if j != labels[i])
        scores.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(scores))


def label(features: np.ndarray) -> list[int] | None:
    """Speaker numbers per row, or None when the voices do not clearly form two or more groups."""
    if len(features) < 12:
        return None
    x = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)
    sample = x if len(x) <= SAMPLE else x[np.linspace(0, len(x) - 1, SAMPLE).astype(int)]
    best, best_score = None, MIN_SILHOUETTE
    for k in range(2, MAX_SPEAKERS + 1):
        labels = kmeans(sample, k)
        shares = np.bincount(labels, minlength=k) / len(labels)
        if shares.min() < MIN_SHARE:
            continue
        score = silhouette(sample, labels)
        if score > best_score:
            best, best_score = k, score
    if best is None:
        return None
    labels = kmeans(x, best)
    order = {old: new for new, old in enumerate(dict.fromkeys(labels.tolist()))}
    return [order[v] for v in labels.tolist()]


def agglomerate(distance: np.ndarray, stop: float) -> np.ndarray:
    """Average-linkage clusters of a distance matrix, merged until the nearest two are `stop` or more apart."""
    n = len(distance)
    d = distance.astype(np.float64)
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    labels = np.arange(n)
    while True:
        i, j = divmod(int(np.argmin(d)), n)
        if d[i, j] >= stop:
            break
        merged = (d[i] * size[i] + d[j] * size[j]) / (size[i] + size[j])
        d[i, :], d[:, i] = merged, merged
        d[i, i] = np.inf
        d[j, :], d[:, j] = np.inf, np.inf
        size[i] += size[j]
        labels[labels == j] = i
    return labels


def centred(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    x = x - mean
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def cosine_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    d = 1 - x @ x.T
    scores = []
    for i in range(len(x)):
        own = labels == labels[i]
        if own.sum() < 2 or len(set(labels.tolist())) < 2:
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, labels == j].mean() for j in set(labels.tolist()) if j != labels[i])
        scores.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(scores)) if scores else 0.0


def cluster_voices(embeddings: np.ndarray, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(unit centres of 2 to MAX_SPEAKERS voices, the mean embedding they are measured from) among the sentence
    embeddings (rows of NaN are sentences too short to embed), or None when the voices do not clearly form groups."""
    firm = ~np.isnan(embeddings[:, 0]) & (seconds >= ANCHOR)
    if firm.sum() < MIN_ANCHORS:
        return None
    mean = embeddings[firm].mean(axis=0)
    rows = np.flatnonzero(firm)
    if len(rows) > SAMPLE:
        rows = rows[np.linspace(0, len(rows) - 1, SAMPLE).astype(int)]
    x = centred(embeddings[rows], mean)
    groups = agglomerate(1 - x @ x.T, STOP)
    weight = np.minimum(seconds[rows], WEIGHT_CAP)
    kinds = np.unique(groups)
    share = np.array([weight[groups == k].sum() for k in kinds]) / weight.sum()
    big = np.argsort(-share)[:MAX_SPEAKERS]
    keep = kinds[big][share[big] >= MIN_VOICE_SHARE]
    if len(keep) < 2:
        return None
    centres = np.array([x[groups == k].mean(axis=0) for k in keep])
    for _ in range(3):
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        near = np.argmax(x @ centres.T, axis=1)
        centres = np.array([x[near == k].sum(axis=0) if np.any(near == k) else centres[k] for k in range(len(keep))])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    near = np.argmax(x @ centres.T, axis=1)
    if len(set(near.tolist())) < 2 or cosine_silhouette(x, near) < MIN_COSINE_SILHOUETTE:
        return None
    return centres, mean


def smooth(scores: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """The best voice per sentence by Viterbi: a sentence's scores (cosine to each voice) count for its length up to
    WEIGHT_CAP seconds, every change of speaker costs SWITCH, so a lone unsure sentence takes its neighbours' voice."""
    n, k = scores.shape
    gain = np.nan_to_num(scores) * (np.minimum(seconds, WEIGHT_CAP) / WEIGHT_CAP * 2)[:, None]
    best = gain[0].copy()
    back = np.zeros((n, k), int)
    for i in range(1, n):
        stay = best[:, None] - SWITCH * (1 - np.eye(k))
        back[i] = np.argmax(stay, axis=0)
        best = stay[back[i], np.arange(k)] + gain[i]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(best))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def turns_of(embeddings: np.ndarray, seconds: np.ndarray) -> list[str]:
    """A letter per sentence from the sentence embeddings; all empty when there is one voice."""
    found = cluster_voices(embeddings, seconds)
    if found is None:
        return [""] * len(embeddings)
    centres, mean = found
    scores = np.full((len(embeddings), len(centres)), np.nan)
    have = ~np.isnan(embeddings[:, 0])
    scores[have] = centred(embeddings[have], mean) @ centres.T
    path = smooth(scores, seconds)
    order = {old: new for new, old in enumerate(dict.fromkeys(path.tolist()))}
    return [LABELS[order[v]] for v in path.tolist()]


def _pure_embed(samples: np.ndarray, duration: float) -> np.ndarray | None:
    """One clean speaker embedding: if a long sentence (> 6 s) merges two different voices, keep the louder half
    instead of blending both voices into a noisy midpoint."""
    if duration > 6.0 and len(samples) >= 2 * voiceprint.MIN_SAMPLES:
        mid = len(samples) // 2
        left, right = samples[:mid], samples[mid:]
        el, er = voiceprint.embed(left), voiceprint.embed(right)
        if el is not None and er is not None and float(el @ er) < 0.45:
            return el if float(np.mean(left ** 2)) >= float(np.mean(right ** 2)) else er
    return voiceprint.embed(samples)


def voice_turns(path: Path, sentences: list[dict]) -> list[str]:
    """The embedding way: one voice print per sentence of MIN_VOICE seconds or more."""
    seconds = np.array([s["end"] - s["start"] for s in sentences], float)
    embeddings = np.full((len(sentences), voiceprint.DIM), np.nan, np.float32)
    for i, samples in voiceprint.stream(path, [(s["start"], s["end"]) for s in sentences]):
        if seconds[i] >= MIN_VOICE:
            found = _pure_embed(samples, float(seconds[i]))
            if found is not None:
                embeddings[i] = found
    return turns_of(embeddings, seconds)


def speaker_turns(path: Path, sentences: list[dict]) -> list[str]:
    """A speaker letter per sentence; all empty when the voices do not clearly differ (one voice). By the voice
    model when it is available, else by the MFCC prints."""
    if voiceprint.ready():
        try:
            return voice_turns(path, sentences)
        except Exception as exc:
            log(f"[hook] voice model failed ({type(exc).__name__}: {str(exc)[:120]}); voices by MFCC only")
    return mfcc_turns(path, sentences)


def method() -> str:
    """The way the turns are told, for the name of their cache file: "" for MFCC, else the model's tag."""
    return voiceprint.TAG if voiceprint.ready() else ""


def runs(sentences: list[dict], turns: list[str]) -> list[dict]:
    """The turns as stretches of one speaker: [{speaker, start, end, first, last}], first and last being sentence
    indexes; sentences without a speaker are left out."""
    out: list[dict] = []
    for i, (s, who) in enumerate(zip(sentences, turns)):
        if not who:
            continue
        if out and out[-1]["speaker"] == who and out[-1]["last"] == i - 1:
            out[-1].update(end=s["end"], last=i)
        else:
            out.append({"speaker": who, "start": s["start"], "end": s["end"], "first": i, "last": i})
    return out


def changes(sentences: list[dict], turns: list[str]) -> list[float]:
    """The times where one speaker hands over to another: the middle of the pause between the two sentences."""
    return [(a["end"] + b["start"]) / 2 for a, b, x, y in zip(sentences, sentences[1:], turns, turns[1:])
            if x and y and x != y]


def mfcc_turns(path: Path, sentences: list[dict]) -> list[str]:
    """The MFCC way: a speaker letter per sentence ("" for short ones between turns); all empty for one voice."""
    times, prints = frame_prints(path)
    keep, features = sentence_prints(times, prints, sentences)
    found = label(features) if len(features) else None
    out = [""] * len(sentences)
    if found is None:
        return out
    for i, n in zip(keep, found):
        out[i] = LABELS[n]
    last = ""
    for i in range(len(out)):
        out[i] = out[i] or last
        last = out[i]
    return out


def cached(path: Path, make) -> list[str]:
    turns, made = json_cache(path, make, list)
    if not made:
        return turns
    voices = sorted(set(t for t in turns if t))
    log(f"[hook] voices: {len(voices) or 1} speaker(s)" + (f" ({', '.join(voices)})" if voices else ""))
    return turns

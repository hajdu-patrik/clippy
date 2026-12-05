"""Forced alignment (torchaudio MMS_FA) that puts every Whisper word on its acoustic frames."""

from __future__ import annotations

import re
import unicodedata
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .audio import envelope, voice_threshold
from .tools import decode_audio, log, read_json, report, write_json

SR = 16000


def available() -> bool:
    """torchaudio with the MMS_FA aligner (removed after torchaudio 2.8, hence the pin)."""
    try:
        import torchaudio

        return hasattr(torchaudio.pipelines, "MMS_FA")
    except Exception:
        return False


HU_DIGITS = ("nulla", "egy", "ketto", "harom", "negy", "ot", "hat", "het", "nyolc", "kilenc")
HU_TENS = ("", "tiz", "husz", "harminc", "negyven", "otven", "hatvan", "hetven", "nyolcvan", "kilencven")
EN_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
EN_TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
EN_TENS = ("", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _number_words(num: int, hu: bool) -> str:
    if num < 0 or num > 999999:
        return "".join((HU_DIGITS if hu else EN_DIGITS)[int(d)] for d in str(abs(num))[:6])
    if num < 10:
        return (HU_DIGITS if hu else EN_DIGITS)[num]
    if hu:
        if num < 100:
            t, u = divmod(num, 10)
            if u == 0:
                return HU_TENS[t]
            stem = "tizen" if t == 1 else "huszon" if t == 2 else HU_TENS[t]
            return stem + HU_DIGITS[u]
        if num < 1000:
            h, rem = divmod(num, 100)
            head = "szaz" if h == 1 else HU_DIGITS[h] + "szaz"
            return head + (_number_words(rem, True) if rem else "")
        th, rem = divmod(num, 1000)
        head = "ezer" if th == 1 else _number_words(th, True) + "ezer"
        return head + (_number_words(rem, True) if rem else "")
    if num < 20:
        return EN_TEENS[num - 10]
    if num < 100:
        t, u = divmod(num, 10)
        return EN_TENS[t] + (EN_DIGITS[u] if u else "")
    if num < 1000:
        h, rem = divmod(num, 100)
        return EN_DIGITS[h] + "hundred" + (_number_words(rem, False) if rem else "")
    th, rem = divmod(num, 1000)
    return _number_words(th, False) + "thousand" + (_number_words(rem, False) if rem else "")


ROMAN_NUMERALS = {"ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}


def romanize(word: str, language: str = "") -> str:
    lang = language.lower()
    raw = (word or "").strip()
    s = unicodedata.normalize("NFKD", raw.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    if lang.startswith(("hu", "en")):
        hu = lang.startswith("hu")
        bare = re.sub(r"[^a-z]", "", s)
        if raw.isupper() and bare in ROMAN_NUMERALS:
            return _number_words(ROMAN_NUMERALS[bare], hu)
        s = re.sub(r"(\d+)[.,](\d+)", lambda m: f"{_number_words(int(m.group(1)), hu)} {'egesz' if hu else 'point'} {_number_words(int(m.group(2)), hu)}", s)
        s = s.replace("%", " szazalek " if hu else " percent ")
        if hu:
            s = re.sub(r"\bft\b", "forint", s)
        s = re.sub(r"\d+", lambda m: _number_words(int(m.group(0)), hu), s)
    s = re.sub(r"[^a-z']", "", s)
    return s or "*"


def refine_onsets(transcript: dict, audio_path: Path, min_gap: float = 0.2) -> dict:
    """Snap word starts after a pause (and ends before one) to the acoustic onset."""
    env = envelope(audio_path)
    n = len(env)
    if n < 10:
        return transcript
    voiced = env > voice_threshold(env)

    words = [w for s in transcript["segments"] for w in s["words"]]
    fixed = 0
    for k, w in enumerate(words):
        prev = words[k - 1] if k else None
        nxt = words[k + 1] if k + 1 < len(words) else None
        if prev is None or w["start"] - prev["end"] >= min_gap:
            a = int(((prev["end"] + 0.03) if prev else max(0.0, w["start"] - 0.5)) * 100)
            b = min(n, int((w["start"] + 0.45) * 100))
            if b - a > 3:
                win = voiced[a:b]
                for i in range(1, len(win) - 2):
                    if not win[i - 1] and win[i] and win[i + 1] and win[i + 2]:
                        onset = (a + i) / 100
                        if abs(onset - w["start"]) > 0.03 and onset < w["end"] - 0.05:
                            w["start"] = round(onset, 3)
                            fixed += 1
                        break
        if nxt is None or nxt["start"] - w["end"] >= min_gap:
            a = max(0, int((w["end"] - 0.45) * 100))
            b = min(n, int(((nxt["start"] - 0.03) if nxt else w["end"] + 0.5) * 100))
            if b - a > 3:
                win = voiced[a:b]
                for i in range(len(win) - 2, 1, -1):
                    if win[i - 2] and win[i - 1] and win[i] and not win[i + 1]:
                        offset = (a + i + 1) / 100 + 0.03
                        if offset > w["start"] + 0.05 and abs(offset - w["end"]) > 0.03:
                            w["end"] = round(offset, 3)
                        break
    for s in transcript["segments"]:
        if s["words"]:
            s["start"], s["end"] = s["words"][0]["start"], s["words"][-1]["end"]
    log(f"[align] {fixed} word starts snapped to the acoustic onset")
    return transcript


def align(transcript: dict, audio_path: Path, cache: Path | None, gpu=nullcontext,
          span: tuple[float, float] | None = None) -> dict:
    """Word times forced onto the audio; `span`: only that stretch of the audio is read (the words lie inside it);
    without a `cache` file nothing is kept."""
    if cache is not None and cache.exists():
        log("[align] cache")
        return read_json(cache)
    with gpu():
        return _align(transcript, audio_path, cache, span)


def _align(transcript: dict, audio_path: Path, cache: Path | None, span: tuple[float, float] | None) -> dict:
    import warnings

    import torch
    import torchaudio

    warnings.filterwarnings("ignore", message=".*forced_align.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[align] word-level forced alignment (MMS_FA, {device})…")
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=True).to(device).eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    base = span[0] if span else 0.0
    audio = decode_audio(audio_path, sr=SR, **({"start": base, "duration": span[1] - base} if span else {}))
    moved = kept = 0
    segments = []
    total = max(1, len(transcript["segments"]))
    language = str(transcript.get("language") or "")
    for i, seg in enumerate(transcript["segments"]):
        if i % 20 == 0:
            report(i / total)
        words = seg["words"]
        if not words:
            segments.append(seg)
            continue
        t0 = max(base, words[0]["start"] - 0.4)
        t1 = min(base + len(audio) / SR, words[-1]["end"] + 0.4)
        chunk = audio[int((t0 - base) * SR): int((t1 - base) * SR)]
        new_words = [dict(w) for w in words]
        try:
            tokens = tokenizer([romanize(w["word"], language) for w in words])
            wave = torch.from_numpy(np.ascontiguousarray(chunk))[None].to(device)
            with torch.inference_mode():
                emission, _ = model(wave)
                spans = aligner(emission[0], tokens)
            ratio = chunk.shape[0] / emission.shape[1] / SR
            for w, sp, orig in zip(new_words, spans, words):
                if not sp:
                    kept += 1
                    continue
                s = t0 + sp[0].start * ratio
                e = t0 + sp[-1].end * ratio
                score = float(np.mean([x.score for x in sp]))
                max_drift = 1.8 if score >= 0.35 else 0.8
                if romanize(orig["word"], language) == "*" or score < 0.1 or abs(s - orig["start"]) > max_drift or e <= s:
                    kept += 1
                    continue
                w["start"], w["end"] = round(s, 3), round(e, 3)
                moved += 1
        except Exception as exc:
            kept += len(words)
            log(f"[align] segment skipped ({type(exc).__name__})")
        for a, b in zip(new_words, new_words[1:]):
            if b["start"] < a["start"]:
                b["start"] = a["start"]
            if a["end"] > b["start"]:
                a["end"] = max(a["start"] + 0.02, b["start"])
        segments.append({**seg, "words": new_words, "start": new_words[0]["start"], "end": new_words[-1]["end"]})

    result = {**transcript, "segments": segments, "aligned": True}
    if cache is not None:
        write_json(cache, result)
    log(f"[align] done: {moved} words re-timed, {kept} kept Whisper timing")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return result

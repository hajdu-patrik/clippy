"""Speaker embeddings by WeSpeaker ResNet34 (VoxCeleb2, 256 numbers per voice, Apache-2.0 code, weights CC-BY-4.0) on
the CPU through onnxruntime. Optional: without the model or onnxruntime the speakers fall back to the MFCC prints."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from .storage import MODELS
from .tools import atomic_path, ffmpeg_path, log

MODEL_URL = ("https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/"
             "f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx")
MODEL_PATH = MODELS / "voxceleb_resnet34_LM.onnx"
MODEL_SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
TAG = "wespeaker"
DIM = 256
RATE = 16000
FRAME = 400
SHIFT = 160
FFT = 512
MELS = 80
LOW_HZ = 20.0
MIN_SAMPLES = FRAME + 4 * SHIFT
MAX_SECONDS = 8.0
THREADS = min(8, os.cpu_count() or 4)
_session = None
_ready: bool | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _fetch() -> None:
    import requests

    log("[hook] downloading the speaker voice model (~26 MB, once)…")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(MODEL_URL, timeout=60, stream=True) as r, atomic_path(MODEL_PATH) as tmp:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
        if _sha256(tmp) != MODEL_SHA256:
            raise ValueError("checksum mismatch")


def ready() -> bool:
    """Whether voices can be embedded: onnxruntime is installed and the model is here with its pinned SHA-256
    (downloaded on first use)."""
    global _ready, _session
    if _ready is not None:
        return _ready
    try:
        import onnxruntime as ort

        if not MODEL_PATH.is_file() or _sha256(MODEL_PATH) != MODEL_SHA256:
            _fetch()
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        avail = set(ort.get_available_providers())
        use_gpu = os.environ.get("CLIPPY_VOICEPRINT_GPU", "auto").strip().lower() not in ("0", "off", "no", "false")
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if use_gpu and "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"])
        _session = ort.InferenceSession(str(MODEL_PATH), options, providers=providers)
        _ready = True
    except Exception as exc:
        log(f"[hook] speaker voice model unavailable ({type(exc).__name__}: {str(exc)[:120]}); voices by MFCC only")
        _ready = False
    return _ready


def _mel_bank() -> np.ndarray:
    """Kaldi's triangular filters on its mel scale (1127 ln(1 + f / 700)), 80 bands from 20 Hz to Nyquist."""
    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    low, high = mel(LOW_HZ), mel(RATE / 2)
    delta = (high - low) / (MELS + 1)
    left = low + delta * np.arange(MELS)[:, None]
    centre, right = left + delta, left + 2 * delta
    here = mel(RATE / FFT * np.arange(FFT // 2))[None, :]
    bank = np.maximum(0.0, np.minimum((here - left) / (centre - left), (right - here) / (right - centre)))
    return np.pad(bank, ((0, 0), (0, 1)))


_BANK = _mel_bank()
_WINDOW = ((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / (FRAME - 1))) ** 0.85).astype(np.float32)


def fbank(samples: np.ndarray) -> np.ndarray:
    """Kaldi log-mel filterbank (80 x 10 ms), mean-normalised over the segment, from float samples in -1..1; the same
    numbers as torchaudio.compliance.kaldi.fbank without dither, which the model was trained on."""
    x = samples.astype(np.float32) * 32768.0
    count = 1 + (len(x) - FRAME) // SHIFT
    if count < 1:
        return np.zeros((0, MELS), np.float32)
    frames = x[np.arange(FRAME)[None, :] + SHIFT * np.arange(count)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1) * -0.97 + frames
    frames = frames * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=FFT, axis=1)) ** 2
    feats = np.log(np.maximum(power @ _BANK.T, np.finfo(np.float32).eps)).astype(np.float32)
    return feats - feats.mean(axis=0)


def embed(samples: np.ndarray) -> np.ndarray | None:
    """The voice of a stretch of speech as DIM unit-length numbers; None when it is too short, a longer one than
    MAX_SECONDS is cropped to its middle."""
    if len(samples) < MIN_SAMPLES:
        return None
    limit = int(MAX_SECONDS * RATE)
    if len(samples) > limit:
        a = (len(samples) - limit) // 2
        samples = samples[a:a + limit]
    out = _session.run(None, {"feats": fbank(samples)[None]})[0][0]
    return out / (np.linalg.norm(out) + 1e-9)


def stream(path: Path, spans: list[tuple[float, float]]):
    """(index, float samples) of each time span, in order of the spans, which must be sorted by start; the file is
    decoded once as a 16 kHz stream and only the stretch still needed is kept."""
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
           "-f", "s16le", "-"]
    buf, offset, odd, done = np.zeros(0, np.int16), 0, b"", False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        for i, (start, end) in enumerate(spans):
            a, b = int(start * RATE), int(end * RATE)
            while not done and offset + len(buf) < b:
                chunk = proc.stdout.read(RATE * 2 * 20)
                if not chunk:
                    done = True
                    break
                data = odd + chunk
                odd = data[len(data) // 2 * 2:]
                buf = np.concatenate([buf, np.frombuffer(data[:len(data) // 2 * 2], np.int16)])
            if a > offset:
                buf, offset = buf[a - offset:], a
            yield i, buf[:max(0, b - offset)].astype(np.float32) / 32768.0

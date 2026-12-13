"""A still image as the source of an edit: JPEG, PNG or WebP, recognised by its first bytes and measured from its header
before anything is decoded, shown for a given time as a silent video the editor treats like any other source."""

from __future__ import annotations

import hashlib
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from .download import is_url, require_public_url
from .editing.assets import MAX_IMAGE_PIXELS, MB, image_dimensions, sniff
from .tools import ClippyError, atomic_path, ffmpeg_path, probe_media

MAX_BYTES = 30 * MB
MIN_SECONDS, MAX_SECONDS, DEFAULT_SECONDS = 1.0, 60.0, 5.0
MAX_SIDE = 3840
MAX_REDIRECTS = 3
TIMEOUT = 30
FPS = 25
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class Still:
    video: Path
    title: str
    seconds: float


def named_as_image(url: str) -> bool:
    return urlsplit(url.strip()).path.lower().endswith(EXTENSIONS)


def checked_image(path: Path) -> str | None:
    """The file's extension when its bytes are an image within the limits, None when they are another thing, an error
    when they are an image that is too large."""
    with open(path, "rb") as f:
        head = f.read(65536)
    found = sniff(head[:64])
    if found is None or found[0] != "image":
        return None
    size = image_dimensions(head)
    if path.stat().st_size > MAX_BYTES or size is None or size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise ClippyError(key="error.still_limits", mb=MAX_BYTES // MB, pixels=MAX_IMAGE_PIXELS // 1_000_000)
    return found[1]


def fetch_image(url: str, folder: Path) -> Path:
    """The image at a public address, kept under the hash of its bytes; every redirect is checked like the first
    address, and what is not an image within the limits is thrown away."""
    current = require_public_url(url)
    for _ in range(MAX_REDIRECTS + 1):
        with requests.get(current, stream=True, allow_redirects=False, timeout=TIMEOUT,
                          headers={"User-Agent": "Clippy"}) as answer:
            if answer.is_redirect:
                current = require_public_url(urljoin(current, answer.headers.get("Location", "")))
                continue
            if answer.status_code != 200:
                raise ClippyError(key="error.still_fetch", host=urlsplit(current).hostname or "")
            return _keep(answer, folder)
    raise ClippyError(key="error.still_fetch", host=urlsplit(current).hostname or "")


def _keep(answer: requests.Response, folder: Path) -> Path:
    digest, size = hashlib.sha1(), 0
    tmp = folder / f".download-{uuid.uuid4().hex[:8]}.part"
    try:
        with open(tmp, "wb") as out:
            for chunk in answer.iter_content(MB):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ClippyError(key="error.still_limits", mb=MAX_BYTES // MB, pixels=MAX_IMAGE_PIXELS // 1_000_000)
                digest.update(chunk)
                out.write(chunk)
        extension = checked_image(tmp)
        if extension is None:
            raise ClippyError(key="error.still_not_image")
        target = folder / f"{digest.hexdigest()[:16]}.{extension}"
        if not target.exists():
            tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def video_of(image: Path, seconds: float, out: Path) -> None:
    """The image as a video of `seconds` seconds with a silent sound track, at most MAX_SIDE pixels on its long side and
    with even sides."""
    fit = (f"scale='min({MAX_SIDE},iw)':'min({MAX_SIDE},ih)':force_original_aspect_ratio=decrease,"
           "scale=trunc(iw/2)*2:trunc(ih/2)*2")
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-framerate", str(FPS),
           "-t", f"{seconds:.3f}", "-i", str(image), "-f", "lavfi", "-t", f"{seconds:.3f}",
           "-i", "anullsrc=r=48000:cl=stereo", "-vf", f"{fit},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
           "-tune", "stillimage", "-crf", "16", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
           str(out)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise ClippyError(key="error.still_video", detail=proc.stderr.decode(errors="replace")[-300:])


def resolve(source: str, folder: Path, seconds: float) -> Still | None:
    """The still video of a source that is an image (a file whose bytes say so, or an address that names one), None for
    any other source. Made once per image and length."""
    seconds = max(MIN_SECONDS, min(MAX_SECONDS, float(seconds)))
    if is_url(source):
        if not named_as_image(source):
            return None
        image = fetch_image(source, folder)
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file() or checked_image(path) is None:
            return None
        image = path
    key = hashlib.sha1(f"{image.resolve()}|{image.stat().st_size}|{image.stat().st_mtime_ns}|{seconds}".encode()).hexdigest()[:16]
    video = folder / f"still-{key}.mp4"
    if not video.is_file() or probe_media(video)["duration"] <= 0:
        with atomic_path(video) as tmp:
            video_of(image, seconds, tmp)
    return Still(video, image.stem[:80], seconds)


def silence(seconds: float, language: str | None) -> dict:
    """The transcript of a source with nobody speaking, so nothing is transcribed."""
    return {"language": language or "en", "duration": seconds, "model": "none", "segments": []}

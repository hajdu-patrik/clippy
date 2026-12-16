"""Optional Playwright mobile webpage capture: 440x810 @ 2.5x DPR, fixed browser clock, frame-by-frame scroll and
typing, real element boundingBox targets, and page version tracking. Playwright is imported only when asked for."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import safety
from .download import require_public_url
from .tools import ClippyError, read_json, write_json

VIEWPORT = (440, 810)
DEVICE_SCALE = 2.5
SCROLL_FRAMES = 40
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class CaptureManifest:
    url: str
    viewport: tuple[int, int]
    device_scale: float
    fixed_time: str | None
    version: str
    frames: tuple[str, ...]
    targets: dict[str, tuple[float, float]]

    def save(self, path: Path) -> Path:
        data = {**asdict(self), "viewport": list(self.viewport), "frames": list(self.frames),
                "targets": {k: list(v) for k, v in self.targets.items()}}
        write_json(path, data)
        return path

    @classmethod
    def load(cls, path: Path) -> "CaptureManifest":
        d = read_json(path)
        return cls(
            url=str(d["url"]),
            viewport=(int(d["viewport"][0]), int(d["viewport"][1])),
            device_scale=float(d["device_scale"]),
            fixed_time=d.get("fixed_time"),
            version=str(d.get("version") or ""),
            frames=tuple(d.get("frames") or ()),
            targets={str(k): (float(v[0]), float(v[1])) for k, v in (d.get("targets") or {}).items()},
        )


def available() -> bool:
    try:
        return importlib.util.find_spec("playwright") is not None
    except ValueError:
        return True


def validate_capture_url(url: str, *, allow_local: bool = False) -> str:
    """Allows public http(s) URLs, and loopback http(s) only when `allow_local=True` (never LAN/metadata/file)."""
    cleaned = safety.require_safe_url((url or "").strip())
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ClippyError(key="error.only_http")
    if allow_local and parts.hostname.lower() in LOCAL_HOSTS:
        return cleaned
    return require_public_url(cleaned)


def normalize_box_center(box: dict | None, viewport: tuple[int, int] = VIEWPORT) -> tuple[float, float] | None:
    if not box:
        return None
    vw, vh = max(1, viewport[0]), max(1, viewport[1])
    cx = (float(box["x"]) + float(box["width"]) / 2.0) / vw
    cy = (float(box["y"]) + float(box["height"]) / 2.0) / vh
    return (round(max(0.0, min(1.0, cx)), 5), round(max(0.0, min(1.0, cy)), 5))


def ensure_fresh_capture(manifest: CaptureManifest, current_version: str) -> None:
    """Refuses rendering against a stale capture when the page version/commit changed."""
    if manifest.version and current_version and manifest.version != current_version:
        raise ClippyError(key="error.capture_stale", recorded=manifest.version, current=current_version)


def _page_version(page, explicit_version: str = "") -> str:
    if explicit_version:
        return explicit_version
    try:
        meta = page.evaluate(
            "() => document.querySelector('meta[name=\"app-version\"]')?.content "
            "|| window.__APP_VERSION__ || document.title || ''"
        )
    except Exception:
        meta = ""
    if meta:
        return str(meta).strip()[:80]
    try:
        html = str(page.content() or "")
    except Exception:
        html = ""
    return hashlib.sha256(html.encode("utf-8", errors="replace")).hexdigest()[:12]


def capture_page(url: str, out_dir: Path, steps: Sequence[dict] = (), *, allow_local: bool = False,
                 viewport: tuple[int, int] = VIEWPORT, device_scale: float = DEVICE_SCALE,
                 fixed_time: str | None = None, version: str = "") -> CaptureManifest:
    """Captures a mobile webpage frame-by-frame using Playwright, recording real target centres and page version."""
    clean_url = validate_capture_url(url, allow_local=allow_local)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise ClippyError(key="error.capture_extra") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[str] = []
    targets: dict[str, tuple[float, float]] = {}

    def snap(page) -> None:
        name = f"frame_{len(frames):05d}.png"
        page.screenshot(path=str(out_dir / name))
        frames.append(name)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            context = browser.new_context(
                viewport={"width": viewport[0], "height": viewport[1]},
                device_scale_factor=device_scale,
                is_mobile=True,
                has_touch=True,
            )
            page = context.new_page()
            if fixed_time:
                page.clock.set_fixed_time(fixed_time)
            page.goto(clean_url, wait_until="networkidle")
            recorded_version = _page_version(page, explicit_version=version)
            snap(page)

            for step in steps:
                action = str(step.get("do") or "").lower()
                if action == "wait":
                    for _ in range(max(1, int(step.get("frames") or 1))):
                        snap(page)
                elif action == "scroll":
                    count = max(1, int(step.get("frames") or SCROLL_FRAMES))
                    y_from = float(step.get("from_y") or 0.0)
                    y_to = float(step.get("y") or 0.0)
                    for i in range(1, count + 1):
                        y = y_from + (y_to - y_from) * (i / count)
                        page.evaluate(f"window.scrollTo(0, {y:.2f})")
                        snap(page)
                elif action == "type":
                    selector = str(step["selector"])
                    text = str(step.get("text") or "")
                    loc = page.locator(selector)
                    if step.get("name"):
                        pt = normalize_box_center(loc.bounding_box(), viewport)
                        if pt is not None:
                            targets[str(step["name"])] = pt
                    loc.click()
                    for ch in text:
                        page.keyboard.type(ch)
                        snap(page)
                elif action == "click":
                    selector = str(step["selector"])
                    loc = page.locator(selector)
                    pt = normalize_box_center(loc.bounding_box(), viewport)
                    if pt is not None and step.get("name"):
                        targets[str(step["name"])] = pt
                    loc.click()
                    for _ in range(max(1, int(step.get("frames") or 1))):
                        snap(page)
                elif action == "mark":
                    selector = str(step["selector"])
                    pt = normalize_box_center(page.locator(selector).bounding_box(), viewport)
                    if pt is not None and step.get("name"):
                        targets[str(step["name"])] = pt
            context.close()
        finally:
            browser.close()

    manifest = CaptureManifest(clean_url, viewport, device_scale, fixed_time, recorded_version, tuple(frames), targets)
    manifest.save(out_dir / "capture.json")
    return manifest

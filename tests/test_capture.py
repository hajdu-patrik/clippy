from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path

import pytest

from clippy import capture
from clippy.capture import CaptureManifest, capture_page, ensure_fresh_capture, validate_capture_url
from clippy.tools import ClippyError


def test_capture_url_guard_enforces_public_and_explicit_local():
    assert validate_capture_url("http://127.0.0.1:3000/demo", allow_local=True) == "http://127.0.0.1:3000/demo"
    assert validate_capture_url("http://localhost:8000/", allow_local=True) == "http://localhost:8000/"

    with pytest.raises(ClippyError) as err:
        validate_capture_url("http://127.0.0.1:3000/demo", allow_local=False)
    assert err.value.key == "error.not_public"

    with pytest.raises(ClippyError) as err2:
        validate_capture_url("http://192.168.1.50/", allow_local=True)
    assert err2.value.key == "error.not_public"

    with pytest.raises(ClippyError) as err3:
        validate_capture_url("file:///etc/passwd", allow_local=True)
    assert err3.value.key == "error.only_http"


def test_missing_playwright_raises_catalogue_error_and_stays_lazy(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("no playwright")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ClippyError) as err:
        capture_page("http://127.0.0.1:3000/app", tmp_path, allow_local=True)
    assert err.value.key == "error.capture_extra"


def test_capture_records_fixed_clock_scroll_typing_targets_and_version(tmp_path, monkeypatch):
    log_calls: list[tuple] = []

    class FakeLocator:
        def __init__(self, selector: str):
            self.selector = selector

        def bounding_box(self):
            return {"x": 110.0, "y": 500.0, "width": 220.0, "height": 60.0}

        def click(self):
            log_calls.append(("click", self.selector))

    class FakeClock:
        def set_fixed_time(self, value):
            log_calls.append(("clock", value))

    class FakeKeyboard:
        def type(self, ch: str):
            log_calls.append(("type", ch))

    class FakePage:
        clock = FakeClock()
        keyboard = FakeKeyboard()

        def goto(self, url, wait_until=None):
            log_calls.append(("goto", url))

        def evaluate(self, expr):
            log_calls.append(("eval", expr))
            return "abc1234" if "app-version" in expr else None

        def locator(self, selector):
            return FakeLocator(selector)

        def screenshot(self, path):
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\n")

    class FakeContext:
        def __init__(self, kw):
            log_calls.append(("context", kw))

        def new_page(self):
            return FakePage()

        def close(self):
            pass

    class FakeBrowser:
        def new_context(self, **kw):
            return FakeContext(kw)

        def close(self):
            pass

    class FakePW:
        class chromium:
            @staticmethod
            def launch():
                return FakeBrowser()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    pw_pkg = types.ModuleType("playwright")
    pw_sync = types.ModuleType("playwright.sync_api")
    pw_sync.sync_playwright = lambda: FakePW()
    monkeypatch.setitem(sys.modules, "playwright", pw_pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", pw_sync)

    steps = [
        {"do": "scroll", "y": 400, "frames": 4},
        {"do": "type", "selector": "#email", "name": "email", "text": "ab"},
        {"do": "click", "selector": "#submit", "name": "submit", "frames": 2},
    ]
    manifest = capture_page(
        "http://127.0.0.1:3000/promo", tmp_path / "cap", steps,
        allow_local=True, fixed_time="2026-12-20T18:00:00Z",
    )
    assert ("clock", "2026-12-20T18:00:00Z") in log_calls
    ctx_kw = next(v for k, v in log_calls if k == "context")
    assert ctx_kw["viewport"] == {"width": 440, "height": 810} and ctx_kw["device_scale_factor"] == 2.5
    assert len(manifest.frames) == 1 + 4 + 2 + 2
    assert manifest.version == "abc1234"
    assert manifest.targets["submit"] == (0.5, round(530.0 / 810.0, 5))

    reloaded = CaptureManifest.load(tmp_path / "cap" / "capture.json")
    assert reloaded == manifest
    ensure_fresh_capture(reloaded, "abc1234")
    with pytest.raises(ClippyError) as stale:
        ensure_fresh_capture(reloaded, "def5678")
    assert stale.value.key == "error.capture_stale"
    assert isinstance(capture.available(), bool)

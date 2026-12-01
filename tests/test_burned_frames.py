import subprocess
import threading

import numpy as np
import pytest

from clippy import burned

WAIT = 10


def _patch(monkeypatch, frame, seen):
    monkeypatch.setattr(burned, "probe_video", lambda video: {"width": 640, "height": 360})
    monkeypatch.setattr(burned, "_frame", frame)
    monkeypatch.setattr(burned, "caption_zone", lambda frames: seen.append(frames))


def _img(value):
    return np.full((2, 2, 3), value, np.uint8)


def test_frames_keep_time_order_when_later_grabs_finish_first(monkeypatch):
    seen = []
    first_done = threading.Event()
    count = burned.SAMPLES

    def frame(video, at, height):
        index = round((at - 1.0) / 10 * count - 0.5)
        if index == 0:
            assert all(done.wait(WAIT) for done in later)
            first_done.set()
        else:
            later[index - 1].set()
        return _img(index)

    later = [threading.Event() for _ in range(count - 1)]
    _patch(monkeypatch, frame, seen)
    burned.has_captions("v.mp4", 1.0, 10.0)
    assert [int(f[0, 0, 0]) for f in seen[0]] == list(range(count))
    assert first_done.is_set()


def test_unreadable_frames_are_dropped(monkeypatch):
    seen = []
    _patch(monkeypatch, lambda video, at, height: None if int(at // 10) % 2 else _img(1), seen)
    burned.has_captions("v.mp4", 0.0, 100.0)
    assert 0 < len(seen[0]) < burned.SAMPLES


def test_sample_times_and_height_are_unchanged(monkeypatch):
    calls = []
    lock = threading.Lock()

    def frame(video, at, height):
        with lock:
            calls.append((at, height))
        return None

    _patch(monkeypatch, frame, [])
    burned.has_captions("v.mp4", 2.0, 20.0)
    assert sorted(calls) == [(2.0 + 20.0 * (i + 0.5) / burned.SAMPLES, 360) for i in range(burned.SAMPLES)]


def test_no_more_than_the_allowed_grabs_run_at_once(monkeypatch):
    running = peak = 0
    lock = threading.Lock()
    full = threading.Barrier(burned.GRAB_THREADS, timeout=WAIT)

    def frame(video, at, height):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        try:
            if at < 5:
                full.wait()
            return None
        finally:
            with lock:
                running -= 1

    _patch(monkeypatch, frame, [])
    burned.has_captions("v.mp4", 0.0, 10.0)
    assert peak == burned.GRAB_THREADS


@pytest.mark.parametrize("error", [OSError("no ffmpeg"), subprocess.TimeoutExpired("ffmpeg", 60)])
def test_an_error_propagates_and_skips_grabs_that_have_not_started(monkeypatch, error):
    started = []
    lock = threading.Lock()
    all_running = threading.Barrier(burned.GRAB_THREADS, timeout=WAIT)

    def frame(video, at, height):
        with lock:
            started.append(at)
        all_running.wait()
        raise error

    _patch(monkeypatch, frame, [])
    with pytest.raises(type(error)):
        burned.has_captions("v.mp4", 0.0, 10.0)
    assert len(started) == burned.GRAB_THREADS

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from clippy import analysis

FRAMES = 70
W, H = 64, 36


def test_opencv_runs_on_one_thread_of_its_own_after_the_import():
    out = subprocess.run([sys.executable, "-c", "import cv2, clippy.analysis; print(cv2.getNumThreads())"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"


def test_the_detection_pool_is_wider_than_before_and_stays_fed():
    assert 1 <= analysis.DETECT_WORKERS <= 16
    assert analysis.DETECT_AHEAD >= 2 * analysis.DETECT_WORKERS


class _Frames:
    def __init__(self, *args, **kwargs):
        self.n = 0

    def read(self, view: memoryview) -> bool:
        if self.n >= FRAMES:
            return False
        view[:] = bytes([self.n]) * len(view)
        self.n += 1
        return True

    def close(self) -> None:
        pass


@pytest.fixture
def stubbed(monkeypatch):
    meta = {"width": W, "height": H, "fps": 30.0, "matrix": "bt709", "range": "tv", "codec": "h264",
            "pix_fmt": "yuv420p", "rotated": False}
    monkeypatch.setattr(analysis, "probe_video", lambda video: meta)
    monkeypatch.setattr(analysis, "_ensure_yunet", lambda: False)
    monkeypatch.setattr(analysis, "Decoder", _Frames)
    monkeypatch.setattr(analysis, "use_nvdec", lambda m, h: False)

    def look(frame, w, h):
        index = int(frame[0, 0, 0])
        time.sleep((FRAMES - index) * 0.0003)
        face = (float(index), 2.0, 20.0, 20.0, 0.9, 8.0, (0.0, 0.0, 8.0, 8.0), (0.0, 0.0, 8.0, 8.0))
        return (np.zeros((h, w), np.uint8), np.zeros((36, 64), np.float32), np.zeros((16, 8), np.float32), [face])

    monkeypatch.setattr(analysis, "_look", look)


def _run(monkeypatch, workers: int):
    monkeypatch.setattr(analysis, "DETECT_WORKERS", workers)
    return analysis.analyze(Path("clip.mp4"), 0.0, FRAMES / 30)


def test_results_are_consumed_in_frame_order(stubbed, monkeypatch):
    result = _run(monkeypatch, 8)
    assert result.n_frames == FRAMES
    assert [round(obs[0].x * W) for obs in result.faces] == list(range(FRAMES))


def test_one_worker_and_many_workers_give_the_same_analysis(stubbed, monkeypatch):
    one = _run(monkeypatch, 1)
    many = _run(monkeypatch, 16)
    assert one == many

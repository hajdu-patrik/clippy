import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from clippy import lanczos
from clippy.compositing import OUT_H, OUT_W, CropCompositor, SplitCompositor
from clippy.director import FramePlan

FLAGS = {"flags": cv2.INTER_LANCZOS4, "borderMode": cv2.BORDER_REPLICATE}


def integer_lanczos(src, m, width, height):
    """OpenCV's 8-bit Lanczos remap written out tap by tap from the replicated tables and coordinates."""
    sx, fx, sy, fy = lanczos._grid(m, width, height)
    kernels = lanczos._kernels(lanczos.TAPS)
    H, W = src.shape[:2]
    total = np.zeros((height, width, src.shape[2]), np.int64)
    for r in range(8):
        rows = np.clip(sy + r - 3, 0, H - 1)
        for c in range(8):
            cols = np.clip(sx + c - 3, 0, W - 1)
            total += src[rows][:, cols].astype(np.int64) * kernels[fy[:, None], fx[None, :], r, c][:, :, None]
    return np.clip((total + 16384) >> 15, 0, 255).astype(np.uint8)


def smooth(rng, h, w, sigma=2.0):
    return cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (0, 0), sigma)


def test_the_replicated_tables_and_coordinates_are_this_opencvs():
    rng = np.random.default_rng(0)
    for _ in range(60):
        h, w = int(rng.integers(20, 90)), int(rng.integers(20, 90))
        src = rng.integers(0, 256, (h, w, 3), np.uint8)
        width, height = int(rng.integers(8, 70)), int(rng.integers(8, 70))
        sx, sy = float(rng.uniform(0.3, 4)), float(rng.uniform(0.3, 4))
        m = np.float32([[sx, 0, -float(rng.uniform(-5, w)) * sx], [0, sy, -float(rng.uniform(-5, h)) * sy]])
        assert np.array_equal(integer_lanczos(src, m, width, height), cv2.warpAffine(src, m, (width, height), **FLAGS))


@pytest.mark.parametrize("kind", ["smooth", "sharp", "noise", "flat"])
def test_a_scale_and_shift_is_the_same_bytes_as_warp_affine(kind):
    rng = np.random.default_rng(1)
    src = {"smooth": smooth(rng, 1080, 1920), "sharp": smooth(rng, 1080, 1920, 1.0),
           "noise": rng.integers(0, 256, (1080, 1920, 3), np.uint8),
           "flat": np.full((1080, 1920, 3), 128, np.uint8)}[kind]
    for s, x0, y0 in ((1.96, 620.3, 40.7), (1.0, 0.0, 0.0), (0.89, 1500.25, 70.0), (2.4, -3.5, 300.0)):
        m = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
        assert np.array_equal(lanczos.warp(src, m, (OUT_W, OUT_H)), cv2.warpAffine(src, m, (OUT_W, OUT_H), **FLAGS))


def test_ordinary_frames_take_the_fast_path():
    src = smooth(np.random.default_rng(8), 1080, 1920)
    m = np.float32([[1.96, 0, -1200], [0, 1.96, -80]])
    assert lanczos._fast(src, m, (OUT_W, OUT_H)) is not None


def test_a_decoded_strip_with_nothing_outside_it_composes_like_before():
    rng = np.random.default_rng(2)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, 600:1240] = smooth(rng, 1080, 640, 1.2)
    crop = CropCompositor()
    for plan in (FramePlan("crop", cx=0.47, cy=0.5, zoom=1.1), FramePlan("crop", cx=0.5, cy=0.0, zoom=1.37)):
        x0, y0, cw, _ = crop.window(1920, 1080, plan)
        s = OUT_W / cw
        m = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
        assert np.array_equal(crop.compose(frame, plan), cv2.warpAffine(frame, m, (OUT_W, OUT_H), **FLAGS))


def test_the_split_screen_panels_keep_their_pixels(monkeypatch):
    rng = np.random.default_rng(3)
    frame = smooth(rng, 720, 1280, 1.5)
    plan = FramePlan("split", cx=0.3, cy=0.45, cx2=0.7, cy2=0.4)
    fast = SplitCompositor().compose(frame, plan)
    monkeypatch.setattr(lanczos, "warp", lambda src, m, size: cv2.warpAffine(src, m, size, **FLAGS))
    assert np.array_equal(fast, SplitCompositor().compose(frame, plan))


def test_threads_composing_at_once_get_their_own_frames():
    rng = np.random.default_rng(4)
    frames = [smooth(rng, 540, 960, 1.0) for _ in range(4)]
    m = np.float32([[1.3, 0, -100], [0, 1.3, -20]])
    expected = [cv2.warpAffine(f, m, (400, 600), **FLAGS) for f in frames]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda f: lanczos.warp(f, m, (400, 600)), frames * 3))
    assert all(np.array_equal(g, expected[i % 4]) for i, g in enumerate(got))


def test_anything_but_a_scale_and_shift_of_a_bgr_frame_is_left_to_opencv(monkeypatch):
    calls = []
    real = cv2.warpAffine
    monkeypatch.setattr(lanczos, "_checked", [True])
    monkeypatch.setattr(lanczos.cv2, "warpAffine", lambda *a, **k: calls.append(1) or real(*a, **k))
    src = smooth(np.random.default_rng(5), 60, 80)
    lanczos.warp(src, np.float32([[1.2, 0.1, 0], [0, 1.2, 0]]), (50, 50))
    lanczos.warp(src[:, :, 0].copy(), np.float32([[1.2, 0, 0], [0, 1.2, 0]]), (50, 50))
    lanczos.warp(src, np.float32([[-1.2, 0, 60], [0, 1.2, 0]]), (50, 50))
    assert len(calls) == 3
    lanczos.warp(src, np.float32([[1.2, 0, 0], [0, 1.2, 0]]), (50, 50))
    assert len(calls) == 3


def test_a_mismatch_with_this_opencv_turns_the_fast_path_off(monkeypatch):
    monkeypatch.setattr(lanczos, "_checked", [])
    monkeypatch.setattr(lanczos, "TAPS", lanczos.TAPS[::-1].copy())
    assert lanczos._trusted() is False
    src = smooth(np.random.default_rng(6), 60, 80)
    m = np.float32([[1.5, 0, -3], [0, 1.5, -2]])
    assert np.array_equal(lanczos.warp(src, m, (40, 60)), cv2.warpAffine(src, m, (40, 60), **FLAGS))


def test_the_self_check_runs_once_across_threads(monkeypatch):
    runs = []
    monkeypatch.setattr(lanczos, "_checked", [])
    monkeypatch.setattr(lanczos, "_self_check", lambda: runs.append(threading.get_ident()) or True)
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(lambda _: lanczos._trusted(), range(32)))
    assert len(runs) == 1

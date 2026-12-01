import numpy as np
import pytest

from clippy.analysis import ClipAnalysis, FaceObs
from clippy.director import (
    FACECAM_CENTRE, FACECAM_DRIFT, FACECAM_MAX_WIDTH, FACECAM_MIDDLE, FACECAM_PRESENCE, _camera_box, _smooth_series,
    guess_facecam,
)


def old_smooth_series(vals, k):
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 3 or k < 2:
        return arr
    pad = k // 2
    padded = np.pad(arr, pad, mode="edge")
    med = np.array([np.median(padded[i: i + k]) for i in range(len(arr))])
    kernel = np.ones(k) / k
    return np.convolve(np.pad(med, pad, mode="edge"), kernel, mode="valid")[: len(arr)]


def old_guess_facecam(an):
    flat = [f for fl in an.faces for f in fl]
    if len(flat) < max(3, an.n_frames * 0.3):
        return None

    def near(f, c):
        return abs(f.cx - c.cx) <= FACECAM_DRIFT and abs(f.cy - c.cy) <= FACECAM_DRIFT

    step = max(1, len(flat) // 200)
    steadiness = {id(c): sum(any(near(f, c) for f in fl) for fl in an.faces) for c in flat[::step]}
    tried, spots = [], []
    for anchor in sorted(flat[::step], key=lambda c: -steadiness[id(c)]):
        if steadiness[id(anchor)] < FACECAM_PRESENCE * an.n_frames:
            break
        if any(near(anchor, t) for t in tried):
            continue
        tried.append(anchor)
        held = [f for f in flat if near(f, anchor)]
        cx = float(np.median([f.cx for f in held]))
        cy = float(np.median([f.cy for f in held]))
        fw = float(np.median([f.w for f in held]))
        middle = FACECAM_CENTRE[0] < cx < FACECAM_CENTRE[1] and FACECAM_MIDDLE[0] < cy < FACECAM_MIDDLE[1]
        if fw <= FACECAM_MAX_WIDTH and not middle:
            spots.append((cx, cy, fw))
    if not spots:
        return None
    cx, cy, fw = max(spots, key=lambda s: (s[0] - 0.5) ** 2 + (s[1] - 0.5) ** 2)
    return _camera_box(an, cx, cy, fw)


def face(cx, cy, w=0.1, h=0.1):
    return FaceObs(cx - w / 2, cy - h / 2, w, h, 0.9, cy)


def analysis(frames):
    return ClipAnalysis(25.0, len(frames), 1920, 1080, frames, [0], "test")


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 25])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 30, 200])
def test_smooth_series_matches_old(n, k):
    rng = np.random.default_rng(n * 100 + k)
    for _ in range(5):
        vals = rng.random(n).tolist()
        new, old = _smooth_series(vals, k), old_smooth_series(vals, k)
        assert new.shape == old.shape
        assert np.array_equal(new, old)


def test_smooth_series_with_repeated_values():
    rng = np.random.default_rng(1)
    for k in (3, 4, 7, 13):
        vals = rng.integers(0, 4, 50).astype(float).tolist()
        assert np.array_equal(_smooth_series(vals, k), old_smooth_series(vals, k))


def random_frames(rng):
    n = int(rng.integers(1, 120))
    spots = [(rng.random(), rng.random(), rng.uniform(0.05, 0.35)) for _ in range(int(rng.integers(1, 4)))]
    frames = []
    for _ in range(n):
        mode = rng.random()
        if mode < 0.2:
            frames.append([])
            continue
        fl = []
        for cx, cy, w in spots:
            if rng.random() < 0.7:
                for _ in range(int(rng.integers(1, 3))):
                    fl.append(face(cx + rng.uniform(-0.06, 0.06), cy + rng.uniform(-0.06, 0.06), w * rng.uniform(0.8, 1.2)))
        if rng.random() < 0.3:
            fl.append(face(rng.random(), rng.random(), rng.uniform(0.05, 0.4)))
        frames.append(fl)
    if rng.random() < 0.5:
        frames[: int(rng.integers(0, 5))] = [[] for _ in range(min(len(frames), 4))]
    if rng.random() < 0.5:
        frames.extend([] for _ in range(int(rng.integers(1, 6))))
    return frames


def test_guess_facecam_matches_old_on_random_cases():
    found = 0
    for seed in range(40):
        an = analysis(random_frames(np.random.default_rng(seed)))
        new, old = guess_facecam(an), old_guess_facecam(an)
        assert new == old
        found += old is not None
    assert 3 < found < 40


def test_guess_facecam_matches_old_with_many_faces():
    rng = np.random.default_rng(7)
    frames = [[face(0.9 + rng.uniform(-0.02, 0.02), 0.1 + rng.uniform(-0.02, 0.02), 0.1) for _ in range(3)] for _ in range(300)]
    an = analysis(frames)
    assert guess_facecam(an) == old_guess_facecam(an) is not None


def test_guess_facecam_several_matching_faces_count_one_frame():
    faces = [face(0.9, 0.1)] + [face(0.91, 0.11)] * 5
    enough = analysis([list(faces) for _ in range(12)] + [[] for _ in range(8)])
    too_few = analysis([list(faces) for _ in range(12)] + [[] for _ in range(30)])
    assert guess_facecam(enough) == old_guess_facecam(enough) is not None
    assert guess_facecam(too_few) is None is old_guess_facecam(too_few)


def test_guess_facecam_faces_at_the_drift_distance():
    for offset in (FACECAM_DRIFT, FACECAM_DRIFT + 1e-9, FACECAM_DRIFT - 1e-9):
        frames = [[face(0.85, 0.15), face(0.85 + offset, 0.15)] for _ in range(10)]
        an = analysis(frames)
        assert guess_facecam(an) == old_guess_facecam(an)


def test_guess_facecam_ties_pick_the_same_spot():
    frames = [[face(0.9, 0.1), face(0.1, 0.9)] for _ in range(20)]
    an = analysis(frames)
    result = guess_facecam(an)
    assert result == old_guess_facecam(an) is not None


def test_guess_facecam_no_facecam():
    an = analysis([[] for _ in range(30)])
    assert guess_facecam(an) is None is old_guess_facecam(an)


def test_guess_facecam_too_few_faces():
    frames = [[face(0.9, 0.1)]] + [[] for _ in range(40)]
    an = analysis(frames)
    assert guess_facecam(an) is None is old_guess_facecam(an)


def test_guess_facecam_face_in_the_middle():
    an = analysis([[face(0.5, 0.5, 0.1)] for _ in range(30)])
    assert guess_facecam(an) is None is old_guess_facecam(an)


def test_guess_facecam_returns_plain_floats():
    an = analysis([[face(0.9, 0.1)] for _ in range(30)])
    box = guess_facecam(an)
    assert box == old_guess_facecam(an)
    assert all(type(v) is float for v in box)

import subprocess
import sys

import numpy as np
import pytest

from clippy import tracking
from clippy.tools import ClippyError
from clippy.tracking import TemplateTracker, Tracked, follow

TEXTURE = np.random.default_rng(7).integers(60, 255, (40, 40, 3), dtype=np.uint8)


def scene(x, y, visible=True, noise=0):
    frame = np.full((240, 320, 3), 30, np.uint8)
    frame[::7] = 38
    if visible:
        frame[y:y + 40, x:x + 40] = TEXTURE
    if noise:
        frame = np.clip(frame.astype(int) + np.random.default_rng(x).integers(-noise, noise + 1, frame.shape), 0, 255).astype(np.uint8)
    return frame


def test_the_baseline_follows_a_moving_square_and_keeps_a_high_confidence():
    tracker = TemplateTracker()
    tracker.start(scene(20, 100), (20, 100, 40, 40))
    for i in range(1, 25):
        x, y = 20 + 7 * i, 100 + 2 * i
        result = tracker.update(scene(x, y, noise=6))
        assert result.confidence > 0.85 and result.found()
        assert abs(result.box[0] - x) <= 1 and abs(result.box[1] - y) <= 1 and result.box[2:] == (40.0, 40.0)


def test_it_loses_the_square_with_a_low_confidence_when_it_disappears_and_finds_it_again():
    tracker = TemplateTracker()
    tracker.start(scene(100, 100), (100, 100, 40, 40))
    assert tracker.update(scene(106, 100)).found()
    for _ in range(3):
        gone = tracker.update(scene(0, 0, visible=False))
        assert gone.confidence < tracking.MIN_CONFIDENCE and not gone.found()
        assert gone.box == (106.0, 100.0, 40.0, 40.0)
    back = tracker.update(scene(130, 110))
    assert back.found() and abs(back.box[0] - 130) <= 1 and abs(back.box[1] - 110) <= 1


def test_a_box_that_is_too_small_or_not_started_is_refused_with_a_catalogue_error():
    with pytest.raises(ClippyError) as small:
        TemplateTracker().start(scene(0, 0), (10, 10, 3, 3))
    assert small.value.key == "error.track_box"
    with pytest.raises(ClippyError) as early:
        TemplateTracker().update(scene(0, 0))
    assert early.value.key == "error.track_not_started"


def test_follow_gives_the_path_as_fractions_of_the_frame_and_ends_where_the_target_is_lost():
    frames = [(i / 10, scene(20 + 10 * i, 100)) for i in range(10)] + [(1.0 + i / 10, scene(0, 0, visible=False))
                                                                       for i in range(5)]
    path = follow(frames, (20, 100, 40, 40), rate=10.0)
    assert path is not None and len(path.times) == 10 and path.times[0] == 0.0 and path.times[-1] == 0.9
    assert path.boxes[0] == pytest.approx((20 / 320, 100 / 240, 40 / 320, 40 / 240))
    assert path.boxes[-1][0] == pytest.approx(110 / 320, abs=0.01)
    assert follow([], (0, 0, 20, 20)) is None


def test_follow_samples_about_ten_times_a_second_and_accepts_any_tracker():
    class Fixed:
        def start(self, frame, box):
            self.box = box

        def update(self, frame):
            return Tracked(self.box, 0.9)

    frames = [(i / 25, scene(50, 50)) for i in range(50)]
    path = follow(frames, (50, 50, 40, 40), Fixed(), rate=25.0)
    assert len(path.times) == 25 and path.times[1] == 0.08


def test_no_optional_tracking_package_is_imported_when_the_module_loads():
    code = ("import sys, clippy.tracking; bad = [m for m in ('mediapipe', 'sam2', 'torch') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0

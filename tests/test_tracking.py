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


def test_follow_gives_the_path_as_fractions_of_the_frame_in_one_run_when_the_target_is_never_lost():
    frames = [(i / 10, scene(20 + 10 * i, 100)) for i in range(10)]
    path = follow(frames, (20, 100, 40, 40), rate=10.0, until=1.0)
    assert path is not None and len(path.runs) == 1 and not path.covers and path.sure == 1.0 and path.regained
    run = path.runs[0]
    assert len(run.track.times) == 10 and run.track.times[0] == 0.0 and run.track.times[-1] == 0.9 and run.end == 1.0
    assert run.track.boxes[0] == pytest.approx((20 / 320, 100 / 240, 40 / 320, 40 / 240))
    assert run.track.boxes[-1][0] == pytest.approx(110 / 320, abs=0.01)
    assert follow([], (0, 0, 20, 20)) is None


class Scripted:
    """A tracker that says what the script says: a confidence per frame, the box standing still."""

    def __init__(self, confidences):
        self.confidences, self.at, self.lost = list(confidences), 0, 0

    def start(self, frame, box):
        self.box = box

    def update(self, frame):
        sure = self.confidences[self.at]
        self.at += 1
        self.lost = 0 if sure >= tracking.MIN_CONFIDENCE else self.lost + 1
        return Tracked(self.box, sure, (self.box[0] - 10 * self.lost, self.box[1] - 10 * self.lost,
                                        self.box[2] + 20 * self.lost, self.box[3] + 20 * self.lost))


def timed(n, rate=10.0):
    return [(i / rate, scene(0, 0, visible=False)) for i in range(n)]


def test_a_loss_longer_than_the_grace_ends_the_run_and_the_patch_grows_until_the_target_is_found_again():
    sure = [0.9] * 5 + [0.1] * 20 + [0.9] * 5
    path = follow(timed(30), (100, 100, 40, 40), Scripted(sure[1:]), rate=10.0, until=3.0)
    assert [(r.start, round(r.end, 2)) for r in path.runs] == [(0.0, 0.9), (2.5, 3.0)]
    assert path.regained and path.sure == pytest.approx(10 / 30)
    assert path.covers[0].start == pytest.approx(0.9) and path.covers[-1].end == pytest.approx(2.5)
    areas = [c.box[2] * c.box[3] for c in path.covers]
    assert len(areas) >= 3 and areas == sorted(areas) and areas[-1] > areas[0]
    assert path.lost_seconds == 1.6
    assert all(a.end == b.start for a, b in zip(path.covers, path.covers[1:]))


def test_a_loss_that_lasts_to_the_end_is_covered_to_the_end_of_the_span():
    path = follow(timed(20), (100, 100, 40, 40), Scripted([0.9] * 4 + [0.0] * 15), rate=10.0, until=2.5)
    assert not path.regained and len(path.runs) == 1 and path.runs[0].end == pytest.approx(0.9)
    assert path.covers[0].start == pytest.approx(0.9) and path.covers[-1].end == pytest.approx(2.5)


def test_a_loss_within_the_grace_is_no_loss_and_leaves_one_run():
    path = follow(timed(12), (100, 100, 40, 40), Scripted([0.9, 0.9, 0.1, 0.1, 0.1, 0.9] + [0.9] * 5), rate=10.0)
    assert len(path.runs) == 1 and not path.covers and path.lost_seconds == 0.0


def test_many_losses_are_capped_by_one_cover_over_everything_after_the_last_patch_kept():
    script = ([0.9] * 3 + [0.0] * 6) * 12
    path = follow(timed(len(script) + 1), (100, 100, 40, 40), Scripted(script), rate=10.0, until=11.0)
    assert len(path.runs) + len(path.covers) == tracking.MAX_PATCHES
    assert path.covers[-1].end == 11.0 and path.covers[-1].start > 3.0


def test_a_tracker_that_gives_no_area_is_covered_by_a_grown_search_window():
    class Bare(Scripted):
        def update(self, frame):
            result = super().update(frame)
            return Tracked(result.box, result.confidence)

    path = follow(timed(12), (100, 100, 40, 40), Bare([0.0] * 12), rate=10.0, until=1.2)
    assert path.covers and path.covers[0].box[2] > 40 / 320


def test_follow_samples_about_ten_times_a_second_and_accepts_any_tracker():
    class Fixed:
        def start(self, frame, box):
            self.box = box

        def update(self, frame):
            return Tracked(self.box, 0.9)

    frames = [(i / 25, scene(50, 50)) for i in range(50)]
    path = follow(frames, (50, 50, 40, 40), Fixed(), rate=25.0)
    assert len(path.runs[0].track.times) == 25 and path.runs[0].track.times[1] == 0.08


def test_no_optional_tracking_package_is_imported_when_the_module_loads():
    code = ("import sys, clippy.tracking; bad = [m for m in ('mediapipe', 'sam2', 'torch') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_the_template_follows_what_the_target_looks_like_now_and_never_a_weak_match():
    first, second = TEXTURE, np.random.default_rng(8).integers(60, 255, (40, 40, 3), dtype=np.uint8)
    tracker = TemplateTracker()
    tracker.start(scene(40, 100), (40, 100, 40, 40))
    for i in range(1, 16):
        mix = (first * (1 - i / 15) + second * (i / 15)).astype(np.uint8)
        frame = scene(40 + 8 * i, 100, visible=False)
        frame[100:140, 40 + 8 * i:80 + 8 * i] = mix
        found = tracker.update(frame)
        assert found.found() and abs(found.box[0] - (40 + 8 * i)) <= 1
    weak = tracker.template.copy()
    assert not tracker.update(scene(0, 0, visible=False)).found()
    assert np.array_equal(tracker.template, weak)


def test_a_lost_template_reports_the_window_it_searched_and_it_grows():
    tracker = TemplateTracker()
    tracker.start(scene(100, 100), (100, 100, 40, 40))
    areas = [tracker.update(scene(0, 0, visible=False)).area for _ in range(3)]
    sizes = [a[2] * a[3] for a in areas]
    assert sizes == sorted(sizes) and sizes[2] > sizes[0]


def face(x, y, colour=(120, 150, 215)):
    frame = np.full((240, 320, 3), 30, np.uint8)
    noise = np.random.default_rng(x + y).integers(-25, 26, (40, 40, 3))
    frame[y:y + 40, x:x + 40] = np.clip(np.array(colour) + noise, 0, 255)
    return frame


class Seen:
    """A face detector that sees what the script says on each call: lists of (box, score)."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def __call__(self, frame):
        self.calls += 1
        return self.script[min(self.calls - 1, len(self.script) - 1)]


def test_a_face_is_followed_by_detection_to_the_nearest_face_that_looks_like_it():
    near, other = ((60, 100, 40, 40), 0.9), ((200, 100, 40, 40), 0.9)
    follower = tracking.FaceFollower(Seen([[near], [((70, 100, 40, 40), 0.9), other], [((80, 102, 40, 40), 0.95), other]]))
    follower.start(face(60, 100), (55, 95, 50, 50))
    for x in (70, 80):
        result = follower.update(face(x, 100))
        assert result.found() and result.box[0] == x
    assert result.confidence == 0.95


def test_a_cut_to_another_person_is_not_followed_even_where_a_face_stands_in_reach():
    follower = tracking.FaceFollower(Seen([[((60, 100, 40, 40), 0.9)], [((64, 100, 40, 40), 0.9)]]))
    follower.start(face(60, 100), (55, 95, 50, 50))
    result = follower.update(face(64, 100, colour=(200, 60, 30)))
    assert not result.found() and result.area is not None


def test_frames_without_a_detection_are_bridged_by_the_template_and_then_the_face_is_lost():
    def textured(x):
        frame = scene(0, 0, visible=False)
        frame[100:140, x:x + 40] = TEXTURE
        return frame

    follower = tracking.FaceFollower(Seen([[((60, 100, 40, 40), 0.9)], []]))
    follower.start(textured(60), (55, 95, 50, 50))
    for x in range(64, 64 + 4 * tracking.BRIDGE_FRAMES, 4):
        bridged = follower.update(textured(x))
        assert bridged.found() and abs(bridged.box[0] - x) <= 1
    gone = follower.update(textured(120))
    assert not gone.found() and gone.area[2] > 40
    wider = follower.update(textured(120)).area
    assert wider[2] > gone.area[2]


def test_a_lost_face_is_found_again_where_it_comes_back_within_the_growing_reach():
    script = [[((60, 100, 40, 40), 0.9)]] + [[]] * 15 + [[((110, 100, 40, 40), 0.9)]]
    follower = tracking.FaceFollower(Seen(script))
    follower.start(face(60, 100), (55, 95, 50, 50))
    results = [follower.update(face(0, 0, colour=(30, 30, 30))) for _ in range(15)]
    assert not any(r.found() for r in results[tracking.BRIDGE_FRAMES:])
    back = follower.update(face(110, 100))
    assert back.found() and back.box[0] == 110


def test_the_follower_is_chosen_by_what_the_box_holds_and_a_box_without_a_face_is_refused_by_it():
    frame = face(60, 100)
    seen = Seen([[((60, 100, 40, 40), 0.9)]])
    assert isinstance(tracking.chosen(frame, (55, 95, 50, 50), seen), tracking.FaceFollower)
    assert isinstance(tracking.chosen(frame, (250, 20, 50, 50), seen), TemplateTracker)
    assert isinstance(tracking.chosen(frame, (55, 95, 50, 50), Seen([[]])), TemplateTracker)
    with pytest.raises(ClippyError) as caught:
        tracking.FaceFollower(Seen([[]])).start(frame, (55, 95, 50, 50))
    assert caught.value.key == "error.track_no_face"
    with pytest.raises(ClippyError) as early:
        tracking.FaceFollower(Seen([[]])).update(frame)
    assert early.value.key == "error.track_not_started"


def test_the_job_reports_a_lost_thing_as_a_note_after_the_new_version():
    from clippy.editing.service import EditOutcome, NewVersion
    from clippy.web.handlers import EditJob

    class Ctx:
        def __init__(self):
            self.said = []

        def store(self, number, version, *rest):
            return {"version": version}

        def say(self, text, **kw):
            self.said.append(("say", kw.get("kind")))

        def note(self, key, **params):
            self.said.append((key, params))

    info = {"notices": [{"key": "note.follow_gone", "params": {"layer": "region-1", "seconds": 3.2}}]}
    ctx = Ctx()
    outcome = EditOutcome(2, "Hid it.", version=NewVersion({}, info, "a.mp4", "a.jpg", "a.txt", "{}"))
    assert EditJob.report(ctx, {"number": 2, "version": 1}, outcome) == 1
    assert ctx.said == [("say", "changes"), ("note.follow_gone", {"layer": "region-1", "seconds": 3.2})]
    from clippy import i18n
    assert "3.2 s" in i18n.t("note.follow_gone", layer="region-1", seconds=3.2)


def test_the_notices_of_a_render_name_each_followed_layer_that_was_lost():
    from clippy.editing.render.finishing import FinishingRenderer
    again = tracking.Followed((), (tracking.Cover(1.0, 2.0, (0, 0, 1, 1)),), 0.5, True)
    gone = tracking.Followed((), (tracking.Cover(1.0, 4.0, (0, 0, 1, 1)),), 0.2, False)
    fine = tracking.Followed((), (), 1.0, True)
    assert FinishingRenderer._notices({"a": again, "b": gone, "c": fine}) == [
        {"key": "note.follow_lost", "params": {"layer": "a", "seconds": 1.0}},
        {"key": "note.follow_gone", "params": {"layer": "b", "seconds": 3.0}}]

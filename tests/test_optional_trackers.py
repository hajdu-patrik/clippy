import subprocess
import sys
import types

import numpy as np
import pytest

from clippy import optional_trackers, tracking
from clippy.cli import build_parser, options_from_args
from clippy.editing.render.finishing import FinishingRenderer
from clippy.editing.render.planner import TimelineRenderer
from clippy.optional_trackers import Sam2Tracker, chosen_by_option, mediapipe_faces
from clippy.pipeline import Options
from clippy.tools import ClippyError
from test_tracking import TEXTURE, scene


def module(name, **attrs):
    made = types.ModuleType(name)
    made.__dict__.update(attrs)
    return made


def install(monkeypatch, *modules):
    for made in modules:
        monkeypatch.setitem(sys.modules, made.__name__, made)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "blaze_face.tflite"
    path.write_bytes(b"x")
    return str(path)


class FakeDetector:
    def __init__(self, found):
        self.found, self.images = found, []

    def detect(self, image):
        self.images.append(image)
        return types.SimpleNamespace(detections=[
            types.SimpleNamespace(bounding_box=types.SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h),
                                  categories=[types.SimpleNamespace(score=s)]) for (x, y, w, h), s in self.found])


def fake_mediapipe(detector):
    given = {}
    vision = module("mediapipe.tasks.python.vision",
                    RunningMode=types.SimpleNamespace(IMAGE="image"),
                    FaceDetectorOptions=lambda **kw: given.update(kw) or kw,
                    FaceDetector=types.SimpleNamespace(create_from_options=lambda options: detector))
    core = module("mediapipe.tasks.python.core", base_options=types.SimpleNamespace(BaseOptions=lambda **kw: kw))
    python = module("mediapipe.tasks.python", core=core, vision=vision)
    tasks = module("mediapipe.tasks", python=python)
    root = module("mediapipe", tasks=tasks, ImageFormat=types.SimpleNamespace(SRGB="srgb"),
                  Image=lambda image_format, data: types.SimpleNamespace(format=image_format, data=data))
    return (root, tasks, python, core, vision), given


def test_the_mediapipe_detector_gives_boxes_in_the_frame_s_pixels_with_their_scores(monkeypatch, model):
    detector = FakeDetector([((60, 100, 40, 40), 0.8)])
    modules, given = fake_mediapipe(detector)
    install(monkeypatch, *modules)
    found = mediapipe_faces(model)(scene(60, 100))
    assert found == [((60.0, 100.0, 40.0, 40.0), 0.8)]
    assert given["base_options"] == {"model_asset_path": model} and detector.images[0].format == "srgb"
    assert detector.images[0].data.shape == (240, 320, 3)


def test_a_face_in_the_box_makes_the_mediapipe_follower_and_anything_else_the_template(monkeypatch, model):
    modules, _ = fake_mediapipe(FakeDetector([((60, 100, 40, 40), 0.8)]))
    install(monkeypatch, *modules)
    assert isinstance(chosen_by_option("mediapipe", model, scene(60, 100), (55, 95, 50, 50), lambda f: []), tracking.FaceFollower)
    assert isinstance(chosen_by_option("mediapipe", model, scene(60, 100), (250, 20, 50, 50), lambda f: []), tracking.TemplateTracker)


def test_auto_is_the_choice_the_tracker_made_before_the_option_existed():
    seen = lambda frame: [((60, 100, 40, 40), 0.9)]
    frame = scene(60, 100)
    assert isinstance(chosen_by_option("auto", "", frame, (55, 95, 50, 50), seen), tracking.FaceFollower)
    assert isinstance(chosen_by_option("auto", "", frame, (250, 20, 50, 50), seen), tracking.TemplateTracker)


@pytest.mark.parametrize("kind", ["mediapipe", "sam2"])
def test_a_package_that_is_not_installed_is_a_catalogue_error_naming_it(monkeypatch, model, tmp_path, kind):
    for name in ("mediapipe", "sam2", "sam2.build_sam", "sam2.sam2_image_predictor"):
        monkeypatch.setitem(sys.modules, name, None)
    checkpoint = tmp_path / "sam2.1_hiera_tiny.pt"
    checkpoint.write_bytes(b"x")
    with pytest.raises(ClippyError) as caught:
        mediapipe_faces(model) if kind == "mediapipe" else Sam2Tracker(str(checkpoint))
    assert caught.value.key == "error.tracker_extra" and caught.value.params["tracker"] == kind


@pytest.mark.parametrize("path", ["", "no-such-file.pt"])
def test_a_missing_model_file_is_a_catalogue_error_before_any_package_is_imported(path):
    for build in (mediapipe_faces, Sam2Tracker):
        with pytest.raises(ClippyError) as caught:
            build(path)
        assert caught.value.key == "error.tracker_model"


class FakePredictor:
    """A SAM 2 image predictor whose mask is the square the script says on each call (None: an empty mask)."""

    def __init__(self, script):
        self.script, self.calls, self.boxes = list(script), 0, []

    def set_image(self, image):
        self.image = image

    def predict(self, box, multimask_output):
        self.boxes.append(box)
        square = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        mask = np.zeros((1, *self.image.shape[:2]), np.float32)
        if square:
            x, y, w, h = square
            mask[0, y:y + h, x:x + w] = 1.0
        return mask, np.array([0.9]), None


def fake_sam2(monkeypatch, predictor, built):
    install(monkeypatch,
            module("sam2"),
            module("sam2.build_sam", build_sam2=lambda config, path, device: built.update(config=config, path=path, device=device) or "model"),
            module("sam2.sam2_image_predictor", SAM2ImagePredictor=lambda model: predictor))


def test_sam2_follows_the_mask_inside_a_box_around_the_last_place_and_loses_what_does_not_look_like_it(monkeypatch, tmp_path):
    checkpoint = tmp_path / "sam2.1_hiera_tiny.pt"
    checkpoint.write_bytes(b"x")
    predictor, built = FakePredictor([(62, 100, 40, 40), (63, 100, 40, 40), None, (64, 100, 40, 40)]), {}
    fake_sam2(monkeypatch, predictor, built)
    tracker = Sam2Tracker(str(checkpoint))
    assert built == {"config": "configs/sam2.1/sam2.1_hiera_t.yaml", "path": str(checkpoint), "device": "cpu"}
    first = scene(60, 100)
    first[100:140, 60:100] = TEXTURE
    tracker.start(first, (60, 100, 40, 40))

    def frame(x):
        out = scene(0, 0, visible=False)
        out[100:140, x:x + 40] = TEXTURE
        return out

    moved = tracker.update(frame(62))
    assert moved.found() and moved.confidence == pytest.approx(0.9) and abs(moved.box[0] - 62) <= 1 and moved.box[2:] == (40.0, 40.0)
    assert predictor.boxes[0][0] < 60 and predictor.boxes[0][2] > 100
    assert tracker.update(frame(63)).found()
    empty = tracker.update(frame(63))
    assert not empty.found() and empty.area is not None
    wider = tracker.update(frame(64))
    assert wider.found() and predictor.boxes[3][2] - predictor.boxes[3][0] > predictor.boxes[1][2] - predictor.boxes[1][0]
    elsewhere = scene(0, 0, visible=False)
    predictor.script = [(200, 20, 40, 40)]
    assert not tracker.update(elsewhere).found()


def test_a_checkpoint_not_named_like_a_sam2_one_is_refused(tmp_path):
    odd = tmp_path / "weights.pt"
    odd.write_bytes(b"x")
    with pytest.raises(ClippyError) as caught:
        Sam2Tracker(str(odd))
    assert caught.value.key == "error.tracker_model"


def test_loading_the_adapters_imports_no_optional_package():
    code = ("import sys, clippy.optional_trackers, clippy.cli; "
            "bad = [m for m in ('mediapipe', 'sam2', 'torch') if m in sys.modules]; sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_the_tracker_is_chosen_only_by_the_option_and_nothing_is_asked_by_default():
    parser = build_parser()
    asked = options_from_args(parser.parse_args(["v.mp4", "--tracker", "sam2", "--tracker-model", "m.pt"]))
    assert (asked.tracker, asked.tracker_model) == ("sam2", "m.pt")
    plain = options_from_args(parser.parse_args(["v.mp4"]))
    assert (plain.tracker, plain.tracker_model) == ("auto", "") == (Options().tracker, Options().tracker_model)
    with pytest.raises(SystemExit):
        parser.parse_args(["v.mp4", "--tracker", "other"])
    assert optional_trackers.CHOICES == ("auto", "mediapipe", "sam2")


def test_the_option_reaches_the_region_follower_through_the_renderers(monkeypatch):
    project = types.SimpleNamespace(opts=Options(tracker="sam2", tracker_model="m.pt", encoder="x264"))
    assert TimelineRenderer(project, store=None).finisher.tracker == ("sam2", "m.pt")
    assert TimelineRenderer(types.SimpleNamespace(), store=None).finisher.tracker == ("auto", "")
    seen = {}
    monkeypatch.setattr("clippy.editing.render.finishing.follow_region",
                        lambda layer, timeline, base, tracker: seen.update(tracker=tracker) or None)
    layer = types.SimpleNamespace(follow=True, id="r")
    timeline = types.SimpleNamespace(layers_of=lambda kind: [layer])
    assert FinishingRenderer(tracker=("mediapipe", "m.tflite"))._followed(timeline, None) == {}
    assert seen["tracker"] == ("mediapipe", "m.tflite")

"""Trackers that need an optional package and a model file, chosen only by the `tracker` option and the path in
`tracker_model`: MediaPipe's BlazeFace as the face detector of the face follower (its Python package has no tracker of
its own), and SAM 2 as a tracker that segments each frame from the last box. Their packages are imported when one is
asked for, never at load; a missing package or model file is an error of the catalogue."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .tools import ClippyError
from .tracking import MIN_LOOK, Faces, Rect, Tracked, Tracker, chosen, colour_look, colour_match, crop_box

CHOICES = ("auto", "mediapipe", "sam2")
SAM2_CONFIGS = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}
SAM2_MARGIN = 0.15
SAM2_GROWTH = 0.15
SAM2_MIN_MASK = 0.02


def _model(kind: str, path: str) -> str:
    if not path or not Path(path).is_file():
        raise ClippyError(key="error.tracker_model", tracker=kind, path=path or "-")
    return str(path)


def _missing(kind: str, exc: ImportError) -> ClippyError:
    return ClippyError(key="error.tracker_extra", tracker=kind, name=exc.name or kind)


def mediapipe_faces(model: str) -> Faces:
    """MediaPipe's face detector (BlazeFace, a .tflite file) as the detection of a face follower; its boxes are
    squares, in the pixels of the frame it is given."""
    path = _model("mediapipe", model)
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import core, vision
    except ImportError as exc:
        raise _missing("mediapipe", exc) from exc
    options = vision.FaceDetectorOptions(base_options=core.base_options.BaseOptions(model_asset_path=path),
                                         running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5)
    detector = vision.FaceDetector.create_from_options(options)

    def detect(frame: np.ndarray):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [((float(d.bounding_box.origin_x), float(d.bounding_box.origin_y), float(d.bounding_box.width),
                  float(d.bounding_box.height)), float(d.categories[0].score)) for d in found.detections]

    return detect


def chosen_by_option(kind: str, model: str, frame: np.ndarray, box: Rect, default: Faces) -> Tracker:
    """The tracker for a box on its first frame: the one the `tracker` option names, else the automatic choice. MediaPipe
    only replaces the face detector, so a box with no face in it is still followed by template matching."""
    if kind == "sam2":
        return Sam2Tracker(model)
    return chosen(frame, box, mediapipe_faces(model) if kind == "mediapipe" else default)


class Sam2Tracker:
    """SAM 2's image predictor prompted on every frame with a box of the start box's size around the last place (a
    little wider, and wider for every frame lost): the new place is the centre of the mask inside that prompt and the
    confidence is the mask's predicted quality, which counts only while the mask fills part of the prompt and still looks
    like the first frame's thing, since SAM 2 will segment whatever stands in a box. Runs on the CPU; the checkpoint is
    a SAM 2 or SAM 2.1 file named as the project names them (hiera_tiny...)."""

    def __init__(self, checkpoint: str):
        path = _model("sam2", checkpoint)
        size = next((c for name, c in SAM2_CONFIGS.items() if f"hiera_{name}" in Path(path).name), None)
        if size is None:
            raise ClippyError(key="error.tracker_model", tracker="sam2", path=path)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise _missing("sam2", exc) from exc
        family = "sam2.1" if "sam2.1" in Path(path).name else "sam2"
        config = f"configs/{family}/{family}_hiera_{size}.yaml"
        self.predictor = SAM2ImagePredictor(build_sam2(config, path, device="cpu"))
        self.box: Rect = (0.0, 0.0, 0.0, 0.0)
        self.look: np.ndarray | None = None
        self.lost = 0

    def start(self, frame: np.ndarray, box: Rect) -> None:
        self.box = crop_box(frame, box)
        self.look, self.lost = colour_look(frame, self.box), 0

    def update(self, frame: np.ndarray) -> Tracked:
        if self.look is None:
            raise ClippyError(key="error.track_not_started")
        height, width = frame.shape[:2]
        x, y, w, h = self.box
        grow = 1 + SAM2_MARGIN + SAM2_GROWTH * self.lost
        x0, y0 = max(0.0, x + w / 2 - w * grow / 2), max(0.0, y + h / 2 - h * grow / 2)
        x1, y1 = min(float(width), x + w / 2 + w * grow / 2), min(float(height), y + h / 2 + h * grow / 2)
        area = (x0, y0, x1 - x0, y1 - y0)
        self.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        masks, scores, _ = self.predictor.predict(box=np.array([x0, y0, x1, y1]), multimask_output=False)
        inside = np.zeros(masks[0].shape, bool)
        inside[int(y0):int(y1), int(x0):int(x1)] = masks[0][int(y0):int(y1), int(x0):int(x1)] > 0.5
        ys, xs = np.nonzero(inside)
        if len(xs) < SAM2_MIN_MASK * area[2] * area[3]:
            self.lost += 1
            return Tracked(self.box, 0.0, area)
        found = (float(xs.mean()) - w / 2, float(ys.mean()) - h / 2, w, h)
        found = (min(max(found[0], 0.0), width - w), min(max(found[1], 0.0), height - h), w, h)
        if colour_match(self.look, colour_look(frame, found)) < MIN_LOOK:
            self.lost += 1
            return Tracked(self.box, 0.0, area)
        self.box, self.lost = found, 0
        return Tracked(found, float(min(max(scores[0], 0.0), 1.0)), area)

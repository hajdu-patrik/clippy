from __future__ import annotations

import cv2
import numpy as np

from clippy.editing.render import scenes
from clippy.editing.render.scenes import (MAX_ZOOM, CameraMove, PhoneLayout, SceneEvent, apply_camera, camera_zoom,
                                          compose_phone, diagonal_wipe, draw_confetti, draw_notification, draw_tap,
                                          filter_usable_frames, is_usable_shot, project_point, resolve_events,
                                          sfx_for_events, tap_indicator_state)


def test_tap_indicator_lands_within_two_pixels_of_target_center():
    layout = PhoneLayout(x=210, y=490, width=660, height=1215)
    target_norm = (0.5, 0.72)
    target_px = layout.screen_point(*target_norm)

    words = [{"word": "Nyomd", "start": 1.0, "end": 1.3}, {"word": "jelentkezem,", "start": 1.5, "end": 2.1}]
    resolved = resolve_events([SceneEvent(on_word="jelentkezem", do="tap", offset=0.25, target="submit")],
                              words, targets={"submit": target_norm})
    assert len(resolved) == 1 and resolved[0].at == 1.75
    assert sfx_for_events(resolved) == [{"sound": "click", "at": 1.75, "gain_db": -10.0}]

    assert tap_indicator_state(1.0, 1.75, target_px) is None
    gliding = tap_indicator_state(1.4, 1.75, target_px)
    assert gliding is not None and gliding[2] == 0.0 and gliding[0] > target_px[0]

    at_tap = tap_indicator_state(1.75, 1.75, target_px)
    assert at_tap is not None
    canvas = np.zeros((1920, 1080, 3), dtype=np.uint8)
    screen = np.full((1215, 660, 3), 30, dtype=np.uint8)
    framed = compose_phone(canvas, screen, layout)
    drawn = draw_tap(framed, at_tap[0], at_tap[1], press=0.0, accent_bgr=(0, 255, 255))

    yellow_mask = (drawn[:, :, 1] > 240) & (drawn[:, :, 2] > 240) & (drawn[:, :, 0] < 30)
    ys, xs = np.nonzero(yellow_mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    assert abs(cx - target_px[0]) <= 2.0 and abs(cy - target_px[1]) <= 2.0


def test_camera_clamps_zoom_ramps_smoothly_and_protects_header_band():
    move = CameraMove(enter=2.0, exit=5.0, target_x=0.5, target_y=0.75, zoom=1.45, ramp=0.9)
    z0, _, _ = camera_zoom(1.0, move)
    z_mid, _, _ = camera_zoom(1.55, move)
    z_hold, _, cy_hold = camera_zoom(3.0, move)
    z_end, _, _ = camera_zoom(6.0, move)
    assert z0 == 1.0 and 1.0 < z_mid < MAX_ZOOM and z_hold == MAX_ZOOM and cy_hold == 0.75 and z_end == 1.0

    frame = np.full((1920, 1080, 3), 200, dtype=np.uint8)
    zoomed = apply_camera(frame, z_hold, 0.5, 0.75, header_band_height=180, header_bgr=(14, 16, 22))
    assert zoomed.shape == frame.shape
    assert tuple(int(v) for v in zoomed[90, 540]) == (14, 16, 22)

    px, py = project_point(540.0, 960.0, (1080, 1920), 1.0, 0.5, 0.5)
    assert (px, py) == (540.0, 960.0)


def test_notification_confetti_diagonal_wipe_and_weak_shot_filter():
    a = np.full((480, 270, 3), (20, 30, 40), dtype=np.uint8)
    b = np.full((480, 270, 3), (200, 180, 160), dtype=np.uint8)
    wiped = diagonal_wipe(a, b, 0.5)
    assert tuple(int(v) for v in wiped[10, 10]) == (200, 180, 160)
    assert tuple(int(v) for v in wiped[470, 260]) == (20, 30, 40)

    notified = draw_notification(np.zeros((1920, 1080, 3), dtype=np.uint8), "You won!", "Check details", 1.0)
    assert notified[240:410, 100:980].sum() > 0

    burst = draw_confetti(np.zeros((1920, 1080, 3), dtype=np.uint8), 0.35)
    assert burst.sum() > 0

    dark = np.full((360, 640, 3), 10, dtype=np.uint8)
    blurry = np.full((360, 640, 3), 140, dtype=np.uint8)
    sharp = np.full((360, 640, 3), 120, dtype=np.uint8)
    for x in range(20, 620, 20):
        cv2.line(sharp, (x, 20), (x, 340), (255, 255, 255), 3)
    assert not is_usable_shot(dark)
    assert not is_usable_shot(blurry)
    assert is_usable_shot(sharp)
    assert filter_usable_frames([dark, blurry, sharp]) == [2]
    assert scenes.PhoneLayout().forbidden_rect()[2] > 0.5

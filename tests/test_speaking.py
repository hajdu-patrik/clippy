import numpy as np

from clippy import speaking
from clippy.analysis import ClipAnalysis, FaceObs
from clippy.director import plan_frames

FPS, HOP = 25.0, 0.04


def talk(n, spans, seed):
    rng = np.random.default_rng(seed)
    pulse = (np.sin(np.arange(n) * 2 * np.pi * 3.0 / FPS) > 0).astype(float)
    on = np.zeros(n)
    for a, b in spans:
        on[a:b] = 1.0
    return pulse * on, rng


def scene(n, speakers, seed=1, noise_at=None):
    """Two faces side by side; speakers = {track: [(a, b), ...]}; returns the analysis and the voice envelope."""
    voice = np.full(n, -60.0)
    mouth = {}
    for track, spans in speakers.items():
        sound, rng = talk(n, spans, seed + track)
        mouth[track] = sound * 0.2 + rng.random(n) * 0.01
        voice = np.maximum(voice, np.where(sound > 0, -20.0, -60.0))
    if noise_at is not None:
        a, b = noise_at
        voice[a:b] = -20.0
    frames = []
    for i in range(n):
        frames.append([FaceObs(cx - 0.05, 0.3, 0.1, 0.14, 0.9, 0.34, track, float(mouth[track][i]))
                       for track, cx in ((1, 0.3), (2, 0.7))])
    return ClipAnalysis(FPS, n, 1920, 1080, frames, [0], "test"), voice


def test_the_face_whose_mouth_follows_the_voice_wins():
    an, voice = scene(250, {1: [(0, 250)], 2: []})
    cue = speaking.cue_for(an, voice, HOP)
    assert (cue.speaker[40:] == 1).all()
    assert cue.exchanges == ()


def test_a_short_noise_does_not_switch_the_speaker():
    an, voice = scene(300, {1: [(0, 300)], 2: []}, noise_at=(150, 156))
    noisy = ClipAnalysis(FPS, 300, 1920, 1080, [list(f) for f in an.faces], [0], "test")
    for i in range(150, 156):
        noisy.faces[i][1].mouth = 0.2 if i % 2 else 0.0
    cue = speaking.cue_for(noisy, voice, HOP)
    assert (cue.speaker[40:] == 1).all()


def test_a_sustained_handover_switches_after_the_hold():
    an, voice = scene(500, {1: [(0, 250)], 2: [(250, 500)]})
    cue = speaking.cue_for(an, voice, HOP)
    assert cue.speaker[200] == 1 and cue.speaker[499] == 2
    first = int(np.argmax(cue.speaker == 2))
    assert 250 <= first <= 250 + int(speaking.WINDOW * FPS) + int(speaking.HOLD * FPS)


def test_a_steady_voice_gives_no_cue():
    an, _ = scene(200, {1: [(0, 200)], 2: []})
    cue = speaking.cue_for(an, np.full(200, -30.0), HOP)
    assert cue.exchanges == () and not len(cue.speaker)


def test_an_exchange_gives_a_split_in_the_auto_layout_only():
    spans = {1: [(a, a + 50) for a in range(0, 500, 100)], 2: [(a, a + 50) for a in range(50, 500, 100)]}
    an, voice = scene(500, spans)
    cue = speaking.cue_for(an, voice, HOP)
    assert cue.exchanges and cue.exchanges[0][1] - cue.exchanges[0][0] >= speaking.EXCHANGE_MIN * FPS
    plans, shots = plan_frames(an, "auto", voice=(voice, HOP))
    assert any(mode == "split" for _, _, mode in shots)
    assert plans[250].mode == "split"
    fixed, shots = plan_frames(an, "face", voice=(voice, HOP))
    assert {mode for _, _, mode in shots} == {"crop"} and fixed[250].mode == "crop"


def test_one_person_talking_stays_a_single_shot_and_off_means_unchanged():
    an, voice = scene(250, {1: [(0, 250)], 2: []})
    on, shots_on = plan_frames(an, "auto", voice=(voice, HOP))
    assert [m for _, _, m in shots_on] == ["crop"]
    exchange, ex_voice = scene(500, {1: [(a, a + 50) for a in range(0, 500, 100)],
                                     2: [(a, a + 50) for a in range(50, 500, 100)]})
    base, shots = plan_frames(exchange, "auto")
    again, same = plan_frames(exchange, "auto", voice=None)
    assert shots == same and base == again and all(m != "split" for _, _, m in shots)


def test_the_camera_leads_to_the_speaking_face_only_with_the_cue():
    an, voice = scene(500, {1: [(0, 500)], 2: []})
    rng = np.random.default_rng(5)
    for frame in an.faces:
        frame[1].mouth = float(rng.random() * 0.3)
        frame[1].w, frame[1].h = 0.13, 0.18
    without, _ = plan_frames(an, "face", punch=False)
    with_cue, _ = plan_frames(an, "face", punch=False, voice=(voice, HOP))
    assert abs(with_cue[450].cx - 0.3) < abs(without[450].cx - 0.3)


def test_the_option_is_off_by_default_and_reaches_the_render_settings():
    from clippy.cli import build_parser, options_from_args
    from clippy.pipeline import Options
    from clippy.render import RenderSettings

    assert Options().active_speaker is False and RenderSettings().active_speaker is False
    assert Options(active_speaker=True).render_settings("", None).active_speaker is True
    args = build_parser().parse_args(["x.mp4", "--active-speaker"])
    assert options_from_args(args).active_speaker is True

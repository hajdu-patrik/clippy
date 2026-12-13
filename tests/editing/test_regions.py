import subprocess
from pathlib import Path

import numpy as np
import pytest

from clippy.analysis import ClipAnalysis, FaceObs
from clippy.director import FramePlan
from clippy.editing.assets import AssetIndex
from clippy.editing.editor import Editor
from clippy.editing.factory import timeline_from_clip
from clippy.editing.operations import EditContext
from clippy.editing.operations.visual import HideRegion
from clippy.editing.planner import EditPlanner, EditRequest, PromptFormatter
from clippy.editing.render.base import BaseRender, BaseStore
from clippy.editing.render.finishing import FINAL, FinishingRenderer
from clippy.editing.render.graph import FilterGraph
from clippy.editing.render.layers import CompileContext, RegionStage
from clippy.editing.render.regions import lerp_expr, thinned
from clippy.editing.timeline import Box, ColorAdjust, ColorLayer, EffectLayer, RegionLayer, TimeRange
from clippy.editing.timeref import Clock, TimeResolver
from clippy.facetracks import FaceTrack, in_frame, output_tracks
from clippy.render import Encoder
from clippy.tools import ClippyError, ffmpeg_path
from clippy.tracking import Cover, Followed, Run

WORDS = [{"start": 0.2, "end": 0.6, "word": "Ez"}, {"start": 0.7, "end": 1.2, "word": "egy"},
         {"start": 1.3, "end": 2.0, "word": "próba."}]
STEPS = [round(0.1 * i, 3) for i in range(0, 51)]
LEFT = FaceTrack(1, tuple(STEPS), tuple((0.10 + 0.002 * i, 0.30, 0.20, 0.10) for i in range(len(STEPS))))
RIGHT = FaceTrack(2, (1.0, 1.1, 1.2), ((0.6, 0.3, 0.2, 0.1),) * 3)


def timeline():
    return timeline_from_clip({"start": 10, "end": 15, "hook": "Ezt nézd"}, {"cta": "Kövess!", "hook": True})


def base(tracks=()):
    return BaseRender(Path("base.mkv"), 5.0, 25.0, "25", WORDS, ((10.0, 15.0),), {"duration_out": 5.0}, tuple(tracks))


def context(tracks=()):
    return EditContext(assets=AssetIndex([]), resolver=TimeResolver(5.0, WORDS), clock=Clock(((10.0, 15.0),)),
                       source_duration=60.0, tracks={t.id: t for t in tracks})


def compile_graph(tl, tracks=(), tmp=Path(".")):
    ctx = CompileContext(FilterGraph(), tl, base(tracks), AssetIndex([]), tmp, "fonts", WORDS, None)
    FinishingRenderer(Encoder("x264"))._compile(ctx, FINAL, None, True)
    return ctx.graph.filter_complex()


def hide(tl, tracks=(), **fields):
    result = Editor().run(tl, [HideRegion(**fields)], context(tracks))
    return result


def at(a, b):
    return {"start": {"type": "at", "at": a}, "end": {"type": "at", "at": b}}


def test_a_timeline_without_a_region_builds_the_graph_it_built_before(tmp_path):
    tl = timeline().with_layer(EffectLayer(id="effect-1", effect="blur", span=TimeRange(start=1.0, end=2.0)))
    tl = tl.with_layer(ColorLayer(id="color", adjust=ColorAdjust(contrast=1.2)))
    assert compile_graph(tl, tmp=tmp_path) == (
        "[0:v]eq=brightness=0:contrast=1.2:saturation=1:gamma=1[p1];"
        "[p1]gblur=sigma=19.6:enable='between(t,1.000,2.000)'[p2];"
        "[p2]subtitles=filename=captions.ass:fontsdir=fonts[p3];"
        "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[p4];"
        "[p4]loudnorm=I=-14:TP=-1:LRA=11,aresample=48000[a5];"
        "[p3]scale=1080:1920:flags=lanczos,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:"
        "colorspace=bt709:range=tv[v6]")


def test_a_fixed_box_is_blurred_over_its_span_only(tmp_path):
    result = hide(timeline(), box=Box(x=0.1, y=0.2, w=0.3, h=0.1), span=at(1, 3))
    assert result.ok and result.changes[0].subject == "region_blur"
    layer = result.timeline.layer("region-1")
    assert (layer.span.start, layer.span.end, layer.track) == (1.0, 3.0, None)
    graph = compile_graph(result.timeline, tmp=tmp_path)
    assert graph.startswith(
        "[0:v]split=2[p1][p2];[p2]crop=324:192:x='108':y='384',gblur=sigma=42.2[p3];"
        "[p1][p3]overlay=x='108':y='384':eof_action=pass:enable='between(t,1.000,3.000)'[p4];")


def test_pixelate_shrinks_the_patch_and_scales_it_back_without_smoothing(tmp_path):
    result = hide(timeline(), effect="pixelate", strength=0.5, box=Box(x=0.0, y=0.0, w=0.5, h=0.25))
    graph = compile_graph(result.timeline, tmp=tmp_path)
    assert "crop=540:480:x='0':y='0',scale=8:7:flags=area,scale=540:480:flags=neighbor" in graph
    assert "enable='between(t,0.000,5.000)'" in graph


def test_a_face_track_moves_the_patch_along_a_straight_line_between_its_samples(tmp_path):
    tl = timeline()
    result = hide(tl, [LEFT], track=1, span=at(1, 2))
    assert result.ok and result.timeline.layer("region-1").base == tl.base_key()
    graph = compile_graph(result.timeline, [LEFT], tmp_path)
    head, crop, over = graph.split(";")[:3]
    assert head == "[0:v]split=2[p1][p2]"
    assert crop.startswith("[p2]crop=") and "if(lt(t," in crop and "gblur=sigma=" in crop
    x_expr = crop.split("x='")[1].split("':y=")[0]
    y_expr = crop.split("y='")[1].split("'")[0]
    assert "(t-" in x_expr and y_expr.replace(".", "").isdigit()
    assert f"x='{x_expr}'" in over and f"y='{y_expr}'" in over
    assert "enable='between(t,1.000,2.000)'" in over


def test_the_patch_is_the_face_plus_a_margin_centred_on_it():
    from clippy.editing.render.regions import placement
    still = FaceTrack(1, (0.0, 0.1, 0.2, 0.3), ((0.1, 0.3, 0.2, 0.1),) * 4)
    layer = RegionLayer(id="region-1", effect="blur", track=1, base="k", span=TimeRange(start=0.0, end=0.3))
    place = placement(layer, {1: still}, "k", (1080, 1920), 5.0)
    assert (place.width, place.height) == (cover(0.2 * 1080 * 1.6), cover(0.1 * 1920 * 1.6))
    assert place.x == f"{216 - place.width / 2:.1f}" and place.y == f"{(0.35 * 1920) - place.height / 2:.1f}"
    assert (place.start, place.end) == (0.0, 0.3)


def cover(value):
    return int(round(value / 2) * 2)


def test_validation_refuses_what_cannot_be_hidden():
    tl = timeline()
    for fields, key in (({}, "edit.one_region"),
                        ({"box": Box(x=0, y=0, w=0.5, h=0.5), "track": 1}, "edit.one_region"),
                        ({"track": 7}, "edit.no_track"),
                        ({"track": 2, "span": at(3, 4)}, "edit.track_absent"),
                        ({"box": Box(x=0, y=0, w=0.5, h=0.5), "span": at(1, 9)}, "edit.outside"),
                        ({"box": Box(x=0, y=0, w=0.5, h=0.5), "span": at(3, 2)}, "edit.bad_range")):
        result = hide(tl, [LEFT, RIGHT], **fields)
        assert not result.ok and result.issues[0].key == key, fields
        assert result.timeline == tl
    gappy = FaceTrack(3, (0.0, 0.1, 2.5, 2.6), ((0.1, 0.3, 0.2, 0.1),) * 4)
    assert hide(tl, [gappy], track=3).issues[0].key == "edit.track_gap"
    wide = tl.evolve(format="16:9")
    assert hide(wide, [LEFT], track=1).issues[0].key == "edit.track_format"
    assert hide(wide, box=Box(x=0.1, y=0.1, w=0.2, h=0.2)).ok


def test_the_box_must_lie_inside_the_frame_and_the_strength_in_its_range():
    for bad in ({"x": 0.8, "y": 0, "w": 0.4, "h": 0.1}, {"x": -0.1, "y": 0, "w": 0.2, "h": 0.1},
                {"x": 0, "y": 0, "w": 0, "h": 0.1}, {"x": 0, "y": 0.95, "w": 0.1, "h": 0.1}):
        with pytest.raises(ValueError):
            Box(**bad)
    with pytest.raises(ValueError):
        HideRegion(box=Box(x=0, y=0, w=0.1, h=0.1), strength=2)
    with pytest.raises(ValueError):
        RegionLayer(id="region-1", effect="blur", track=1)


def test_the_planner_can_emit_it_from_the_catalogue_and_sees_the_tracks(catalogue):
    ops, errors = catalogue.parse([{"kind": "hide_region", "effect": "blur", "track": 1, "span": at(10, 20)},
                                   {"kind": "hide_region", "effect": "smear", "track": 1}])
    assert [op.kind for op in ops] == ["hide_region"] and len(errors) == 1 and "effect" in errors[0]
    assert "hide_region(" in catalogue.describe()
    state = PromptFormatter().state(EditRequest("x", timeline(), (), faces=(LEFT, RIGHT)))
    assert "track 1: left" in state and "track 2: right" in state and "Face tracks (for hide_region)" in state
    assert "Face tracks" not in PromptFormatter().state(EditRequest("x", timeline(), ()))


def test_a_region_after_a_new_cut_is_refused_instead_of_following_the_wrong_face(tmp_path):
    result = hide(timeline(), [LEFT], track=1)
    cut = result.timeline.evolve(camera=result.timeline.camera.evolve(layout="center"))
    with pytest.raises(ClippyError) as caught:
        compile_graph(cut, [LEFT], tmp_path)
    assert caught.value.key == "edit.track_stale"
    with pytest.raises(ClippyError) as unknown:
        compile_graph(result.timeline, [RIGHT], tmp_path)
    assert unknown.value.key == "edit.no_track"


def test_the_expression_helpers_hold_the_ends_and_thin_the_samples_evenly():
    assert lerp_expr([(0.0, 5.0), (1.0, 5.0)]) == "5.0"
    expr = lerp_expr([(1.0, 10.0), (2.0, 30.0)])
    assert expr == "if(lt(t,1.000),10.0,if(lt(t,2.000),(10.0+(20.000)*(t-1.000)),30.0))"
    picks = thinned(list(range(100)), 5)
    assert picks[0] == 0 and picks[-1] == 99 and len(picks) == 5


def analysis(faces):
    return ClipAnalysis(10.0, len(faces), 1920, 1080, faces, [0], "yunet")


def test_a_face_lands_in_the_cameras_crop_and_a_fitted_shot_gives_none():
    face = FaceObs(0.45, 0.30, 0.05, 0.12, 0.9, 0.34, track=4)
    an = analysis([[face]] * 12)
    crop = FramePlan("crop", 0.5, 0.5, 1.0)
    box = in_frame(an, face, crop)
    cw = 1080 * 9 / 16
    assert box == pytest.approx(((0.45 * 1920 - (960 - cw / 2)) / cw, 0.30, 0.05 * 1920 / cw, 0.12), abs=1e-6)
    assert in_frame(an, face, FramePlan("fit")) is None
    off = FaceObs(0.05, 0.3, 0.05, 0.12, 0.9, 0.34, track=4)
    assert in_frame(an, off, crop) is None
    tracks = output_tracks(an, [crop] * 12, [(0, 12)])
    assert [t.id for t in tracks] == [4] and len(tracks[0].times) == 12 and tracks[0].start == 0.0 and tracks[0].end == 1.1
    assert output_tracks(an, [FramePlan("fit")] * 12, [(0, 12)]) == ()


def test_the_tracks_of_a_base_survive_its_cache(tmp_path):
    (tmp_path / "rendered.mkv").write_bytes(b"x")
    store = BaseStore(tmp_path / "base")
    store.put("key", base([LEFT]).__class__(tmp_path / "rendered.mkv", 5.0, 25.0, "25", [], ((0.0, 5.0),), {}, (LEFT,)))
    assert store.get("key").tracks == (LEFT,)
    meta = store.paths("key")[1]
    meta.write_text(meta.read_text(encoding="utf-8").replace(',"tracks"', ',"old"').replace(', "tracks"', ', "old"'),
                    encoding="utf-8")
    assert store.get("key").tracks == ()


def raw_frames(graph: str | None, size=(1080, 1920)) -> np.ndarray:
    w, h = size
    source = f"testsrc2=s={w}x{h}:r=5:d=1"
    flt = (f"[0:v]{graph}" if graph else "[0:v]null[out]")
    cmd = [ffmpeg_path(), "-v", "error", "-f", "lavfi", "-i", source, "-filter_complex", flt, "-map", "[out]",
           "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, h, w)


def stage_graph(tl, tracks=(), tmp=Path(".")):
    ctx = CompileContext(FilterGraph(), tl, base(tracks), AssetIndex([]), tmp, "fonts", WORDS, None)
    out = RegionStage().apply(ctx, ctx.graph.input("x.mkv").video)
    ctx.graph.chains[-1] = ctx.graph.chains[-1].replace(str(out), "[out]")
    return ";".join(c.replace("[0:v]", "", 1) if i == 0 else c for i, c in enumerate(ctx.graph.chains))


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(int) - b.astype(int)) > 6


def test_ffmpeg_hides_exactly_the_box_inside_the_span_and_nothing_else(tmp_path):
    result = hide(timeline(), box=Box(x=0.25, y=0.25, w=0.25, h=0.125), span=at(0.3, 0.7))
    plain, hidden = raw_frames(None), raw_frames(stage_graph(result.timeline, tmp=tmp_path))
    assert len(hidden) == len(plain) == 5
    for i in (0, 1, 4):
        assert not changed(plain[i], hidden[i]).any()
    for i in (2, 3):
        mask = changed(plain[i], hidden[i])
        ys, xs = np.nonzero(mask)
        assert mask.sum() > 1000
        assert 270 <= xs.min() and xs.max() < 540 and 480 <= ys.min() and ys.max() < 720


def test_ffmpeg_pixelates_a_box_into_flat_blocks(tmp_path):
    result = hide(timeline(), effect="pixelate", strength=1.0, box=Box(x=0.25, y=0.25, w=0.25, h=0.125))
    hidden = raw_frames(stage_graph(result.timeline, tmp=tmp_path))[1][480:720, 270:540]
    row = hidden[100]
    runs = np.count_nonzero(np.diff(row.astype(int)) != 0)
    assert runs < 20


def test_ffmpeg_moves_the_patch_with_the_face(tmp_path):
    track = FaceTrack(1, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                      tuple((0.1 + 0.15 * i, 0.3, 0.2, 0.1) for i in range(6)))
    result = hide(timeline(), [track], track=1)
    plain, hidden = raw_frames(None), raw_frames(stage_graph(result.timeline, [track], tmp_path))
    centres = []
    for i in (0, 4):
        ys, xs = np.nonzero(changed(plain[i], hidden[i]))
        assert len(xs) > 1000
        centres.append(xs.mean())
    assert centres[1] - centres[0] > 0.4 * 1080 * 0.5


def test_a_sentence_becomes_a_validated_region_through_the_planner(words):
    class Scripted:
        prompts: list = []

        def chat_json(self, system, user, think=False, schema=None):
            self.prompts.append((system, user))
            return {"reply": "Blurred it.", "operations": [{"kind": "hide_region", "effect": "blur", "track": 1,
                                                            "span": at(1, 2)}]}

    llm = Scripted()
    request = EditRequest("blur the face on the left from 0:01 to 0:02", timeline(), (), words=tuple(words), faces=(LEFT,))
    plan = EditPlanner(llm).plan(request, context([LEFT]))
    assert plan.result.ok and plan.result.timeline.layer("region-1").track == 1
    assert "track 1: left" in llm.prompts[0][1] and "hide_region with effect blur or pixelate" in llm.prompts[0][0]


def moving_base(tmp_path, tracks=()):
    video = tmp_path / "moving.mkv"
    subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x303030:s=540x960:r=10:d=2",
                    "-f", "lavfi", "-i", "smptebars=s=120x120:r=10:d=2", "-filter_complex",
                    "[0:v][1:v]overlay=x='100+150*t':y=300", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt",
                    "yuv420p", str(video)], check=True)
    return BaseRender(video, 2.0, 10.0, "10", WORDS, ((10.0, 12.0),), {}, tuple(tracks))


def no_faces(width, height):
    return lambda frame: []


def test_a_box_that_follows_a_moving_thing_is_decoded_and_tracked_from_the_base(tmp_path):
    from clippy.editing.render.following import follow_region
    box = Box(x=100 / 540, y=300 / 960, w=120 / 540, h=120 / 960)
    result = hide(timeline(), box=box, follow=True, span=at(0.0, 1.8))
    layer = result.timeline.layer("region-1")
    assert result.ok and layer.follow and layer.track is None
    followed = follow_region(layer, result.timeline, moving_base(tmp_path), no_faces)
    assert followed is not None and followed.sure > 0.9 and not followed.covers
    path = followed.runs[0].track
    assert path.times[0] == 0.0 and len(path.times) >= 15
    assert path.boxes[0] == pytest.approx((100 / 540, 300 / 960, 120 / 540, 120 / 960), abs=0.01)
    assert path.boxes[-1][0] - path.boxes[0][0] == pytest.approx(150 * path.times[-1] / 540, abs=0.04)


def test_a_box_that_holds_a_face_is_followed_by_detection(tmp_path):
    from clippy.editing.render.following import follow_region
    from clippy.tracking import FaceFollower
    seen = []

    def faces(width, height):
        def detect(frame):
            seen.append(frame.shape)
            return [((100 / 540 * width, 300 / 960 * height, 120 / 540 * width, 120 / 960 * height), 0.9)]
        return detect

    box = Box(x=100 / 540, y=300 / 960, w=120 / 540, h=120 / 960)
    result = hide(timeline(), box=box, follow=True, span=at(0.0, 1.8))
    followed = follow_region(result.timeline.layer("region-1"), result.timeline, moving_base(tmp_path), faces)
    assert followed is not None and len(seen) > 15 and seen[0] == (480, 270, 3)
    assert isinstance(FaceFollower(faces(270, 480)), FaceFollower)


def at_rest(tmp_path, followed):
    tl = hide(timeline(), box=Box(x=0.1, y=0.3, w=0.2, h=0.1), follow=True, span=at(0.0, 3.0)).timeline
    ctx = CompileContext(FilterGraph(), tl, base(), AssetIndex([]), tmp_path, "fonts", WORDS, None,
                         followed={"region-1": followed})
    RegionStage().apply(ctx, ctx.graph.input("x.mkv").video)
    return tl, ctx.graph.chains


def test_the_followed_patch_holds_where_it_was_last_seen_to_the_end_of_the_span(tmp_path):
    path = FaceTrack(0, (0.0, 0.1, 0.2), ((0.1, 0.3, 0.2, 0.1), (0.2, 0.3, 0.2, 0.1), (0.3, 0.3, 0.2, 0.1)))
    tl, (split, crop, over) = at_rest(tmp_path, Followed((Run(path, 0.0, 0.3),)))
    assert "enable='between(t,0.000,3.000)'" in over and "if(lt(t,0.100)" in crop
    with pytest.raises(ClippyError) as caught:
        RegionStage().apply(CompileContext(FilterGraph(), tl, base(), AssetIndex([]), tmp_path), FilterGraph().input("x").video)
    assert caught.value.key == "edit.follow_lost"


def test_a_lost_thing_gets_a_patch_over_the_area_searched_that_grows_until_it_is_found_again(tmp_path):
    first = FaceTrack(0, (0.0, 0.1), ((0.1, 0.3, 0.2, 0.1), (0.15, 0.3, 0.2, 0.1)))
    again = FaceTrack(0, (2.0, 2.1), ((0.5, 0.5, 0.2, 0.1), (0.5, 0.5, 0.2, 0.1)))
    covers = (Cover(0.5, 1.0, (0.0, 0.2, 0.5, 0.3)), Cover(1.0, 2.0, (0.0, 0.0, 1.0, 0.6)))
    _, chains = at_rest(tmp_path, Followed((Run(first, 0.0, 0.5), Run(again, 2.0, 3.0)), covers, 0.5, True))
    overlays = [c for c in chains if "overlay" in c]
    assert [c.split("enable='")[1].split("'")[0] for c in overlays] == [
        "between(t,0.000,0.500)", "between(t,2.000,3.000)", "between(t,0.500,1.000)", "between(t,1.000,2.000)"]
    crops = [c for c in chains if "crop=" in c]
    assert "crop=540:576" in crops[2] and "crop=1080:1152" in crops[3]


def test_a_thing_never_found_again_is_covered_to_the_end_of_its_span_and_a_cover_off_the_frame_is_dropped(tmp_path):
    first = FaceTrack(0, (0.0,), ((0.1, 0.3, 0.2, 0.1),))
    covers = (Cover(0.5, 3.0, (0.0, 0.0, 1.0, 1.0)), Cover(0.2, 0.4, (1.2, 1.2, 0.1, 0.1)))
    _, chains = at_rest(tmp_path, Followed((Run(first, 0.0, 0.5),), covers, 0.2, False))
    ends = [c.split("enable='")[1].split("'")[0] for c in chains if "overlay" in c]
    assert ends == ["between(t,0.000,0.500)", "between(t,0.500,3.000)"]


def test_only_a_box_in_a_format_that_has_a_frame_can_follow():
    tl = timeline()
    assert hide(tl, [LEFT], track=1, follow=True).issues[0].key == "edit.follow_box"
    assert hide(tl.evolve(format="16:9"), box=Box(x=0, y=0, w=0.2, h=0.2), follow=True).issues[0].key == "edit.follow_box"
    with pytest.raises(ValueError):
        RegionLayer(id="region-1", effect="blur", track=1, base="k", follow=True)

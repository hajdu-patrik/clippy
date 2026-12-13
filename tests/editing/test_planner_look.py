import json
import subprocess

import pytest

from clippy import llm
from clippy.editing import lookout
from clippy.editing.planner import EditPlanner, EditRequest
from clippy.editing.render.base import BaseRender, BaseStore
from clippy.editing.service import EditService
from clippy.pipeline import Options
from clippy.tools import ffmpeg_path

FRAME = b"\xff\xd8\xff\xe0frame"
GOOD = {"reply": "Kész.", "operations": [{"kind": "add_music", "asset": "a1b2c3", "gain_db": -20}]}
BAD = {"reply": "x", "operations": [{"kind": "remove_layer", "layer": "title"}]}


class Recording:
    """A stub LLM that records everything it was given, with a switch for whether it reads pictures."""

    def __init__(self, *replies, sees=True):
        self.replies, self.reads, self.calls = list(replies), sees, []

    def sees(self):
        return self.reads

    def chat_json(self, system, user, think=False, schema=None, **pictures):
        self.calls.append({"user": user, "pictures": pictures})
        return self.replies.pop(0)


class Grab:
    def __init__(self, fail=None):
        self.asked, self.fail = [], fail

    def __call__(self, video, at):
        self.asked.append((video, list(at)))
        if self.fail:
            raise self.fail
        return [(t, FRAME) for t in at]


@pytest.fixture
def make_request(timeline, words, asset_index, tmp_path):
    def make(length=20.0, footage=True, text="Tedd alá a zenét halkan"):
        return EditRequest(text, timeline, tuple(asset_index.assets.values()), ("a1b2c3",), tuple(words), 2, "T",
                           footage=tmp_path / "base.mkv" if footage else None, length=length)
    return make


def test_the_planner_looks_only_when_the_option_and_the_model_both_allow_it(make_request, ctx):
    for look, reads, footage in ((False, True, True), (True, False, True), (True, True, False)):
        stub, grab = Recording(GOOD, sees=reads), Grab()
        plan = EditPlanner(stub, look=look, grab=grab).plan(make_request(footage=footage), ctx)
        assert plan.result.ok and stub.calls[0]["pictures"] == {} and grab.asked == []
    stub, grab = Recording(GOOD), Grab()
    plan = EditPlanner(stub, look=True, grab=grab).plan(make_request(), ctx)
    assert plan.result.ok and plan.reply == "Kész."
    pictures = stub.calls[0]["pictures"]
    assert len(pictures["images"]) == 6 and set(pictures) == {"images", "images_note"}
    assert len(grab.asked) == 1 and grab.asked[0][1] == lookout.times(20.0)


def test_a_chat_without_a_sees_method_never_gets_pictures(make_request, ctx):
    class Plain:
        def __init__(self):
            self.kwargs = None

        def chat_json(self, system, user, think=False, schema=None):
            self.kwargs = (think, schema is not None)
            return GOOD

    plain, grab = Plain(), Grab()
    assert EditPlanner(plain, look=True, grab=grab).plan(make_request(), ctx).result.ok
    assert plain.kwargs == (False, True) and grab.asked == []


def test_the_frames_are_at_most_six_spread_evenly_over_the_clip():
    assert lookout.times(0) == [] and lookout.times(-3) == []
    assert lookout.times(1) == [0.5]
    assert lookout.times(3) == [0.5, 1.5, 2.5]
    long = lookout.times(600)
    assert len(long) == 6 == lookout.MAX_FRAMES == llm.MAX_IMAGES
    assert long == [50.0, 150.0, 250.0, 350.0, 450.0, 550.0]
    assert all(0 < t < 600 for t in long) and long == sorted(long)


def test_the_prompt_says_the_frames_are_the_clip_in_order_with_their_times(make_request, ctx):
    stub = Recording(GOOD)
    EditPlanner(stub, look=True, grab=Grab()).plan(make_request(length=4.0), ctx)
    note = stub.calls[0]["pictures"]["images_note"]
    assert "4 attached pictures" in note and "in order" in note and "0.5 s, 1.5 s, 2.5 s, 3.5 s" in note
    assert "as the viewer sees them" in note and "not drawn on them" in note
    assert "PICTURES" not in stub.calls[0]["user"]


def test_a_frame_that_cannot_be_taken_is_left_out_of_the_pictures_and_the_note(make_request, ctx):
    def patchy(video, at):
        return [(t, FRAME) for t in at if t != 1.5]

    stub = Recording(GOOD)
    EditPlanner(stub, look=True, grab=patchy).plan(make_request(length=4.0), ctx)
    sent = stub.calls[0]["pictures"]
    assert len(sent["images"]) == 3 and "1.5 s" not in sent["images_note"] and "3 attached" in sent["images_note"]


@pytest.mark.parametrize("failure", [OSError("no ffmpeg"), subprocess.TimeoutExpired("ffmpeg", 60)])
def test_a_failed_grab_leaves_the_pictures_out_and_the_edit_goes_on(make_request, ctx, failure):
    stub = Recording(GOOD)
    plan = EditPlanner(stub, look=True, grab=Grab(fail=failure)).plan(make_request(), ctx)
    assert plan.result.ok and stub.calls[0]["pictures"] == {}


def test_the_answer_is_checked_as_before_and_the_correction_round_shows_the_pictures_again(make_request, ctx):
    stub = Recording(BAD, {"reply": "Levettem.", "operations": [{"kind": "remove_layer", "layer": "hook"}]})
    plan = EditPlanner(stub, look=True, grab=Grab()).plan(make_request(text="vedd le a címet"), ctx)
    assert plan.result.ok and plan.result.timeline.text_with_role("hook") is None
    assert len(stub.calls) == 2 and "THEY FAILED" in stub.calls[1]["user"]
    assert len(stub.calls[1]["pictures"]["images"]) == 6
    unfixed = Recording(BAD, BAD)
    plan = EditPlanner(unfixed, look=True, grab=Grab()).plan(make_request(text="vedd le a címet"), ctx)
    assert not plan.result.ok and plan.errors


def test_the_same_answer_gives_the_same_plan_with_and_without_the_pictures(make_request, ctx):
    plain = EditPlanner(Recording(GOOD)).plan(make_request(), ctx)
    seen = EditPlanner(Recording(GOOD), look=True, grab=Grab()).plan(make_request(), ctx)
    assert [op.model_dump() for op in plain.operations] == [op.model_dump() for op in seen.operations]
    assert plain.result.ok and seen.result.ok and plain.reply == seen.reply


def test_a_chain_without_a_seeing_step_never_triggers_a_grab(make_request, ctx, tmp_path):
    class Step(llm.LLM):
        backend = "text"

        def __init__(self):
            super().__init__("m")
            self.asked = []

        def _complete(self, system, user, think, schema):
            self.asked.append(user)
            return json.dumps(GOOD)

    step, grab = Step(), Grab()
    chain = llm.FallbackLLM([step], health=llm.ProviderHealth(), storage=None)
    assert EditPlanner(chain, look=True, grab=grab).plan(make_request(), ctx).result.ok
    assert grab.asked == [] and "PICTURES" not in step.asked[0]


def test_a_seeing_step_gets_the_frames_and_a_text_step_after_it_does_not(make_request, ctx):
    class Eyes(llm.LLM):
        backend, pictures = "eyes", True

        def __init__(self, fail):
            super().__init__("e")
            self.fail, self.sight, self.asked = fail, (lambda: True), []

        def _complete(self, system, user, think, schema, images=()):
            self.asked.append((user, list(images)))
            if self.fail:
                raise llm.ClippyError(key="error.llm_quota")
            return json.dumps(GOOD)

    class Words(Eyes):
        backend, pictures = "words", False

    eyes, words = Eyes(True), Words(False)
    chain = llm.FallbackLLM([eyes, words], health=llm.ProviderHealth(), storage=None)
    plan = EditPlanner(chain, look=True, grab=Grab()).plan(make_request(length=4.0), ctx)
    assert plan.result.ok
    assert len(eyes.asked[0][1]) == 4 and "PICTURES" in eyes.asked[0][0]
    assert words.asked[0][1] == [] and "PICTURES" not in words.asked[0][0]


def test_the_service_takes_the_frames_from_the_base_video_it_already_has(timeline, words, asset_index, tmp_path):
    from clippy.storage import Storage

    storage = Storage(tmp_path / "data", tmp_path / "library")
    base = BaseRender(tmp_path / "b.mkv", 20.0, 25.0, "25", words, ((100.0, 120.0),), {})
    (tmp_path / "b.mkv").write_bytes(b"x")
    BaseStore(storage.chat_base(5)).put(timeline.base_key(), base)
    row = {"number": 2, "version": 2, "clip": {"start": 100, "end": 120}, "info": {}, "timeline": timeline.to_json(),
           "mp4": "v2.mp4", "jpg": "v2.jpg", "txt": "v2.txt", "overrides": {}}

    class DB:
        def clip_versions(self, chat_id, number):
            return [row]

        def current_clips(self, chat_id):
            return [row]

    class Assets:
        def index(self, chat_id):
            return asset_index

    class Project:
        source, transcript, scratch_root = "src", {"duration": 600}, None

    Project.storage = storage
    grab, stub = Grab(), Recording({"reply": "Which?", "operations": [{"kind": "ask", "question": "Which text?"}]})
    service = EditService(DB(), storage, Assets(), EditPlanner(stub, look=True, grab=grab))
    assert service.edit(Project(), {"id": 5, "options": {}}, row, "remove the text").question == "Which text?"
    (video, at), = grab.asked
    assert video.parent == storage.chat_base(5) and video.suffix == ".mkv" and at == lookout.times(20.0)
    assert len(stub.calls[0]["pictures"]["images"]) == 6


def test_the_option_is_off_by_default_and_a_chat_or_a_job_can_turn_it_on():
    assert Options().edit_vision is False
    assert Options.from_dict({"edit_vision": True}).edit_vision is True
    assert Options.from_dict({}).merged({"edit_vision": True}).edit_vision is True


needs_ffmpeg = pytest.mark.skipif(not ffmpeg_path(), reason="no ffmpeg")


@needs_ffmpeg
def test_real_frames_are_jpeg_with_a_long_side_of_at_most_512_and_never_upscaled(tmp_path):
    import cv2
    import numpy as np

    def make(name, size):
        path = tmp_path / name
        subprocess.run([ffmpeg_path(), "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=s={size}:r=5:d=4",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
        return path

    def shape(data):
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    tall = lookout.frames(make("tall.mp4", "1080x1920"), [0.5, 2.0])
    assert [t for t, _ in tall] == [0.5, 2.0]
    assert all(d.startswith(b"\xff\xd8\xff") and len(d) <= llm.MAX_IMAGE_BYTES for _, d in tall)
    assert shape(tall[0][1]) == (512, 288)
    assert shape(lookout.frames(make("wide.mp4", "1920x1080"), [1.0])[0][1]) == (288, 512)
    assert shape(lookout.frames(make("small.mp4", "320x180"), [1.0])[0][1]) == (180, 320)
    assert lookout.frames(make("short.mp4", "320x180"), [99.0]) == []


def test_the_web_job_builds_its_planner_from_the_projects_option(tmp_path):
    from types import SimpleNamespace

    from clippy.storage import Storage
    from clippy.web.jobs import default_edit_service

    runner = SimpleNamespace(storage=Storage(tmp_path / "data", tmp_path / "library"), db=None)
    build = default_edit_service(runner)
    for on in (False, True):
        project = SimpleNamespace(opts=Options(edit_vision=on))
        assert build(project).planner.look is on

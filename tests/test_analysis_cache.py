import os
import threading

import numpy as np
import pytest

from clippy import analysis_cache, pipeline, render
from clippy.analysis import ClipAnalysis, FaceObs
from clippy.analysis_cache import cache_name, cached_analysis, decode, encode
from clippy.editing.render import base as base_module
from clippy.editing.render.base import BaseRenderer
from clippy.editing.factory import timeline_from_clip
from clippy.highlights import Clip
from clippy.storage import Storage
from clippy.tools import ClippyError, ThreadContext, report_span


def sample(detector="yunet") -> ClipAnalysis:
    faces = [[FaceObs(0.1 + i / 7, 0.2, 0.3, 0.4, 0.93, 0.31, track=i % 2, mouth=0.015 * i)] * (1 + i % 3)
             for i in range(40)]
    return ClipAnalysis(29.97002997002997, 40, 480, 270, faces, [0, 12, 31], detector)


class Counter:
    def __init__(self, detector="yunet"):
        self.calls, self.detector = [], detector

    def __call__(self, video, start, duration):
        self.calls.append((video, start, duration))
        return sample(self.detector)


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "lib")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "a" / "talk.mkv"
    path.parent.mkdir()
    path.write_bytes(b"video")
    return path


def files(storage):
    return sorted(storage.cache("analysis").iterdir())


def test_round_trip_is_exact():
    an = sample()
    an.faces[3] = [FaceObs(np.float32(0.25), np.float64(0.1), 0.2, 0.2, np.float32(0.7), 0.3, np.int64(2), 0.0)]
    an.fps = np.float64(25.0)
    an.cuts = [np.int64(0), np.int64(9)]
    back = decode(encode(an))
    assert back == an
    assert all(type(v) is float for v in (back.fps, back.faces[3][0].x, back.faces[3][0].score))
    assert type(back.faces[3][0].track) is int and type(back.cuts[1]) is int


def test_compact_encoding_has_no_spaces_or_newlines():
    text = encode(sample())
    assert "\n" not in text and ", " not in text and ": " not in text


def test_miss_then_hit(storage, video):
    compute = Counter()
    first = cached_analysis(storage, video, 10.0, 32.0, compute)
    second = cached_analysis(storage, video, 10.0, 32.0, compute)
    assert first == second == sample()
    assert len(compute.calls) == 1 and len(files(storage)) == 1


def test_file_name_starts_with_stem_and_hides_the_path(storage, video):
    cached_analysis(storage, video, 0.0, 5.0, Counter())
    (file,) = files(storage)
    assert file.name.startswith("talk.") and file.suffix == ".json"
    assert str(video.parent) not in file.name
    assert str(video.resolve()) not in file.read_text(encoding="utf-8")
    assert storage.purge_source("talk") == [file]


def test_every_key_part_changes_the_entry(storage, video, monkeypatch):
    base = cache_name(video, 10.0, 32.0)
    assert cache_name(video, 10.0, 32.0) == base
    assert cache_name(video, 10.0000001, 32.0) != base
    assert cache_name(video, 10.0, 32.0000001) != base
    video.write_bytes(b"videos")
    sized = cache_name(video, 10.0, 32.0)
    assert sized != base
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert cache_name(video, 10.0, 32.0) != sized
    before = cache_name(video, 10.0, 32.0)
    monkeypatch.setattr(analysis_cache, "ANALYSIS_VERSION", analysis_cache.ANALYSIS_VERSION + 1)
    assert cache_name(video, 10.0, 32.0) != before


def test_version_change_ignores_old_file(storage, video, monkeypatch):
    compute = Counter()
    cached_analysis(storage, video, 0.0, 5.0, compute)
    monkeypatch.setattr(analysis_cache, "ANALYSIS_VERSION", analysis_cache.ANALYSIS_VERSION + 1)
    cached_analysis(storage, video, 0.0, 5.0, compute)
    assert len(compute.calls) == 2 and len(files(storage)) == 2


def test_same_stem_different_paths_do_not_share(storage, tmp_path, video):
    other = tmp_path / "b" / "talk.mkv"
    other.parent.mkdir()
    other.write_bytes(b"video")
    os.utime(other, ns=(video.stat().st_atime_ns, video.stat().st_mtime_ns))
    compute = Counter()
    cached_analysis(storage, video, 0.0, 5.0, compute)
    cached_analysis(storage, other, 0.0, 5.0, compute)
    assert len(compute.calls) == 2 and len({f.name for f in files(storage)}) == 2


@pytest.mark.parametrize("damage", [b"", b"{", b"\xff\xfe", b"[]", b"null", b'{"version":1}',
                                    b'{"version":1,"fps":"x","n_frames":1,"width":1,"height":1,"cuts":[],'
                                    b'"detector":"yunet","faces":[[[1,2,3]]]}'])
def test_damaged_file_is_computed_again_and_replaced(storage, video, damage):
    compute = Counter()
    cached_analysis(storage, video, 0.0, 5.0, compute)
    (file,) = files(storage)
    file.write_bytes(damage)
    assert cached_analysis(storage, video, 0.0, 5.0, compute) == sample()
    assert len(compute.calls) == 2
    assert decode(file.read_text(encoding="utf-8")) == sample()


def test_truncated_file_is_computed_again(storage, video):
    compute = Counter()
    cached_analysis(storage, video, 0.0, 5.0, compute)
    (file,) = files(storage)
    file.write_bytes(file.read_bytes()[:-20])
    assert cached_analysis(storage, video, 0.0, 5.0, compute) == sample()
    assert len(compute.calls) == 2


def test_failed_write_does_not_fail_the_render(storage, video, monkeypatch):
    def broken(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(analysis_cache, "atomic_write_text", broken)
    assert cached_analysis(storage, video, 0.0, 5.0, Counter()) == sample()
    assert files(storage) == []


def test_unencodable_result_is_not_stored(storage, video):
    def nan(video, start, duration):
        an = sample()
        an.fps = float("nan")
        return an

    assert cached_analysis(storage, video, 0.0, 5.0, nan).n_frames == 40
    assert files(storage) == []


def test_missing_video_is_left_to_analyze(storage, tmp_path):
    compute = Counter()
    assert cached_analysis(storage, tmp_path / "gone.mkv", 0.0, 5.0, compute) == sample()
    assert files(storage) == []


def test_haar_result_is_not_stored(storage, video):
    compute = Counter("haar")
    cached_analysis(storage, video, 0.0, 5.0, compute)
    cached_analysis(storage, video, 0.0, 5.0, compute)
    assert len(compute.calls) == 2 and files(storage) == []


def test_deleted_video_gets_no_late_entry(storage, video):
    def deleting(video, start, duration):
        video.unlink()
        return sample()

    cached_analysis(storage, video, 0.0, 5.0, deleting)
    assert files(storage) == []


def test_stop_error_propagates_and_nothing_is_stored(storage, video):
    def stopped(video, start, duration):
        raise ClippyError(key="error.chat_deleted")

    with pytest.raises(ClippyError):
        cached_analysis(storage, video, 0.0, 5.0, stopped)
    assert files(storage) == []


def test_stop_is_checked_before_a_hit(storage, video):
    import threading

    cached_analysis(storage, video, 0.0, 5.0, Counter())
    stop = threading.Event()
    context = ThreadContext(stop=stop)
    tid = context.install()
    try:
        stop.set()
        with pytest.raises(ClippyError):
            cached_analysis(storage, video, 0.0, 5.0, Counter())
    finally:
        context.clear(tid)


def test_a_hit_completes_the_progress_span(storage, video):
    cached_analysis(storage, video, 0.0, 5.0, Counter())
    seen = []
    context = ThreadContext(reporter=seen.append)
    tid = context.install()
    try:
        with report_span(0.0, 0.3):
            cached_analysis(storage, video, 0.0, 5.0, Counter())
    finally:
        context.clear(tid)
    assert seen[0] == 0.0 and seen[-1] == pytest.approx(0.3)


def test_renderer_uses_the_given_analyzer(monkeypatch, tmp_path):
    seen = []

    def analyzer(video, start, duration):
        seen.append((video, start, duration))
        raise ClippyError(key="error.chat_deleted")

    monkeypatch.setattr(render, "probe_video", lambda v: {"fps": 25.0})
    monkeypatch.setattr(render.aud, "envelope", lambda *a: None)
    monkeypatch.setattr(render, "build_edit", lambda *a, **k: None)
    renderer = render.ClipRenderer(tmp_path / "v.mkv", [], 4.0, 20.0, render.RenderSettings(analyzer=analyzer))
    with pytest.raises(ClippyError):
        renderer.render(tmp_path / "o.mp4", tmp_path, tmp_path)
    assert seen == [(tmp_path / "v.mkv", 4.0, 16.0)]


def test_editor_base_renders_analyse_a_span_once(storage, video, monkeypatch, tmp_path):
    compute = Counter()
    monkeypatch.setattr(analysis_cache, "analyze", compute)

    class Project:
        def __init__(self):
            self.storage, self.video, self.words = storage, video, []
            self.opts = type("Opts", (), {"encoder": "auto", "facecam": None})()

        def prepare(self):
            return self

        def audio_source(self, duck):
            return None

        def refine(self, spans):
            return None

        def analyze(self, video, start, duration):
            return cached_analysis(self.storage, video, start, duration)

    def fake_render_clip(video, words, start, end, out, work, fonts, settings, analysis=None):
        settings.analyzer(video, start, end - start)
        return {"duration_out": 1.0, "words": [], "intervals": []}

    monkeypatch.setattr(base_module, "render_clip", fake_render_clip)
    monkeypatch.setattr(base_module, "prepare_fonts", lambda folder: folder)
    monkeypatch.setattr(base_module, "probe_video", lambda v: {"fps": 25.0})
    timeline = timeline_from_clip({"start": 10, "end": 42, "hook": ""}, {})
    renderer = BaseRenderer(Project())
    renderer.render(timeline, tmp_path)
    renderer.render(timeline, tmp_path)
    assert compute.calls == [(video, 10.0, 32.0)]


def test_a_job_stopped_while_analysing_stores_nothing(storage, video):
    stop = threading.Event()

    def compute(*args):
        stop.set()
        return sample()

    with pytest.raises(ClippyError):
        ThreadContext(stop=stop).wrap(cached_analysis)(storage, video, 0.0, 5.0, compute)
    assert files(storage) == []


def prefetching(storage, video, monkeypatch):
    counter = Counter()
    monkeypatch.setattr(analysis_cache, "analyze", counter)
    project = pipeline.Project(str(video), storage=storage)
    project.video = video
    clip = Clip(1.0, 6.0, 50.0)
    project.prefetch(clip)
    project._analyzer.shutdown(wait=True)
    return project, clip, counter


def test_a_prefetch_writes_nothing_until_its_render_uses_it(storage, video, monkeypatch):
    project, clip, counter = prefetching(storage, video, monkeypatch)
    assert len(counter.calls) == 1 and files(storage) == []
    assert project._prefetched(clip) == sample()
    assert len(files(storage)) == 1
    assert project.analyze(video, 1.0, 5.0) == sample() and len(counter.calls) == 1


def test_a_prefetch_of_a_deleted_chat_is_never_stored(storage, video, monkeypatch):
    project, clip, _ = prefetching(storage, video, monkeypatch)
    stop = threading.Event()
    stop.set()
    with pytest.raises(ClippyError):
        ThreadContext(stop=stop).wrap(project._prefetched)(clip)
    assert files(storage) == []

import cv2
import numpy as np
import pytest

from clippy import modes, pipeline, stills
from clippy.pipeline import Options, Project
from clippy.storage import Storage
from clippy.tools import ClippyError, probe_media


def picture(path, size=(64, 48)):
    image = np.random.default_rng(3).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


@pytest.fixture(params=["png", "jpg", "webp"])
def image(request, tmp_path):
    return picture(tmp_path / f"photo.{request.param}")


class Answer:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self.body, self.headers = status, body, headers or {}
        self.is_redirect = status in (301, 302)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        for i in range(0, len(self.body), size):
            yield self.body[i:i + size]


def web(monkeypatch, answers):
    asked = []

    def get(url, **kw):
        asked.append(url)
        assert kw["allow_redirects"] is False and kw["stream"] is True
        return answers[url]

    monkeypatch.setattr(stills.requests, "get", get)
    monkeypatch.setattr(stills, "require_public_url", lambda url: url.strip())
    return asked


def test_an_image_file_is_recognised_by_its_bytes_not_its_name(image, tmp_path):
    assert stills.checked_image(image) in ("png", "jpg", "webp")
    disguised = tmp_path / "talk.png"
    disguised.write_bytes(b"\x1a\x45\xdf\xa3" + bytes(100))
    assert stills.checked_image(disguised) is None
    assert stills.resolve(str(disguised), tmp_path, 3.0) is None


def test_an_image_over_the_pixel_or_byte_limit_is_refused_before_it_is_decoded(tmp_path, monkeypatch):
    big = picture(tmp_path / "wide.png", (64, 48))
    monkeypatch.setattr(stills, "MAX_IMAGE_PIXELS", 3000)
    with pytest.raises(ClippyError) as pixels:
        stills.checked_image(big)
    assert pixels.value.key == "error.still_limits"
    monkeypatch.setattr(stills, "MAX_IMAGE_PIXELS", 10 ** 8)
    monkeypatch.setattr(stills, "MAX_BYTES", 100)
    with pytest.raises(ClippyError) as heavy:
        stills.checked_image(big)
    assert heavy.value.key == "error.still_limits"


def test_a_still_video_has_the_given_length_even_sides_and_a_silent_sound_track(image, tmp_path):
    made = stills.resolve(str(image), tmp_path, 2.0)
    info = probe_media(made.video)
    assert made.seconds == 2.0 and made.title == "photo"
    assert info["video"] == (64, 48) and info["audio"] and 1.8 <= info["duration"] <= 2.3
    assert stills.resolve(str(image), tmp_path, 2.0).video == made.video


def test_the_length_is_kept_between_one_and_sixty_seconds(tmp_path, monkeypatch):
    monkeypatch.setattr(stills, "video_of", lambda img, seconds, out: out.write_bytes(b"x"))
    monkeypatch.setattr(stills, "probe_media", lambda path: {"duration": 1.0})
    path = picture(tmp_path / "photo.png")
    assert stills.resolve(str(path), tmp_path, 0.1).seconds == 1.0
    assert stills.resolve(str(path), tmp_path, 500).seconds == 60.0


def test_an_odd_sized_image_gets_even_sides(tmp_path):
    odd = picture(tmp_path / "odd.png", (63, 47))
    info = probe_media(stills.resolve(str(odd), tmp_path, 1.0).video)
    assert info["video"] == (62, 46)


def test_only_an_address_that_names_an_image_is_fetched_as_one(monkeypatch, tmp_path, image):
    asked = web(monkeypatch, {"https://example.org/a.jpg": Answer(body=image.read_bytes())})
    assert stills.resolve("https://example.org/watch?v=1", tmp_path, 2.0) is None
    assert asked == []
    made = stills.resolve("https://example.org/a.jpg", tmp_path, 1.0)
    assert asked == ["https://example.org/a.jpg"] and made.video.is_file()


def test_every_redirect_is_checked_like_the_first_address(monkeypatch, tmp_path):
    seen = []

    def check(url):
        seen.append(url)
        if "internal" in url:
            raise ClippyError(key="error.not_public", host="internal")
        return url

    monkeypatch.setattr(stills, "require_public_url", check)
    monkeypatch.setattr(stills.requests, "get", lambda url, **kw: Answer(302, headers={"Location": "http://internal/x.jpg"}))
    with pytest.raises(ClippyError) as caught:
        stills.fetch_image("https://example.org/a.jpg", tmp_path)
    assert caught.value.key == "error.not_public" and seen[-1] == "http://internal/x.jpg"


def test_a_download_that_is_not_an_image_or_too_big_leaves_nothing(monkeypatch, tmp_path):
    web(monkeypatch, {"https://example.org/a.jpg": Answer(body=b"<html>nope</html>"),
                      "https://example.org/b.jpg": Answer(404)})
    with pytest.raises(ClippyError) as html:
        stills.fetch_image("https://example.org/a.jpg", tmp_path)
    assert html.value.key == "error.still_not_image"
    with pytest.raises(ClippyError) as missing:
        stills.fetch_image("https://example.org/b.jpg", tmp_path)
    assert missing.value.key == "error.still_fetch"
    monkeypatch.setattr(stills, "MAX_BYTES", 10)
    web(monkeypatch, {"https://example.org/c.jpg": Answer(body=bytes(100))})
    with pytest.raises(ClippyError) as heavy:
        stills.fetch_image("https://example.org/c.jpg", tmp_path)
    assert heavy.value.key == "error.still_limits" and list(tmp_path.iterdir()) == []


def test_an_image_source_is_prepared_without_a_download_a_transcript_or_voice_isolation(tmp_path, monkeypatch, image):
    def refuse(*a, **kw):
        raise AssertionError("an image needs no download, transcript or voice isolation")

    for name in ("fetch", "transcribe", "probe"):
        monkeypatch.setattr(pipeline, name, refuse)
    monkeypatch.setattr(pipeline.separation, "separate", refuse)
    stems = []
    project = Project(str(image), Options(still_seconds=4.0), Storage(tmp_path / "data", tmp_path / "lib"))
    project.on_stem = lambda stem, source: stems.append(stem)
    project.prepare()
    assert project.transcript["duration"] == 4.0 and project.words == [] and project.transcript["segments"] == []
    assert project.video.suffix == ".mp4" and project.sound == project.video and stems == [project.video.stem]
    brief = modes.Brief(1, (), "", "", "slow zoom on the picture", None)
    [clip] = modes.CustomEdit().find(project, brief).clips
    assert (clip.start, clip.end) == (0.0, 4.0)


def test_a_source_that_is_no_image_goes_the_old_way_and_a_missing_file_still_fails_as_before(tmp_path, monkeypatch):
    used = []
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(40))
    monkeypatch.setattr(pipeline, "fetch", lambda source, downloads: (used.append(source), (video, "Talk"))[1])
    monkeypatch.setattr(pipeline, "probe_media", lambda path: {"audio": False})
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    with pytest.raises(ClippyError):
        Project(str(video), Options(isolate="off"), storage).prepare()
    assert used == [str(video)]
    with pytest.raises(ClippyError) as gone:
        Project(str(tmp_path / "none.png"), Options(), storage).prepare()
    assert used == [str(video), str(tmp_path / "none.png")] or gone.value


def test_a_large_image_is_scaled_down_to_the_side_limit_and_a_small_one_is_never_scaled_up(tmp_path, monkeypatch):
    monkeypatch.setattr(stills, "MAX_SIDE", 40)
    wide = picture(tmp_path / "wide.png", (80, 40))
    assert probe_media(stills.resolve(str(wide), tmp_path, 1.0).video)["video"] == (40, 20)
    small = picture(tmp_path / "small.png", (30, 20))
    assert probe_media(stills.resolve(str(small), tmp_path, 1.0).video)["video"] == (30, 20)


def test_a_job_for_an_image_address_keeps_the_length_in_range_and_the_other_sources_as_before(monkeypatch):
    from clippy.web.api_jobs import NewJob, payload_of

    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    body = NewJob(mode="custom_edit", source="https://example.org/photo.jpg", prompt="slow zoom on the picture",
                  options={"still_seconds": 500})
    payload = payload_of(body)
    assert payload["url"] == "https://example.org/photo.jpg" and payload["options"]["still_seconds"] == 60.0
    plain = payload_of(NewJob(mode="custom_edit", source="https://youtu.be/aaaaaaaaaaa", prompt="a"))
    assert "still_seconds" not in plain["options"]

import pytest

import test_jobs_api
import test_web
from clippy import cli, remote_job
from clippy.cli import build_parser, options_from_args
from clippy.pipeline import Options
from clippy.tools import ClippyError
from clippy.web import api_jobs

env = test_web.env
web = test_jobs_api.web
IMAGE = "https://example.com/poster.png"
VIDEO = "https://youtu.be/aaaaaaaaaaa"


def parse(*argv):
    return build_parser().parse_args(list(argv))


def body(*argv):
    return remote_job.body_of(parse(*argv), vars(parse()))


def test_a_command_with_no_mode_is_the_plain_run_and_asks_nothing_of_the_app():
    args = parse(VIDEO, "-n", "3")
    assert not remote_job.asked_for(args) and args.mode is None and args.prompt == "" and args.span is None
    assert options_from_args(args).still_seconds == Options().still_seconds == 5.0


def test_custom_edit_takes_its_prompt_and_span_and_sends_no_count():
    request = body(IMAGE, "--mode", "custom_edit", "--prompt", "blur the face", "--span", "2", "10.5",
                   "--still-seconds", "8")
    assert request == {"mode": "custom_edit", "source": IMAGE, "prompt": "blur the face", "span": [2.0, 10.5],
                       "options": {"still_seconds": 8.0}}


def test_the_other_modes_send_the_count_and_the_wish_and_only_the_options_that_were_changed():
    request = body(VIDEO, "--mode", "funny_montage", "--wish", "the best bits", "-n", "4", "--hook", "--no-upper",
                   "--max", "40", "--strict-max")
    assert request == {"mode": "funny_montage", "source": VIDEO, "prompt": "the best bits", "span": None,
                       "options": {"max_len": 40.0, "strict_len": True, "hook": True, "uppercase": False, "n": 4}}
    assert body(VIDEO, "--mode", "podcast_clip", "--prompt", "calm parts")["prompt"] == "calm parts"


def test_a_prompt_or_span_without_a_mode_and_a_span_for_another_mode_are_refused():
    for argv in ([VIDEO, "--prompt", "x"], [VIDEO, "--span", "1", "9"], [VIDEO, "--mode", "podcast_clip", "--span", "1", "9"]):
        with pytest.raises(ClippyError) as caught:
            body(*argv)
        assert caught.value.key == "error.cli_mode_flags"


@pytest.mark.parametrize("value", ["x", "nan", "inf"])
def test_a_still_length_that_is_no_number_is_refused_by_the_parser(value, capsys):
    with pytest.raises(SystemExit):
        parse(IMAGE, "--still-seconds", value)
    assert "--still-seconds is a number of seconds" in capsys.readouterr().err


def test_a_still_length_outside_the_limits_is_held_to_them_as_the_endpoint_holds_it():
    assert [parse(IMAGE, "--still-seconds", v).still_seconds for v in ("0.2", "8", "99")] == [1.0, 8.0, 60.0]
    sent = api_jobs.agent.clean_options({"still_seconds": 99})[0]
    assert sent == {"still_seconds": 60.0}


def test_the_endpoint_s_checks_apply_to_the_command_line_request_before_the_app_is_asked(monkeypatch):
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    for argv, key in (([IMAGE, "--mode", "custom_edit"], "error.mode_prompt"),
                      ([IMAGE, "--mode", "custom_edit", "--prompt", "x", "--span", "9", "3"], "error.span_invalid"),
                      ([IMAGE, "--mode", "custom_edit", "--prompt", "x", "--span", "0", "0.5"], "error.span_invalid")):
        with pytest.raises(ClippyError) as caught:
            remote_job.checked(body(*argv))
        assert caught.value.key == key
    payload = remote_job.checked(body(IMAGE, "--mode", "custom_edit", "--prompt", " blur the face ", "--span", "2", "9",
                                      "--still-seconds", "99"))
    assert (payload["mode"], payload["prompt"], payload["span"], payload["options"]) == (
        "custom_edit", "blur the face", [2.0, 9.0], {"still_seconds": 60.0})


def test_a_local_file_is_refused_the_way_the_endpoint_refuses_it():
    with pytest.raises(ClippyError) as caught:
        remote_job.checked(body("C:/pictures/poster.png", "--mode", "custom_edit", "--prompt", "x"))
    assert caught.value.key in ("error.not_public", "error.only_http")


def test_the_command_line_request_is_the_one_the_endpoint_makes_a_job_of(web):
    local, runner, _ = web
    request = body(IMAGE, "--mode", "custom_edit", "--prompt", "blur the face", "--span", "2", "9", "--still-seconds", "8")
    started = local.post("/api/jobs", json=request)
    assert started.status_code == 200 and started.json()["mode"] == "custom_edit"
    [queued] = runner.pending
    assert queued.payload == remote_job.checked(request) == {
        "type": "generate", "url": IMAGE, "sources": [IMAGE], "n": 1, "instructions": "",
        "options": {"still_seconds": 8.0}, "mode": "custom_edit", "prompt": "blur the face", "span": [2.0, 9.0]}
    assert api_jobs.NewJob(**request).span == [2.0, 9.0]


class Answer:
    def __init__(self, data, ok=True, status=200):
        self.data, self.ok, self.status_code = data, ok, status

    def json(self):
        return self.data


def test_without_the_running_app_the_request_is_refused_in_plain_words(monkeypatch):
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    monkeypatch.setattr(remote_job, "running", lambda: None)
    with pytest.raises(ClippyError) as caught:
        remote_job.submit(body(IMAGE, "--mode", "custom_edit", "--prompt", "x"))
    assert caught.value.key == "error.cli_needs_app"


def test_the_command_waits_for_the_job_and_lists_its_results(monkeypatch, capsys):
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    monkeypatch.setattr(remote_job, "running", lambda: {})
    monkeypatch.setattr(remote_job, "POLL", 0)
    sent = {}
    states = iter([{"done": False, "state": "running", "stage": "edit", "percent": 40},
                   {"done": True, "state": "done", "message": "Done.",
                    "results": [{"number": 1, "version": 2, "title": "Poster", "mp4": "/media/3/clip.mp4"}]}])
    monkeypatch.setattr(remote_job.requests, "post",
                        lambda url, json, headers, timeout: sent.update(url=url, json=json, headers=headers) or
                        Answer({"id": 7, "mode": "custom_edit"}))
    monkeypatch.setattr(remote_job.requests, "get", lambda url, headers, timeout: Answer(next(states)))
    assert cli.main([IMAGE, "--mode", "custom_edit", "--prompt", "blur the face", "--span", "2", "9"]) == 0
    assert sent["url"].endswith("/api/jobs") and sent["headers"] == {"X-Clippy-Request": "1"}
    assert sent["json"]["prompt"] == "blur the face" and sent["json"]["span"] == [2.0, 9.0]
    seen = capsys.readouterr()
    out = seen.out + seen.err
    assert "Job 7 started" in out and "running edit 40%" in out and "#1 v2  Poster  " in out and "/media/3/clip.mp4" in out


def test_a_job_that_ends_in_another_state_than_done_makes_the_command_fail(monkeypatch):
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    monkeypatch.setattr(remote_job, "running", lambda: {})
    monkeypatch.setattr(remote_job.requests, "post", lambda *a, **k: Answer({"id": 1, "mode": "podcast_clip"}))
    monkeypatch.setattr(remote_job.requests, "get", lambda *a, **k: Answer(
        {"done": True, "state": "needs_source", "message": "Below the bar.", "results": []}))
    assert cli.main([VIDEO, "--mode", "podcast_clip"]) == 1


def test_the_app_s_refusal_is_shown_as_its_message(monkeypatch):
    monkeypatch.setattr("clippy.web.api_jobs.require_public_url", lambda url: url)
    monkeypatch.setattr(remote_job, "running", lambda: {})
    monkeypatch.setattr(remote_job.requests, "post", lambda *a, **k: Answer({"detail": {"message": "Not today."}}, ok=False, status=400))
    with pytest.raises(ClippyError, match="Not today."):
        remote_job.submit(body(VIDEO, "--mode", "podcast_clip"))

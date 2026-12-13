"""`clippy clip --mode ...`: the request goes to the running app through its job endpoint, after the same checks the
endpoint makes, and the command waits for the job and lists what it made. Modes and edits are carried out by the app's
job runner (its chats, its LLM and its editor), so they have no run of their own."""

from __future__ import annotations

import argparse
import math
import time

import requests

from . import i18n, stills
from .control import URL, running
from .tools import ClippyError, log

POLL = 2.0
FLAGS = {"min_len": "min_len", "max_len": "max_len", "strict_max": "strict_len", "quality_gate": "quality_gate",
         "active_speaker": "active_speaker", "lang": "lang", "captions": "captions", "vocab": "vocab", "layout": "layout",
         "cta": "cta", "hook": "hook", "highlight": "highlight", "font": "font", "punch": "punch", "audio": "audio",
         "duck": "duck", "still_seconds": "still_seconds"}
INVERTED = {"no_tighten": "tighten", "no_upper": "uppercase"}


def still_seconds(text: str) -> float:
    """A `--still-seconds` value; a number outside the limits is held to them as the job endpoint holds it."""
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(i18n.t("error.cli_still_seconds", min=int(stills.MIN_SECONDS),
                                                max=int(stills.MAX_SECONDS)))
    return min(max(value, stills.MIN_SECONDS), stills.MAX_SECONDS)


def asked_for(args) -> bool:
    return args.mode is not None


def body_of(args, defaults: dict) -> dict:
    """The job request of the command line: the options that were changed from their defaults, the mode, the prompt (the
    edit request of custom_edit, else the wish) and the span."""
    if args.mode is None and (args.prompt or args.span):
        raise ClippyError(key="error.cli_mode_flags")
    if args.span and args.mode != "custom_edit":
        raise ClippyError(key="error.cli_mode_flags")
    options = {name: getattr(args, flag) for flag, name in FLAGS.items() if getattr(args, flag) != defaults[flag]}
    options.update({name: not getattr(args, flag) for flag, name in INVERTED.items() if getattr(args, flag)})
    if args.mode != "custom_edit":
        options["n"] = args.clips
    prompt = args.prompt or (args.wish if args.mode != "custom_edit" else "")
    return {"mode": args.mode, "source": args.source, "prompt": prompt, "span": args.span, "options": options}


def checked(body: dict) -> dict:
    """The payload the endpoint would make of the request; refuses what the endpoint refuses."""
    from .web import api_jobs

    return api_jobs.payload_of(api_jobs.NewJob(**body))


def submit(body: dict) -> int:
    checked(body)
    if running() is None:
        raise ClippyError(key="error.cli_needs_app")
    headers = {"X-Clippy-Request": "1"}
    answer = requests.post(f"{URL}/api/jobs", json=body, headers=headers, timeout=30)
    if not answer.ok:
        try:
            detail = answer.json()["detail"]
        except (ValueError, KeyError):
            detail = ""
        raise ClippyError(detail.get("message") if isinstance(detail, dict) else str(detail or answer.status_code))
    job = answer.json()
    log(i18n.t("cli.job_started", id=job["id"], mode=job.get("mode") or body["mode"]))
    return wait(job["id"], headers)


def wait(job_id: int, headers: dict) -> int:
    seen = None
    while True:
        job = requests.get(f"{URL}/api/jobs/{job_id}", headers=headers, timeout=30).json()
        progress = (job.get("stage"), job.get("percent"))
        if progress != seen and not job["done"]:
            seen = progress
            log(f"[job] {job['state']} {progress[0] or ''} {'' if progress[1] is None else f'{progress[1]}%'}".rstrip())
        if job["done"]:
            break
        time.sleep(POLL)
    log(i18n.t("cli.job_done", id=job_id, state=job["state"], message=job.get("message") or "").rstrip())
    for r in job["results"]:
        log(i18n.t("cli.job_result", number=r["number"], version=r["version"], title=r.get("title") or "", url=f"{URL}{r['mp4']}"))
    return 0 if job["state"] == "done" else 1

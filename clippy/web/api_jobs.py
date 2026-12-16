"""Jobs through the API: a request that starts a generate job in a chat of its own, and the view of a job by the id of
its progress card, which lives in the database, so a job can be read after it ended and after a restart."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .. import modes, safety
from ..download import require_public_url
from ..tools import ClippyError
from . import agent
from .jobstate import JobState

MAX_SOURCES = 10
RESULT_KEYS = ("title", "hook", "score", "start", "end")


class NewJob(BaseModel):
    mode: str = modes.DEFAULT
    source: str | None = Field(None, max_length=2000)
    sources: list[str] = Field(default_factory=list, max_length=MAX_SOURCES)
    prompt: str = Field("", max_length=4000)
    span: list[float] | None = Field(None, max_length=2)
    options: dict = Field(default_factory=dict)


def payload_of(body: NewJob) -> dict:
    """The generate payload of a request, after every check that needs no work: the mode, its prompt and span, the
    options the chat would accept, and every source a public address."""
    sources = list(dict.fromkeys(s.strip() for s in ([body.source] if body.source else []) + body.sources if s.strip()))
    if not sources:
        raise ClippyError(key="error.job_needs_source")
    if len(sources) > MAX_SOURCES:
        raise ClippyError(key="error.too_many_sources", limit=MAX_SOURCES)
    if body.prompt.strip():
        safety.require_safe_text(body.prompt)
    for source in sources:
        require_public_url(source)
    mode = modes.get(body.mode)
    options, _ = agent.clean_options({**body.options, "instructions": None if mode.name == "custom_edit" else body.prompt})
    wish = options.pop("instructions", "")
    n = options.pop("n", 1 if mode.name == "custom_edit" else 5)
    payload = {"type": "generate", "url": sources[0], "sources": sources, "n": n, "instructions": wish,
               "options": options, "mode": mode.name}
    if mode.name == "custom_edit":
        payload.update(prompt=body.prompt.strip(), span=body.span)
    modes.checked(payload)
    return payload


def state_of(data: dict) -> str:
    """The job's state; a card stored before states were kept is read from its phase."""
    if data.get("state"):
        return data["state"]
    if data.get("done"):
        return JobState.FAILED.value if data.get("error") else JobState.DONE.value
    return JobState.RUNNING.value if data.get("started") else JobState.QUEUED.value


def view(db, presenter, card: dict) -> dict:
    data = card.get("data") or {}
    job = data.get("job") or {}
    payload = job.get("payload") or {}
    out = {"id": card["id"], "chat_id": card["chat_id"], "kind": job.get("kind"), "mode": payload.get("mode"),
           "state": state_of(data), "reasons": list(data.get("reasons") or ()), "tried": payload.get("tried") or [],
           "done": bool(data.get("done")), "percent": data.get("percent"), "stage": data.get("stage")}
    if data.get("done"):
        out["message"] = card["content"]
    follow = db.get_message(payload["edit_card"]) if out["state"] == JobState.DONE.value and payload.get("edit_card") else None
    if follow is not None:  # the edit a job asked for is part of it: the job is done when its clips carry the edit
        after = follow.get("data") or {}
        if not after.get("done"):
            out.update(state=JobState.RUNNING.value, done=False, percent=after.get("percent"), stage=after.get("stage"))
            del out["message"]
        else:
            out.update(state=state_of(after), message=follow["content"])
    rows = db.current_clips(card["chat_id"]) if job.get("kind") == "generate" else []
    out["results"] = [{"number": r["number"], "version": r["version"], "mp4": shown["mp4"], "jpg": shown["jpg"],
                       **{k: r["clip"].get(k) for k in RESULT_KEYS}}
                      for r in rows for shown in (presenter.present(r, current=True),)]
    return out

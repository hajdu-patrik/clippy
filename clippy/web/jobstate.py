"""The life of a job as named states and the moves between them. The state is kept and published with the job's progress
card (`Progress.job_state`), so a reader of the card, in the app or through the API, sees where a job is without
reading its stages."""

from __future__ import annotations

from enum import Enum

from ..tools import ClippyError


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    NEEDS_SOURCE = "needs_source"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


S = JobState
TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    S.QUEUED: frozenset({S.RUNNING, S.CANCELLED}),
    S.RUNNING: frozenset({S.RETRYING, S.NEEDS_SOURCE, S.DONE, S.FAILED, S.CANCELLED}),
    S.RETRYING: frozenset({S.RUNNING, S.FAILED, S.CANCELLED}),
    S.NEEDS_SOURCE: frozenset({S.RUNNING, S.CANCELLED}),
    S.DONE: frozenset(),
    S.FAILED: frozenset(),
    S.CANCELLED: frozenset(),
}


def advance(current: JobState, new: JobState) -> JobState:
    """`new` when the job may move there from `current`, else a catalogue error."""
    if new not in TRANSITIONS[current]:
        raise ClippyError(key="error.job_transition", old=current.value, new=new.value)
    return new


def ending(exc: Exception) -> tuple[JobState, tuple[str, ...]]:
    """How a job that raised ends: no clip good enough is a source that does not suit (with the reasons the gate gave),
    a deleted chat is a cancelled job, anything else a failure."""
    key = exc.key if isinstance(exc, ClippyError) else None
    if key == "error.quality_gate":
        return S.NEEDS_SOURCE, tuple(exc.params.get("reasons") or ())
    if key == "error.chat_deleted":
        return S.CANCELLED, ()
    return S.FAILED, (key,) if key else ()

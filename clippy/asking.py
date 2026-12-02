"""Many questions to the LLM at once: the answers the cache holds are read, the others are asked `llm.parallel` at a
time under one hold of the GPU. The window picker, the topic finder and the clip tournament all ask this way."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Callable

from .tools import ClippyError, SharedProgress, log, report, report_span


def _together(llm):
    together = getattr(llm, "together", None)
    return together() if callable(together) else nullcontext(llm)


def ask_cached(llm, system: str, texts: list[str], cache, think: bool, schema: dict,
               span: tuple[float, float] = (0.0, 1.0), note: Callable[[int], str] | None = None,
               tolerant: bool = False) -> tuple[list[dict | None], bool]:
    """The reply to every text in order, and whether all of them came from the cache. `cache` is a PickCache or None.
    A failed call raises, or with `tolerant` its reply is None (the others still count). A text that comes twice is
    asked once."""
    replies = [cache.get(llm, system, text, think) if cache else None for text in texts]
    first: dict[str, int] = {}
    missing = [n for n, reply in enumerate(replies) if reply is None and first.setdefault(texts[n], n) == n]
    if missing:
        with report_span(*span), _together(llm) as model:
            progress = SharedProgress(len(missing))

            def ask(n: int) -> dict | None:
                if note:
                    log(f"[hook] {note(n)}  {llm.describe()}")
                try:
                    reply = model.chat_json(system, texts[n], think=think, schema=schema)
                except ClippyError as exc:
                    if not tolerant:
                        raise
                    log(f"[hook] a question was skipped: {exc}")
                    reply = None
                else:
                    if cache is not None:
                        cache.put(llm, system, texts[n], think, reply)
                report(1.0)
                return reply

            workers = max(1, min(len(missing), int(getattr(llm, "parallel", 1) or 1)))
            with ThreadPoolExecutor(workers, thread_name_prefix="clippy-ask") as pool:
                for n, reply in zip(missing, pool.map(lambda k: progress.wrap(k, ask)(missing[k]),
                                                      range(len(missing)))):
                    replies[n] = reply
        replies = [reply if reply is not None or texts[n] not in first else replies[first[texts[n]]]
                   for n, reply in enumerate(replies)]
    return replies, not missing

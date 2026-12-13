import os

import pytest

os.environ["CLIPPY_LANG"] = "en"


@pytest.fixture(autouse=True)
def no_sound_event_model(monkeypatch):
    from clippy import audio_events

    monkeypatch.setattr(audio_events, "_ready", False)


@pytest.fixture
def tools(monkeypatch):
    """Both command line tools "installed"; each launch is recorded and answered by the next queued FakeProc."""
    from clippy import llm

    launched, queue = [], []
    monkeypatch.setattr(llm.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(llm, "_kill_tree", lambda proc: launched.append(("killed", proc.pid)))

    def popen(argv, **kwargs):
        launched.append((argv, kwargs))
        return queue.pop(0)

    monkeypatch.setattr(llm.subprocess, "Popen", popen)
    return launched, queue

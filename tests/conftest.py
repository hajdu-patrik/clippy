import os

import pytest

os.environ["CLIPPY_LANG"] = "en"


@pytest.fixture(autouse=True)
def no_sound_event_model(monkeypatch):
    from clippy import audio_events

    monkeypatch.setattr(audio_events, "_ready", False)


@pytest.fixture(autouse=True)
def no_catalogue_lookups(monkeypatch):
    """Building a chain asks the model catalogue about its models (Ollama's list, OpenRouter's); tests that mean it set
    `llm.CATALOG_VIEW` themselves."""
    from clippy import llm

    monkeypatch.setattr(llm, "CATALOG_VIEW", llm._no_view)
    monkeypatch.setattr(llm, "SIGHT_VIEW", llm._no_sight)


@pytest.fixture(autouse=True)
def no_capability_lookups(monkeypatch):
    """Listing Ollama's models asks the server what each can do; tests that mean it patch `ollama_capabilities`."""
    from clippy import llm_setup

    monkeypatch.setattr(llm_setup, "ollama_capabilities", lambda name, digest: [])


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

import pytest
from fastapi.testclient import TestClient

from clippy import llm, llm_setup
from clippy.storage import Storage
from clippy.web.server import create_app

CSRF = {"X-Clippy-Request": "1"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("BACKEND", "MODEL", "BASE_URL", "API_KEY", "CLI_TIMEOUT"):
        monkeypatch.delenv(f"CLIPPY_LLM_{name}", raising=False)
    monkeypatch.setattr(llm_setup, "unload_all", lambda: [])


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


@pytest.fixture
def app(storage, tmp_path):
    return create_app(storage, db_path=tmp_path / "t.db", start_worker=False)


@pytest.fixture
def client(app):
    return TestClient(app, headers=CSRF, client=("127.0.0.1", 50000))


def test_the_chat_asks_for_its_own_chain(app, storage):
    llm_setup.save_chains(storage, {
        "bulk": [{"mode": "ollama", "model": ""}],
        "chat": [{"mode": "openrouter", "model": "a/b:free"}, {"mode": "ollama", "model": "small"}],
    }, keys={"openrouter": "sk-or-v1-0123456789abcdef"})
    chat = app.state.chats.llm_factory()
    assert isinstance(chat, llm.FallbackLLM) and chat.role == "chat"
    assert [c.describe() for c in chat.candidates] == ["openrouter:a/b:free", "ollama:small"]
    assert llm.create_llm(storage=storage).describe() == "ollama:" + llm.DEFAULT_MODEL
    llm_setup.save_chains(storage, {"chat": [{"mode": "none", "model": ""}]})
    assert app.state.chats.llm_factory().backend == "none"

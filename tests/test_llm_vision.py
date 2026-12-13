import pytest

from clippy import catalog, llm, llm_setup
from clippy.storage import Storage
from test_llm_metered import KEYS, Net, Reply, chain_with


@pytest.fixture(autouse=True)
def fresh_catalogue(monkeypatch):
    for name in ("BACKEND", "MODEL", "BASE_URL", "API_KEY"):
        monkeypatch.delenv(f"CLIPPY_LLM_{name}", raising=False)
    monkeypatch.setattr(llm_setup, "unload_all", lambda: [])
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    monkeypatch.setattr(llm, "HEALTH", llm.ProviderHealth())
    catalog.SHARED.invalidate()
    llm_setup._shown.clear()
    yield
    catalog.SHARED.invalidate()


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


@pytest.fixture
def net(monkeypatch):
    fake = Net()
    monkeypatch.setattr(llm.requests, "post", fake.post)
    monkeypatch.setattr(llm.requests, "get", fake.get)
    return fake


class Answer:
    def __init__(self, body, ok=True):
        self.body, self.ok = body, ok

    def json(self):
        return self.body


def serve_ollama(monkeypatch, shown, tags):
    """Ollama's `/api/tags` and `/api/show` as the documentation shows them: show answers {"capabilities": [...]}."""
    asked = []

    def get(url, **kwargs):
        return Answer({"models": tags})

    def post(url, json=None, **kwargs):
        asked.append((url, json))
        body = shown.get(json["model"])
        return Answer(body, ok=body is not None)

    monkeypatch.setattr(llm_setup.requests, "get", get)
    monkeypatch.setattr(llm_setup.requests, "post", post)
    monkeypatch.setattr(llm_setup, "ollama_capabilities", _real_capabilities)
    return asked


_real_capabilities = llm_setup.ollama_capabilities


def test_ollama_models_that_list_vision_in_their_capabilities_are_marked(monkeypatch, storage):
    asked = serve_ollama(monkeypatch, {
        "eyes:7b": {"details": {}, "capabilities": ["completion", "vision"]},
        "words:8b": {"capabilities": ["completion", "tools"]},
        "old:1b": {"details": {}}},
        [{"name": "eyes:7b", "digest": "aa", "size": 1}, {"name": "words:8b", "digest": "bb", "size": 1},
         {"name": "old:1b", "digest": "cc", "size": 1}, {"name": "gone:1b", "digest": "dd", "size": 1}])
    shown = {m["name"]: m["capabilities"] for m in catalog.Catalog().models(storage, "ollama")["models"]}
    assert shown["eyes:7b"] == ["vision"] and shown["words:8b"] == [] and shown["old:1b"] == []
    assert shown["gone:1b"] == []
    assert ("http://127.0.0.1:11434/api/show", {"model": "eyes:7b"}) in asked
    assert catalog.sees("ollama", "eyes:7b", storage) is True
    assert catalog.sees("ollama", "words:8b", storage) is False
    assert catalog.sees("ollama", "never-listed", storage) is False


def test_ollama_is_asked_once_per_model_version_and_a_failed_answer_means_no_vision(monkeypatch):
    asked = serve_ollama(monkeypatch, {"eyes:7b": {"capabilities": ["vision"]}}, [])
    assert llm_setup.ollama_capabilities("eyes:7b", "aa") == ["vision"]
    assert llm_setup.ollama_capabilities("eyes:7b", "aa") == ["vision"]
    assert len(asked) == 1
    assert llm_setup.ollama_capabilities("eyes:7b", "bb") == ["vision"] and len(asked) == 2
    assert llm_setup.ollama_capabilities("missing:1b", "cc") == [] and llm_setup.ollama_capabilities("missing:1b", "cc") == []
    assert len(asked) == 4

    def broken(url, **kwargs):
        raise llm_setup.requests.ConnectionError("down")

    monkeypatch.setattr(llm_setup.requests, "post", broken)
    assert llm_setup.ollama_capabilities("other:1b", "ee") == []


def test_openrouter_models_that_take_images_say_so_in_their_architecture(monkeypatch, storage):
    free = [{"id": "a/eyes:free", "supported_parameters": ["tools"],
             "architecture": {"modality": "text+image->text", "input_modalities": ["text", "image"],
                              "output_modalities": ["text"]}},
            {"id": "b/words:free", "architecture": {"modality": "text->text", "input_modalities": ["text"]}},
            {"id": "c/silent:free"}, {"id": "d/odd:free", "architecture": {"input_modalities": "image"}}]
    monkeypatch.setattr(llm_setup.requests, "get", lambda url, **kw: Answer({"data": free}))
    shown = {m["name"]: m["capabilities"] for m in catalog.Catalog().models(storage, "openrouter")["models"]}
    assert shown["a/eyes:free"] == ["tools", "vision"]
    assert shown["b/words:free"] == [] and shown["c/silent:free"] == [] and shown["d/odd:free"] == []
    assert catalog.sees("openrouter", "a/eyes:free", storage) is True
    assert catalog.sees("openrouter", "b/words:free", storage) is False


def test_anthropic_models_that_accept_image_blocks_say_so_and_the_other_providers_say_nothing(net, storage):
    net.answers["api.anthropic.com/v1/models"] = Reply({"data": [
        {"id": "model-a", "lifecycle": "active", "capabilities": {"image_input": {"supported": True}}},
        {"id": "model-b", "lifecycle": "active", "capabilities": {"image_input": {"supported": False}}},
        {"id": "model-c", "lifecycle": "active"}]})
    net.answers["api.openai.com/v1/models"] = Reply({"data": [{"id": "gpt-a"}]})
    net.answers["generativelanguage.googleapis.com/v1beta/models"] = Reply({"models": [
        {"name": "models/gem-a", "supportedGenerationMethods": ["generateContent"]}]})
    chain_with(storage, "anthropic", "model-a")
    llm_setup.save_chains(storage, {"chat": [{"mode": "openai_api", "model": "gpt-a"},
                                             {"mode": "gemini", "model": "gem-a"}]},
                          keys={"openai_api": KEYS["openai_api"], "gemini": KEYS["gemini"]})
    caps = {m["name"]: m["capabilities"] for p in ("anthropic", "openai_api", "gemini")
            for m in catalog.Catalog().models(storage, p)["models"]}
    assert caps == {"model-a": ["vision"], "model-b": [], "model-c": [], "gpt-a": [], "gem-a": []}
    assert catalog.sees("anthropic", "model-a", storage) is True
    assert catalog.sees("anthropic", "model-b", storage) is False
    assert catalog.sees("openai_api", "gpt-a", storage) is False
    assert catalog.sees("gemini", "gem-a", storage) is False


def test_a_metered_provider_is_not_asked_without_its_key_and_a_chain(net, storage):
    assert catalog.sees("anthropic", "model-a", storage) is False
    assert net.metered() == []


def test_the_command_line_tools_and_any_other_openai_style_api_never_claim_vision(storage):
    for mode in ("claude", "codex", "openai", "none", "bogus"):
        assert catalog.sees(mode, "anything", storage) is False

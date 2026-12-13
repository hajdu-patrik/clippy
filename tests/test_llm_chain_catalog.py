import json

import pytest

from clippy import catalog, llm, llm_setup
from clippy.storage import Storage
from clippy.tools import ClippyError, write_json

KEY = "sk-or-v1-0123456789abcdef"


class Reply:
    ok, status_code, headers, text = True, 200, {}, ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class Web:
    """Stands in for the two listings the catalogue reads (Ollama's tags, OpenRouter's models) and the chat calls."""

    def __init__(self):
        self.up, self.calls, self.posts, self.tags, self.free = True, [], [], [], []

    def get(self, url, **kwargs):
        self.calls.append(url)
        if not self.up:
            raise llm.requests.ConnectionError("offline")
        return Reply({"models": self.tags} if url.endswith("/api/tags") else {"data": self.free})

    def post(self, url, json=None, **kwargs):
        self.posts.append((url, json))
        if url.endswith("/api/chat"):
            return Reply({"message": {"content": '{"ok": true}'}})
        return Reply({"choices": [{"message": {"content": '{"ok": true}'}}]})


def router(name, efforts=None, default=None, free=True):
    entry = {"id": name + (":free" if free else "")}
    if efforts is not None:
        entry["reasoning"] = {"supported_efforts": efforts, **({"default_effort": default} if default else {})}
    return entry


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("BACKEND", "MODEL", "BASE_URL", "API_KEY", "THINK", "THINK_BUDGET"):
        monkeypatch.delenv(f"CLIPPY_LLM_{name}", raising=False)
    monkeypatch.setattr(llm_setup, "unload_all", lambda: [])
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    monkeypatch.setattr(llm, "HEALTH", llm.ProviderHealth())


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


@pytest.fixture
def web(monkeypatch):
    fake = Web()
    fake.tags = [{"name": "small:1b", "size": 1_000_000_000}, {"name": "big:latest", "size": 2_000_000_000}]
    fake.free = [router("a/plain"), router("b/thinker", ["high", "medium", "low", "minimal"], "medium"),
                 router("c/high-only", ["high"]), router("d/odd", ["xhigh", "max"]),
                 {"id": "e/paid", "reasoning": {"supported_efforts": ["low"]}}]
    monkeypatch.setattr(llm.requests, "get", fake.get)
    monkeypatch.setattr(llm.requests, "post", fake.post)
    monkeypatch.setattr(catalog.SHARED, "clock", lambda: 1000.0)
    catalog.SHARED.invalidate()
    monkeypatch.setattr(llm, "CATALOG_VIEW", catalog.verdict)
    return fake


def keyed(storage, chains):
    return llm_setup.save_chains(storage, chains, keys={"openrouter": KEY})


def test_a_model_advertises_the_efforts_it_takes_and_only_those_are_offered(web, storage):
    models = {m["name"]: m for m in catalog.Catalog().models(storage, "openrouter")["models"]}
    assert models["a/plain:free"]["efforts"] == [] and models["a/plain:free"]["default_effort"] is None
    assert models["b/thinker:free"]["efforts"] == ["low", "medium", "high"]
    assert models["b/thinker:free"]["default_effort"] == "medium"
    assert models["c/high-only:free"]["efforts"] == ["high"] and models["c/high-only:free"]["default_effort"] is None
    assert models["d/odd:free"]["efforts"] == []
    assert "e/paid" not in models
    assert models[llm.OPENROUTER_MODEL]["efforts"] == []


def test_a_saved_model_beyond_the_shown_list_still_has_its_efforts(web, storage):
    web.free = [router(f"m/{i:03}") for i in range(llm_setup.LIST_MAX + 5)] + [router("z/deep", ["low"])]
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]}, models={"openrouter": "z/deep:free"})
    models = {m["name"]: m for m in catalog.Catalog().models(storage, "openrouter")["models"]}
    assert len([n for n in models if n.startswith("m/")]) == llm_setup.LIST_MAX
    assert models["z/deep:free"]["efforts"] == ["low"] and models["z/deep:free"]["default"] is True


def test_a_step_may_ask_for_an_effort_only_of_a_model_that_advertises_it(web, storage):
    saved = keyed(storage, {"bulk": [{"mode": "openrouter", "model": "b/thinker:free", "effort": "High"}]})
    assert saved["chains"]["bulk"] == [{"mode": "openrouter", "model": "b/thinker:free", "effort": "high"}]
    for model, effort, supported in (("b/thinker:free", "extreme", "low, medium, high"),
                                     ("c/high-only:free", "low", "high"), ("a/plain:free", "low", "none"),
                                     ("e/paid", "low", "none"), ("not/listed:free", "low", "none")):
        with pytest.raises(ClippyError) as refused:
            keyed(storage, {"chat": [{"mode": "openrouter", "model": model, "effort": effort}]})
        assert refused.value.key == "error.llm_effort" and refused.value.params["supported"] == supported
    assert llm.stored(storage)["chains"]["bulk"][0]["effort"] == "high"
    assert llm.stored(storage)["chains"]["chat"] == [{"mode": "ollama", "model": ""}]


def test_an_effort_is_refused_when_the_listing_cannot_be_read(web, storage):
    web.up = False
    with pytest.raises(ClippyError) as refused:
        keyed(storage, {"bulk": [{"mode": "openrouter", "model": "b/thinker:free", "effort": "low"}]})
    assert refused.value.key == "error.llm_effort" and refused.value.params["supported"] == "none"


def test_the_effort_goes_out_as_reasoning_effort_only_for_a_step_that_has_one(web, storage):
    keyed(storage, {"bulk": [{"mode": "openrouter", "model": "b/thinker:free", "effort": "low"},
                             {"mode": "openrouter", "model": "a/plain:free"}]})
    built = llm.create_llm(storage=storage)
    assert [(c.model, c.effort) for c in built.candidates] == [("b/thinker:free", "low"), ("a/plain:free", "")]
    built.candidates[0].chat_json("sys", "q")
    built.candidates[1].chat_json("sys", "q")
    first, second = (body for _, body in web.posts)
    assert first["reasoning"] == {"effort": "low"} and "reasoning" not in second
    assert first["model"] == "b/thinker:free" and "temperature" in first


def test_a_hand_edited_effort_the_model_does_not_advertise_costs_the_step_only_its_effort(web, storage):
    write_json(storage.llm_file, {"keys": {"openrouter": KEY}, "chains": {"bulk": [
        {"mode": "openrouter", "model": "a/plain:free", "effort": "high"},
        {"mode": "openrouter", "model": "c/high-only:free", "effort": "high"},
        {"mode": "openrouter", "model": "b/thinker:free", "effort": "high"},
        {"mode": "openrouter", "model": "e/paid", "effort": "low"}]}})
    built = llm.create_llm(storage=storage)
    assert [(c.model, c.effort) for c in built.candidates] == [
        ("a/plain:free", ""), ("c/high-only:free", "high"), ("b/thinker:free", "high"), ("e/paid", "")]


def test_without_a_catalogue_view_no_openrouter_effort_is_sent(storage, monkeypatch):
    monkeypatch.setattr(llm, "CATALOG_VIEW", llm._no_view)
    write_json(storage.llm_file, {"keys": {"openrouter": KEY}, "chains": {"bulk": [
        {"mode": "openrouter", "model": "b/thinker:free", "effort": "high"}]}})
    assert llm.create_llm(storage=storage).effort == ""
    assert llm.build_llm("openrouter", "b/thinker:free", KEY, effort="low").effort == "low"
    with pytest.raises(ClippyError) as refused:
        llm.build_llm("openrouter", "m", KEY, effort="turbo")
    assert refused.value.key == "error.llm_effort"


def test_the_chains_answer_never_carries_the_key(web, storage):
    keyed(storage, {"bulk": [{"mode": "openrouter", "model": "b/thinker:free", "effort": "low"}]})
    assert KEY not in json.dumps(llm_setup.chain_status(storage))

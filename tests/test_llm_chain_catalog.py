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


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def chain(storage, steps, role="bulk"):
    keyed(storage, {role: steps})


def step(mode, model):
    return {"mode": mode, "model": model}


def test_an_ollama_model_that_was_removed_is_skipped_and_the_next_step_answers(web, storage):
    chain(storage, [step("ollama", "removed:7b"), step("ollama", "small:1b"), step("ollama", "big")])
    built = llm.create_llm(storage=storage)
    assert isinstance(built, llm.FallbackLLM)
    assert [c.describe() for c in built.candidates] == ["ollama:small:1b", "ollama:big"]
    assert built.chat_json("sys", "q") == {"ok": True}
    status = catalog.Catalog().status(storage, "ollama")
    assert [(n.key, n.params) for n in status.notices] == [(
        "catalog.chain_model_gone", {"role": "bulk", "mode": "ollama", "model": "removed:7b"})]
    assert "removed:7b" in status.notices[0].message and status.notices[0].message.startswith("removed:7b is no longer")
    assert catalog.Catalog().status(storage, "openrouter").notices == []


def test_a_free_openrouter_model_that_is_no_longer_listed_is_skipped_but_a_paid_one_is_not(web, storage):
    chain(storage, [step("openrouter", "gone/model:free"), step("openrouter", "a/plain:free"),
                    step("openrouter", "some/paid-model"), step("ollama", "")])
    built = llm.create_llm(storage=storage)
    assert [c.describe() for c in built.candidates] == [
        "openrouter:a/plain:free", "openrouter:some/paid-model", f"ollama:{llm.DEFAULT_MODEL}"]
    notices = catalog.Catalog().status(storage, "openrouter").notices
    assert [n.params["model"] for n in notices] == ["gone/model:free"]


def test_an_unreachable_or_stale_catalogue_never_drops_a_step(web, storage):
    web.up = False
    chain(storage, [step("ollama", "removed:7b"), step("openrouter", "gone/model:free"), step("ollama", "small:1b")])
    built = llm.create_llm(storage=storage)
    assert [c.describe() for c in built.candidates] == ["ollama:removed:7b", "openrouter:gone/model:free",
                                                        "ollama:small:1b"]
    assert all(catalog.Catalog().status(storage, p).notices == [] for p in ("ollama", "openrouter"))


def test_a_listing_that_later_fails_keeps_the_steps_it_had_dropped(web, storage):
    clock = Clock()
    catalog.SHARED.clock = clock
    catalog.SHARED.invalidate()
    chain(storage, [step("ollama", "removed:7b"), step("ollama", "small:1b")])
    assert llm.create_llm(storage=storage).describe() == "ollama:small:1b"
    web.up, clock.now = False, clock.now + 31
    again = llm.create_llm(storage=storage)
    assert [c.describe() for c in again.candidates] == ["ollama:removed:7b", "ollama:small:1b"]
    web.up, clock.now = True, clock.now + 31
    assert llm.create_llm(storage=storage).describe() == "ollama:small:1b"
    web.tags.append({"name": "removed:7b", "size": 1})
    clock.now += 31
    assert len(llm.create_llm(storage=storage).candidates) == 2
    assert catalog.Catalog(clock).status(storage, "ollama").notices == []


def test_a_chain_whose_every_step_is_gone_is_left_as_it_is(web, storage):
    chain(storage, [step("ollama", "removed:7b"), step("openrouter", "gone/model:free")])
    built = llm.create_llm(storage=storage)
    assert [c.describe() for c in built.candidates] == ["ollama:removed:7b", "openrouter:gone/model:free"]
    assert catalog.Catalog().status(storage, "ollama").notices == []


def test_the_editorial_chain_falls_back_to_the_main_one_when_all_its_steps_are_gone(web, storage):
    llm_setup.save_chains(storage, {"bulk": [step("ollama", "small:1b")], "editorial": [step("ollama", "removed:7b")]})
    smart = llm.create_smart_llm(storage=storage)
    assert smart.describe() == "ollama:small:1b"
    assert [n.params["role"] for n in catalog.Catalog().status(storage, "ollama").notices] == ["editorial"]


def test_a_default_model_and_a_latest_tag_count_as_installed(web, storage):
    web.tags = [{"name": "big:latest", "size": 1}, {"name": "small:1b", "size": 1}]
    chain(storage, [step("ollama", "big"), step("ollama", "big:latest"), step("ollama", "small:1b")])
    assert [c.describe() for c in llm.create_llm(storage=storage).candidates] == ["ollama:big", "ollama:big:latest",
                                                                                 "ollama:small:1b"]


def test_the_notice_comes_with_the_providers_endpoint_and_a_save_forgets_the_listing(web, storage, tmp_path):
    from fastapi.testclient import TestClient

    from clippy.web.server import create_app

    chain(storage, [step("ollama", "removed:7b"), step("ollama", "small:1b")])
    client = TestClient(create_app(storage, db_path=tmp_path / "t.db", start_worker=False),
                        headers={"X-Clippy-Request": "1"}, client=("127.0.0.1", 50000))
    status = {p["id"]: p for p in client.get("/api/llm/providers").json()["providers"]}
    assert status["ollama"]["notices"][0]["key"] == "catalog.chain_model_gone"
    assert status["openrouter"]["notices"] == []
    web.tags.append({"name": "removed:7b", "size": 1})
    llm_setup.save_chains(storage, {"bulk": [step("ollama", "removed:7b"), step("ollama", "small:1b")]})
    again = {p["id"]: p for p in client.get("/api/llm/providers").json()["providers"]}
    assert again["ollama"]["notices"] == []


def test_a_step_that_names_no_model_is_never_judged(web, storage):
    chain(storage, [step("ollama", ""), step("ollama", "small:1b")])
    assert [c.describe() for c in llm.create_llm(storage=storage).candidates] == [
        f"ollama:{llm.DEFAULT_MODEL}", "ollama:small:1b"]
    assert catalog.Catalog().status(storage, "ollama").notices == []

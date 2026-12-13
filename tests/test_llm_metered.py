import json

import pytest
from fastapi.testclient import TestClient

from clippy import catalog, llm, llm_setup
from clippy.storage import Storage
from clippy.tools import ClippyError, write_json
from clippy.web.server import create_app

CSRF = {"X-Clippy-Request": "1"}
KEYS = {"anthropic": "sk-ant-api03-0123456789abcdef", "openai_api": "sk-proj-0123456789abcdef",
        "gemini": "AIzaSy0123456789abcdefghij"}


class Reply:
    def __init__(self, body=None, status=200, text=None, headers=None):
        self.body, self.status_code, self.headers = body, status, headers or {}
        self.text = text if text is not None else json.dumps(body)
        self.ok = status < 400

    def json(self):
        if self.body is None:
            raise ValueError("no json")
        return self.body


class Net:
    """Stands in for every network call: answers by URL, records each request, keeps the answers' order."""

    def __init__(self):
        self.calls, self.answers, self.ollama = [], {}, '{"ok": true}'

    def reply(self, url):
        for part, answer in self.answers.items():
            if part in url:
                return answer.pop(0) if isinstance(answer, list) else answer
        if url.endswith("/api/chat"):
            return Reply({"message": {"content": self.ollama}})
        if url.endswith("/api/tags"):
            return Reply({"models": [{"name": llm.DEFAULT_MODEL}]})
        if url == f"{llm.OPENROUTER_URL}/models":
            return Reply({"data": []})
        raise AssertionError(f"unexpected request to {url}")

    def post(self, url, json=None, headers=None, timeout=None, stream=False):
        self.calls.append(("POST", url, headers or {}, json))
        return self.reply(url)

    def get(self, url, headers=None, timeout=None, **kw):
        self.calls.append(("GET", url, headers or {}, None))
        return self.reply(url)

    def metered(self):
        return [c for c in self.calls if not c[1].startswith("http://127.0.0.1")]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("BACKEND", "MODEL", "BASE_URL", "API_KEY", "THINK", "THINK_BUDGET"):
        monkeypatch.delenv(f"CLIPPY_LLM_{name}", raising=False)
    monkeypatch.setattr(llm_setup, "unload_all", lambda: [])
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    monkeypatch.setattr(llm, "HEALTH", llm.ProviderHealth())
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    catalog.SHARED.invalidate()


@pytest.fixture
def net(monkeypatch):
    fake = Net()
    monkeypatch.setattr(llm.requests, "post", fake.post)
    monkeypatch.setattr(llm.requests, "get", fake.get)
    return fake


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


@pytest.fixture
def client(storage, tmp_path):
    app = create_app(storage, db_path=tmp_path / "t.db", start_worker=False)
    return TestClient(app, headers=CSRF, client=("127.0.0.1", 50000))


def keep_key_only(storage, provider):
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]}, keys={provider: KEYS[provider]})


def chain_with(storage, provider, model="m-1", effort=""):
    return llm_setup.save_chains(storage, {"bulk": [{"mode": provider, "model": model, "effort": effort},
                                                    {"mode": "ollama", "model": ""}]}, keys={provider: KEYS[provider]},
                                  models={provider: model})


def test_the_providers_are_catalogue_entries_billed_per_use(storage):
    providers = {p.id: p for p in catalog.Catalog().providers(storage)}
    assert all(providers[name].kind == "key" for name in llm.METERED)
    assert set(llm.METERED) <= set(llm.BACKENDS) and all(llm.BACKENDS[name].metered for name in llm.METERED)
    assert not any(llm.BACKENDS[name].metered for name in llm.MODES)


@pytest.mark.parametrize("provider", llm.METERED)
def test_nothing_is_asked_of_a_provider_without_a_stored_key(net, storage, provider):
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]})
    config = llm.stored(storage)
    config["chains"]["bulk"].insert(0, {"mode": provider, "model": "m-1"})
    write_json(storage.llm_file, config)
    shown = catalog.Catalog().models(storage, provider)
    status = catalog.Catalog().status(storage, provider)
    assert shown["models"] == [] and not status.configured and not status.ready
    assert status.problem.key == "error.llm_metered_key"
    built = llm.create_llm(storage=storage)
    assert built.backend == "ollama" and not isinstance(built, llm.FallbackLLM)
    with pytest.raises(ClippyError) as gate:
        llm_setup.candidate(storage, provider, "m-1")
    assert gate.value.key == "error.llm_metered_gate"
    direct = llm.build_llm(provider, "m-1")
    assert direct.problem().key == "error.llm_metered_key"
    with pytest.raises(ClippyError) as refused:
        direct.chat_json("s", "u")
    assert refused.value.key == "error.llm_metered_key"
    assert net.metered() == []


@pytest.mark.parametrize("provider", llm.METERED)
def test_nothing_is_asked_of_a_provider_with_a_key_that_is_in_no_chain(net, storage, provider):
    keep_key_only(storage, provider)
    status = catalog.Catalog().status(storage, provider)
    assert status.configured and not status.ready and status.problem.key == "error.llm_metered_gate"
    assert catalog.Catalog().models(storage, provider)["models"] == []
    assert llm.create_llm(storage=storage).backend == "ollama"
    for call in (lambda: llm.create_llm(provider, "m-1", storage=storage),
                 lambda: llm_setup.candidate(storage, provider, "m-1"),
                 lambda: llm_setup.candidate(storage, provider, "m-1", key=KEYS[provider])):
        with pytest.raises(ClippyError) as gate:
            call()
        assert gate.value.key == "error.llm_metered_gate"
    llm_setup.save_chains(storage, {"chat": [{"mode": provider, "model": "m-1"}]})
    assert llm.create_llm(storage=storage, role="chat").backend == provider
    assert llm.create_llm(storage=storage, role="bulk").backend == "ollama"
    assert net.metered() == []


def test_the_environment_alone_never_turns_a_billed_provider_on(net, storage, monkeypatch):
    monkeypatch.setenv("CLIPPY_LLM_BACKEND", "anthropic")
    monkeypatch.setenv("CLIPPY_LLM_API_KEY", KEYS["anthropic"])
    assert llm.key_of("anthropic", {}) == ""
    with pytest.raises(ClippyError) as gate:
        llm.create_llm(storage=storage)
    assert gate.value.key == "error.llm_metered_gate"
    assert llm_setup.default_chains({"mode": "anthropic"})["bulk"] == [{"mode": "ollama", "model": ""}]
    assert net.metered() == []


def test_a_billed_provider_cannot_be_the_single_choice_or_a_step_without_its_key(storage):
    for provider in llm.METERED:
        with pytest.raises(ClippyError) as single:
            llm_setup.save(storage, provider, "m-1", KEYS[provider])
        assert single.value.key == "error.llm_backend"
        with pytest.raises(ClippyError) as keyless:
            llm_setup.save_chains(storage, {"bulk": [{"mode": provider, "model": "m-1"}]})
        assert keyless.value.key == "error.llm_metered_key"
    assert not storage.llm_file.exists()


def test_no_default_chain_and_no_preset_holds_a_billed_provider(storage):
    chains = llm_setup.default_chains({})
    assert all(step["mode"] not in llm.METERED for steps in chains.values() for step in steps)
    for preset in llm_setup.CHAIN_PRESETS.values():
        assert preset.keys() == set(llm.CHAIN_ROLES)
        assert all(step["mode"] not in llm.METERED for steps in preset.values() for step in steps)
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]},
                          keys={name: KEYS[name] for name in llm.METERED})
    status = llm_setup.chain_status(storage)
    assert all(step["mode"] not in llm.METERED for steps in status["chains"].values() for step in steps)
    assert all(step["mode"] not in llm.METERED for p in status["presets"].values() for s in p.values() for step in s)
    assert llm.stored(storage)["mode"] == "ollama"


def test_chain_with_a_billed_first_step_keeps_a_local_choice_and_marks_the_provider(storage):
    chain_with(storage, "anthropic")
    assert llm.stored(storage)["mode"] == "ollama"
    public = llm_setup.public(storage)
    assert [m["id"] for m in public["modes"]] == list(llm.MODES)
    assert [(m["id"], m["label"], m["model"], m["key"]) for m in public["metered"]] == [
        ("anthropic", "Anthropic", "m-1", "…cdef"), ("openai_api", "OpenAI", "", ""), ("gemini", "Google Gemini", "", "")]


def test_the_catalogue_lists_a_providers_own_models_only_when_key_and_chain_are_there(net, storage):
    net.answers["api.anthropic.com/v1/models"] = Reply({"data": [
        {"id": "model-b", "lifecycle": "active", "max_input_tokens": 200000, "capabilities": {"effort": {
            "supported": True, "low": {"supported": True}, "medium": {"supported": True},
            "high": {"supported": False}}}},
        {"id": "model-a", "lifecycle": "active", "capabilities": {"effort": {"supported": False}}},
        {"id": "model-old", "lifecycle": "deprecated"}, {"id": "bad name!"}], "has_more": False})
    chain_with(storage, "anthropic", "model-a")
    shown = catalog.Catalog().models(storage, "anthropic")["models"]
    assert [m["name"] for m in shown] == ["model-a", "model-b"]
    assert all(m["cost"] == "metered" and m["source"] == "cloud_api" and m["usable"] for m in shown)
    assert shown[0]["default"] is True and shown[0]["efforts"] == []
    assert shown[1]["efforts"] == ["low", "medium"] and shown[1]["context"] == 200000
    (method, url, headers, _), = net.metered()
    assert (method, url) == ("GET", "https://api.anthropic.com/v1/models?limit=1000")
    assert headers["x-api-key"] == KEYS["anthropic"] and headers["anthropic-version"] == llm.ANTHROPIC_VERSION
    status = catalog.Catalog().status(storage, "anthropic")
    assert status.configured and status.ready and status.problem is None


def test_the_openai_and_gemini_lists_are_read_from_their_own_endpoints(net, storage):
    net.answers["api.openai.com/v1/models"] = Reply({"object": "list", "data": [{"id": "gpt-b"}, {"id": "gpt-a"}]})
    net.answers["generativelanguage.googleapis.com/v1beta/models?pageSize=1000&pageToken=next"] = Reply({"models": [
        {"name": "models/gem-c", "supportedGenerationMethods": ["generateContent"], "thinking": False}]})
    net.answers["generativelanguage.googleapis.com/v1beta/models?pageSize=1000"] = Reply({"models": [
        {"name": "models/gem-a", "inputTokenLimit": 1000000, "thinking": True,
         "supportedGenerationMethods": ["generateContent", "countTokens"]},
        {"name": "models/embed-1", "supportedGenerationMethods": ["embedContent"]}], "nextPageToken": "next"})
    chain_with(storage, "openai_api")
    llm_setup.save_chains(storage, {"chat": [{"mode": "gemini", "model": "gem-a"}]}, keys={"gemini": KEYS["gemini"]},
                          models={"gemini": "gem-a"})
    fresh = catalog.Catalog()
    openai = fresh.models(storage, "openai_api")["models"]
    assert [m["name"] for m in openai] == ["gpt-a", "gpt-b"] and openai[0]["efforts"] == []
    gemini = fresh.models(storage, "gemini")["models"]
    assert [m["name"] for m in gemini] == ["gem-a", "gem-c"]
    assert gemini[0]["context"] == 1000000 and gemini[0]["capabilities"] == ["reasoning"] and gemini[0]["default"]
    calls = {c[1]: c[2] for c in net.metered()}
    assert calls["https://api.openai.com/v1/models"]["Authorization"] == f"Bearer {KEYS['openai_api']}"
    assert all(h["x-goog-api-key"] == KEYS["gemini"] for u, h in calls.items() if "googleapis" in u)
    assert not any(KEYS["gemini"] in url for url in calls)


def test_anthropic_gets_the_documented_request_and_the_text_block_is_the_answer(net, storage):
    net.answers["api.anthropic.com/v1/messages"] = Reply({"content": [
        {"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": '{"ok": true}'}]})
    chain_with(storage, "anthropic", "model-a", effort="medium")
    built = llm.create_llm(storage=storage)
    assert built.candidates[0].describe() == "anthropic:model-a" and built.candidates[0].effort == "medium"
    assert built.chat_json("sys", "q", schema={"type": "object"}) == {"ok": True}
    (method, url, headers, body), = net.metered()
    assert (method, url) == ("POST", "https://api.anthropic.com/v1/messages")
    assert headers["x-api-key"] == KEYS["anthropic"] and headers["anthropic-version"] == "2026-10-21"
    assert body["model"] == "model-a" and body["system"] == "sys" and body["max_tokens"] == llm.ANTHROPIC_MAX_TOKENS
    assert body["output_config"] == {"effort": "medium"} and "temperature" not in body
    assert body["messages"][0]["role"] == "user" and "JSON" in body["messages"][0]["content"]


def test_anthropic_without_an_effort_sends_none_and_a_reply_without_text_is_an_error(net, storage):
    net.answers["api.anthropic.com/v1/messages"] = [Reply({"content": [{"type": "text", "text": '{"a": 1}'}]}),
                                                    Reply({"content": [{"type": "thinking"}]})]
    chain_with(storage, "anthropic", "model-a")
    first = llm.build_llm("anthropic", "model-a", KEYS["anthropic"])
    assert first.chat_json("s", "u") == {"a": 1} and "output_config" not in net.metered()[0][3]
    with pytest.raises(ClippyError) as empty:
        first.chat_json("s", "u")
    assert empty.value.key == "error.llm_failed"


def test_openai_uses_the_common_call_without_a_temperature_and_has_no_effort(net, storage):
    net.answers["api.openai.com/v1/chat/completions"] = Reply({"choices": [{"message": {"content": '{"ok": true}'}}]})
    with pytest.raises(ClippyError) as effort:
        llm_setup.save_chains(storage, {"bulk": [{"mode": "openai_api", "model": "m-1", "effort": "low"}]},
                              keys={"openai_api": KEYS["openai_api"]})
    assert effort.value.key == "error.llm_effort"
    chain_with(storage, "openai_api", "gpt-a")
    assert llm.create_llm(storage=storage).chat_json("sys", "q") == {"ok": True}
    (method, url, headers, body), = net.metered()
    assert (method, url) == ("POST", "https://api.openai.com/v1/chat/completions")
    assert headers["Authorization"] == f"Bearer {KEYS['openai_api']}"
    assert body["model"] == "gpt-a" and "temperature" not in body and "reasoning_effort" not in body
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_gemini_keeps_the_key_in_a_header_and_skips_thought_parts(net, storage):
    net.answers["generativelanguage.googleapis.com"] = Reply({"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": '{"ok": '}, {"text": "true}"}]}}]})
    with pytest.raises(ClippyError) as effort:
        llm_setup.save_chains(storage, {"bulk": [{"mode": "gemini", "model": "m-1", "effort": "high"}]},
                              keys={"gemini": KEYS["gemini"]})
    assert effort.value.key == "error.llm_effort"
    chain_with(storage, "gemini", "gemini/x:y")
    assert llm.create_llm(storage=storage).chat_json("sys", "q") == {"ok": True}
    (method, url, headers, body), = net.metered()
    assert method == "POST" and url == "https://generativelanguage.googleapis.com/v1beta/models/gemini%2Fx%3Ay:generateContent"
    assert headers["x-goog-api-key"] == KEYS["gemini"] and KEYS["gemini"] not in url
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["contents"][0]["parts"][0]["text"].startswith("q")


@pytest.mark.parametrize("provider,url", [("anthropic", "api.anthropic.com/v1/messages"),
                                          ("openai_api", "api.openai.com/v1/chat/completions"),
                                          ("gemini", "generativelanguage.googleapis.com")])
@pytest.mark.parametrize("failure", [Reply({"error": "slow down"}, 429, headers={"Retry-After": "60"}),
                                     Reply({"error": "bad key"}, 401), Reply({"error": "down"}, 529),
                                     Reply(None, 200, text="not json")])
def test_a_failing_or_limited_billed_provider_falls_through_to_the_next_step(net, storage, provider, url, failure):
    net.answers[url] = [failure, failure]
    chain_with(storage, provider, "m-1")
    built = llm.create_llm(storage=storage)
    assert isinstance(built, llm.FallbackLLM)
    assert built.chat_json("sys", "q") == {"ok": True}
    assert net.metered() and net.calls[-1][1].endswith("/api/chat")
    assert llm.HEALTH.snapshot()["providers"][f"{provider}:m-1"]["failures"] >= 1
    assert llm.HEALTH.snapshot()["last_fallback"]["to"] == f"ollama:{llm.DEFAULT_MODEL}"


def test_no_key_appears_in_an_error_a_log_line_or_the_health_record(net, storage, monkeypatch):
    lines = []
    monkeypatch.setattr(llm, "log", lines.append)
    for provider, url in (("anthropic", "api.anthropic.com/v1/messages"),
                          ("openai_api", "api.openai.com/v1/chat/completions"),
                          ("gemini", "generativelanguage.googleapis.com")):
        key = KEYS[provider]
        net.answers[url] = [Reply(None, 500, text=f"internal error for key {key}")] * 3
        chain_with(storage, provider, "m-1")
        built = llm.create_llm(storage=storage)
        assert built.chat_json("s", "u") == {"ok": True}
        with pytest.raises(ClippyError) as direct:
            llm.build_llm(provider, "m-1", key).chat_json("s", "u")
        assert key not in str(direct.value) and "***" in str(direct.value)
    everything = json.dumps(llm.HEALTH.snapshot()) + "\n".join(lines)
    assert not any(key in everything for key in KEYS.values())


def test_the_endpoints_never_return_a_stored_key(net, storage, client):
    net.answers["api.anthropic.com/v1/models"] = Reply({"data": [{"id": "model-a", "lifecycle": "active"}]})
    net.answers["api.anthropic.com/v1/messages"] = Reply(None, 500, text=f"failed for {KEYS['anthropic']}")
    body = {"chains": {"bulk": [{"mode": "anthropic", "model": "model-a"}, {"mode": "ollama", "model": ""}]},
            "keys": {name: key for name, key in KEYS.items()}}
    saved = client.put("/api/llm/chains", json=body)
    assert saved.status_code == 200
    responses = [saved, client.get("/api/llm"), client.get("/api/llm/chains"), client.get("/api/llm/providers"),
                 client.get("/api/llm/catalog"), client.get("/api/llm/catalog", params={"provider": "anthropic"}),
                 client.post("/api/llm/catalog/refresh"), client.get("/api/llm/models", params={"mode": "anthropic"}),
                 client.post("/api/llm/chains/test", json={"role": "bulk"}),
                 client.post("/api/llm/test", json={"mode": "anthropic", "model": "model-a", "key": KEYS["anthropic"]}),
                 client.post("/api/llm/problem", json={"mode": "gemini", "model": "m-1"}),
                 client.post("/api/llm/test", json={"mode": "gemini", "model": "m-1"})]
    for response in responses:
        assert not any(key in response.text for key in KEYS.values()), response.url
    listed = {m["name"] for m in responses[4].json()["models"] if m["provider"] == "anthropic"}
    assert listed == {"model-a"}
    assert responses[3].json()["providers"][4]["id"] == "anthropic"
    refused = responses[-1]
    assert refused.status_code >= 400 and refused.json()["detail"]["key"] == "error.llm_metered_gate"
    shown = {m["id"]: m["key"] for m in responses[1].json()["metered"]}
    assert shown["anthropic"] == "…cdef" and shown["gemini"] == "…ghij"

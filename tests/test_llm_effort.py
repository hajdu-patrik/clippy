import json

import pytest
from fastapi.testclient import TestClient

from clippy import catalog, llm, llm_setup
from clippy.storage import Storage
from clippy.tools import ClippyError
from clippy.web.server import create_app
from fakes import FakeProc
from test_picking import thinking_server

CSRF = {"X-Clippy-Request": "1"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("BACKEND", "MODEL", "BASE_URL", "API_KEY", "THINK", "THINK_BUDGET"):
        monkeypatch.delenv(f"CLIPPY_LLM_{name}", raising=False)
    monkeypatch.setattr(llm_setup, "unload_all", lambda: [])


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data", tmp_path / "library")


def sent_by(monkeypatch, effort, think, budget="0"):
    monkeypatch.setenv("CLIPPY_LLM_THINK_BUDGET", budget)
    sent, _ = thinking_server(monkeypatch, steps=1)
    llm.build_llm("ollama", llm.DEFAULT_MODEL, effort=effort).chat_json("sys", "q", think=think)
    return [(s["stream"], s["think"], s["options"]["num_predict"]) for s in sent]


def test_without_an_effort_ollama_behaves_as_before(monkeypatch):
    assert sent_by(monkeypatch, "", True) == [(False, True, 8192)]
    assert sent_by(monkeypatch, "", False) == [(False, False, llm.ANSWER_TOKENS)]
    assert sent_by(monkeypatch, "", True, "100") == [(True, True, 100 + llm.ANSWER_TOKENS)]


def test_low_effort_never_reasons_medium_caps_the_reasoning_and_high_always_reasons(monkeypatch):
    plain = (False, False, llm.ANSWER_TOKENS)
    assert sent_by(monkeypatch, "low", True) == [plain]
    assert sent_by(monkeypatch, "low", True, "100") == [plain]
    capped = llm.MEDIUM_THINK_BUDGET + llm.ANSWER_TOKENS
    assert sent_by(monkeypatch, "medium", True) == [(True, True, capped)]
    assert sent_by(monkeypatch, "medium", True, "100") == [(True, True, 100 + llm.ANSWER_TOKENS)]
    assert sent_by(monkeypatch, "medium", True, "9000") == [(True, True, capped)]
    assert sent_by(monkeypatch, "medium", False) == [plain]
    assert sent_by(monkeypatch, "high", False) == [(False, True, 8192)]
    assert sent_by(monkeypatch, "high", True, "100") == [(True, True, 100 + llm.ANSWER_TOKENS)]


def test_claude_gets_the_effort_flag_only_when_one_is_chosen(monkeypatch):
    launched, queue = [], []
    monkeypatch.setattr(llm.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(llm.subprocess, "Popen", lambda argv, **kw: launched.append(argv) or queue.pop(0))
    queue += [FakeProc(out=json.dumps({"result": '{"ok": true}'})) for _ in range(2)]
    assert llm.build_llm("claude", "sonnet", effort="HIGH").chat_json("s", "u") == {"ok": True}
    assert llm.build_llm("claude", "sonnet").chat_json("s", "u") == {"ok": True}
    with_effort, without = launched
    assert with_effort[-4:] == ["--model", "sonnet", "--effort", "high"]
    assert without[-2:] == ["--model", "sonnet"] and "--effort" not in without
    assert with_effort[:-5] == without[:-3]


def test_a_backend_that_cannot_take_an_effort_refuses_it():
    for mode in ("codex", "openrouter", "openai", "none"):
        with pytest.raises(ClippyError) as refused:
            llm.build_llm(mode, "", "k" * 10, base_url_override="http://x", effort="high")
        assert refused.value.key == "error.llm_effort" and refused.value.params["supported"] == "none"
    with pytest.raises(ClippyError) as unknown:
        llm.build_llm("claude", "sonnet", effort="extreme")
    assert unknown.value.params == {"mode": "claude", "effort": "extreme", "supported": "low, medium, high"}
    assert llm.build_llm("ollama", "m", effort="").effort == ""


def test_the_effort_of_a_chain_step_is_validated_saved_and_built(storage):
    saved = llm_setup.save_chains(storage, {
        "bulk": [{"mode": "ollama", "model": "", "effort": "Low"}],
        "editorial": [{"mode": "claude", "model": "opus", "effort": "high"}, {"mode": "ollama", "model": ""}],
    })
    assert saved["chains"]["bulk"] == [{"mode": "ollama", "model": "", "effort": "low"}]
    assert saved["chains"]["editorial"] == [{"mode": "claude", "model": "opus", "effort": "high"},
                                            {"mode": "ollama", "model": ""}]
    assert saved["chains"]["chat"] == [{"mode": "ollama", "model": ""}]
    assert llm.create_llm(storage=storage).effort == "low"
    smart = llm.create_smart_llm(storage=storage)
    assert [(c.backend, c.effort) for c in smart.candidates] == [("claude", "high"), ("ollama", "")]
    on_disk = json.loads(storage.llm_file.read_text(encoding="utf-8"))["chains"]["editorial"]
    assert on_disk[0]["effort"] == "high" and "effort" not in on_disk[1]


def test_an_unsupported_effort_is_refused_and_nothing_is_saved(storage):
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]})
    before = storage.llm_file.read_text(encoding="utf-8")
    for step, supported in (({"mode": "codex", "model": "", "effort": "high"}, "none"),
                            ({"mode": "ollama", "model": "", "effort": "max"}, "low, medium, high"),
                            ({"mode": "openrouter", "model": "a/b:free", "effort": "low"}, "none")):
        with pytest.raises(ClippyError) as refused:
            llm_setup.save_chains(storage, {"chat": [{"mode": "ollama", "model": ""}, step]})
        assert refused.value.key == "error.llm_effort" and refused.value.params["supported"] == supported
        assert step["effort"] in str(refused.value) and step["mode"] in str(refused.value)
    assert storage.llm_file.read_text(encoding="utf-8") == before


def test_a_hand_edited_unsupported_effort_costs_the_step_only_its_effort(storage):
    from clippy.tools import write_json

    write_json(storage.llm_file, {"chains": {"bulk": [{"mode": "codex", "model": "", "effort": "high"},
                                                      {"mode": "ollama", "model": "m", "effort": "turbo"}]}})
    chain = llm.create_llm(storage=storage)
    assert [(c.backend, c.effort) for c in chain.candidates] == [("codex", ""), ("ollama", "")]


def test_the_probe_builds_each_step_with_its_effort(storage):
    assert llm_setup.candidate(storage, "claude", "haiku", effort="low").effort == "low"
    assert llm_setup.candidate(storage, "claude", "haiku").effort == ""
    seen = []

    def fake_candidate(store, mode, model="", key="", effort=""):
        seen.append((mode, effort))
        raise ClippyError(key="error.llm_none")

    llm_setup.save_chains(storage, {"bulk": [{"mode": "claude", "model": "", "effort": "medium"}]})
    original = llm_setup.candidate
    try:
        llm_setup.candidate = fake_candidate
        with pytest.raises(ClippyError):
            llm_setup.probe_chain(storage, "bulk")
    finally:
        llm_setup.candidate = original
    assert seen == [("claude", "medium")]


def test_the_catalogue_offers_the_efforts_the_backends_take(storage, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "none"))
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    monkeypatch.setattr(llm_setup.requests, "get", lambda *a, **k: (_ for _ in ()).throw(llm.requests.ConnectionError()))
    cat = catalog.Catalog()
    efforts = {}
    for provider in ("claude", "codex"):
        efforts[provider] = {m["name"]: m["efforts"] for m in cat.models(storage, provider)["models"]}
    assert efforts["claude"] == {n: ["low", "medium", "high"] for n in ("", "sonnet", "opus", "haiku")}
    assert efforts["codex"] == {"": []}
    assert catalog.efforts_of("openrouter") == [] and catalog.efforts_of("huggingface") == []
    assert catalog.efforts_of("ollama") == ["low", "medium", "high"]


def test_the_chains_endpoint_takes_an_effort_and_names_a_refused_one_by_key(storage, tmp_path):
    app = create_app(storage, db_path=tmp_path / "t.db", start_worker=False)
    here = TestClient(app, headers=CSRF, client=("127.0.0.1", 50000))
    ok = here.put("/api/llm/chains", json={"chains": {"bulk": [{"mode": "ollama", "model": "", "effort": "medium"}]}})
    assert ok.status_code == 200 and ok.json()["chains"]["bulk"] == [{"mode": "ollama", "model": "", "effort": "medium"}]
    assert here.get("/api/llm/chains").json()["chains"]["bulk"][0]["effort"] == "medium"
    bad = here.put("/api/llm/chains", json={"chains": {"bulk": [{"mode": "codex", "model": "", "effort": "high"}]}})
    assert bad.status_code == 400 and bad.json()["detail"]["key"] == "error.llm_effort"
    assert here.get("/api/llm/chains").json()["chains"]["bulk"][0]["mode"] == "ollama"

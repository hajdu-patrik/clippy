import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clippy import catalog, hf_cache, llm, llm_setup
from clippy.storage import Storage
from clippy.tools import ClippyError
from clippy.web.server import create_app
from fakes import FakeProc

CSRF = {"X-Clippy-Request": "1"}


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-hub"))
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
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


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Web:
    """Stands in for the network: answers by URL, counts the requests, and can be switched off."""

    def __init__(self):
        self.up, self.calls, self.tags, self.free = True, [], [], []

    def __call__(self, url, **kwargs):
        self.calls.append(url)
        if not self.up:
            raise catalog.requests.ConnectionError("offline")
        body = {"models": self.tags} if url.endswith("/api/tags") else {"data": self.free}

        class Answer:
            ok = True

            @staticmethod
            def json():
                return body

        return Answer()


@pytest.fixture
def web(monkeypatch):
    fake = Web()
    fake.tags = [{"name": "qwen3:8b", "size": 5_200_000_000}, {"name": "bad name!", "size": 1}]
    fake.free = [{"id": "b/two:free", "context_length": 32768, "supported_parameters": ["tools", "reasoning"]},
                 {"id": "a/one:free", "supported_parameters": ["response_format"]},
                 {"id": "c/paid", "supported_parameters": []}]
    monkeypatch.setattr(llm_setup.requests, "get", fake)
    catalog.SHARED.invalidate()
    return fake


def test_the_ollama_models_come_with_size_and_the_default_is_listed_even_when_not_installed(web, storage):
    found = catalog.Catalog().models(storage, "ollama")
    by_name = {m["name"]: m for m in found["models"]}
    assert set(by_name) == {"qwen3:8b", llm.DEFAULT_MODEL}
    assert by_name["qwen3:8b"] | {} == {
        "id": "ollama:qwen3:8b", "provider": "ollama", "name": "qwen3:8b", "source": "ollama", "cost": "local",
        "usable": True, "usable_reason": "", "tier_verified": True, "efforts": ["low", "medium", "high"], "default_effort": None,
        "size_gb": 5.2, "context": None, "capabilities": [], "default": False}
    absent = by_name[llm.DEFAULT_MODEL]
    assert absent["usable"] is False and absent["usable_reason"] == "catalog.not_installed" and absent["default"]
    assert found["stale"] is False and found["providers"]["ollama"]["ttl_s"] == 30.0


def test_openrouter_lists_only_free_models_and_needs_a_key_to_use_them(web, storage):
    shown = catalog.Catalog().models(storage, "openrouter")["models"]
    assert [m["name"] for m in shown] == ["a/one:free", "b/two:free", llm.OPENROUTER_MODEL]
    two = shown[1]
    assert two["cost"] == "free" and two["context"] == 32768 and two["capabilities"] == ["reasoning", "tools"]
    assert shown[0]["capabilities"] == ["json"]
    assert all(m["usable"] is False and m["usable_reason"] == "error.llm_openrouter_key" for m in shown)
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]},
                          keys={"openrouter": "sk-or-v1-0123456789abcdef"})
    keyed = catalog.Catalog().models(storage, "openrouter")["models"]
    assert all(m["usable"] for m in keyed)


def test_results_are_kept_for_the_ttl_per_provider_and_refresh_skips_it(web, storage):
    clock = Clock()
    cat = catalog.Catalog(clock)
    cat.models(storage, "ollama")
    cat.models(storage, "ollama")
    assert len(web.calls) == 1
    clock.now += 29
    cat.models(storage, "ollama")
    assert len(web.calls) == 1
    clock.now += 2
    cat.models(storage, "ollama")
    assert len(web.calls) == 2
    cat.models(storage, "ollama", refresh=True)
    assert len(web.calls) == 3
    cat.models(storage, "openrouter")
    clock.now += 100
    cat.models(storage, "openrouter")
    assert [u.endswith("/models") for u in web.calls].count(True) == 1


def test_a_failed_refresh_keeps_the_old_models_stale_and_a_later_success_clears_it(web, storage):
    clock = Clock()
    cat = catalog.Catalog(clock)
    assert cat.models(storage, "ollama")["stale"] is False
    web.up = False
    clock.now += 31
    stale = cat.models(storage, "ollama")
    assert stale["stale"] is True and "qwen3:8b" in [m["name"] for m in stale["models"]]
    status = cat.providers(storage)[0]
    assert status.id == "ollama" and status.ready is False and status.problem.key == "error.ollama_unreachable"
    assert status.checked_at == clock.now
    web.up = True
    clock.now += 31
    assert cat.models(storage, "ollama")["stale"] is False
    assert cat.providers(storage)[0].ready is True


def test_a_provider_that_was_never_reachable_has_no_models_and_a_problem(web, storage):
    web.up = False
    cat = catalog.Catalog()
    assert cat.models(storage, "ollama") == {"models": [], "stale": True, "providers": {
        "ollama": {"stale": True, "checked_at": cat.entry(storage, "ollama").checked_at, "ttl_s": 30.0}}}
    assert cat.providers(storage)[0].problem.params["url"].startswith("http")


def test_provider_status_shows_the_cooldown_and_the_openrouter_account(web, storage, monkeypatch):
    clock = Clock()
    health = llm.ProviderHealth(clock=clock)
    monkeypatch.setattr(llm, "HEALTH", health)
    health.record_failure("openrouter:a/one:free", ClippyError(key="error.llm_quota"))
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]},
                          keys={"openrouter": "sk-or-v1-0123456789abcdef"})
    health.record_failure("openrouter:a/one:free", ClippyError(key="error.llm_quota"))
    monkeypatch.setattr(llm_setup, "openrouter_quota", lambda st: {"is_free_tier": True, "label": "sk-or-v1-secret"})
    status = {p.id: p for p in catalog.Catalog(clock).providers(storage)}
    router = status["openrouter"]
    assert router.kind == "key" and router.configured and router.ready and router.problem is None
    assert router.cooling and router.remaining_s == 300.0 and router.last_error_key == "error.llm_quota"
    assert router.account.plan == "free" and router.account.plan_source == "reported"
    assert status["ollama"].kind == "local" and not status["ollama"].cooling
    clock.now += 301
    assert not {p.id: p for p in catalog.Catalog(clock).providers(storage)}["openrouter"].cooling


def test_saving_the_choice_or_the_chains_drops_what_was_kept(web, storage):
    catalog.SHARED.models(storage, "ollama")
    assert len(web.calls) == 1
    catalog.SHARED.models(storage, "ollama")
    assert len(web.calls) == 1
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]})
    catalog.SHARED.models(storage, "ollama")
    assert len(web.calls) == 2
    llm_setup.save(storage, "ollama", "qwen3:8b")
    catalog.SHARED.models(storage, "ollama")
    assert len(web.calls) == 3


def test_the_endpoints_answer_without_a_secret_and_refresh_only_from_this_computer(web, storage, client, app):
    key = "sk-or-v1-0123456789abcdef"
    llm_setup.save_chains(storage, {"bulk": [{"mode": "ollama", "model": ""}]}, keys={"openrouter": key})
    away = TestClient(app, headers=CSRF, client=("192.168.1.20", 50000))
    providers = client.get("/api/llm/providers")
    assert [p["id"] for p in providers.json()["providers"]] == ["ollama", "openrouter", "claude", "codex", "anthropic", "openai_api", "gemini", "huggingface"]
    everything = client.get("/api/llm/catalog")
    assert {m["provider"] for m in everything.json()["models"]} == {"ollama", "openrouter", "claude", "codex"}
    only = client.get("/api/llm/catalog", params={"provider": "ollama"}).json()
    assert {m["provider"] for m in only["models"]} == {"ollama"} and list(only["providers"]) == ["ollama"]
    assert client.get("/api/llm/catalog", params={"provider": "nonesuch"}).status_code == 400
    before = len(web.calls)
    assert client.get("/api/llm/catalog", params={"refresh": "true"}).status_code == 200
    assert client.post("/api/llm/catalog/refresh").status_code == 200 and len(web.calls) == before + 6
    assert away.get("/api/llm/catalog", params={"refresh": "true"}).json()["detail"]["key"] == "error.llm_here_only"
    assert away.post("/api/llm/catalog/refresh").status_code == 403
    assert TestClient(app, client=("127.0.0.1", 50000)).post("/api/llm/catalog/refresh").status_code == 403
    assert away.get("/api/llm/catalog").status_code == 200 and len(web.calls) == before + 6
    for response in (providers, everything, client.get("/api/llm/catalog?refresh=true"), away.get("/api/llm/providers")):
        assert key not in response.text and "secret" not in response.text.lower()
    assert client.get("/api/llm/models", params={"mode": "ollama"}).json()["models"][0] == llm.DEFAULT_MODEL


def make_hf(root, name, blobs=(), snapshot=()):
    folder = root / name
    (folder / "blobs").mkdir(parents=True)
    (folder / "snapshots" / "abc").mkdir(parents=True)
    for i, size in enumerate(blobs):
        (folder / "blobs" / f"sha{i}").write_bytes(b"x" * size)
    for i, size in enumerate(snapshot):
        (folder / "snapshots" / "abc" / f"w{i}.bin").write_bytes(b"x" * size)
    return folder


def test_the_hf_cache_folder_follows_hub_cache_then_hf_home_then_the_home_folder(tmp_path):
    home = tmp_path / "me"
    assert hf_cache.cache_dir({}, home) == home / ".cache" / "huggingface" / "hub"
    assert hf_cache.cache_dir({"HF_HOME": str(tmp_path / "hf")}, home) == tmp_path / "hf" / "hub"
    both = {"HF_HOME": str(tmp_path / "hf"), "HF_HUB_CACHE": str(tmp_path / "direct")}
    assert hf_cache.cache_dir(both, home) == tmp_path / "direct"
    assert hf_cache.cache_dir({"HF_HOME": ""}, home) == home / ".cache" / "huggingface" / "hub"
    assert hf_cache.cache_dir({"HF_HUB_CACHE": "~/models"}, home) == Path("~/models").expanduser()


def test_the_hf_cache_lists_model_folders_with_their_size(tmp_path):
    hub = tmp_path / "hub"
    make_hf(hub, "models--Qwen--Qwen3-8B", blobs=(3_000_000, 1_000_000), snapshot=(3_000_000, 1_000_000))
    make_hf(hub, "models--solo", snapshot=(2_000_000,))
    make_hf(hub, "models--meta-llama--Llama-3.2-1B--ft", blobs=(500_000,))
    make_hf(hub, "datasets--org--data", blobs=(9_000_000,))
    (hub / "models--").mkdir()
    (hub / "models--file").write_bytes(b"not a folder")
    (hub / ".locks").mkdir()
    exists, found = hf_cache.scan(hub)
    assert exists is True
    assert found == [{"name": "meta-llama/Llama-3.2-1B--ft", "bytes": 500_000},
                     {"name": "Qwen/Qwen3-8B", "bytes": 4_000_000}, {"name": "solo", "bytes": 2_000_000}]


def test_a_missing_or_unreadable_hf_cache_is_an_empty_list(tmp_path):
    assert hf_cache.scan(tmp_path / "nowhere") == (False, [])
    (tmp_path / "plain").write_bytes(b"a file where the folder should be")
    assert hf_cache.scan(tmp_path / "plain") == (False, [])
    empty = tmp_path / "empty"
    empty.mkdir()
    assert hf_cache.scan(empty) == (True, [])


def test_hf_models_in_a_path_with_spaces_and_a_trailing_separator_are_found(tmp_path, monkeypatch):
    hub = tmp_path / "my models" / "hub"
    make_hf(hub, "models--Org--Name", blobs=(150_000_000,))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", (tmp_path / "my models").as_posix().replace("/", os.sep) + os.sep)
    assert hf_cache.cache_dir() == hub
    exists, models = catalog.hf_models()
    assert exists and [(m.name, m.size_gb) for m in models] == [("Org/Name", 0.15)]


def test_hf_models_are_informational_in_the_catalogue_and_under_their_own_endpoint(web, storage, client, tmp_path,
                                                                              monkeypatch):
    hub = tmp_path / "hub"
    make_hf(hub, "models--Qwen--Qwen3-8B", blobs=(2_000_000_000,))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    shown = client.get("/api/llm/catalog", params={"provider": "huggingface"}).json()["models"]
    assert shown == [{
        "id": "huggingface:Qwen/Qwen3-8B", "provider": "huggingface", "name": "Qwen/Qwen3-8B", "source": "hf_cache",
        "cost": "local", "usable": False, "usable_reason": "catalog.needs_serving", "tier_verified": True,
        "efforts": [], "default_effort": None, "size_gb": 2.0, "context": None, "capabilities": [],
        "default": False}]
    direct = client.get("/api/llm/local/hf").json()
    assert direct == {"found": True, "models": shown} and str(hub) not in json.dumps(direct)
    status = {p["id"]: p for p in client.get("/api/llm/providers").json()["providers"]}["huggingface"]
    assert status["kind"] == "local" and status["configured"] is True and status["ready"] is False
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "gone"))
    catalog.SHARED.invalidate()
    assert client.get("/api/llm/local/hf").json() == {"found": False, "models": []}
    gone = {p["id"]: p for p in client.get("/api/llm/providers").json()["providers"]}["huggingface"]
    assert gone["configured"] is False


def cli_models(found, provider):
    return {m["name"]: m for m in found["models"] if m["provider"] == provider}


def test_claude_aliases_are_subscription_models_and_the_plan_is_read_from_its_own_status(tools, storage):
    launched, queue = tools
    report = {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "max", "planTier": "max_5x",
              "email": "someone@example.com", "orgId": "org-1", "orgName": "An Organization"}
    queue.append(FakeProc(out=json.dumps(report)))
    cat = catalog.Catalog()
    shown = cat.models(storage, "claude")
    assert launched[0][0] == ["/bin/claude", "auth", "status"]
    models = cli_models(shown, "claude")
    assert list(models) == ["", "sonnet", "opus", "haiku"]
    assert models["sonnet"] == {
        "id": "claude:sonnet", "provider": "claude", "name": "sonnet", "source": "cli_alias", "cost": "subscription",
        "usable": True, "usable_reason": "", "tier_verified": True, "efforts": ["low", "medium", "high"], "default_effort": None,
        "size_gb": None, "context": None, "capabilities": [], "default": False}
    assert models[""]["id"] == "claude:default" and models[""]["default"] is True
    status = cat.status(storage, "claude")
    assert status.id == "claude" and status.kind == "cli" and status.configured and status.ready
    assert status.account.plan == "max" and status.account.plan_source == "reported"
    leaked = json.dumps([status.model_dump(), shown])
    assert not any(secret in leaked for secret in ("someone@example.com", "org-1", "An Organization", "max_5x"))
    assert len(launched) == 1


def test_claude_without_a_reported_plan_is_unknown_and_signed_out_or_missing_is_told(tools, storage, monkeypatch):
    _, queue = tools
    queue.append(FakeProc(out=json.dumps({"loggedIn": True})))
    first = catalog.Catalog()
    status = first.status(storage, "claude")
    assert status.ready and status.account.plan == "" and status.account.plan_source == "unknown"
    assert cli_models(first.models(storage, "claude"), "claude")["opus"]["tier_verified"] is False

    queue.append(FakeProc(out=json.dumps({"loggedIn": False}), code=1))
    cat = catalog.Catalog()
    out = cat.models(storage, "claude")
    assert all(m["usable"] is False and m["usable_reason"] == "error.claude_login" for m in out["models"])
    assert cat.status(storage, "claude").problem.key == "error.claude_login" and not cat.status(storage, "claude").ready

    queue.append(FakeProc(out="a plan nobody can read: <b>max</b>"))
    assert catalog.Catalog().status(storage, "claude").account.plan_source == "unknown"
    queue.append(FakeProc(out=json.dumps({"loggedIn": True, "subscriptionType": "Max <script>"})))
    assert catalog.Catalog().status(storage, "claude").account.plan == ""

    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    missing = catalog.Catalog().status(storage, "claude")
    assert not missing.configured and not missing.ready and missing.problem.key == "error.claude_missing"


def test_codex_never_has_a_verified_tier_and_never_a_plan(tools, storage):
    launched, queue = tools
    queue.append(FakeProc(out="Logged in using ChatGPT"))
    cat = catalog.Catalog()
    models = cli_models(cat.models(storage, "codex"), "codex")
    assert list(models) == [""] and models[""]["id"] == "codex:default" and models[""]["default"] is True
    assert models[""]["cost"] == "subscription" and models[""]["usable"] is True
    assert models[""]["tier_verified"] is False
    assert launched[0][0] == ["/bin/codex", "login", "status"]
    status = cat.status(storage, "codex")
    assert status.id == "codex" and status.ready and status.account.plan == "" and status.account.plan_source == "unknown"

    queue.append(FakeProc(out="Logged in using an API key"))
    other = catalog.Catalog()
    assert other.status(storage, "codex").problem.key == "error.codex_not_subscription"
    assert cli_models(other.models(storage, "codex"), "codex")[""]["usable_reason"] == "error.codex_not_subscription"


def test_a_saved_cli_model_is_listed_and_marked_as_the_one_in_force(tools, storage):
    _, queue = tools
    queue.append(FakeProc(out=json.dumps({"loggedIn": True, "subscriptionType": "pro"})))
    llm_setup.save(storage, "claude", "claude-opus-4-1")
    models = cli_models(catalog.Catalog().models(storage, "claude"), "claude")
    assert list(models) == ["", "sonnet", "opus", "haiku", "claude-opus-4-1"]
    assert [n for n, m in models.items() if m["default"]] == ["claude-opus-4-1"]


def test_no_cli_is_launched_for_the_other_providers_or_for_a_cached_answer(tools, storage, web):
    launched, queue = tools
    cat = catalog.Catalog()
    cat.models(storage, "ollama")
    cat.models(storage, "huggingface")
    assert launched == []
    queue += [FakeProc(out=json.dumps({"loggedIn": True})), FakeProc(out="Logged in using ChatGPT")]
    cat.status(storage, "claude")
    cat.status(storage, "codex")
    cat.providers(storage)
    assert len(launched) == 2

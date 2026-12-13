import json

import pytest

from clippy import catalog, llm, llm_setup
from clippy.storage import Storage
from clippy.tools import ClippyError
from fakes import FakeProc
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


JPEG = b"\xff\xd8\xff\xe0" + b"frame"
NOTE = "The pictures show the clip in order."


def jpegs(n):
    return [JPEG + bytes([i]) for i in range(n)]


@pytest.fixture
def sights(monkeypatch):
    """Which (mode, model) pairs the catalogue says see; everything else is blind."""
    seen = set()
    monkeypatch.setattr(llm, "SIGHT_VIEW", lambda mode, model, storage: (mode, model) in seen)
    return seen


def test_ollama_gets_the_pictures_as_base64_in_the_user_message_and_the_note_with_them(net, sights):
    sights.add(("ollama", "eyes:7b"))
    made = llm.build_llm("ollama", "eyes:7b")
    assert made.chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE) == {"ok": True}
    (_, url, _, body), = net.calls
    assert url.endswith("/api/chat")
    system, user = body["messages"]
    assert system == {"role": "system", "content": "sys"}
    assert user == {"role": "user", "content": f"plan it\n\n{NOTE}", "images": llm.encoded(jpegs(2))}
    assert llm.base64.b64decode(user["images"][0]) == jpegs(2)[0]


def test_openrouter_gets_image_url_parts_with_data_urls_after_the_text(net, sights):
    sights.add(("openrouter", "a/eyes:free"))
    net.answers["/chat/completions"] = Reply({"choices": [{"message": {"content": '{"ok": true}'}}]})
    made = llm.build_llm("openrouter", "a/eyes:free", "sk-or-v1-0123456789abcdef")
    assert made.chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE) == {"ok": True}
    (_, url, headers, body), = net.calls
    assert url == f"{llm.OPENROUTER_URL}/chat/completions" and headers["Authorization"].startswith("Bearer ")
    content = body["messages"][1]["content"]
    assert content[0]["type"] == "text" and content[0]["text"].startswith(f"plan it\n\n{NOTE}")
    assert [part["type"] for part in content[1:]] == ["image_url", "image_url"]
    assert content[1]["image_url"] == {"url": "data:image/jpeg;base64," + llm.encoded(jpegs(2))[0]}


def test_anthropic_gets_base64_image_blocks_before_the_text_block(net, sights, storage):
    sights.add(("anthropic", "model-a"))
    net.answers["api.anthropic.com/v1/messages"] = Reply({"content": [{"type": "text", "text": '{"ok": true}'}]})
    made = llm.build_llm("anthropic", "model-a", KEYS["anthropic"])
    assert made.chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE) == {"ok": True}
    (_, _, _, body), = net.metered()
    blocks = body["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert blocks[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": llm.encoded(jpegs(2))[0]}}
    assert blocks[2]["text"].startswith(f"plan it\n\n{NOTE}")
    assert body["system"] == "sys"


def request_body(net, build, **ask):
    net.calls.clear()
    build().chat_json("sys", "plan it", **ask)
    return net.calls[0][3]


@pytest.mark.parametrize("name,model,key,url", [
    ("ollama", "words:7b", "", "/api/chat"),
    ("openrouter", "a/words:free", "sk-or-v1-0123456789abcdef", "/chat/completions"),
    ("anthropic", "model-b", KEYS["anthropic"], "/messages"),
])
def test_a_model_without_the_capability_gets_the_request_it_would_get_without_pictures(net, sights, name, model, key, url):
    net.answers[url] = Reply({"choices": [{"message": {"content": "{}"}}], "content": [{"type": "text", "text": "{}"}],
                              "message": {"content": "{}"}})
    plain = request_body(net, lambda: llm.build_llm(name, model, key))
    asked = request_body(net, lambda: llm.build_llm(name, model, key), images=jpegs(3), images_note=NOTE)
    assert asked == plain and "images" not in json_of(asked) and NOTE not in json_of(asked)


def json_of(body):
    return json.dumps(body)


def test_a_text_only_backend_gets_no_picture_even_when_one_is_offered(net, sights, tools):
    net.answers["api.openai.com/v1/chat/completions"] = Reply({"choices": [{"message": {"content": "{}"}}]})
    net.answers["generativelanguage.googleapis.com"] = Reply({"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
    net.answers["api.example.com"] = Reply({"choices": [{"message": {"content": "{}"}}]})
    for name, model, key in (("openai_api", "gpt-a", KEYS["openai_api"]), ("gemini", "gem-a", KEYS["gemini"]),
                             ("openai", "any", "k")):
        sights.add((name, model))
        base = "https://api.example.com/v1" if name == "openai" else ""
        net.calls.clear()
        made = llm.build_llm(name, model, key, base_url_override=base)
        assert made.sees() is False
        made.chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE)
        assert NOTE not in json_of(net.calls[0][3]) and "image" not in json_of(net.calls[0][3])
    launched, queue = tools
    queue.append(FakeProc(out=json.dumps({"is_error": False, "result": "{}"})))
    sights.add(("claude", "haiku"))
    assert llm.build_llm("claude", "haiku").chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE) == {}
    assert queue == [] and not any("image" in a for a in launched[0][0])
    plain = FakeProc(out=json.dumps({"is_error": False, "result": "{}"}))
    queue.append(plain)
    llm.build_llm("claude", "haiku").chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE)
    assert NOTE not in plain.fed

    def write_answer():
        argv = launched[-1][0]
        llm.Path(argv[argv.index("--output-last-message") + 1]).write_text("{}", encoding="utf-8")

    answer = FakeProc(out="", write=write_answer)
    queue.extend([FakeProc(out="Logged in using ChatGPT"), answer])
    sights.add(("codex", ""))
    assert llm.build_llm("codex", "").chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE) == {}
    assert NOTE not in answer.fed and not any(a in ("-i", "--image") for a in launched[-1][0])


def test_the_size_caps_live_in_one_place_and_drop_what_does_not_fit(net, sights):
    sights.add(("ollama", "eyes:7b"))
    huge = JPEG + b"x" * llm.MAX_IMAGE_BYTES
    offered = [*jpegs(llm.MAX_IMAGES + 3), huge, b"\x89PNG....", "text", b""]
    assert llm.usable_images(offered) == jpegs(llm.MAX_IMAGES + 3)[:llm.MAX_IMAGES]
    assert llm.usable_images(None) == [] and llm.usable_images([huge]) == []
    made = llm.build_llm("ollama", "eyes:7b")
    made.chat_json("sys", "plan it", images=offered)
    assert len(net.calls[0][3]["messages"][1]["images"]) == llm.MAX_IMAGES
    net.calls.clear()
    made.chat_json("sys", "plan it", images=[huge, b"\x89PNG"], images_note=NOTE)
    assert set(net.calls[0][3]["messages"][1]) == {"role", "content"}
    assert NOTE not in net.calls[0][3]["messages"][1]["content"]


class Step(llm.LLM):
    """A scripted step: records what it was asked and fails when told to."""

    def __init__(self, name, sees, fail=None, local=False):
        super().__init__(name)
        self.backend, self.pictures, self.local, self.fail, self.asked = name, sees, local, fail, []
        self.sight = lambda: sees

    def _complete(self, system, user, think, schema, images=()):
        self.asked.append((user, list(images)))
        if self.fail:
            raise ClippyError(key=self.fail)
        return '{"who": "%s"}' % self.backend


def test_a_chain_falls_over_from_a_failing_vision_step_to_a_text_step_without_the_pictures(storage):
    eyes, words = Step("eyes", True, fail="error.llm_api"), Step("words", False)
    chain = llm.FallbackLLM([eyes, words], health=llm.ProviderHealth(), storage=storage)
    assert chain.sees() is True
    out = chain.chat_json("sys", "plan it", images=jpegs(2), images_note=NOTE)
    assert out == {"who": "words"}
    assert eyes.asked == [(f"plan it\n\n{NOTE}", jpegs(2))] * 2
    assert words.asked == [("plan it", [])]


def test_a_chain_of_text_steps_does_not_see_and_asks_the_plain_question(storage):
    first, second = Step("a", False), Step("b", False)
    chain = llm.FallbackLLM([first, second], health=llm.ProviderHealth(), storage=storage)
    assert chain.sees() is False
    assert chain.chat_json("sys", "plan it", images=jpegs(1), images_note=NOTE) == {"who": "a"}
    assert first.asked == [("plan it", [])] and second.asked == []


def test_a_step_without_pictures_in_the_request_is_called_exactly_as_before(storage):
    class Old:
        """A step written before pictures existed: its chat_json takes no picture argument."""

        backend, model, local = "old", "m", False

        def __init__(self):
            self.calls = []

        def describe(self):
            return "old:m"

        def sees(self):
            raise AssertionError("not asked without pictures")

        def chat_json(self, system, user, think=False, schema=None):
            self.calls.append((system, user, think, schema))
            return {"ok": True}

    old = Old()
    chain = llm.FallbackLLM([old], health=llm.ProviderHealth(), storage=storage)
    assert chain.chat_json("sys", "plan it", think=True, schema={"type": "object"}) == {"ok": True}
    assert old.calls == [("sys", "plan it", True, {"type": "object"})]


def test_the_plain_ollama_request_has_exactly_the_old_shape(net):
    llm.build_llm("ollama", "words:7b").chat_json("sys", "plan it")
    body = net.calls[0][3]
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "plan it"}]


def test_the_guard_passes_pictures_on_and_tells_whether_the_step_sees(storage):
    from clippy.concurrency import GuardedLLM

    eyes = Step("eyes", True)
    guarded = GuardedLLM(eyes)
    assert guarded.sees() is True
    assert guarded.chat_json("sys", "plan it", images=jpegs(1), images_note=NOTE) == {"who": "eyes"}
    assert eyes.asked == [(f"plan it\n\n{NOTE}", jpegs(1))]
    chain = GuardedLLM(llm.FallbackLLM([Step("words", False)], health=llm.ProviderHealth(), storage=storage))
    assert chain.sees() is False


def test_a_chain_built_from_the_saved_choice_asks_the_catalogue_for_each_step(net, storage, sights):
    net.answers["openrouter.ai/api/v1/key"] = Reply({"data": {"is_free_tier": True}})
    llm_setup.save_chains(storage, {"bulk": [{"mode": "openrouter", "model": "a/eyes:free"},
                                             {"mode": "ollama", "model": "words:7b"}]},
                          keys={"openrouter": "sk-or-v1-0123456789abcdef"})
    sights.add(("openrouter", "a/eyes:free"))
    built = llm.create_llm(storage=storage)
    assert [c.sees() for c in built.candidates] == [True, False] and built.sees()
    sights.clear()
    assert not built.sees()

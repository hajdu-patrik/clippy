"""LLM backends behind one interface: local Ollama, OpenRouter or any OpenAI-compatible API, the user's Claude or
ChatGPT subscription through the vendor's own command line tool, or none. The mode the user picked lives in
data/web/llm.json and is read at every call, so a change takes effect at once."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests

from .concurrency import GPU
from .storage import Storage
from .tools import ClippyError, check_stop, log, read_json, register_process, write_json

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "clippy-qwen3:14b-q6k"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "qwen/qwen3-235b-a22b:free"
MODES = ("ollama", "openrouter", "claude", "codex", "none")
METERED = ("anthropic", "openai_api", "gemini")
ALL_MODES = (*MODES, *METERED)
METERED_LABELS = {"anthropic": "Anthropic", "openai_api": "OpenAI", "gemini": "Google Gemini"}
ANTHROPIC_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2026-10-21"
ANTHROPIC_MAX_TOKENS = 8192
OPENAI_URL = "https://api.openai.com/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
LIST_TIMEOUT = 8
LIST_PAGES = 3
LIST_CAP = 300
DEFAULT_MODELS = {"ollama": DEFAULT_MODEL, "openrouter": OPENROUTER_MODEL}
MODEL_NAME = re.compile(r"[\w./:@+-]{0,100}", re.ASCII)
UNSAFE_ARGUMENT = re.compile(r'[%^&|<>"]')
CLI_TIMEOUT = 600
CLI_ENV = frozenset(("PATH PATHEXT SYSTEMROOT SYSTEMDRIVE COMSPEC WINDIR USERPROFILE HOMEDRIVE HOMEPATH HOME APPDATA "
                     "LOCALAPPDATA PROGRAMDATA TEMP TMP USERNAME LANG CLAUDE_CONFIG_DIR CODEX_HOME HTTP_PROXY "
                     "HTTPS_PROXY NO_PROXY").split())
CLI_ENV_PREFIXES = ("PROGRAMFILES", "LC_")
PARALLEL = 2
THINK_STEPS = {"all": ("windows", "compare", "rerank"), "windows": ("windows",), "rerank": ("rerank",), "off": ()}
THINK_ALIASES = {"1": "all", "0": "off", "on": "all", "none": "off"}
DEFAULT_THINK = "rerank"
THINK_BUDGET = 0
ANSWER_TOKENS = 2048
EFFORTS = ("low", "medium", "high")
VISION = "vision"
MAX_IMAGES = 6
MAX_IMAGE_BYTES = 1_000_000
JPEG_START = b"\xff\xd8\xff"
MEDIUM_THINK_BUDGET = 2048
NOTES_RULE = ("\n\nYOUR NOTES SO FAR (your reasoning was cut short here; do not reason further, answer now from "
              "them):\n")


def setting(name: str, default: str = "") -> str:
    return os.environ.get(f"CLIPPY_LLM_{name}") or default


def think_mode() -> str:
    """Where the model reasons before it answers (CLIPPY_LLM_THINK): "windows", "rerank", "all" or "off"; the old
    1 and 0 mean all and off, anything else the default."""
    value = setting("THINK", DEFAULT_THINK).strip().lower()
    value = THINK_ALIASES.get(value, value)
    return value if value in THINK_STEPS else DEFAULT_THINK


def thinks(step: str) -> bool:
    """Whether a picking step reasons: "windows" (reading the transcript windows), "compare" (ranking small groups of
    candidates, many short questions that the repeated answers average out, so only "all" reasons there) or "rerank"
    (the final side-by-side reading of the best candidates, and the post texts written for them)."""
    return step in THINK_STEPS[think_mode()]


def _number(name: str, default: int) -> int:
    try:
        return max(0, int(setting(name, str(default))))
    except ValueError:
        return default


def think_budget() -> int:
    """About how many tokens a reasoning answer may think before it must answer (0: up to the answer's limit)."""
    return _number("THINK_BUDGET", THINK_BUDGET)


def parallel_requests() -> int:
    """How many requests of one job the local model serves at the same time (OLLAMA_NUM_PARALLEL of the server)."""
    return max(1, _number("PARALLEL", PARALLEL))


def ollama_server_env() -> dict[str, str]:
    """What `clippy start` gives the Ollama server it starts: one slot per window the picker reads at once."""
    return {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0",
            "OLLAMA_NUM_PARALLEL": str(parallel_requests()), "OLLAMA_MAX_LOADED_MODELS": "1"}


def cli_timeout() -> int:
    """Seconds a command line tool may take, read at every call; a wrong value means the default."""
    try:
        seconds = int(setting("CLI_TIMEOUT", str(CLI_TIMEOUT)))
    except ValueError:
        return CLI_TIMEOUT
    return seconds if seconds > 0 else CLI_TIMEOUT


def cli_env() -> dict[str, str]:
    """What a command line tool gets of the server's environment: the system basics, the tool's own home and the
    proxy; never a Clippy setting or any API key."""
    env = {k: v for k, v in os.environ.items() if k.upper() in CLI_ENV or k.upper().startswith(CLI_ENV_PREFIXES)}
    return {**env, "NO_COLOR": "1"}


def stored(storage: Storage | None = None) -> dict:
    """The user's choice from Settings or `clippy llm`: {"mode", "models": {mode: name}, "keys": {mode: key}}."""
    try:
        data = read_json((storage or Storage()).llm_file)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def strict_schema(schema) -> bool:
    """Whether a JSON Schema meets the strict structured-output rules (every object closed and fully required)."""
    if isinstance(schema, list):
        return all(strict_schema(item) for item in schema)
    if not isinstance(schema, dict):
        return True
    if schema.get("type") == "object" and (schema.get("additionalProperties") is not False
                                           or set(schema.get("required") or ()) != set(schema.get("properties") or ())):
        return False
    return all(strict_schema(value) for value in schema.values())


def usable_images(images) -> list[bytes]:
    """The pictures a request may carry, the one place their caps live: JPEG bytes only, each at most MAX_IMAGE_BYTES,
    the first MAX_IMAGES of them."""
    kept = [bytes(i) for i in images or () if isinstance(i, bytes | bytearray) and bytes(i[:3]) == JPEG_START
            and len(i) <= MAX_IMAGE_BYTES]
    return kept[:MAX_IMAGES]


def encoded(images: list[bytes]) -> list[str]:
    return [base64.b64encode(i).decode("ascii") for i in images]


def _image_urls(images: list[bytes]) -> list[dict]:
    return [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}} for b64 in encoded(images)]


def json_prompt(user: str, schema: dict | None) -> str:
    """The question for a model that cannot be forced to answer in JSON: it is told the shape in words."""
    ask = "Reply with one JSON object only, without markdown fences or any other text."
    if schema:
        ask += " It must match this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False)
    return f"{user}\n\n{ask}"


class LLM(ABC):
    backend = ""
    local = False
    metered = False
    pictures = False
    parallel = 1
    efforts: tuple[str, ...] = ()

    def __init__(self, model: str, base_url: str = "", api_key: str = ""):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.effort = ""
        self.sight: Callable[[], bool] = _blind

    def describe(self) -> str:
        return f"{self.backend}:{self.model}"

    def sees(self) -> bool:
        """Whether this step can be shown pictures: its backend sends them in the shape its API documents, and the
        provider's own listing says the model reads them."""
        return self.pictures and bool(self.sight())

    def chat_json(self, system: str, user: str, think: bool = False, schema: dict | None = None,
                  images: list[bytes] | None = None, images_note: str = "") -> dict:
        """`images` (JPEG bytes) go along only when this step sees; `images_note` tells the model about them and is
        added to the question only then. A step that cannot see answers the plain question."""
        kept = usable_images(images) if images and self.sees() else []
        if not kept:
            return parse_json_reply(self._complete(system, user, think, schema))
        return parse_json_reply(self._complete(system, f"{user}\n\n{images_note}" if images_note else user, think,
                                               schema, images=kept))

    def unload(self) -> None:
        return None

    def warm(self) -> None:
        """Load the model ahead of the first request (a cold 14B model takes about a minute)."""
        return None

    def problem(self) -> ClippyError | None:
        """Why this backend cannot answer right now (not installed, not signed in, no key), else None."""
        return None

    @abstractmethod
    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str: ...


class OllamaLLM(LLM):
    backend = "ollama"
    local = True
    pictures = True
    efforts = EFFORTS
    SAMPLING = {
        True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
    }

    @property
    def parallel(self) -> int:
        return parallel_requests()

    def reasoning(self, think: bool) -> tuple[bool, int]:
        """Whether to reason and the reasoning budget for a request: what the step asks (`think`) and the
        configured budget, as this chain step's effort bends them: low never reasons, medium reasons when asked
        within at most MEDIUM_THINK_BUDGET tokens, high always reasons; no effort leaves both as they are."""
        budget = think_budget()
        if self.effort == "low":
            return False, budget
        if self.effort == "medium":
            return think, min(budget, MEDIUM_THINK_BUDGET) if budget else MEDIUM_THINK_BUDGET
        return (True if self.effort == "high" else think), budget

    def options(self, think: bool, budget: int | None = None) -> dict:
        budget = think_budget() if budget is None else budget
        thinking = budget + ANSWER_TOKENS if budget else 8192
        return {**self.SAMPLING[think], "presence_penalty": 1.5, "repeat_penalty": 1.0,
                "num_ctx": int(setting("CTX", "16384")), "num_predict": thinking if think else ANSWER_TOKENS}

    def _complete(self, system: str, user: str, think: bool, schema: dict | None, images: list[bytes] = ()) -> str:
        think, budget = self.reasoning(think)
        shown = {"images": encoded(images)} if images else {}
        payload = {
            "model": self.model, "stream": False, "think": think, "format": schema or "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user, **shown}],
            "keep_alive": setting("KEEP_ALIVE", "30m"), "options": self.options(think, budget),
        }
        budget = budget if think else 0
        streamed = self._think_within(payload, budget) if budget else None
        if streamed is None:
            return self._send(payload)
        text, finished = streamed
        if finished:
            return text
        log(f"[llm] reasoning stopped after about {budget} tokens: answering from it")
        return self._send({**payload, "think": False, "options": self.options(False),
                           "messages": [payload["messages"][0],
                                        {"role": "user", "content": user + NOTES_RULE + text, **shown}]})

    def _think_within(self, payload: dict, budget: int) -> tuple[str, bool] | None:
        """Streams a reasoning answer: (the answer, True) when the model finished thinking within about `budget`
        tokens, else (its unfinished reasoning, False); None when the server cannot stream it (the plain request then
        tells why)."""
        try:
            r = requests.post(f"{self.base_url}/api/chat", json={**payload, "stream": True}, timeout=1800, stream=True)
        except requests.RequestException:
            return None
        with r:
            if not r.ok:
                return None
            thought, said, steps, answering = [], [], 0, False
            try:
                for line in r.iter_lines():
                    check_stop()
                    chunk = json.loads(line) if line else {}
                    message = chunk.get("message") or {}
                    if message.get("thinking"):
                        thought.append(message["thinking"])
                        steps += 1
                    said.append(message.get("content") or "")
                    answering = answering or bool(said[-1].strip())
                    if chunk.get("done"):
                        return "".join(said), True
                    if steps > budget and not answering:
                        return "".join(thought), False
            except (requests.RequestException, ValueError):
                return None
        return None

    def _send(self, payload: dict) -> str:
        r = self._chat(payload)
        if r.status_code == 400 and "think" in r.text.lower():
            payload["messages"][0]["content"] += "\n/think" if payload.pop("think") else "\n/no_think"
            r = self._chat(payload)
        if r.status_code == 404:
            raise ClippyError(key="error.ollama_no_model", model=self.model)
        if r.status_code == 500 and "memory" in r.text.lower():
            raise ClippyError(key="error.llm_vram", model=self.model, detail=r.text[:200])
        if not r.ok:
            raise ClippyError(key="error.llm_api", status=r.status_code, detail=r.text[:300])
        return _answer(r, "message", "content")

    def _chat(self, payload: dict) -> requests.Response:
        try:
            return requests.post(f"{self.base_url}/api/chat", json=payload, timeout=1800)
        except requests.ConnectionError as exc:
            raise ClippyError(key="error.ollama_unreachable", url=self.base_url, model=self.model) from exc
        except requests.RequestException as exc:
            raise _failed(exc) from exc

    def problem(self) -> ClippyError | None:
        try:
            body = requests.get(f"{self.base_url}/api/tags", timeout=3).json()
        except (requests.RequestException, ValueError):
            return ClippyError(key="error.ollama_unreachable", url=self.base_url, model=self.model)
        models = body.get("models") if isinstance(body, dict) else None
        names = {m.get("name") for m in models or [] if isinstance(m, dict)}
        if self.model in names or f"{self.model}:latest" in names:
            return None
        return ClippyError(key="error.ollama_no_model", model=self.model)

    def unload(self) -> None:
        _signal(f"{self.base_url}/api/generate", {"model": self.model, "keep_alive": 0})

    def warm(self) -> None:
        _signal(f"{self.base_url}/api/generate", {"model": self.model, "keep_alive": setting("KEEP_ALIVE", "30m")},
                timeout=300)


class OpenAICompatibleLLM(LLM):
    backend = "openai"
    parallel = 2
    extra_headers: dict[str, str] = {}
    temperature: float | None = 0.4

    def _extras(self) -> dict:
        """Request fields a subclass adds on top of the common chat call."""
        return {}

    def _complete(self, system: str, user: str, think: bool, schema: dict | None, images: list[bytes] = ()) -> str:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        content = [{"type": "text", "text": user}, *_image_urls(images)] if images else user
        payload = {"model": self.model, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                   **({} if self.temperature is None else {"temperature": self.temperature}), **self._extras()}
        url = f"{self.base_url}/chat/completions"
        r = self._post(url, payload, headers)
        if r.status_code == 400 and "response_format" in r.text:
            payload.pop("response_format")
            r = self._post(url, payload, headers)
        if r.status_code == 429:
            retry_after = _parse_retry_after(r.headers.get("Retry-After"))
            raise ClippyError(key="error.llm_quota", retry_after=retry_after)
        if r.status_code in (401, 403):
            raise ClippyError(key="error.llm_auth", status=r.status_code)
        if not r.ok:
            raise ClippyError(key="error.llm_api", status=r.status_code, detail=r.text[:300])
        try:
            body = r.json()
        except ValueError as exc:
            raise ClippyError(key="error.llm_failed", detail=r.text[:300]) from exc
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            code = int(body["error"].get("code") or 500)
            msg = str(body["error"].get("message") or "")[:300]
            if code == 429:
                raise ClippyError(key="error.llm_quota")
            if code in (401, 403):
                raise ClippyError(key="error.llm_auth", status=code)
            raise ClippyError(key="error.llm_api", status=code, detail=msg)
        return _answer(r, "choices", 0, "message", "content")

    @staticmethod
    def _post(url: str, payload: dict, headers: dict) -> requests.Response:
        try:
            return requests.post(url, json=payload, headers=headers, timeout=300)
        except requests.RequestException as exc:
            raise _failed(exc) from exc


class OpenRouterLLM(OpenAICompatibleLLM):
    """OpenRouter's OpenAI-compatible API with the user's key; its ":free" models cost nothing. A step's effort goes
    out as `reasoning.effort`, which the chain builder allows only for models that advertise it."""

    backend = "openrouter"
    pictures = True
    efforts = EFFORTS
    extra_headers = {"X-Title": "Clippy"}

    def _extras(self) -> dict:
        return {"reasoning": {"effort": self.effort}} if self.effort else {}

    def problem(self) -> ClippyError | None:
        return None if self.api_key else ClippyError(key="error.llm_openrouter_key")

    def _complete(self, system: str, user: str, think: bool, schema: dict | None, images: list[bytes] = ()) -> str:
        if not self.api_key:
            raise ClippyError(key="error.llm_openrouter_key")
        return super()._complete(system, json_prompt(user, schema), think, None, images)


class CliLLM(LLM):
    """A subscription used through the vendor's own command line tool, signed in by the user, with no API key."""

    tool = ""
    timeout: int | None = None

    def describe(self) -> str:
        return f"{self.backend}:{self.model or 'default'}"

    def executable(self) -> str:
        found = shutil.which(self.tool)
        if not found:
            raise ClippyError(key=f"error.{self.backend}_missing")
        return found

    def problem(self) -> ClippyError | None:
        try:
            return self._sign_in_problem(self.executable())
        except ClippyError as exc:
            return exc

    def run(self, argv: list[str], text: str = "", timeout: float | None = None,
            cwd: str | None = None) -> tuple[int, str, str]:
        """Run the tool without a shell and without a window; a tool that hangs is stopped with its children."""
        for arg in argv[1:]:
            if UNSAFE_ARGUMENT.search(arg):
                raise ClippyError(key="error.llm_bad_argument", arg=arg[:40])
        extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=cwd, env=cli_env(), **extra)
        except OSError as exc:
            raise ClippyError(key=f"error.{self.backend}_missing") from exc
        register_process(proc)
        wait = timeout or self.timeout or cli_timeout()
        try:
            out, err = proc.communicate(text.encode("utf-8"), timeout=wait)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            try:
                proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            raise ClippyError(key="error.llm_cli_timeout", tool=self.tool, seconds=int(wait)) from None
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    def refused(self, detail: str) -> ClippyError:
        """The error for a tool that ran and said no: its usage limit, a missing sign-in, or anything else."""
        if re.search(r"usage limit|rate limit|limit reached|quota", detail, re.I):
            return ClippyError(key="error.llm_cli_limit", tool=self.tool, detail=detail[:200])
        if re.search(r"not logged in|log ?in|sign ?in|unauthori[sz]ed|authenticat|credentials|401", detail, re.I):
            return ClippyError(key=f"error.{self.backend}_login")
        return ClippyError(key="error.llm_failed", detail=detail[:300])

    @abstractmethod
    def _sign_in_problem(self, exe: str) -> ClippyError | None: ...


class ClaudeLLM(CliLLM):
    """Claude Code in print mode: no tools, no saved session, no settings files, its own system prompt."""

    backend = "claude"
    tool = "claude"
    efforts = EFFORTS

    def auth_status(self, exe: str) -> dict:
        """What `claude auth status` reports; a reply that is no JSON object counts as signed in when it succeeded."""
        code, out, _ = self.run([exe, "auth", "status"], timeout=20)
        try:
            data = json.loads(out)
        except ValueError:
            data = None
        return data if isinstance(data, dict) else {"loggedIn": code == 0}

    def _sign_in_problem(self, exe: str) -> ClippyError | None:
        return None if self.auth_status(exe).get("loggedIn") else ClippyError(key="error.claude_login")

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        exe = self.executable()
        with tempfile.TemporaryDirectory(prefix="clippy-", ignore_cleanup_errors=True) as scratch:
            prompt = Path(scratch, "system.txt")
            prompt.write_text(system, encoding="utf-8")
            argv = [exe, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
                    "--disable-slash-commands", "--setting-sources", "", "--strict-mcp-config",
                    "--system-prompt-file", str(prompt)]
            if self.model:
                argv += ["--model", self.model]
            if self.effort:
                argv += ["--effort", self.effort]
            code, out, err = self.run(argv, json_prompt(user, schema), cwd=scratch)
        try:
            reply = json.loads(out)
        except ValueError:
            raise self.refused(err or out) from None
        if not isinstance(reply, dict):
            raise self.refused(err or out)
        if code != 0 or reply.get("is_error"):
            raise self.refused(str(reply.get("result") or err or out))
        return str(reply.get("result") or "")


class CodexLLM(CliLLM):
    """Codex in exec mode: read-only sandbox, no saved session, no user config, and every tool that reaches beyond
    the question switched off (shell, apps, plugins, browser, computer, search). The last message is the answer.
    Signed out, `codex exec` waits for a login that never comes, so the sign-in is checked first."""

    backend = "codex"
    tool = "codex"
    FEATURES = ("apps", "plugins", "remote_plugin", "browser_use", "computer_use", "shell_tool", "image_generation",
                "multi_agent")

    def _sign_in_problem(self, exe: str) -> ClippyError | None:
        code, out, _ = self.run([exe, "login", "status"], timeout=20)
        if code != 0:
            return ClippyError(key="error.codex_login")
        return None if "chatgpt" in out.lower() else ClippyError(key="error.codex_not_subscription")

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        exe = self.executable()
        problem = self._sign_in_problem(exe)
        if problem is not None:
            raise problem
        with tempfile.TemporaryDirectory(prefix="clippy-", ignore_cleanup_errors=True) as scratch:
            answer = Path(scratch, "answer.txt")
            argv = [exe, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
                    "--ignore-user-config", "--ignore-rules", "--color", "never", "-c", "web_search=disabled",
                    "--output-last-message", str(answer)]
            for feature in self.FEATURES:
                argv += ["--disable", feature]
            if schema and strict_schema(schema):
                shape = Path(scratch, "schema.json")
                shape.write_text(json.dumps(schema), encoding="utf-8")
                argv += ["--output-schema", str(shape)]
            if self.model:
                argv += ["--model", self.model]
            prompt = (f"{system}\n\n---\n\n{json_prompt(user, schema)}\n\n"
                      "Answer directly: run no commands and read no files.")
            code, out, err = self.run(argv + ["-"], prompt, cwd=scratch)
            text = answer.read_text(encoding="utf-8").strip() if answer.is_file() else ""
        if code != 0 or not text:
            lines = [ln[len("ERROR:"):].strip() for ln in err.splitlines() if ln.startswith("ERROR:")]
            raise self.refused(lines[-1] if lines else err or out)
        return text


class MeteredLLM(LLM):
    """A provider that bills per use. It answers only with a key the user stored, and the chain builder lets it in
    only when a chain of the user's lists it; no key ever appears in an error."""

    metered = True
    parallel = 2

    @property
    def label(self) -> str:
        return METERED_LABELS[self.backend]

    def problem(self) -> ClippyError | None:
        if not self.api_key:
            return ClippyError(key="error.llm_metered_key", provider=self.label)
        if not self.model:
            return ClippyError(key="error.llm_metered_model", provider=self.label)
        return None

    def require(self) -> None:
        problem = self.problem()
        if problem is not None:
            raise problem

    def scrub(self, text: str) -> str:
        return text.replace(self.api_key, "***") if len(self.api_key) >= 8 else text

    def scrubbed(self, exc: ClippyError) -> ClippyError:
        if not exc.key:
            return ClippyError(self.scrub(str(exc)))
        return ClippyError(key=exc.key, **{k: self.scrub(v) if isinstance(v, str) else v for k, v in exc.params.items()})

    def request(self, url: str, headers: dict, payload: dict | None = None, timeout: float = 300) -> dict:
        """One call to the provider: a POST with `payload`, else a GET; answers a JSON object or raises the error."""
        try:
            r = (requests.post(url, json=payload, headers=headers, timeout=timeout) if payload is not None
                 else requests.get(url, headers=headers, timeout=timeout))
        except requests.RequestException as exc:
            raise self.scrubbed(_failed(exc)) from None
        if r.status_code == 429:
            raise ClippyError(key="error.llm_quota", retry_after=_parse_retry_after(r.headers.get("Retry-After")))
        if r.status_code in (401, 403) or (r.status_code == 400 and "API_KEY_INVALID" in r.text):
            raise ClippyError(key="error.llm_auth", status=r.status_code)
        if not r.ok:
            raise ClippyError(key="error.llm_api", status=r.status_code, detail=self.scrub(r.text[:300]))
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ClippyError(key="error.llm_failed", detail=self.scrub(r.text[:300]))
        return body

    def list_models(self) -> list[dict]:
        """The provider's own list of its models: dicts with `id`, `context`, `efforts` and `capabilities`."""
        raise NotImplementedError


def _listed(found: list[dict]) -> list[dict]:
    return sorted((m for m in found if MODEL_NAME.fullmatch(m["id"]) and m["id"]), key=lambda m: m["id"])[:LIST_CAP]


class AnthropicLLM(MeteredLLM):
    """The Anthropic Messages API with the user's API key (billed per token)."""

    backend = "anthropic"
    pictures = True
    efforts = EFFORTS

    def headers(self) -> dict:
        return {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}

    def _complete(self, system: str, user: str, think: bool, schema: dict | None, images: list[bytes] = ()) -> str:
        self.require()
        question = json_prompt(user, schema)
        content = [*({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
                     for b64 in encoded(images)), {"type": "text", "text": question}] if images else question
        payload = {"model": self.model, "max_tokens": ANTHROPIC_MAX_TOKENS, "system": system,
                   "messages": [{"role": "user", "content": content}]}
        if self.effort:
            payload["output_config"] = {"effort": self.effort}
        body = self.request(f"{ANTHROPIC_URL}/messages", self.headers(), payload)
        blocks = body.get("content")
        text = "".join(b.get("text") or "" for b in blocks if isinstance(b, dict) and b.get("type") == "text") \
            if isinstance(blocks, list) else ""
        if not text:
            raise ClippyError(key="error.llm_failed", detail=self.scrub(json.dumps(body)[:300]))
        return text

    def list_models(self) -> list[dict]:
        body = self.request(f"{ANTHROPIC_URL}/models?limit=1000", self.headers(), timeout=LIST_TIMEOUT)
        out = []
        for m in body.get("data") or []:
            if not isinstance(m, dict) or not isinstance(m.get("id"), str) or m.get("lifecycle", "active") != "active":
                continue
            effort = (m.get("capabilities") or {}).get("effort")
            effort = effort if isinstance(effort, dict) and effort.get("supported") else {}
            sees = ((m.get("capabilities") or {}).get("image_input") or {}).get("supported") is True
            context = m.get("max_input_tokens")
            out.append({"id": m["id"], "context": context if isinstance(context, int) and context > 0 else None,
                        "efforts": [e for e in EFFORTS if (effort.get(e) or {}).get("supported")],
                        "capabilities": [VISION] if sees else []})
        return _listed(out)


class OpenAIKeyLLM(MeteredLLM, OpenAICompatibleLLM):
    """OpenAI's Chat Completions API with the user's API key (billed per token), through the common OpenAI-style call."""

    backend = "openai_api"
    temperature = None

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        self.require()
        try:
            return OpenAICompatibleLLM._complete(self, system, json_prompt(user, schema), think, None)
        except ClippyError as exc:
            raise self.scrubbed(exc) from None

    def list_models(self) -> list[dict]:
        body = self.request(f"{OPENAI_URL}/models", {"Authorization": f"Bearer {self.api_key}"}, timeout=LIST_TIMEOUT)
        return _listed([{"id": m["id"], "context": None, "efforts": [], "capabilities": []}
                        for m in body.get("data") or [] if isinstance(m, dict) and isinstance(m.get("id"), str)])


class GeminiLLM(MeteredLLM):
    """The Gemini API (generateContent) with the user's API key, sent in a header, never in the address."""

    backend = "gemini"

    def headers(self) -> dict:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        self.require()
        payload = {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"parts": [{"text": json_prompt(user, schema)}]}]}
        body = self.request(f"{GEMINI_URL}/models/{quote(self.model, safe='')}:generateContent", self.headers(), payload)
        candidates = body.get("candidates")
        content = candidates[0].get("content") if isinstance(candidates, list) and candidates \
            and isinstance(candidates[0], dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        text = "".join(p.get("text") or "" for p in parts if isinstance(p, dict) and not p.get("thought")) \
            if isinstance(parts, list) else ""
        if not text:
            raise ClippyError(key="error.llm_failed", detail=self.scrub(json.dumps(body)[:300]))
        return text

    def list_models(self) -> list[dict]:
        out, token = [], ""
        for _ in range(LIST_PAGES):
            url = f"{GEMINI_URL}/models?pageSize=1000" + (f"&pageToken={quote(token, safe='')}" if token else "")
            body = self.request(url, self.headers(), timeout=LIST_TIMEOUT)
            for m in body.get("models") or []:
                name = m.get("name") if isinstance(m, dict) else None
                if not isinstance(name, str) or "generateContent" not in (m.get("supportedGenerationMethods") or ()):
                    continue
                context = m.get("inputTokenLimit")
                out.append({"id": name.removeprefix("models/"),
                            "context": context if isinstance(context, int) and context > 0 else None, "efforts": [],
                            "capabilities": ["reasoning"] if m.get("thinking") is True else []})
            token = str(body.get("nextPageToken") or "")
            if not token:
                break
        return _listed(out)


class NoLLM(LLM):
    backend = "none"

    def describe(self) -> str:
        return "heuristic (no LLM)"

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        raise ClippyError(key="error.llm_none")


BACKENDS: dict[str, type[LLM]] = {
    c.backend: c for c in (OllamaLLM, OpenAICompatibleLLM, OpenRouterLLM, ClaudeLLM, CodexLLM, AnthropicLLM,
                           OpenAIKeyLLM, GeminiLLM, NoLLM)}

COOLDOWN_BY_KEY = {
    "error.llm_cli_limit": 1800.0,
    "error.llm_quota": 300.0,
    "error.llm_auth": 3600.0,
    "error.llm_openrouter_key": 3600.0,
    "error.llm_metered_key": 3600.0,
    "error.llm_metered_model": 3600.0,
    "error.claude_login": 3600.0,
    "error.codex_login": 3600.0,
    "error.codex_not_subscription": 3600.0,
    "error.claude_missing": 3600.0,
    "error.codex_missing": 3600.0,
    "error.ollama_no_model": 3600.0,
    "error.ollama_unreachable": 60.0,
    "error.llm_api": 60.0,
    "error.llm_failed": 60.0,
    "error.llm_cli_timeout": 120.0,
    "error.llm_json": 30.0,
}
RETRYABLE_KEYS = frozenset({"error.llm_api", "error.llm_failed", "error.llm_json"})
CHAIN_ROLES = ("bulk", "editorial", "chat")


def _parse_retry_after(raw: str | None) -> float:
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return 0.0


def normalize_strict_schema(schema):
    """Converts a JSON Schema object tree into strict structured-output form (additionalProperties: false, all keys
    required with previously optional properties nullable)."""
    if isinstance(schema, list):
        return [normalize_strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: normalize_strict_schema(v) for k, v in schema.items()}
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        orig_req = set(out.get("required") or ())
        props = {}
        for name, sub in out["properties"].items():
            if name not in orig_req and isinstance(sub, dict) and "type" in sub:
                t = sub["type"]
                if isinstance(t, str) and t != "null":
                    sub = {**sub, "type": [t, "null"]}
                elif isinstance(t, list) and "null" not in t:
                    sub = {**sub, "type": [*t, "null"]}
            props[name] = sub
        out["properties"] = props
        out["required"] = list(props.keys())
        out["additionalProperties"] = False
    return out


class ProviderHealth:
    """Thread-safe circuit breaker & cooldown registry shared across LLM fallback chains."""

    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, dict] = {}
        self._last_fallback: dict | None = None

    def is_cooling(self, provider: str) -> bool:
        return self.cooldown_remaining(provider) > 0.0

    def cooldown_remaining(self, provider: str) -> float:
        with self._lock:
            entry = self._state.get(provider)
            if not entry:
                return 0.0
            return max(0.0, float(entry.get("until") or 0.0) - self._clock())

    def record_failure(self, provider: str, exc: ClippyError, retry_after: float = 0.0) -> float:
        key = exc.key or "error.llm_failed"
        base = COOLDOWN_BY_KEY.get(key, 60.0)
        wait = max(base, retry_after) if retry_after > 10.0 else base
        now = self._clock()
        with self._lock:
            prev = self._state.get(provider) or {}
            self._state[provider] = {
                "until": now + wait, "reason": key, "failures": int(prev.get("failures") or 0) + 1,
                "last_error": str(exc)[:200], "updated": now,
            }
        return wait

    def record_success(self, provider: str, latency_ms: float = 0.0) -> None:
        now = self._clock()
        with self._lock:
            prev = self._state.get(provider) or {}
            self._state[provider] = {
                "until": 0.0, "reason": "", "failures": 0, "last_error": "",
                "calls": int(prev.get("calls") or 0) + 1, "latency_ms": round(latency_ms, 1), "updated": now,
            }

    def note_fallback(self, role: str, failed_provider: str, active_provider: str, reason: str) -> None:
        with self._lock:
            self._last_fallback = {
                "role": role, "from": failed_provider, "to": active_provider, "reason": reason, "at": self._clock(),
            }

    def reset(self, provider: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._state.clear()
                self._last_fallback = None
            else:
                self._state.pop(provider, None)

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            providers = {}
            for name, entry in self._state.items():
                rem = max(0.0, float(entry.get("until") or 0.0) - now)
                providers[name] = {**entry, "cooling": rem > 0.0, "remaining_s": round(rem, 1)}
            return {"providers": providers, "last_fallback": dict(self._last_fallback) if self._last_fallback else None}

    def persist(self, storage: Storage | None) -> None:
        if storage is None:
            return
        try:
            write_json(storage.llm_health_file, self.snapshot())
        except OSError:
            pass


HEALTH = ProviderHealth()


class FallbackLLM(LLM):
    """Ordered multi-provider LLM chain with automatic circuit-breaker failover and GPU-safe local fallback."""

    local = False

    def __init__(self, candidates: list[LLM], role: str = "primary", health: ProviderHealth | None = None,
                 storage: Storage | None = None, on_fallback=None):
        if not candidates:
            raise ClippyError(key="error.llm_none")
        self.candidates = list(candidates)
        self.role = role
        self.health = health or HEALTH
        self.storage = storage
        self.on_fallback = on_fallback
        super().__init__(candidates[0].model)

    @property
    def backend(self) -> str:
        return self.candidates[0].backend

    @property
    def parallel(self) -> int:
        first = self.candidates[0]
        return first.parallel if not self.health.is_cooling(first.describe()) else 1

    def describe(self) -> str:
        return " -> ".join(c.describe() for c in self.candidates)

    def problem(self) -> ClippyError | None:
        first_err = None
        for cand in self.candidates:
            err = cand.problem()
            if err is None:
                return None
            if first_err is None:
                first_err = err
        return first_err

    def unload(self) -> None:
        for cand in self.candidates:
            cand.unload()

    def warm(self) -> None:
        for cand in self.candidates:
            if not self.health.is_cooling(cand.describe()):
                cand.warm()
                return

    def sees(self) -> bool:
        return any(c.sees() for c in self.candidates)

    def _call_candidate(self, cand: LLM, system: str, user: str, think: bool, schema: dict | None,
                        pictures: dict | None = None) -> dict:
        """The pictures go only to a step that sees; the others get the plain question."""
        extra = pictures if pictures and cand.sees() else {}
        if cand.local:
            with GPU.hold():
                return cand.chat_json(system, user, think=think, schema=schema, **extra)
        return cand.chat_json(system, user, think=think, schema=schema, **extra)

    def _complete(self, system: str, user: str, think: bool, schema: dict | None) -> str:
        return json.dumps(self.chat_json(system, user, think=think, schema=schema), ensure_ascii=False)

    def chat_json(self, system: str, user: str, think: bool = False, schema: dict | None = None,
                  images: list[bytes] | None = None, images_note: str = "") -> dict:
        pictures = {"images": images, "images_note": images_note} if images else None
        ready = [c for c in self.candidates if not self.health.is_cooling(c.describe())]
        if not ready:
            ready = sorted(self.candidates, key=lambda c: self.health.cooldown_remaining(c.describe()))
        last_exc: ClippyError | None = None
        failed_first: tuple[str, str] | None = None
        for idx, cand in enumerate(ready):
            check_stop()
            name = cand.describe()
            started = time.monotonic()
            try:
                out = self._attempt(cand, system, user, think, schema, pictures)
            except ClippyError as exc:
                if exc.key == "error.chat_deleted":
                    raise
                last_exc = exc
                retry_after = float(exc.params.get("retry_after") or 0.0) if isinstance(exc.params, dict) else 0.0
                self.health.record_failure(name, exc, retry_after=retry_after)
                self.health.persist(self.storage)
                if failed_first is None:
                    failed_first = (name, exc.key or "error.llm_failed")
                if idx + 1 < len(ready):
                    nxt = ready[idx + 1].describe()
                    log(f"[llm] {name} failed ({exc.key or exc}); falling back to {nxt}")
                continue
            self.health.record_success(name, (time.monotonic() - started) * 1000.0)
            if failed_first is not None:
                self.health.note_fallback(self.role, failed_first[0], name, failed_first[1])
                if self.on_fallback is not None:
                    self.on_fallback(self.role, failed_first[0], name, failed_first[1])
            self.health.persist(self.storage)
            return out
        raise last_exc or ClippyError(key="error.llm_failed", detail="All providers in fallback chain failed")

    def _attempt(self, cand: LLM, system: str, user: str, think: bool, schema: dict | None,
                 pictures: dict | None = None) -> dict:
        try:
            return self._call_candidate(cand, system, user, think, schema, pictures)
        except ClippyError as exc:
            if exc.key == "error.chat_deleted":
                raise
            retry_after = float(exc.params.get("retry_after") or 0.0) if isinstance(exc.params, dict) else 0.0
            if exc.key == "error.llm_quota" and 0.0 < retry_after <= 10.0:
                time.sleep(retry_after)
                return self._call_candidate(cand, system, user, think, schema, pictures)
            if exc.key in RETRYABLE_KEYS:
                if exc.key == "error.llm_json":
                    return self._call_candidate(cand, system, user + "\n\nReturn strictly valid JSON only.", think,
                                                schema, pictures)
                time.sleep(1.0)
                return self._call_candidate(cand, system, user, think, schema, pictures)
            raise


def mode_of(config: dict, backend: str | None = None) -> str:
    """The backend in force: the one asked for, else the user's choice, else CLIPPY_LLM_BACKEND, else Ollama."""
    return (backend or config.get("mode") or setting("BACKEND", "ollama")).lower()


def model_of(name: str, config: dict) -> str:
    """The user's model for a mode, else the environment's (when that is the mode it configures), else the default."""
    env = setting("MODEL") if name == setting("BACKEND", "ollama").lower() else ""
    return (config.get("models") or {}).get(name) or env or DEFAULT_MODELS.get(name, "")


def key_of(name: str, config: dict) -> str:
    """The user's key for a mode, else the environment's (only for the mode CLIPPY_LLM_BACKEND configures)."""
    env = setting("API_KEY") if name in ("openai", "openrouter") and name == setting("BACKEND").lower() else ""
    return (config.get("keys") or {}).get(name) or env


@dataclass(frozen=True)
class Verdict:
    """What the model catalogue knows of one chain step's model: whether a fresh listing lacks it, and the efforts it
    advertises (None when the model is not listed)."""

    gone: bool
    efforts: tuple[str, ...] | None


def _no_view(mode: str, model: str, storage: Storage | None) -> Verdict | None:
    return None


def _no_sight(mode: str, model: str, storage: Storage | None) -> bool:
    return False


def _blind() -> bool:
    return False


CATALOG_VIEW: Callable[[str, str, Storage | None], Verdict | None] = _no_view
SIGHT_VIEW: Callable[[str, str, Storage | None], bool] = _no_sight
PER_MODEL_EFFORTS = frozenset({"openrouter"})


def advertised_efforts(name: str, model: str, storage: Storage | None) -> tuple[str, ...]:
    """The efforts the catalogue says a model of a per-model provider accepts, none when it says nothing."""
    view = CATALOG_VIEW(name, model, storage)
    return view.efforts or () if view else ()


def checked_step_effort(name: str, model: str, effort: str | None, storage: Storage | None) -> str:
    """`checked_effort`, and for a provider that advertises efforts model by model, the model's own list too."""
    effort = checked_effort(name, effort)
    if effort and name in PER_MODEL_EFFORTS:
        supported = advertised_efforts(name, model or model_of(name, stored(storage)), storage)
        if effort not in supported:
            raise ClippyError(key="error.llm_effort", mode=name, effort=effort, supported=", ".join(supported) or "none")
    return effort


def metered_ready(config: dict, name: str) -> bool:
    """Whether a provider billed per use may be called: its key is stored by the user (the environment never counts)
    and a chain of the saved choice lists it."""
    chains = config.get("chains") if isinstance(config.get("chains"), dict) else {}
    listed = any(isinstance(item, dict) and item.get("mode") == name
                 for steps in chains.values() if isinstance(steps, list) for item in steps)
    return bool((config.get("keys") or {}).get(name)) and listed


def require_metered(config: dict, name: str) -> None:
    if name in METERED and not metered_ready(config, name):
        raise ClippyError(key="error.llm_metered_gate", provider=METERED_LABELS[name])


def checked_effort(name: str, effort: str | None) -> str:
    """The effort a chain step asks for ("" for none); one the backend cannot give is refused, not ignored."""
    effort = str(effort or "").strip().lower()
    if effort and effort not in BACKENDS[name].efforts:
        raise ClippyError(key="error.llm_effort", mode=name, effort=effort,
                          supported=", ".join(BACKENDS[name].efforts) or "none")
    return effort


def build_llm(name: str, model: str, key: str = "", base_url_override: str = "", effort: str = "",
              storage: Storage | None = None) -> LLM:
    if name not in BACKENDS:
        raise ClippyError(key="error.llm_backend", name=name, choices=", ".join(MODES))
    if not MODEL_NAME.fullmatch(model):
        raise ClippyError(key="error.llm_model_name")
    base_url = base_url_override or {"ollama": setting("BASE_URL", OLLAMA_URL), "openai": setting("BASE_URL"),
                                     "openrouter": OPENROUTER_URL, "openai_api": OPENAI_URL}.get(name, "")
    if name == "openai" and not base_url:
        raise ClippyError(key="error.llm_base_url")
    made = BACKENDS[name](model, base_url, key)
    made.effort = checked_effort(name, effort)
    made.sight = lambda: SIGHT_VIEW(name, model, storage)
    return made


def _steps(entries: list[dict], config: dict):
    """The usable steps of a saved chain as (mode, resolved model, entry)."""
    for item in entries:
        mode = str(item.get("mode") or "").strip().lower() if isinstance(item, dict) else ""
        if mode and mode in BACKENDS:
            yield mode, str(item.get("model") or "").strip() or model_of(mode, config), item


def skipped_steps(role: str, entries: list[dict], config: dict, storage: Storage | None, guarded: bool = True,
                  view: Callable[[str, str, Storage | None], Verdict | None] | None = None) -> list[dict]:
    """The steps of a chain whose chosen model a fresh listing of its provider lacks: they are left out when the chain
    is built. A step that names no model (the provider's default) is never judged, and a chain that would be left with
    nothing keeps all its steps (`guarded`), so the call reports the real problem."""
    view = view or CATALOG_VIEW
    saved = config.get("models") or {}
    steps = list(_steps(entries, config))
    gone = [{"role": role, "mode": mode, "model": model} for mode, model, item in steps
            if (str(item.get("model") or "").strip() or saved.get(mode))
            and (found := view(mode, model, storage)) is not None and found.gone]
    return [] if guarded and len(gone) == len(steps) else gone


def _build_chain(entries: list[dict], config: dict, role: str, storage: Storage | None,
                 tail: LLM | None = None) -> LLM | None:
    built: list[LLM] = []
    seen: set[tuple[str, str]] = set()
    left_out = {(s["mode"], s["model"]) for s in skipped_steps(role, entries, config, storage, guarded=tail is None)}
    for mode, model, item in _steps(entries, config):
        if (mode, model) in left_out:
            continue
        key = key_of(mode, config) if mode in METERED else str(item.get("key") or "").strip() or key_of(mode, config)
        base_url = "" if mode in METERED else str(item.get("base_url") or "").strip()
        if mode in METERED and not metered_ready(config, mode):
            continue
        effort = str(item.get("effort") or "").strip().lower()
        sig = (mode, model)
        if sig in seen:
            continue
        if effort not in BACKENDS[mode].efforts or (
                mode in PER_MODEL_EFFORTS and effort not in advertised_efforts(mode, model, storage)):
            effort = ""
        try:
            cand = build_llm(mode, model, key, base_url_override=base_url, effort=effort, storage=storage)
        except ClippyError:
            continue
        seen.add(sig)
        built.append(cand)
    if tail is not None:
        if isinstance(tail, FallbackLLM):
            for cand in tail.candidates:
                csig = (getattr(cand, "backend", ""), getattr(cand, "model", ""))
                if csig not in seen:
                    seen.add(csig)
                    built.append(cand)
        else:
            sig = (getattr(tail, "backend", ""), getattr(tail, "model", ""))
            if sig not in seen:
                built.append(tail)
    if not built:
        return tail
    return built[0] if len(built) == 1 else FallbackLLM(built, role=role, storage=storage)


def create_llm(backend: str | None = None, model: str | None = None, storage: Storage | None = None,
               role: str = "bulk") -> LLM:
    config = stored(storage)
    if backend is None and model is None:
        chains = config.get("chains") if isinstance(config.get("chains"), dict) else {}
        entries = chains.get(role) if isinstance(chains.get(role), list) else None
        if entries:
            built = _build_chain(entries, config, role, storage)
            if built is not None:
                return built
    name = mode_of(config, backend)
    require_metered(config, name)
    return build_llm(name, model or model_of(name, config), key_of(name, config), storage=storage)


def create_smart_llm(fallback: LLM | None = None, storage: Storage | None = None) -> LLM:
    """Optional stronger LLM or fallback chain for reranking, viral packaging, claims and Hungarian copywriting;
    always falls back to the primary LLM at runtime when quota runs out or a provider fails."""
    config = stored(storage)
    primary = fallback if fallback is not None else create_llm(storage=storage)
    chains = config.get("chains") if isinstance(config.get("chains"), dict) else {}
    entries = chains.get("editorial") if isinstance(chains.get("editorial"), list) else None
    if entries:
        built = _build_chain(entries, config, "editorial", storage, tail=primary)
        if built is not None:
            return built
    saved = config.get("smart") if isinstance(config.get("smart"), dict) else {}
    backend = (setting("SMART_BACKEND") or str(saved.get("mode") or "")).strip().lower()
    if not backend or backend == "none":
        return primary
    model = (setting("SMART_MODEL") or str(saved.get("model") or "")).strip() or model_of(backend, config)
    key = (setting("SMART_API_KEY") or str(saved.get("key") or "")).strip() or key_of(backend, config)
    base_url = (setting("SMART_BASE_URL") or str(saved.get("base_url") or "")).strip()
    try:
        require_metered(config, backend)
        built = build_llm(backend, model, key, base_url_override=base_url, storage=storage)
    except ClippyError as exc:
        log(f"[llm] smart backend skipped ({exc}); using primary LLM")
        return primary
    if (built.backend, built.model) == (getattr(primary, "backend", None), getattr(primary, "model", None)):
        return built
    return FallbackLLM([built, primary], role="editorial", storage=storage)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a tool and everything it started (the npm shims start node under cmd.exe)."""
    try:
        if sys.platform == "win32":
            done = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                                  creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
            if done.returncode == 0:
                return
        else:
            os.killpg(proc.pid, signal.SIGKILL)
            return
    except (OSError, subprocess.SubprocessError):
        pass
    proc.kill()


def _failed(exc: Exception) -> ClippyError:
    """A request that broke off (a timeout, a dropped connection): an error the optional LLM steps can skip."""
    return ClippyError(key="error.llm_failed", detail=f"{type(exc).__name__}: {exc}"[:300])


def _answer(response: requests.Response, *path) -> str:
    """The text at `path` in a model's JSON answer; a malformed answer is an LLM error too."""
    try:
        value = response.json()
        for step in path:
            value = value[step]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ClippyError(key="error.llm_failed", detail=response.text[:300]) from exc
    return str(value or "")


def _signal(url: str, data: dict, timeout: float = 30) -> None:
    """A request whose answer does not matter (loading or unloading a model)."""
    try:
        requests.post(url, json=data, timeout=timeout)
    except requests.RequestException:
        pass


def ollama_running(base_url: str = OLLAMA_URL) -> bool:
    try:
        return requests.get(f"{base_url}/api/version", timeout=2).ok
    except requests.RequestException:
        return False


def loaded_models(base_url: str = OLLAMA_URL) -> list[dict] | None:
    try:
        return requests.get(f"{base_url}/api/ps", timeout=2).json().get("models", [])
    except (requests.RequestException, ValueError):
        return None


def unload_all(base_url: str = OLLAMA_URL) -> list[str]:
    names = [m["name"] for m in loaded_models(base_url) or []]
    for name in names:
        _signal(f"{base_url}/api/generate", {"model": name, "keep_alive": 0})
    return names


def parse_json_reply(text: str) -> dict:
    """Tolerant JSON extraction: drops <think> blocks and ``` fences, then takes the outer object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise ClippyError(key="error.llm_json", detail=text[:500])

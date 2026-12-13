"""Choosing the AI: what Settings and `clippy llm` read and write. The choice (and an OpenRouter key) is kept in
data/web/llm.json, which git ignores, and a key is only ever shown masked."""

from __future__ import annotations

import argparse
import getpass
import re
import sys
import threading
import time
from collections.abc import Callable

import requests

from . import i18n
from .llm import (ALL_MODES, CHAIN_ROLES, DEFAULT_MODELS, HEALTH, METERED, METERED_LABELS, MODEL_NAME, MODES,
                  OLLAMA_URL, OPENROUTER_URL, CliLLM, build_llm, checked_step_effort, key_of, mode_of, model_of,
                  require_metered, setting, stored, unload_all)
from .shell import command_doc, flags_of
from .storage import Storage
from .tools import ClippyError, write_json

KEY_FORMAT = re.compile(r"[\x21-\x7e]{8,300}")
NAMED = ("ollama", "openrouter", "claude", "codex", *METERED)
KEYED = ("openrouter", *METERED)
PROBE_TIMEOUT = 120
PROBE_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                "additionalProperties": False}
CHAIN_PRESETS = {
    "local_only": {
        "bulk": [{"mode": "ollama", "model": ""}],
        "editorial": [{"mode": "ollama", "model": ""}],
        "chat": [{"mode": "ollama", "model": ""}],
    },
    "chatgpt_hybrid": {
        "bulk": [{"mode": "ollama", "model": ""}],
        "editorial": [{"mode": "codex", "model": ""}, {"mode": "openrouter", "model": ""}, {"mode": "ollama", "model": ""}],
        "chat": [{"mode": "ollama", "model": ""}, {"mode": "codex", "model": ""}],
    },
    "cloud_fallback": {
        "bulk": [{"mode": "openrouter", "model": ""}, {"mode": "ollama", "model": ""}],
        "editorial": [{"mode": "codex", "model": ""}, {"mode": "openrouter", "model": ""}, {"mode": "ollama", "model": ""}],
        "chat": [{"mode": "openrouter", "model": ""}, {"mode": "ollama", "model": ""}],
    },
}
_or_quota_cache: tuple[float, str, dict | None] = (0.0, "", None)
OR_QUOTA_TTL = 300.0
SAVED_HOOKS: list[Callable[[], None]] = []


CLI_MODELS = {"claude": ("sonnet", "opus", "haiku")}
LIST_TIMEOUT = 4
LIST_MAX = 40
_listed: dict[str, tuple[float, list[str]]] = {}
_shown: dict[tuple[str, str, str], list[str]] = {}
LIST_TTL = 3600.0


def ollama_tags() -> list[dict]:
    """What the Ollama server lists as installed: its model entries, each with a string `name`."""
    body = requests.get(f"{setting('BASE_URL', OLLAMA_URL)}/api/tags", timeout=LIST_TIMEOUT).json()
    return [m for m in body.get("models") or [] if isinstance(m, dict) and isinstance(m.get("name"), str)]


def ollama_capabilities(name: str, digest: str) -> list[str]:
    """The capabilities Ollama's `/api/show` lists for an installed model (a vision model lists "vision"); asked once
    per model version, as the digest names it. A model it cannot be asked about has none."""
    base = setting("BASE_URL", OLLAMA_URL)
    key = (base, name, digest)
    if digest and key in _shown:
        return _shown[key]
    try:
        reply = requests.post(f"{base}/api/show", json={"model": name}, timeout=LIST_TIMEOUT)
        listed = reply.json().get("capabilities") if reply.ok else None
    except (requests.RequestException, ValueError, AttributeError):
        return []
    if not reply.ok:
        return []
    found = [c for c in listed if isinstance(c, str)] if isinstance(listed, list) else []
    if digest:
        _shown[key] = found
    return found


def openrouter_free_models(limit: int | None = LIST_MAX) -> list[dict]:
    """OpenRouter's free (":free") model entries by id, at most `limit` (all with None)."""
    body = requests.get(f"{OPENROUTER_URL}/models", timeout=LIST_TIMEOUT).json()
    free = [m for m in body.get("data") or [] if isinstance(m, dict) and str(m.get("id") or "").endswith(":free")]
    return sorted(free, key=lambda m: m["id"])[:limit]


def _ollama_models() -> list[str]:
    return [m["name"] for m in ollama_tags()]


def _openrouter_free() -> list[str]:
    return [m["id"] for m in openrouter_free_models()]


LISTERS: dict[str, Callable[[], list[str]]] = {"ollama": _ollama_models, "openrouter": _openrouter_free}


def choices(storage: Storage, mode: str, now: Callable[[], float] = time.time) -> list[str]:
    """The models to offer for a mode: the installed (Ollama) or free (OpenRouter) ones, a CLI's own names, and always
    the default and the saved one. A list that cannot be read leaves just those two."""
    found: list[str] = list(CLI_MODELS.get(mode, ()))
    lister = LISTERS.get(mode)
    if lister is not None:
        cached = _listed.get(mode)
        if cached and now() - cached[0] < LIST_TTL:
            found = cached[1]
        else:
            try:
                found = lister()
                _listed[mode] = (now(), found)
            except (requests.RequestException, ValueError, AttributeError, TypeError):
                found = []
    saved = model_of(mode, stored(storage)) if mode in NAMED else ""
    picks = [m for m in (DEFAULT_MODELS.get(mode, ""), saved, *found) if m and MODEL_NAME.fullmatch(m)]
    return list(dict.fromkeys(picks))


def mask(key: str) -> str:
    return "" if not key else f"…{key[-4:]}" if len(key) >= 12 else "…"


def public(storage: Storage) -> dict:
    """The choice for the browser: the mode in force, whether the user ever chose, and each mode's model and masked key."""
    config = stored(storage)
    mode = mode_of(config)
    ids = (*MODES, "openai") if mode == "openai" else MODES
    return {"mode": mode, "chosen": config.get("mode") in MODES,
            "modes": [{"id": m, "model": model_of(m, config) if m in NAMED else "",
                       "default": DEFAULT_MODELS.get(m, ""), "key": mask(key_of(m, config)) if m in KEYED else ""}
                      for m in ids],
            "metered": [{"id": m, "label": METERED_LABELS[m], "model": model_of(m, config),
                         "key": mask(key_of(m, config))} for m in METERED]}


def save(storage: Storage, mode: str, model: str = "", key: str = "") -> dict:
    """Make `mode` the AI. An empty model means the default, an empty key keeps the one saved."""
    if mode not in MODES:
        raise ClippyError(key="error.llm_backend", name=mode, choices=", ".join(MODES))
    model, key = model.strip(), key.strip()
    if not MODEL_NAME.fullmatch(model):
        raise ClippyError(key="error.llm_model_name")
    if key and not KEY_FORMAT.fullmatch(key):
        raise ClippyError(key="error.llm_key_format")
    config = stored(storage)
    models, keys = dict(config.get("models") or {}), dict(config.get("keys") or {})
    if mode in NAMED:
        models.pop(mode, None)
        if model:
            models[mode] = model
    if key and mode in KEYED:
        keys[mode] = key
    if mode == "openrouter" and not key_of(mode, {"keys": keys}):
        raise ClippyError(key="error.llm_openrouter_key")
    if mode_of(config) == "ollama" and mode != "ollama":
        unload_all()
    updated = {**config, "mode": mode, "models": models, "keys": keys}
    write_json(storage.llm_file, updated)
    saved_choice()
    return public(storage)


def openrouter_quota(storage: Storage, now: Callable[[], float] = time.time) -> dict | None:
    """Reads OpenRouter key metadata (free call, never counts against rate caps) to show daily free quota/balance."""
    global _or_quota_cache
    key = key_of("openrouter", stored(storage))
    if not key:
        return None
    ts, cached_key, cached = _or_quota_cache
    if cached_key == key and now() - ts < OR_QUOTA_TTL:
        return cached
    try:
        r = requests.get(f"{OPENROUTER_URL}/key", headers={"Authorization": f"Bearer {key}"}, timeout=LIST_TIMEOUT)
        data = (r.json() or {}).get("data") if r.ok else None
    except (requests.RequestException, ValueError):
        data = None
    if not isinstance(data, dict):
        return None
    out = {
        "is_free_tier": bool(data.get("is_free_tier")),
        "usage_daily": round(float(data.get("usage_daily") or 0.0), 4),
        "limit_remaining": None if data.get("limit_remaining") is None else round(float(data["limit_remaining"]), 4),
        "label": str(data.get("label") or "")[:60],
    }
    _or_quota_cache = (now(), key, out)
    return out


def saved_choice() -> None:
    """Forget what was learnt about the old choice: readiness, cooldowns and whatever the hooks keep."""
    PROBLEMS.clear()
    HEALTH.reset()
    for hook in SAVED_HOOKS:
        hook()


def default_chains(config: dict) -> dict[str, list[dict]]:
    mode = mode_of(config)
    saved = config.get("chains") if isinstance(config.get("chains"), dict) else {}
    out: dict[str, list[dict]] = {}
    for role in CHAIN_ROLES:
        raw = saved.get(role)
        if isinstance(raw, list) and raw:
            out[role] = [{"mode": str(x.get("mode") or ""), "model": str(x.get("model") or ""),
                          **({"effort": str(x["effort"])} if x.get("effort") else {})}
                         for x in raw if isinstance(x, dict) and x.get("mode") in ALL_MODES]
        else:
            out[role] = [{"mode": mode if mode in MODES else "ollama", "model": ""}]
    return out


def save_chains(storage: Storage, chains: dict[str, list[dict]], keys: dict[str, str] | None = None,
                models: dict[str, str] | None = None) -> dict:
    """Saves per-role ordered provider fallback chains while preserving existing keys and primary mode."""
    config = stored(storage)
    saved_models = dict(config.get("models") or {})
    saved_keys = dict(config.get("keys") or {})
    for m, val in (models or {}).items():
        if m in NAMED:
            val = str(val or "").strip()
            if not MODEL_NAME.fullmatch(val):
                raise ClippyError(key="error.llm_model_name")
            if val:
                saved_models[m] = val
            else:
                saved_models.pop(m, None)
    for m, val in (keys or {}).items():
        if m in KEYED:
            val = str(val or "").strip()
            if val:
                if not KEY_FORMAT.fullmatch(val):
                    raise ClippyError(key="error.llm_key_format")
                saved_keys[m] = val
    cleaned: dict[str, list[dict]] = {}
    for role in CHAIN_ROLES:
        entries = chains.get(role)
        if entries is None:
            continue
        if not isinstance(entries, list) or not entries:
            raise ClippyError(key="error.llm_backend", name=role, choices=", ".join(MODES))
        role_list = []
        for item in entries[:5]:
            mode = str((item or {}).get("mode") or "").strip().lower()
            model = str((item or {}).get("model") or "").strip()
            if mode not in ALL_MODES:
                raise ClippyError(key="error.llm_backend", name=mode, choices=", ".join(ALL_MODES))
            if not MODEL_NAME.fullmatch(model):
                raise ClippyError(key="error.llm_model_name")
            if mode in METERED and not saved_keys.get(mode):
                raise ClippyError(key="error.llm_metered_key", provider=METERED_LABELS[mode])
            resolved = model or model_of(mode, {**config, "models": saved_models})
            effort = checked_step_effort(mode, resolved, (item or {}).get("effort"), storage)
            role_list.append({"mode": mode, "model": model, **({"effort": effort} if effort else {})})
        cleaned[role] = role_list
    merged_chains = {**default_chains(config), **cleaned}
    first = merged_chains["bulk"][0]["mode"] if merged_chains.get("bulk") else mode_of(config)
    primary_mode = first if first in MODES else config.get("mode") if config.get("mode") in MODES else "ollama"
    updated = {**config, "mode": primary_mode, "models": saved_models, "keys": saved_keys, "chains": merged_chains}
    write_json(storage.llm_file, updated)
    saved_choice()
    return chain_status(storage)


def chain_status(storage: Storage) -> dict:
    config = stored(storage)
    return {
        **public(storage),
        "chains": default_chains(config),
        "health": HEALTH.snapshot(),
        "openrouter_quota": openrouter_quota(storage),
        "presets": CHAIN_PRESETS,
    }


def probe_chain(storage: Storage, role: str) -> dict:
    if role not in CHAIN_ROLES:
        raise ClippyError(key="error.llm_backend", name=role, choices=", ".join(CHAIN_ROLES))
    config = stored(storage)
    results = []
    for entry in default_chains(config)[role]:
        mode, model = entry["mode"], entry["model"]
        cand = candidate(storage, mode, model, effort=entry.get("effort", ""))
        err = cand.problem()
        if err is not None:
            results.append({"mode": mode, "model": cand.model, "ok": False, "error": str(err), "key": err.key})
            continue
        try:
            done = probe(cand)
            results.append({"mode": mode, "model": cand.model, "ok": True, "seconds": done["seconds"], "llm": done["llm"]})
        except ClippyError as exc:
            results.append({"mode": mode, "model": cand.model, "ok": False, "error": str(exc), "key": exc.key})
    return {"role": role, "steps": results, "ok": any(r["ok"] for r in results)}


def candidate(storage: Storage, mode: str, model: str = "", key: str = "", effort: str = ""):
    """The backend for a mode as typed in Settings (nothing saved yet): blanks fall back to what is saved."""
    config = stored(storage)
    name = mode_of(config, mode)
    key = "" if name in METERED else key.strip()
    if key and not KEY_FORMAT.fullmatch(key):
        raise ClippyError(key="error.llm_key_format")
    require_metered(config, name)
    made = build_llm(name, model.strip() or model_of(name, config), key or key_of(name, config), effort=effort)
    if isinstance(made, CliLLM):
        made.timeout = PROBE_TIMEOUT
    return made


def probe(llm) -> dict:
    """One tiny round trip, to see that the whole way to the model works."""
    problem = llm.problem()
    if problem is not None:
        raise problem
    started = time.monotonic()
    llm.chat_json("You are a health check. Answer with JSON only.", 'Return {"ok": true}.', schema=PROBE_SCHEMA)
    return {"ok": True, "seconds": round(time.monotonic() - started, 1), "llm": llm.describe()}


class ProblemCache:
    """What a mode's readiness check said, kept for a few seconds, with at most one check of a kind running."""

    def __init__(self, ttl: float = 10.0, clock: Callable[[], float] = time.monotonic):
        self.ttl, self.clock = ttl, clock
        self._guard = threading.Lock()
        self._slots: dict[tuple, list] = {}

    def clear(self) -> None:
        with self._guard:
            self._slots.clear()

    def get(self, key: tuple, check: Callable[[], ClippyError | None]) -> ClippyError | None:
        with self._guard:
            slot = self._slots.setdefault(key, [threading.Lock(), None, None])
        with slot[0]:
            if slot[2] is None or self.clock() - slot[2] > self.ttl:
                slot[1], slot[2] = check(), self.clock()
            return slot[1]


PROBLEMS = ProblemCache()


def problem(storage: Storage, mode: str, model: str = "", key: str = "") -> ClippyError | None:
    """Why a mode cannot answer right now, as typed in Settings; the answer is reused for a few seconds."""
    made = candidate(storage, mode, model, key)
    return PROBLEMS.get((mode, model, bool(key.strip())), made.problem)


def tr(key: str, **params) -> str:
    return i18n.t(key, **params)


def _model_text(model: str) -> str:
    return f" ({model})" if model else ""


def _apply(storage: Storage, mode: str, model: str | None, secret: Callable[[str], str]) -> None:
    """Save the choice; OpenRouter without a key asks for it (hidden) when there is a person to ask."""
    config = stored(storage)
    key = ""
    if mode == "openrouter" and not key_of(mode, config) and sys.stdin.isatty():
        key = secret(tr("cli.llm_key_prompt"))
    save(storage, mode, model if model is not None else (config.get("models") or {}).get(mode, ""), key)


def first_run(say: Callable[[str], None], storage: Storage | None = None, ask: Callable[[str], str] = input,
              secret: Callable[[str], str] = getpass.getpass) -> bool:
    """Ask once, when no AI was ever chosen and someone is there to answer; True when a choice was saved."""
    storage = storage or Storage()
    if stored(storage).get("mode") in MODES or not sys.stdin.isatty():
        return False
    say(tr("cli.llm_ask"))
    for number, mode in enumerate(MODES, 1):
        print(f"  {number}  {mode:<11}{tr('cli.llm_about_' + mode)}")
    while True:
        try:
            answer = ask(tr("cli.llm_pick")).strip().lower() or "1"
        except (EOFError, KeyboardInterrupt):
            return False
        mode = MODES[int(answer) - 1] if answer.isdigit() and 0 < int(answer) <= len(MODES) else answer
        if mode in MODES:
            break
    try:
        _apply(storage, mode, None, secret)
    except ClippyError as exc:
        say(str(exc))
        return False
    say(tr("cli.llm_saved", mode=mode, model=_model_text(model_of(mode, stored(storage)) if mode in NAMED else "")))
    return True


def listing(storage: Storage, say: Callable[[str], None]) -> None:
    """Every mode with a mark on the one in force and whether it is ready to answer."""
    config = stored(storage)
    current = mode_of(config)
    for mode in MODES:
        problem = build_llm(mode, model_of(mode, config), key_of(mode, config)).problem()
        say(tr("cli.llm_line", mark="*" if mode == current else " ", mode=mode,
               state=tr("cli.llm_ready") if problem is None else str(problem)))


def command(args: list[str], say: Callable[[str], None], storage: Storage | None = None) -> int:
    """`clippy llm [mode] [--model NAME] [--test]`: show the AI, change it, check it."""
    parser = argparse.ArgumentParser(prog="clippy llm", description=command_doc("llm"))
    parser.add_argument("mode", nargs="?", choices=MODES, help=", ".join(MODES))
    for flag, doc, _ in flags_of("llm"):
        parser.add_argument(flag, help=doc, **({"action": "store_true"} if flag == "--test" else {"default": None}))
    given = parser.parse_args(args)
    storage = storage or Storage()
    try:
        config = stored(storage)
        mode = given.mode or (mode_of(config) if given.model is not None else None)
        if mode is None and not given.test:
            listing(storage, say)
            return 0
        if mode is not None:
            _apply(storage, mode, given.model, getpass.getpass)
            say(tr("cli.llm_saved", mode=mode, model=_model_text(model_of(mode, stored(storage)) if mode in NAMED else "")))
        if given.test:
            done = probe(candidate(storage, mode_of(stored(storage))))
            say(tr("cli.llm_tested", seconds=done["seconds"], llm=done["llm"]))
    except ClippyError as exc:
        say(str(exc))
        return 1
    return 0

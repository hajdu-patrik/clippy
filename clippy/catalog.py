"""The model catalogue: every model Clippy can see or use, grouped by provider, and each provider's state. Discovery
results are kept per provider for a while and marked stale when a refresh fails; saving the AI settings or the chains
drops them. A response never carries a key or any other secret."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import requests
from pydantic import BaseModel, Field

from . import hf_cache, llm, llm_setup
from .storage import Storage
from .tools import ClippyError

Source = Literal["ollama", "hf_cache", "cli_alias", "cloud_api", "openrouter"]
Cost = Literal["local", "free", "subscription", "metered"]
Effort = Literal["low", "medium", "high"]
Kind = Literal["local", "cli", "key"]
PlanSource = Literal["reported", "inferred", "unknown"]
LIST_ERRORS = (requests.RequestException, ValueError, AttributeError, TypeError, KeyError)
BYTES_PER_GB = 1e9


class Account(BaseModel):
    plan: str = ""
    plan_source: PlanSource = "unknown"


class Problem(BaseModel):
    key: str
    params: dict[str, str] = Field(default_factory=dict)
    message: str = ""


class ModelInfo(BaseModel):
    """One model: `usable_reason` is a catalogue key, `tier_verified` says the plan it needs is known to be held."""

    id: str
    provider: str
    name: str
    source: Source
    cost: Cost
    usable: bool = True
    usable_reason: str = ""
    tier_verified: bool = True
    efforts: list[Effort] = Field(default_factory=list)
    default_effort: Effort | None = None
    size_gb: float | None = None
    context: int | None = None
    capabilities: list[str] = Field(default_factory=list)
    default: bool = False


class ProviderStatus(BaseModel):
    id: str
    kind: Kind
    configured: bool
    ready: bool
    problem: Problem | None = None
    account: Account = Field(default_factory=Account)
    cooling: bool = False
    remaining_s: float = 0.0
    last_error_key: str = ""
    notices: list[Problem] = Field(default_factory=list)
    checked_at: float | None = None
    ttl_s: float


def problem_of(exc: ClippyError) -> Problem:
    return Problem(key=exc.key or "error.llm_failed", params={k: str(v) for k, v in exc.params.items()},
                   message=str(exc))


def efforts_of(provider: str) -> list[Effort]:
    """The efforts every model of a provider takes; a provider that advertises them model by model has none here."""
    return list(llm.BACKENDS[provider].efforts) if provider in llm.BACKENDS and provider not in llm.PER_MODEL_EFFORTS else []


def model_id(provider: str, name: str) -> str:
    """The same name `describe()` gives the backend, which the failover health is keyed by."""
    return f"{provider}:{name or 'default'}"


@dataclass
class Found:
    models: list[ModelInfo]
    configured: bool = True
    ready: bool = True
    problem: Problem | None = None
    account: Account = field(default_factory=Account)
    known: dict[str, list[str]] | None = None
    sight: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Provider:
    id: str
    kind: Kind
    ttl: float
    discover: Callable[[Storage], Found]


@dataclass
class Entry:
    found: Found
    checked_at: float
    stale: bool = False


def _with_picks(provider: str, found: list[ModelInfo], storage: Storage,
                missing: Callable[[str], ModelInfo]) -> list[ModelInfo]:
    """The listed models, the one in force marked, and the default and the saved one even when the list lacks them."""
    config = llm.stored(storage)
    chosen = llm.model_of(provider, config)
    have = {m.name for m in found}
    extra = [missing(n) for n in dict.fromkeys((llm.DEFAULT_MODELS.get(provider, ""), chosen))
             if n and n not in have and llm.MODEL_NAME.fullmatch(n)]
    return [m.model_copy(update={"default": m.name == chosen}) for m in [*found, *extra]]


def _ollama(storage: Storage) -> Found:
    try:
        tags = llm_setup.ollama_tags()
    except LIST_ERRORS as exc:
        raise ClippyError(key="error.ollama_unreachable", url=llm.setting("BASE_URL", llm.OLLAMA_URL),
                          model=llm.DEFAULT_MODEL) from exc
    names = {m["name"] for m in tags}
    shown = {m["name"]: llm_setup.ollama_capabilities(m["name"], str(m.get("digest") or ""))
             for m in tags if llm.MODEL_NAME.fullmatch(m["name"])}
    sight = frozenset(name for name, caps in shown.items() if llm.VISION in caps)
    listed = [ModelInfo(id=model_id("ollama", name), provider="ollama", name=name, source="ollama",
                        cost="local", efforts=efforts_of("ollama"), size_gb=_gb(m.get("size")),
                        capabilities=[llm.VISION] if name in sight else [])
              for m in tags if llm.MODEL_NAME.fullmatch(name := m["name"])]

    def missing(name: str) -> ModelInfo:
        installed = name in names or f"{name}:latest" in names
        return ModelInfo(id=model_id("ollama", name), provider="ollama", name=name, source="ollama", cost="local",
                         efforts=efforts_of("ollama"), usable=installed,
                         usable_reason="" if installed else "catalog.not_installed")

    return Found(_with_picks("ollama", listed, storage, missing), known={m["name"]: [] for m in tags}, sight=sight)


def _gb(size) -> float | None:
    return round(size / BYTES_PER_GB, 2) if isinstance(size, int | float) and size > 0 else None


def _openrouter(storage: Storage) -> Found:
    config = llm.stored(storage)
    keyed = bool(llm.key_of("openrouter", config))
    try:
        raw = llm_setup.openrouter_free_models(None)
    except LIST_ERRORS as exc:
        raise ClippyError(key="error.llm_failed", detail=type(exc).__name__) from exc
    reason = "" if keyed else "error.llm_openrouter_key"
    entries = {m["id"]: m for m in raw}
    known = {name: _advertised_efforts(entry) for name, entry in entries.items()}

    def info(name: str, entry: dict | None = None) -> ModelInfo:
        entry = entry or entries.get(name) or {}
        context = entry.get("context_length")
        efforts = known.get(name, [])
        default = (entry.get("reasoning") or {}).get("default_effort") if isinstance(entry.get("reasoning"), dict) else None
        return ModelInfo(id=model_id("openrouter", name), provider="openrouter", name=name, source="openrouter",
                         cost="free", usable=keyed, usable_reason=reason, efforts=efforts,
                         default_effort=default if default in efforts else None,
                         context=context if isinstance(context, int) and context > 0 else None,
                         capabilities=_capabilities(entry.get("supported_parameters"), entry.get("architecture")))

    listed = [info(m["id"], m) for m in raw[:llm_setup.LIST_MAX] if llm.MODEL_NAME.fullmatch(m["id"])]
    models = _with_picks("openrouter", listed, storage, info)
    account = _openrouter_account(storage) if keyed else Account()
    problem = None if keyed else problem_of(ClippyError(key="error.llm_openrouter_key"))
    sight = frozenset(name for name, entry in entries.items() if _takes_images(entry.get("architecture")))
    return Found(models, configured=keyed, ready=keyed, problem=problem, account=account, known=known, sight=sight)


def _advertised_efforts(entry: dict) -> list[Effort]:
    """The efforts a model lists in its `reasoning.supported_efforts`; a model without that object lists none."""
    reasoning = entry.get("reasoning")
    supported = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
    return [e for e in llm.EFFORTS if isinstance(supported, list) and e in supported]


def _metered(provider: str) -> Callable[[Storage], Found]:
    """A provider billed per use: nothing is asked of it unless its key is stored and a chain lists it; then its own
    model list is read."""

    def discover(storage: Storage) -> Found:
        config = llm.stored(storage)
        keyed = bool(llm.key_of(provider, config))
        if not llm.metered_ready(config, provider):
            reason = "error.llm_metered_gate" if keyed else "error.llm_metered_key"
            idle = ClippyError(key=reason, provider=llm.METERED_LABELS[provider])
            return Found([], configured=keyed, ready=False, problem=problem_of(idle))
        try:
            listed = llm.build_llm(provider, "", llm.key_of(provider, config)).list_models()
        except LIST_ERRORS as exc:
            raise ClippyError(key="error.llm_failed", detail=type(exc).__name__) from exc
        chosen = llm.model_of(provider, config)
        return Found([ModelInfo(id=model_id(provider, m["id"]), provider=provider, name=m["id"], source="cloud_api",
                                cost="metered", efforts=m["efforts"], context=m["context"],
                                capabilities=m["capabilities"], default=m["id"] == chosen) for m in listed],
                     sight=frozenset(m["id"] for m in listed if llm.VISION in m["capabilities"]))

    return discover


def _takes_images(architecture) -> bool:
    """OpenRouter lists what a model reads in `architecture.input_modalities`."""
    modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    return isinstance(modalities, list) and "image" in modalities


def _capabilities(supported, architecture=None) -> list[str]:
    names = {str(x) for x in supported} if isinstance(supported, list) else set()
    found = [("reasoning", "reasoning" in names), ("tools", "tools" in names),
             ("json", bool(names & {"response_format", "structured_outputs"})),
             (llm.VISION, _takes_images(architecture))]
    return [name for name, has in found if has]


def _openrouter_account(storage: Storage) -> Account:
    quota = llm_setup.openrouter_quota(storage)
    if quota is None:
        return Account()
    return Account(plan="free" if quota["is_free_tier"] else "paid", plan_source="reported")


def hf_models() -> tuple[bool, list[ModelInfo]]:
    """Whether the Hugging Face cache exists and the models in it: known to be on disk, but nothing serves them."""
    exists, found = hf_cache.scan()
    return exists, [ModelInfo(id=model_id("huggingface", m["name"]), provider="huggingface", name=m["name"],
                              source="hf_cache", cost="local", usable=False, usable_reason="catalog.needs_serving",
                              size_gb=_gb(m["bytes"])) for m in found]


def _huggingface(storage: Storage) -> Found:
    exists, models = hf_models()
    return Found(models, configured=exists, ready=False)


PLAN = re.compile(r"[a-z0-9][a-z0-9 _-]{0,29}")


def _cli_models(provider: str, storage: Storage, usable: bool, reason: str, tier_verified: bool) -> list[ModelInfo]:
    def info(name: str) -> ModelInfo:
        return ModelInfo(id=model_id(provider, name), provider=provider, name=name, source="cli_alias",
                         cost="subscription", usable=usable, usable_reason=reason, tier_verified=tier_verified,
                         efforts=efforts_of(provider))

    return _with_picks(provider, [info(n) for n in ("", *llm_setup.CLI_MODELS.get(provider, ()))], storage, info)


def _cli_found(provider: str, storage: Storage, problem: ClippyError | None, account: Account) -> Found:
    reason = problem.key if problem else ""
    tier = account.plan_source == "reported"
    return Found(_cli_models(provider, storage, problem is None, reason, tier),
                 configured=reason != f"error.{provider}_missing", ready=problem is None,
                 problem=problem_of(problem) if problem else None, account=account)


def _claude(storage: Storage) -> Found:
    tool, plan, problem = llm.ClaudeLLM(""), Account(), None
    try:
        status = tool.auth_status(tool.executable())
    except ClippyError as exc:
        return _cli_found("claude", storage, exc, plan)
    if not status.get("loggedIn"):
        problem = ClippyError(key="error.claude_login")
    elif PLAN.fullmatch(str(status.get("subscriptionType") or "")):
        plan = Account(plan=status["subscriptionType"], plan_source="reported")
    return _cli_found("claude", storage, problem, plan)


def _codex(storage: Storage) -> Found:
    return _cli_found("codex", storage, llm.CodexLLM("").problem(), Account())


CHECKED = frozenset({"ollama", "openrouter"})
PROVIDERS: dict[str, Provider] = {p.id: p for p in (
    Provider("ollama", "local", 30.0, _ollama),
    Provider("openrouter", "key", 3600.0, _openrouter),
    Provider("claude", "cli", 300.0, _claude),
    Provider("codex", "cli", 300.0, _codex),
    *(Provider(name, "key", 3600.0, _metered(name)) for name in llm.METERED),
    Provider("huggingface", "local", 60.0, _huggingface),
)}


class Catalog:
    """Per-provider discovery results with a time-to-live; a failed refresh keeps the old models, marked stale."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._guard = threading.Lock()
        self._locks = {pid: threading.Lock() for pid in PROVIDERS}
        self._entries: dict[str, Entry] = {}

    def invalidate(self) -> None:
        with self._guard:
            self._entries.clear()

    def entry(self, storage: Storage, provider: str, refresh: bool = False) -> Entry:
        spec = PROVIDERS[provider]
        with self._locks[provider]:
            with self._guard:
                kept = self._entries.get(provider)
            if kept is not None and not refresh and self.clock() - kept.checked_at < spec.ttl:
                return kept
            now = self.clock()
            try:
                made = Entry(spec.discover(storage), now)
            except ClippyError as exc:
                failed = problem_of(exc)
                if kept is not None:
                    found = Found(kept.found.models, kept.found.configured, False, failed, kept.found.account,
                                  kept.found.known)
                    made = Entry(found, now, stale=True)
                else:
                    made = Entry(Found([], True, False, failed), now, stale=True)
            with self._guard:
                self._entries[provider] = made
            return made

    def status(self, storage: Storage, provider: str, refresh: bool = False) -> ProviderStatus:
        quiet = {"cooling": False, "remaining_s": 0.0, "reason": ""}
        return _status(PROVIDERS[provider], self.entry(storage, provider, refresh), _health().get(provider, quiet),
                       self.notices(storage, provider))

    def notices(self, storage: Storage, provider: str) -> list[Problem]:
        """The chain steps of this provider that are left out because its listing no longer has their model."""
        if provider not in CHECKED:
            return []
        config = llm.stored(storage)

        def view(mode: str, model: str, store: Storage | None) -> llm.Verdict | None:
            return _judge(mode, model, self.entry(store, mode)) if mode in CHECKED and model else None

        left_out = [step for role, steps in llm_setup.default_chains(config).items()
                    for step in llm.skipped_steps(role, steps, config, storage, guarded=role != "editorial", view=view)]
        return [problem_of(ClippyError(key="catalog.chain_model_gone", **step))
                for step in left_out if step["mode"] == provider]

    def providers(self, storage: Storage, refresh: bool = False) -> list[ProviderStatus]:
        return [self.status(storage, pid, refresh) for pid in PROVIDERS]

    def models(self, storage: Storage, provider: str | None = None, refresh: bool = False) -> dict:
        if provider is not None and provider not in PROVIDERS:
            raise ClippyError(key="error.llm_backend", name=provider, choices=", ".join(PROVIDERS))
        models, state = [], {}
        for spec in PROVIDERS.values():
            if provider not in (None, spec.id):
                continue
            entry = self.entry(storage, spec.id, refresh)
            models += entry.found.models
            state[spec.id] = {"stale": entry.stale, "checked_at": entry.checked_at, "ttl_s": spec.ttl}
        return {"models": [m.model_dump() for m in models], "stale": any(s["stale"] for s in state.values()),
                "providers": state}


def _health() -> dict[str, dict]:
    """Per provider from the failover health (entries are named provider:model): whether one is cooling, the longest
    cooldown left and the reason of the latest failure."""
    out: dict[str, dict] = {}
    for name, state in llm.HEALTH.snapshot()["providers"].items():
        seen = out.setdefault(name.split(":", 1)[0], {"cooling": False, "remaining_s": 0.0, "reason": ""})
        seen["cooling"] = seen["cooling"] or state["cooling"]
        seen["remaining_s"] = max(seen["remaining_s"], state["remaining_s"])
        seen["reason"] = seen["reason"] or str(state.get("reason") or "")
    return out


def _status(spec: Provider, entry: Entry, health: dict, notices: list[Problem]) -> ProviderStatus:
    found = entry.found
    return ProviderStatus(
        id=spec.id, kind=spec.kind, configured=found.configured, ready=found.ready, problem=found.problem,
        account=found.account, cooling=health["cooling"], remaining_s=health["remaining_s"],
        last_error_key=health["reason"], notices=notices, checked_at=entry.checked_at, ttl_s=spec.ttl)


SHARED = Catalog()
llm_setup.SAVED_HOOKS.append(SHARED.invalidate)


def _judge(mode: str, model: str, entry: Entry) -> llm.Verdict | None:
    known = entry.found.known
    if known is None:
        return None
    present = model in known or f"{model}:latest" in known
    verifiable = mode != "openrouter" or model.endswith(":free")
    return llm.Verdict(gone=verifiable and not present and not entry.stale,
                       efforts=tuple(known.get(model) or ()) if present else None)


def sees(mode: str, model: str, storage: Storage | None) -> bool:
    """Whether the provider's own listing says this model reads pictures: Ollama's capabilities, OpenRouter's input
    modalities, a metered provider's model list. A listing that is missing, or silent on it, says no."""
    if mode not in CHECKED and mode not in llm.METERED or not model:
        return False
    return model in (found := SHARED.entry(storage, mode).found).sight or f"{model}:latest" in found.sight


def verdict(mode: str, model: str, storage: Storage | None) -> llm.Verdict | None:
    """What the catalogue knows of a chain step's model, from the kept listing of Ollama or OpenRouter: the efforts it
    advertises, and whether a fresh listing lacks it. An OpenRouter model that is not free is not in that listing, so
    it is never called gone; a listing that could not be read never says a model is gone."""
    return _judge(mode, model, SHARED.entry(storage, mode)) if mode in CHECKED and model else None


llm.CATALOG_VIEW = verdict
llm.SIGHT_VIEW = sees

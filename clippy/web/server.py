"""FastAPI wiring: REST for chats/messages, SSE for live progress, Range-capable media for clip previews."""

from __future__ import annotations

import asyncio
import logging
import hashlib
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field, StringConstraints

from .. import categories, feedback, i18n, streamers
from ..editing.assets import LIMITS
from ..tools import ClippyError, log
from ..download import sweep_partials
from .. import llm_setup
from ..catalog import SHARED as MODELS, hf_models
from ..concurrency import GuardedLLM
from ..llm import create_llm
from ..publish.registry import LABELS, PLATFORMS, POSTING
from ..publish.oauth import OAuthFlows
from ..settings import LIMITS as SETTINGS_LIMITS, Settings
from ..storage import Storage
from . import agenda, api_jobs, profiles, results, schedule
from .chats import ChatService, NotFound
from .clips import ClipLibrary, ClipPresenter, rewrite_post_texts
from .db import DB
from .hub import Hub
from .handlers import problem_of
from .jobs import Runner
from .media import MediaStore
from .lan import Lan, is_loopback
from .security import SecurityMiddleware
from .kit import StyleKit
from .campaigns import Campaigns
from .daily import DEFAULT_TIMES, Daily, daily_settings, present_daily
from .presets import WATCH_PRESETS
from .watch import EVERY_MINUTES, Watcher, present_watch, watch_settings

STATIC = Path(__file__).resolve().parent / "static"


def static_build(folder: Path = STATIC) -> str:
    """A hash of every static file: it goes into the static URLs, so a change gives new URLs and no stale cache."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def index_html(build: str) -> str:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return re.sub(r"""(["'])/static/""", rf"\1/static/{build}/", html)


AssetId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]{6,16}$")]
MAX_UPLOAD = max(LIMITS.values())
SPOOL_BYTES = 16 * 1024 * 1024
DICTATION_BYTES = 8 * 1024 * 1024


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    attachments: list[AssetId] = Field(default_factory=list, max_length=30)


def error_detail(exc: ClippyError) -> dict:
    return {"message": str(exc), "key": exc.key, "params": {k: str(v) for k, v in exc.params.items()}}


def is_local(request: Request) -> bool:
    return is_loopback(request.client.host if request.client else "")


async def save_body(request: Request, out, limit: int) -> None:
    """Streams the request body into `out`; a body over `limit` bytes is refused."""
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, "File too large")
        out.write(chunk)


class ChatPatch(BaseModel):
    title: str = Field(max_length=200)


class SettingsPatch(BaseModel):
    profile_links: str | None = Field(default=None, max_length=2000)
    post_slots: str | None = Field(default=None, max_length=120)


class GlossaryPatch(BaseModel):
    terms: list[str] | str = ""


class CsvImportBody(BaseModel):
    csv: str = Field(min_length=5, max_length=2_000_000)
    platform: Literal["tiktok", "youtube", "instagram", "facebook", "x"] = "tiktok"


class ProfilesBody(BaseModel):
    profiles: list[Annotated[str, StringConstraints(max_length=200)]] = Field(max_length=20)


Platform = Literal[PLATFORMS]
PostingPlatform = Literal[POSTING]


class PublishRequest(BaseModel):
    platforms: list[PostingPlatform] = Field(min_length=1, max_length=len(POSTING))
    youtube_privacy: Literal["public", "unlisted", "private"] = "public"
    tiktok_mode: Literal["draft", "private"] = "draft"
    variant: Literal["a", "b"] = "a"
    at: float | None = Field(default=None, gt=0)


class ScheduledPatch(BaseModel):
    at: float = Field(gt=0)


class NewWatch(BaseModel):
    url: str = Field(min_length=8, max_length=500)
    n: int = Field(default=0, ge=0, le=12)
    preset: str = Field(default="", max_length=20)
    instructions: str = Field(default="", max_length=400)
    every: int = 60
    platforms: list[PostingPlatform] = Field(default_factory=list, max_length=len(POSTING))
    youtube_privacy: Literal["public", "unlisted", "private"] = "public"
    tiktok_mode: Literal["draft", "private"] = "draft"
    slots: str = Field(default="", max_length=120)
    latest: bool = False


class EnabledPatch(BaseModel):
    enabled: bool


class NewDaily(BaseModel):
    game: str = Field(min_length=2, max_length=40)
    n: int = Field(default=3, ge=1, le=5)
    at: str = Field(default="09:00", max_length=5)
    times: str = Field(default="", max_length=80)
    platforms: list[PostingPlatform] = Field(default_factory=list, max_length=len(POSTING))
    now: bool = True


class CampaignBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    client: str = Field(default="", max_length=80)
    brief: str = Field(default="", max_length=400)
    preset: str = Field(default="gameplay", max_length=20)
    cpm: float = Field(default=0.0, ge=0, le=1000)
    cap: float = Field(default=0.0, ge=0, le=1_000_000)
    sources: list[str] = Field(default_factory=list, max_length=40)
    active: bool = True


class PostLink(BaseModel):
    url: str = Field(min_length=8, max_length=500)


class PostStatsPatch(BaseModel):
    views: int | None = Field(default=None, ge=0, le=2_000_000_000)
    likes: int | None = Field(default=None, ge=0, le=2_000_000_000)
    comments: int | None = Field(default=None, ge=0, le=2_000_000_000)
    shares: int | None = Field(default=None, ge=0, le=2_000_000_000)
    saved: int | None = Field(default=None, ge=0, le=2_000_000_000)
    subscribers: int | None = Field(default=None, ge=0, le=2_000_000_000)
    watched: float | None = Field(default=None, ge=0, le=1.5)
    hold: float | None = Field(default=None, ge=0, le=1.5)


class CaptionAppearance(BaseModel):
    visible: bool | None = None
    font: str | None = Field(default=None, max_length=40)
    size: int | None = Field(default=None, ge=24, le=160)
    highlight: str | None = Field(default=None, max_length=20)
    color: str | None = Field(default=None, max_length=20)
    outline_color: str | None = Field(default=None, max_length=20)
    outline_width: int | None = Field(default=None, ge=0, le=20)
    box: bool | None = None
    box_color: str | None = Field(default=None, max_length=20)
    speaker_colors: bool | None = None
    uppercase: bool | None = None
    position: float | None = Field(default=None, ge=0.1, le=0.95)


class TextAppearance(BaseModel):
    layer: str = Field(min_length=1, max_length=40)
    font: str | None = Field(default=None, max_length=40)
    size: int | None = Field(default=None, ge=16, le=220)
    color: str | None = Field(default=None, max_length=20)
    box: bool | None = None
    box_color: str | None = Field(default=None, max_length=20)
    uppercase: bool | None = None
    animation: Literal["none", "fade", "pop", "slide", "typewriter"] | None = None
    position: Literal["top", "center", "bottom", "top-left", "top-right", "bottom-left", "bottom-right"] | None = None


class ClipAppearanceBody(BaseModel):
    captions: CaptionAppearance | None = None
    texts: list[TextAppearance] = Field(default_factory=list, max_length=10)


class AudioPresetBody(BaseModel):
    preset: Literal["voice", "clean", "studio", "natural"]
    message_id: int | None = Field(default=None, ge=1)


class PromoPlanBody(BaseModel):
    plan: dict
    platforms: list[Literal["tiktok", "instagram", "youtube"]] | None = None


class PromoRenderBody(BaseModel):
    plan: dict | None = None
    platforms: list[Literal["tiktok", "instagram", "youtube"]] | None = None


class PromoAnalyzeMusicBody(BaseModel):
    asset_id: AssetId


class PromoCaptureBody(BaseModel):
    url: str = Field(min_length=8, max_length=500)
    name: str = Field(default="", max_length=60)
    fixed_time: str | None = Field(default=None, max_length=40)
    selectors: dict[str, str] = Field(default_factory=dict)
    allow_local: bool = False


class CampaignPost(BaseModel):
    clipper: str = Field(default="", max_length=60)
    url: str = Field(min_length=8, max_length=500)


class KitPatch(BaseModel):
    font: str = Field(default="", max_length=40)
    highlight: str = Field(default="", max_length=20)
    uppercase: bool | None = None
    caption_size: int | None = Field(default=None, ge=20, le=200)
    caption_position: float | None = Field(default=None, ge=0, le=1)
    position: str = Field(default="top-right", max_length=20)
    width: float = Field(default=0.22, ge=0.05, le=0.5)
    opacity: float = Field(default=1.0, ge=0.05, le=1)


class LLMChoice(BaseModel):
    mode: str = Field(max_length=20)
    model: str = Field(default="", max_length=100)
    key: str = Field(default="", max_length=300)


class ChainStep(BaseModel):
    mode: str = Field(max_length=20)
    model: str = Field(default="", max_length=100)
    effort: str = Field(default="", max_length=10)


class LLMChainsBody(BaseModel):
    chains: dict[str, list[ChainStep]] = Field(default_factory=dict)
    keys: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)


class ChainTestBody(BaseModel):
    role: Literal["bulk", "editorial", "chat"] = "editorial"


class InstagramToken(BaseModel):
    token: str = Field(min_length=20, max_length=2000)


KeyName = Annotated[str, StringConstraints(max_length=40)]
KeyValue = Annotated[str, StringConstraints(max_length=300)]


class AppSetup(BaseModel):
    values: dict[KeyName, KeyValue] = Field(default_factory=dict, max_length=4)


class ClosedByPeer(logging.Filter):
    """Windows reports every browser tab that closes its connection as a long asyncio traceback; that is no error."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.exc_info and isinstance(record.exc_info[1], ConnectionResetError))


def quiet_closed_connections() -> None:
    logging.getLogger("asyncio").addFilter(ClosedByPeer())


def create_app(storage: Storage | None = None, db_path: Path | None = None, runner: Runner | None = None,
               llm_factory=None, start_worker: bool = True, lan: Lan | None = None) -> FastAPI:
    storage = storage or Storage()
    db = DB(db_path or storage.web / "clippy.db")
    hub = runner.hub if runner is not None else Hub()
    media = MediaStore(storage)
    presenter, library = ClipPresenter(media, db), ClipLibrary(storage)
    runner = runner or Runner(db, hub, storage, presenter, library, start=start_worker)
    make_llm = llm_factory or (lambda: create_llm(storage=storage, role="chat"))
    chats = ChatService(db, hub, runner, storage, presenter, library, make_llm)
    watcher = Watcher(db, runner, hub)
    watcher.daily = Daily(db, runner, hub)
    campaigns = Campaigns(db, runner, hub)
    chats.watcher = watcher
    if start_worker:
        watcher.start()
        sweep_partials(storage.cache("downloads"))
        threading.Thread(target=lambda: make_llm().warm(), name="clippy-llm-warmup", daemon=True).start()

    build = static_build()
    index_page = index_html(build)
    app = FastAPI(title="Clippy", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(SecurityMiddleware, build=build, lan=lan)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.state.db, app.state.hub, app.state.runner, app.state.chats = db, hub, runner, chats
    app.state.campaigns = campaigns
    app.mount(f"/static/{build}", StaticFiles(directory=STATIC), name="static-built")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(ClippyError)
    async def clippy_error(_request: Request, exc: ClippyError):
        return JSONResponse({"detail": error_detail(exc)}, status_code=400)

    @app.exception_handler(NotFound)
    async def not_found(_request: Request, _exc: NotFound):
        return JSONResponse({"detail": "No such chat"}, status_code=404)

    @app.get("/")
    def index(request: Request):
        tag = f'"{build}"'
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers={"ETag": tag})
        return HTMLResponse(index_page, headers={"ETag": tag})

    @app.get("/favicon.ico")
    def favicon():
        return FileResponse(STATIC / "brand" / "favicon.ico", media_type="image/x-icon")

    @app.get("/api/status")
    def status():
        return {**runner.status(), "lan": lan is not None}

    def lan_from_this_computer(request: Request) -> Lan:
        if lan is None or not is_local(request):
            raise HTTPException(404, "Not found")
        return lan

    @app.post("/api/lan/pair")
    def lan_pair(request: Request):
        return lan_from_this_computer(request).new_code()

    @app.post("/api/lan/forget")
    def lan_forget(request: Request):
        return {"forgotten": lan_from_this_computer(request).forget_all()}

    settings = Settings(storage)
    accounts, flows, notices = runner.accounts, OAuthFlows(), {}

    def from_this_computer(request: Request, key: str = "error.accounts_here_only") -> None:
        if not is_local(request):
            raise HTTPException(403, error_detail(ClippyError(key=key)))

    def accounts_changed() -> None:
        hub.publish(None, {"type": "accounts"})

    def redirect_uri(request: Request, platform: str) -> str:
        return f"http://127.0.0.1:{request.url.port or 80}/oauth/{platform}/callback"

    @app.get("/api/accounts")
    def get_accounts(request: Request):
        status = accounts.status()
        for name, entry in status.items():
            entry["redirect"] = redirect_uri(request, name)
        return {"accounts": status, "notices": notices, "here": is_local(request)}

    @app.put("/api/accounts/{platform}/app")
    def set_up_account(platform: Platform, body: AppSetup, request: Request):
        """The keys of the user's own developer app, typed into the card's setup."""
        from_this_computer(request)
        accounts.set_up(platform, body.values)
        notices.pop(platform, None)
        accounts_changed()
        return {"configured": accounts.platform(platform).configured()}

    @app.delete("/api/accounts/{platform}/app")
    def forget_account_app(platform: Platform, request: Request):
        from_this_computer(request)
        accounts.forget_app(platform)
        notices.pop(platform, None)
        accounts_changed()
        return {"ok": True}

    @app.post("/api/accounts/{platform}/connect")
    def connect_account(platform: Platform, request: Request):
        """The sign-in page's address; the browser goes there and the platform sends it back to the callback."""
        from_this_computer(request)
        target = accounts.platform(platform)
        if not target.oauth:
            raise HTTPException(400, "Paste the token instead")
        state, verifier = flows.start(platform)
        return {"url": target.auth_url(redirect_uri(request, platform), state, verifier)}

    @app.get("/oauth/{platform}/callback")
    def oauth_callback(platform: Platform, request: Request, code: str = "", state: str = "", error: str = ""):
        from_this_computer(request)
        verifier = flows.finish(platform, state)
        notices.pop(platform, None)
        try:
            if error:
                raise ClippyError(key="error.oauth_denied", platform=LABELS[platform])
            if verifier is None or not code:
                raise ClippyError(key="error.oauth_state", platform=LABELS[platform])
            tokens = accounts.platform(platform).exchange(accounts.http, code, verifier,
                                                          redirect_uri(request, platform), time.time())
            accounts.save(platform, tokens)
        except ClippyError as exc:
            notices[platform] = problem_of(exc)
        except Exception as exc:
            notices[platform] = problem_of(ClippyError(key="error.platform_network", platform=LABELS[platform]))
            log(f"[publish] sign-in failed: {type(exc).__name__}: {exc}")
        accounts_changed()
        return RedirectResponse("/#settings", status_code=303)

    @app.put("/api/accounts/instagram")
    def connect_instagram(body: InstagramToken, request: Request):
        from_this_computer(request)
        try:
            tokens = accounts.platform("instagram").connect(accounts.http, body.token, time.time())
        except (OSError, requests.RequestException):
            raise ClippyError(key="error.platform_network", platform=LABELS["instagram"]) from None
        accounts.save("instagram", tokens)
        notices.pop("instagram", None)
        accounts_changed()
        return accounts.status()["instagram"]

    @app.delete("/api/accounts/{platform}")
    def disconnect_account(platform: Platform, request: Request):
        from_this_computer(request)
        accounts.remove(platform)
        notices.pop(platform, None)
        accounts_changed()
        return {"ok": True}

    @app.get("/api/glossary")
    def get_glossary():
        from ..transcribe import GLOSSARY_LIMITS, read_glossary
        return {"terms": read_glossary(storage), **GLOSSARY_LIMITS}

    @app.put("/api/glossary")
    def put_glossary(body: GlossaryPatch):
        from ..transcribe import GLOSSARY_LIMITS, save_glossary
        return {"terms": save_glossary(storage, body.terms), **GLOSSARY_LIMITS}

    @app.get("/api/settings")
    def get_settings():
        return {**settings.load(), "limits": SETTINGS_LIMITS}

    @app.put("/api/settings")
    def put_settings(body: SettingsPatch):
        saved = settings.load()
        if body.profile_links is not None:
            saved = settings.set_profile_links(body.profile_links)
            rewrite_post_texts(db, runner.library, saved["profile_links"])
        if body.post_slots is not None:
            saved = settings.set_post_slots(schedule.clean_slots(body.post_slots))
        saved = {**saved, "limits": SETTINGS_LIMITS}
        hub.publish(None, {"type": "settings", "settings": saved})
        return saved

    @app.get("/api/llm")
    def get_llm(request: Request):
        return {**llm_setup.public(storage), "here": is_local(request)}

    @app.put("/api/llm")
    def put_llm(body: LLMChoice, request: Request):
        from_this_computer(request, "error.llm_here_only")
        saved = llm_setup.save(storage, body.mode, body.model, body.key)
        hub.publish(None, {"type": "llm", "llm": saved})
        return saved

    @app.get("/api/llm/models")
    async def llm_models(mode: str = Query(max_length=20)):
        if mode not in llm_setup.NAMED:
            return {"models": []}
        return {"models": await run_in_threadpool(llm_setup.choices, storage, mode)}

    @app.get("/api/llm/providers")
    async def llm_providers():
        return {"providers": [p.model_dump() for p in await run_in_threadpool(MODELS.providers, storage)]}

    @app.get("/api/llm/catalog")
    async def llm_catalog(request: Request, provider: str | None = Query(default=None, max_length=20),
                          refresh: bool = False):
        if refresh:
            from_this_computer(request, "error.llm_here_only")
        return await run_in_threadpool(MODELS.models, storage, provider, refresh)

    @app.get("/api/llm/local/hf")
    async def llm_local_hf():
        found, models = await run_in_threadpool(hf_models)
        return {"found": found, "models": [m.model_dump() for m in models]}

    @app.post("/api/llm/catalog/refresh")
    async def llm_catalog_refresh(request: Request):
        from_this_computer(request, "error.llm_here_only")
        return await run_in_threadpool(MODELS.models, storage, None, True)

    @app.post("/api/llm/problem")
    def llm_problem(body: LLMChoice, request: Request):
        """Whether a mode can answer right now, and if not, what the user has to do."""
        from_this_computer(request, "error.llm_here_only")
        problem = llm_setup.problem(storage, body.mode, body.model, body.key)
        return {"problem": None if problem is None else error_detail(problem)}

    @app.post("/api/llm/test")
    def test_llm(body: LLMChoice, request: Request):
        from_this_computer(request, "error.llm_here_only")
        llm = llm_setup.candidate(storage, body.mode, body.model, body.key)
        return llm_setup.probe(GuardedLLM(llm))

    @app.get("/api/llm/chains")
    def get_llm_chains(request: Request):
        return {**llm_setup.chain_status(storage), "here": is_local(request)}

    @app.put("/api/llm/chains")
    def put_llm_chains(body: LLMChainsBody, request: Request):
        from_this_computer(request, "error.llm_here_only")
        raw = {role: [s.model_dump() for s in steps] for role, steps in body.chains.items()}
        saved = llm_setup.save_chains(storage, raw, keys=body.keys, models=body.models)
        hub.publish(None, {"type": "llm", "llm": saved})
        return saved

    @app.post("/api/llm/health/reset")
    def reset_llm_health(request: Request):
        from_this_computer(request, "error.llm_here_only")
        from ..llm import HEALTH
        HEALTH.reset()
        return {"ok": True, "health": HEALTH.snapshot()}

    @app.post("/api/llm/chains/test")
    async def test_llm_chain(body: ChainTestBody, request: Request):
        from_this_computer(request, "error.llm_here_only")
        return await run_in_threadpool(llm_setup.probe_chain, storage, body.role)

    @app.get("/api/i18n")
    def catalog():
        return {k: v for k, v in i18n.CATALOG.items() if k.split(".")[0] not in ("cli", "cmd", "flag", "help")}

    @app.get("/api/chats")
    def list_chats():
        return db.list_chats()

    @app.post("/api/chats")
    def new_chat():
        return chats.create()

    @app.patch("/api/chats/{chat_id}")
    def rename_chat(chat_id: int, body: ChatPatch):
        return chats.rename(chat_id, body.title)

    @app.get("/api/chats/{chat_id}/storage")
    def chat_storage(chat_id: int):
        return chats.storage_info(chat_id)

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: int):
        return chats.delete(chat_id)

    @app.get("/api/storage")
    def get_storage():
        active_chats = db.all_chat_ids() | runner.active_chat_ids()
        active_stems = db.all_used_stems() | runner.sources_in_use()
        summary = storage.storage_summary(active_chats, active_stems, protect_golden=True)
        return {**summary, "pending_deletes": len(db.list_pending_deletes())}

    @app.post("/api/storage/gc")
    def run_storage_gc(request: Request, protect_golden: bool = Query(default=True)):
        from_this_computer(request)
        active_chats = db.all_chat_ids() | runner.active_chat_ids()
        active_stems = db.all_used_stems() | runner.sources_in_use()
        watcher.sweep_pending_deletes()
        out = storage.gc(active_chats, active_stems, protect_golden=protect_golden, include_cache=True)
        db.maintenance()
        return out

    @app.get("/api/chats/{chat_id}")
    def get_chat(chat_id: int):
        return chats.view(chat_id)

    @app.post("/api/chats/{chat_id}/messages")
    def post_message(chat_id: int, body: NewMessage):
        if not body.text.strip():
            raise HTTPException(400, "Empty message")
        return chats.post_message(chat_id, body.text.strip(), tuple(body.attachments))

    @app.put("/api/chats/{chat_id}/assets")
    async def upload_asset(chat_id: int, request: Request, name: str = Query(min_length=1, max_length=200)):
        chats.get(chat_id)
        with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as spool:
            await save_body(request, spool, MAX_UPLOAD)
            spool.seek(0)
            return await run_in_threadpool(chats.upload, chat_id, name, spool)

    @app.get("/api/chats/{chat_id}/assets")
    def list_assets(chat_id: int):
        return chats.list_assets(chat_id)

    @app.delete("/api/chats/{chat_id}/assets/{asset_id}")
    def delete_asset(chat_id: int, asset_id: AssetId):
        if not chats.remove_asset(chat_id, asset_id):
            raise HTTPException(404, "No such attachment")
        return {"ok": True}

    @app.get("/api/chats/{chat_id}/promo")
    def get_promo(chat_id: int):
        return chats.get_promo(chat_id)

    @app.put("/api/chats/{chat_id}/promo")
    def save_promo(chat_id: int, body: PromoPlanBody):
        return chats.save_promo(chat_id, body.plan)

    @app.post("/api/chats/{chat_id}/promo/render")
    def render_promo_endpoint(chat_id: int, body: PromoRenderBody):
        return chats.render_promo(chat_id, body.plan, body.platforms)

    @app.post("/api/chats/{chat_id}/promo/analyze-music")
    async def analyze_promo_music(chat_id: int, body: PromoAnalyzeMusicBody):
        return await run_in_threadpool(chats.analyze_promo_music, chat_id, body.asset_id)

    @app.post("/api/chats/{chat_id}/promo/capture")
    async def capture_promo_page(chat_id: int, body: PromoCaptureBody):
        return await run_in_threadpool(chats.capture_promo_page, chat_id, body.url, body.name, body.fixed_time,
                                       body.selectors, body.allow_local)

    @app.get("/api/chats/{chat_id}/clips/{number}/timeline")
    def clip_timeline(chat_id: int, number: int):
        return chats.timeline(chat_id, number)

    @app.get("/api/chats/{chat_id}/clips/{number}/appearance")
    def get_clip_appearance(chat_id: int, number: int):
        return chats.appearance(chat_id, number)

    @app.post("/api/chats/{chat_id}/clips/{number}/appearance")
    def apply_clip_appearance(chat_id: int, number: int, body: ClipAppearanceBody):
        cap = body.captions.model_dump(exclude_none=True) if body.captions is not None else None
        texts = [t.model_dump(exclude_none=True) for t in body.texts]
        return chats.apply_appearance(chat_id, number, cap, texts)

    @app.post("/api/chats/{chat_id}/clips/{number}/audio-preview")
    def start_audio_preview(chat_id: int, number: int):
        return chats.audio_preview(chat_id, number)

    @app.post("/api/chats/{chat_id}/clips/{number}/audio-preset")
    def apply_audio_preset(chat_id: int, number: int, body: AudioPresetBody):
        return chats.apply_audio_preset(chat_id, number, body.preset, body.message_id)

    @app.post("/api/chats/{chat_id}/clips/{number}/undo")
    def undo_clip(chat_id: int, number: int):
        return chats.undo(chat_id, number)

    @app.post("/api/chats/{chat_id}/clips/{number}/publish")
    def publish_clip(chat_id: int, number: int, body: PublishRequest):
        status = accounts.status()
        missing = [p for p in body.platforms if not status[p]["connected"]]
        if missing:
            raise ClippyError(key="error.account_missing", platform=LABELS[missing[0]])
        options = {"youtube": {"privacy": body.youtube_privacy}, "tiktok": {"mode": body.tiktok_mode},
                   **({"variant": "b"} if body.variant == "b" else {})}
        return chats.publish(chat_id, number, list(dict.fromkeys(body.platforms)), options, body.at)

    @app.post("/api/chats/{chat_id}/clips/{number}/posts")
    def link_clip_post(chat_id: int, number: int, body: PostLink):
        return chats.link_post(chat_id, number, body.url)

    @app.delete("/api/chats/{chat_id}/clips/{number}/posts/{post_id}")
    def unlink_clip_post(chat_id: int, number: int, post_id: int):
        return {"ok": chats.unlink_post(chat_id, number, post_id)}

    @app.patch("/api/chats/{chat_id}/clips/{number}/posts/{post_id}/stats")
    def update_clip_post_stats(chat_id: int, number: int, post_id: int, body: PostStatsPatch):
        return chats.update_post_stats(chat_id, number, post_id, body.model_dump(exclude_none=True))

    @app.get("/api/schedule")
    def get_schedule():
        return agenda.view(db, media, runner.jobs_of("publish"), settings.load()["post_slots"], time.time())

    @app.patch("/api/scheduled/{item_id}")
    def reschedule_scheduled(item_id: int, body: ScheduledPatch):
        item = chats.reschedule_scheduled(item_id, body.at)
        if item is None:
            raise HTTPException(404, "Not planned")
        return item

    @app.delete("/api/scheduled/{item_id}")
    def cancel_scheduled(item_id: int):
        if not chats.cancel_scheduled(item_id):
            raise HTTPException(404, "Not planned")
        return {"ok": True}

    kit = StyleKit(storage)

    @app.post("/api/dictate")
    async def dictate(request: Request):
        """Voice input: a short recording in, its words out (the small Whisper model on the CPU)."""
        from ..dictation import dictate as words_of

        with tempfile.TemporaryDirectory(prefix="clippy-voice-") as folder:
            path = Path(folder) / "voice.webm"
            with path.open("wb") as out:
                await save_body(request, out, DICTATION_BYTES)
            return {"text": await run_in_threadpool(words_of, path)}

    @app.get("/api/kit")
    def get_kit():
        return kit.present()

    @app.get("/api/kit/asset/{slot}")
    def get_kit_asset(slot: Literal["logo", "intro", "outro"]):
        target = kit.asset_path(slot)
        if target is None:
            raise HTTPException(404, "No such file")
        return FileResponse(target)

    @app.put("/api/kit")
    def put_kit(body: KitPatch):
        kit.save(**body.model_dump())
        return kit.present()

    @app.put("/api/kit/{slot}")
    async def put_kit_file(slot: Literal["logo", "intro", "outro"], request: Request,
                           name: str = Query(min_length=1, max_length=200)):
        with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as spool:
            await save_body(request, spool, MAX_UPLOAD)
            spool.seek(0)
            await run_in_threadpool(kit.put, slot, name, spool)
        return kit.present()

    @app.delete("/api/kit/{slot}")
    def delete_kit_file(slot: Literal["logo", "intro", "outro"]):
        kit.remove(slot)
        return kit.present()

    @app.get("/api/results")
    def get_results():
        status = accounts.status()
        return {**results.insights(db), "analytics": status["youtube"].get("analytics", True)}

    @app.post("/api/results/refresh")
    def refresh_results():
        return {"read": watcher.measure(), **results.insights(db)}

    @app.get("/api/results/playbook")
    def get_playbook():
        return feedback.build_playbook(storage, results.lessons(results.insights(db)))

    @app.get("/api/results/overview")
    def get_results_overview():
        status = accounts.status()
        return {**results.overview(db, storage), "analytics": status["youtube"].get("analytics", True)}

    @app.post("/api/results/import-csv")
    def import_results_csv(body: CsvImportBody):
        imported = feedback.import_studio_csv(storage, body.csv, body.platform)
        feedback.save_playbook(storage, results.lessons(results.insights(db)))
        hub.publish(None, {"type": "results"})
        return {"imported": imported, "overview": results.overview(db, storage)}

    @app.get("/api/results/profiles")
    def get_results_profiles():
        return {"profiles": profiles.listing(storage)}

    @app.put("/api/results/profiles")
    def put_results_profiles(body: ProfilesBody):
        return {"profiles": profiles.replace(storage, body.profiles)}

    @app.post("/api/results/sync")
    async def sync_results():
        outcome = await run_in_threadpool(profiles.sync_all, storage, accounts)
        feedback.save_playbook(storage, results.lessons(results.insights(db)))
        hub.publish(None, {"type": "results"})
        return {**outcome, "overview": results.overview(db, storage)}

    @app.get("/api/streamers")
    def list_streamers():
        return {"streamers": streamers.listing()}

    @app.get("/api/watches")
    def list_watches():
        return {"watches": [present_watch(w) for w in db.list_watches()], "every": list(EVERY_MINUTES),
                "max_slots": schedule.MAX_SLOTS}

    @app.post("/api/watches")
    def add_watch(body: NewWatch):
        chosen = watch_settings(body.n, body.preset, body.instructions, body.every, body.platforms,
                                body.youtube_privacy, body.tiktok_mode, body.slots)
        return present_watch(watcher.add(body.url, chosen, body.latest))

    @app.patch("/api/watches/{watch_id}")
    def toggle_watch(watch_id: int, body: EnabledPatch):
        if db.get_watch(watch_id) is None:
            raise HTTPException(404, "No such watch")
        watch = db.update_watch(watch_id, enabled=int(body.enabled))
        watcher.changed()
        return present_watch(watch)

    @app.post("/api/watches/{watch_id}/check")
    def check_watch(watch_id: int):
        watch = db.get_watch(watch_id)
        if watch is None:
            raise HTTPException(404, "No such watch")
        return {"new": watcher.check(watch)}

    @app.delete("/api/watches/{watch_id}")
    def delete_watch(watch_id: int):
        if not db.delete_watch(watch_id):
            raise HTTPException(404, "No such watch")
        watcher.changed()
        return {"ok": True}

    @app.get("/api/daily")
    def list_daily():
        return {"daily": [present_daily(db, presenter, d) for d in db.list_daily()],
                "games": [{"key": g.key, "name": g.name} for g in categories.GAMES],
                "times": list(DEFAULT_TIMES), "max_times": schedule.MAX_SLOTS}

    @app.post("/api/daily")
    def add_daily(body: NewDaily):
        d = watcher.daily.add(body.game, daily_settings(body.n, body.at, body.times, body.platforms), body.now)
        return present_daily(db, presenter, d)

    @app.patch("/api/daily/{daily_id}")
    def toggle_daily(daily_id: int, body: EnabledPatch):
        if db.get_daily(daily_id) is None:
            raise HTTPException(404, "No such daily pick")
        d = db.update_daily(daily_id, enabled=int(body.enabled))
        watcher.daily.changed()
        return present_daily(db, presenter, d)

    @app.post("/api/daily/{daily_id}/run")
    def run_daily(daily_id: int):
        d = db.get_daily(daily_id)
        if d is None:
            raise HTTPException(404, "No such daily pick")
        return {"new": watcher.daily.run(d)}

    @app.get("/api/campaigns")
    def list_campaigns():
        return {"campaigns": campaigns.list(), "presets": [p.key for p in WATCH_PRESETS]}

    @app.post("/api/campaigns")
    def add_campaign(body: CampaignBody):
        return campaigns.save(None, {**body.model_dump(), "active": int(body.active)})

    @app.put("/api/campaigns/{campaign_id}")
    def save_campaign(campaign_id: int, body: CampaignBody):
        return campaigns.save(campaign_id, {**body.model_dump(), "active": int(body.active)})

    @app.delete("/api/campaigns/{campaign_id}")
    def delete_campaign(campaign_id: int):
        if not campaigns.delete(campaign_id):
            raise HTTPException(404, "No such campaign")
        return {"ok": True}

    @app.post("/api/campaigns/{campaign_id}/clip")
    def clip_campaign(campaign_id: int):
        return campaigns.clip(campaign_id)

    @app.post("/api/campaigns/{campaign_id}/posts")
    def add_campaign_post(campaign_id: int, body: CampaignPost):
        return campaigns.add_post(campaign_id, body.clipper, body.url)

    @app.delete("/api/campaigns/{campaign_id}/posts/{post_id}")
    def delete_campaign_post(campaign_id: int, post_id: int):
        if not campaigns.remove_post(campaign_id, post_id):
            raise HTTPException(404, "No such post")
        return {"ok": True}

    @app.post("/api/campaigns/{campaign_id}/refresh")
    async def refresh_campaign(campaign_id: int):
        return await run_in_threadpool(campaigns.refresh, campaign_id)

    @app.delete("/api/daily/{daily_id}")
    def delete_daily(daily_id: int):
        if not db.delete_daily(daily_id):
            raise HTTPException(404, "No such daily pick")
        watcher.daily.changed()
        return {"ok": True}

    @app.post("/api/jobs")
    def start_job(body: api_jobs.NewJob, request: Request):
        from_this_computer(request, "error.jobs_here_only")
        payload = api_jobs.payload_of(body)
        chat = chats.create()
        runner.submit(chat["id"], "generate", payload)
        card = next(m for m in db.list_messages(chat["id"]) if m["kind"] in ("progress", "error"))
        return api_jobs.view(db, presenter, card)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int, request: Request):
        from_this_computer(request, "error.jobs_here_only")
        card = db.get_message(job_id)
        if card is None or card["kind"] not in ("progress", "error") or "job" not in (card.get("data") or {}):
            raise HTTPException(404, "No such job")
        return api_jobs.view(db, presenter, card)

    @app.get("/api/events")
    async def events(request: Request):
        """One stream per browser (the windows share it): every chat's events, tagged with the chat id. It starts
        with "hello", so a window that reconnects knows it may have missed something and reloads."""
        q = hub.subscribe()

        async def stream():
            try:
                hello = {"type": "hello", "chat_id": None, "status": runner.status(), "build": build}
                yield f"data: {json.dumps(hello, ensure_ascii=False)}\n\n"
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                hub.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/media/{chat_id}/assets/{asset_id}")
    def asset_media(chat_id: int, asset_id: AssetId):
        target = chats.asset_file(chat_id, asset_id)
        if target is None:
            raise HTTPException(404, "No such file")
        return FileResponse(target)

    @app.get("/media/{chat_id}/base/{number}")
    async def base_preview_media(chat_id: int, number: int):
        target = await run_in_threadpool(chats.base_preview_file, chat_id, number)
        if target is None:
            raise HTTPException(404, "No such preview")
        return FileResponse(target, media_type="video/mp4")

    @app.get("/media/{chat_id}/previews/{name}")
    def audio_preview_media(chat_id: int, name: str):
        target = media.resolve_preview(chat_id, name)
        if target is None:
            raise HTTPException(404, "No such preview")
        return FileResponse(target, media_type="audio/mp4")

    @app.get("/media/{chat_id}/{name}")
    def clip_media(chat_id: int, name: str):
        target = media.resolve(chat_id, name)
        if target is None:
            raise HTTPException(404, "No such file")
        return FileResponse(target)

    return app

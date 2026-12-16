"""Web and chat orchestration for narrated promos: plan defaults, safe chat-scoped asset resolution,
LLM-assisted chat promo editing, music BPM/chorus analysis and mobile webpage capture."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .. import capture, music, promo, safety
from ..editing.assets import Asset, AssetIndex, AssetKind, AssetService
from ..storage import Storage
from ..tools import ClippyError, safe_name
from .kit import StyleKit

PROMO_EDITOR_PROMPT = """You are the narrated promo director inside "Clippy".
You build or update a JSON narrated promo plan (`PromoPlan`) from the user's message and the chat's attached assets.
Return ONLY JSON: {"reply": "<1-2 concise sentences in the user's language>", "plan": {<full valid PromoPlan JSON>}, "render": true|false}.

Rules:
- Reference files ONLY by `asset:<id>` (from AVAILABLE ASSETS), `capture:<name>` (from AVAILABLE CAPTURES), or `kit:logo`.
  Never invent file paths or ids.
- Keep existing fields from CURRENT PLAN unless the user asks to change them.
- Voice takes go in `voice.takes` (list of `asset:<id>` audio files). Voice presets: "clean" (natural clear speech),
  "studio" (warmer close-mic studio voice, optional `isolate_vocals: true`), "voice" (podcast), "natural" (raw).
- Music goes in `music` (`asset`: `asset:<id>`, `instrumental`: true to strip vocals or false for full song with
  `voice_carve_db: -4.0`, `start`: "chorus" or seconds, `lufs`: -14.0 typical or -15.5 for full vocal track,
  `duck`: {"threshold": 0.05, "ratio": 3.0}).
- Platforms: subset of ["tiktok", "instagram", "youtube"].
- Each scene in `scenes` has `id`, `say` (spoken script line, or "" with `duration` for a silent closing card),
  `pad_before`, `pad_after`, `visual` (`type`: "footage"|"device"|"still"|"solid"|"app_mockup"|"safari_flow"|"closing_card"),
  optional `panels`, `step_badge`, `step_headers`, `wipe_in`, `overlay`, `events` (`on_word`, `do`: tap/confetti/like/success),
  `camera` (`zoom` <= 1.18, `ramp`: 0.9), `suppress_captions`.
- Set `captions.renderer` to "pil", `captions.band` to "above_device", `captions.max_chars` to 16, `validate_output` to true.
- Set `render` to true when the user asks to create, generate, render or update the promo video; set false only when
  they explicitly ask to just draft or save the plan without rendering."""

LUFS_RE = re.compile(r"(-\d{1,2}(?:[.,]\d+)?)\s*lufs", re.I)
BPM_RE = re.compile(r"(\d{2,3}(?:[.,]\d+)?)\s*bpm", re.I)
PRESET_PATTERNS = (
    ("studio", re.compile(r"\b(st[úu]di[óo]\w*|studio|m[ée]lyebb)\b", re.I)),
    ("clean", re.compile(r"\b(clean|term[ée]szetes|tiszta)\b", re.I)),
    ("voice", re.compile(r"\b(podcast|voice)\b", re.I)),
    ("natural", re.compile(r"\b(natural|nyers|raw)\b", re.I)),
)
PLATFORM_PATTERNS = {
    "tiktok": re.compile(r"\btik ?tok\w*\b", re.I),
    "instagram": re.compile(r"\b(insta\w*|reels?)\b", re.I),
    "youtube": re.compile(r"\b(you ?tube\w*|shorts?)\b", re.I),
}
FULL_SONG_RE = re.compile(r"\b(teljes dal|énekes|enekes|with vocals|full song|eredeti dal)\b", re.I)
INSTRUMENTAL_RE = re.compile(r"\b(ének nélkül|enek nelkul|instrument\w*|karaoke|no vocals|alapzene)\b", re.I)
LOUDER_MUSIC_RE = re.compile(r"\b(hangosabb\w* (?:a )?zen|louder music|boost music)\b", re.I)
QUIETER_MUSIC_RE = re.compile(r"\b(halkabb\w* (?:a )?zen|quieter music|lower music)\b", re.I)


def _split_audio_assets(assets: list[Asset]) -> tuple[list[Asset], Asset | None]:
    audios = [a for a in assets if a.kind == AssetKind.AUDIO]
    if not audios:
        return [], None
    music_cand = next((a for a in sorted(audios, key=lambda x: -(x.duration or 0.0))
                       if (a.duration or 0.0) >= 35.0 or any(k in a.name.lower() for k in ("music", "song", "zene", "beat", "dal", "track"))), None)
    takes_list = [a for a in audios if music_cand is None or a.id != music_cand.id]
    if not takes_list and music_cand is not None:
        return [music_cand], None
    return takes_list, music_cand


def default_plan(chat: dict, assets: list[Asset], storage: Storage) -> dict[str, Any]:
    """Builds a valid starting `PromoPlan` dictionary from the chat's uploaded assets and Brand Kit."""
    takes_list, music_asset = _split_audio_assets(assets)
    videos = [a for a in assets if a.kind == AssetKind.VIDEO]
    images = [a for a in assets if a.kind == AssetKind.IMAGE]
    kit_data = StyleKit(storage).present()
    title = str(chat.get("title") or "Promo").strip()
    if title.lower() in ("new clip", "new chat", ""):
        title = "Narrated Promo"

    brand_style: dict[str, Any] = {
        "ink": [21, 19, 19],
        "accent": [242, 193, 78],
        "paper": [243, 237, 226],
        "white": [255, 255, 255],
        "danger": [214, 18, 44],
        "progress_bar": True,
        "vignette": True,
    }
    if kit_data.get("logo"):
        brand_style["logo_path"] = "kit:logo"

    footage: dict[str, Any] | None = None
    if videos:
        clips = [{"asset": f"asset:{v.id}", "start": 0.0, "duration": round(min(4.0, max(0.6, float(v.duration or 2.0))), 2),
                  "cx": 0.5, "zoom": 1.0} for v in videos[:8]]
        footage = {"bpm": "auto", "outer": clips, "inner": clips[:4]}

    scenes: list[dict[str, Any]] = [
        {
            "id": "hook",
            "say": "Imagine getting this notification today.",
            "pad_before": 0.12,
            "pad_after": 0.35,
            "suppress_captions": True,
            "visual": {"type": "footage" if videos else ("still" if images else "solid"),
                       "asset": f"asset:{images[0].id}" if (not videos and images) else "",
                       "darken": 0.28},
            "overlay": {"type": "notification", "title": title[:32], "text": "Tap to see how to enter!", "delay": 0.2},
            "panels": [{"top_lines": [title.upper()[:22]], "bottom_lines": ["WATCH THIS!"],
                        "top_size": 124, "bottom_size": 134, "at": 0.0}],
        },
        {
            "id": "main",
            "say": "Follow the steps on screen and you are in.",
            "pad_before": 0.14,
            "pad_after": 0.45,
            "wipe_in": True,
            "step_badge": "1",
            "step_headers": [{"label": "HOW IT WORKS", "at": 0.0}],
            "visual": {
                "type": "still" if images else ("footage" if videos else "solid"),
                "asset": f"asset:{images[0].id}" if images else "",
                "backdrop": "blurred_footage" if videos else "none",
                "darken": 0.45,
            },
        },
        {
            "id": "closing",
            "say": "",
            "duration": 3.0,
            "suppress_captions": True,
            "visual": {
                "type": "closing_card",
                "closing": {
                    "headline_lines": [title.upper()[:24]],
                    "url_text": "LINK IN BIO",
                    "cta_panel": "ENTER TODAY",
                    "legal_lines": [],
                },
            },
        },
    ]

    plan: dict[str, Any] = {
        "fps": 50,
        "crf": 14,
        "preset": "medium",
        "validate_output": True,
        "brand": "default",
        "brand_style": brand_style,
        "title": title,
        "description": "",
        "hashtags": [],
        "platforms": ["youtube"],
        "voice": {
            "takes": [f"asset:{a.id}" for a in takes_list] if takes_list else [],
            "preset": "clean",
            "target_lufs": -16.0,
            "max_pause": 0.20,
            "match_tone": True,
            "isolate_vocals": False,
        },
        "captions": {
            "renderer": "pil",
            "band": "above_device",
            "y": 330,
            "max_chars": 16,
            "gap": 0.4,
            "max_hold": 0.35,
            "size": 58,
        },
        "scenes": scenes,
    }
    if footage is not None:
        plan["footage"] = footage
    if music_asset is not None:
        plan["music"] = {
            "asset": f"asset:{music_asset.id}",
            "instrumental": True,
            "start": "chorus",
            "lufs": -14.0,
            "duck": {"threshold": 0.05, "ratio": 3.0},
            "voice_carve_db": 0.0,
            "credit": Path(music_asset.name).stem,
            "fade_out": 1.5,
            "limiter": 0.78,
        }
    return plan


def _resolve_ref(raw: str, chat_id: int, index: AssetIndex, storage: Storage, *,
                 allow_capture: bool = False, allow_kit: bool = False) -> str:
    val = str(raw or "").strip()
    if not val:
        return ""
    if val.startswith("asset:"):
        aid = val.split(":", 1)[1].strip()
        asset = index.find(aid)
        if asset is None or not asset.path.is_file():
            raise ClippyError(key="edit.no_asset", asset=aid)
        return str(asset.path)
    if allow_kit and val == "kit:logo":
        kit = StyleKit(storage)
        logo = kit.load().get("logo")
        asset = kit.files.index(0).find(logo["asset"]) if isinstance(logo, dict) and logo.get("asset") else None
        return str(asset.path) if asset is not None and asset.path.is_file() else ""
    if allow_capture and val.startswith("capture:"):
        slug = safe_name(val.split(":", 1)[1].strip())
        root = storage.chat_captures(chat_id).resolve()
        target = (root / slug).resolve()
        if target.parent != root or not target.exists():
            raise ClippyError(key="edit.no_asset", asset=val)
        return str(target)
    by_name = next((a for a in index.assets.values() if a.name == val or Path(a.name).stem == val), None)
    if by_name is not None and by_name.path.is_file():
        return str(by_name.path)
    candidate = Path(val)
    if candidate.is_absolute() and candidate.is_file():
        resolved = candidate.resolve()
        allowed_roots = (
            storage.chat_assets(chat_id).resolve(),
            storage.chat_captures(chat_id).resolve(),
            storage.chat_clips(chat_id).resolve(),
            storage.web.resolve(),
        )
        if any(resolved == root or root in resolved.parents for root in allowed_roots):
            return str(resolved)
    raise ClippyError(key="edit.no_asset", asset=val)


def resolve_plan_assets(raw_plan: dict[str, Any], chat_id: int, assets: AssetService, storage: Storage) -> promo.PromoPlan:
    """Resolves chat-scoped asset/capture/kit references into concrete paths and validates a `PromoPlan`."""
    safety.require_safe_promo_plan(raw_plan)
    data = json.loads(json.dumps(raw_plan))
    index = assets.index(chat_id)

    voice = data.get("voice") or {}
    raw_takes = [t for t in (voice.get("takes") or []) if str(t).strip()]
    if not raw_takes:
        auto_takes, _ = _split_audio_assets(list(index.assets.values()))
        raw_takes = [f"asset:{a.id}" for a in auto_takes]
    if not raw_takes:
        raise ClippyError(key="promo.no_takes")
    voice["takes"] = [_resolve_ref(t, chat_id, index, storage) for t in raw_takes]
    if voice.get("words_cache"):
        voice["words_cache"] = _resolve_ref(voice["words_cache"], chat_id, index, storage)
    data["voice"] = voice

    if data.get("music") and data["music"].get("asset"):
        data["music"]["asset"] = _resolve_ref(data["music"]["asset"], chat_id, index, storage)
    elif data.get("music") and not data["music"].get("asset"):
        data["music"] = None

    if data.get("brand_style"):
        bs = data["brand_style"]
        if bs.get("logo_path"):
            bs["logo_path"] = _resolve_ref(bs["logo_path"], chat_id, index, storage, allow_kit=True)
        if bs.get("font_path"):
            bs["font_path"] = _resolve_ref(bs["font_path"], chat_id, index, storage, allow_kit=True)
        if bs.get("ui_font_path"):
            bs["ui_font_path"] = _resolve_ref(bs["ui_font_path"], chat_id, index, storage, allow_kit=True)

    if data.get("footage"):
        for group in ("outer", "inner"):
            resolved_clips = []
            for clip in data["footage"].get(group) or []:
                if clip.get("asset"):
                    clip["asset"] = _resolve_ref(clip["asset"], chat_id, index, storage)
                    resolved_clips.append(clip)
            data["footage"][group] = resolved_clips
        if not data["footage"].get("outer") and not data["footage"].get("inner"):
            data["footage"] = None

    if data.get("cover") and data["cover"].get("asset"):
        data["cover"]["asset"] = _resolve_ref(data["cover"]["asset"], chat_id, index, storage)
    elif data.get("cover"):
        data["cover"] = None

    for scene in data.get("scenes") or []:
        if scene.get("takes"):
            for sl in scene["takes"]:
                if sl.get("take"):
                    sl["take"] = _resolve_ref(sl["take"], chat_id, index, storage)
        if scene.get("overlay") and scene["overlay"].get("image"):
            scene["overlay"]["image"] = _resolve_ref(scene["overlay"]["image"], chat_id, index, storage)
        vis = scene.get("visual") or {}
        if vis.get("asset"):
            vis["asset"] = _resolve_ref(vis["asset"], chat_id, index, storage)
        if vis.get("capture"):
            vis["capture"] = _resolve_ref(vis["capture"], chat_id, index, storage, allow_capture=True)
        if vis.get("overlays"):
            vis["overlays"] = [_resolve_ref(p, chat_id, index, storage) for p in vis["overlays"]]
        if vis.get("entry_still"):
            vis["entry_still"] = _resolve_ref(vis["entry_still"], chat_id, index, storage)
        if vis.get("status_dark"):
            vis["status_dark"] = _resolve_ref(vis["status_dark"], chat_id, index, storage)
        if vis.get("status_light"):
            vis["status_light"] = _resolve_ref(vis["status_light"], chat_id, index, storage)
        for sub in vis.get("sub_apps") or []:
            if sub.get("overlays"):
                sub["overlays"] = [_resolve_ref(p, chat_id, index, storage) for p in sub["overlays"]]
        for st in vis.get("safari_steps") or []:
            if st.get("frames"):
                st["frames"] = [_resolve_ref(p, chat_id, index, storage) for p in st["frames"]]

    try:
        return promo.PromoPlan.model_validate(data)
    except Exception as exc:
        raise ClippyError(key="error.plain", error=f"Invalid promo plan: {exc}") from exc


def apply_quick_edits(plan: dict[str, Any], message: str, assets: list[Asset],
                      attached_ids: tuple[str, ...] = ()) -> dict[str, Any]:
    """Deterministic adjustments from natural language when the LLM is unavailable or omits obvious toggles."""
    out = json.loads(json.dumps(plan))
    text = message or ""
    voice = out.setdefault("voice", {"takes": [], "preset": "clean", "target_lufs": -16.0})

    for preset, pat in PRESET_PATTERNS:
        if pat.search(text):
            voice["preset"] = preset
            if preset == "studio":
                voice["isolate_vocals"] = True
            break

    attached_set = set(attached_ids)
    newly_attached = [a for a in assets if a.id in attached_set] if attached_set else []
    new_audios = [a for a in newly_attached if a.kind == AssetKind.AUDIO]
    new_videos = [a for a in newly_attached if a.kind == AssetKind.VIDEO]
    if new_audios:
        new_takes, new_music = _split_audio_assets(new_audios)
        if new_music is not None:
            m = out.get("music") or {"instrumental": True, "start": "chorus", "lufs": -14.0,
                                     "duck": {"threshold": 0.05, "ratio": 3.0}, "fade_out": 1.5, "limiter": 0.78}
            m["asset"] = f"asset:{new_music.id}"
            m["credit"] = Path(new_music.name).stem
            out["music"] = m
        if new_takes:
            existing = list(voice.get("takes") or [])
            for a in new_takes:
                ref = f"asset:{a.id}"
                if ref not in existing:
                    existing.append(ref)
            voice["takes"] = existing
    if new_videos:
        fg = out.get("footage") or {"bpm": "auto", "outer": [], "inner": []}
        for v in new_videos:
            clip = {"asset": f"asset:{v.id}", "start": 0.0,
                    "duration": round(min(4.0, max(0.6, float(v.duration or 2.0))), 2), "cx": 0.5, "zoom": 1.0}
            fg.setdefault("outer", []).append(clip)
            fg.setdefault("inner", []).append(clip)
        out["footage"] = fg

    plats = [p for p, pat in PLATFORM_PATTERNS.items() if pat.search(text)]
    if plats:
        out["platforms"] = plats

    if out.get("music"):
        m = out["music"]
        if FULL_SONG_RE.search(text):
            m["instrumental"] = False
            m["voice_carve_db"] = -4.0
        elif INSTRUMENTAL_RE.search(text):
            m["instrumental"] = True
            m["voice_carve_db"] = 0.0
        lufs_m = LUFS_RE.search(text)
        if lufs_m:
            m["lufs"] = max(-30.0, min(-6.0, float(lufs_m.group(1).replace(",", "."))))
        elif LOUDER_MUSIC_RE.search(text):
            m["lufs"] = min(-10.0, round(float(m.get("lufs", -14.0)) + 2.0, 1))
        elif QUIETER_MUSIC_RE.search(text):
            m["lufs"] = max(-26.0, round(float(m.get("lufs", -14.0)) - 2.0, 1))

    bpm_m = BPM_RE.search(text)
    if bpm_m and out.get("footage"):
        out["footage"]["bpm"] = max(60.0, min(200.0, float(bpm_m.group(1).replace(",", "."))))
    return out


def plan_promo_via_chat(llm, current_plan: dict[str, Any] | None, chat: dict, request: str, assets: list[Asset],
                        storage: Storage, attached_ids: tuple[str, ...] = ()) -> tuple[dict[str, Any], str, bool]:
    """Uses the LLM (with deterministic fallback) to create or update a chat's narrated promo plan."""
    safety.require_safe_text(request)
    base = current_plan if isinstance(current_plan, dict) and current_plan.get("scenes") else default_plan(chat, assets, storage)
    captures = list_chat_captures(chat["id"], storage)
    asset_lines = [
        f"- asset:{a.id} | {a.kind.value} | {a.name}" + (f" | {a.duration:.1f}s" if a.duration else "")
        for a in assets
    ] or ["- none"]
    capture_lines = [f"- capture:{c['name']} | {c['url']} | {c['frame_count']} frames" for c in captures] or ["- none"]
    prompt = (
        f"CURRENT PLAN:\n{json.dumps(base, ensure_ascii=False)}\n\n"
        "AVAILABLE ASSETS:\n" + "\n".join(asset_lines) + "\n\n"
        "AVAILABLE CAPTURES:\n" + "\n".join(capture_lines) + "\n\n"
        f"NEWLY ATTACHED IDS: {', '.join(f'asset:{i}' for i in attached_ids) or 'none'}\n\n"
        f"USER REQUEST:\n{request}"
    )
    updated = base
    reply = ""
    should_render = True
    if llm is not None and getattr(llm, "backend", "none") != "none":
        try:
            out = llm.chat_json(PROMO_EDITOR_PROMPT, prompt, think=False)
            if isinstance(out, dict) and isinstance(out.get("plan"), dict) and out["plan"].get("scenes"):
                candidate = out["plan"]
                promo.PromoPlan.model_validate(candidate)
                updated = candidate
                reply = str(out.get("reply") or "").strip()
                if "render" in out:
                    should_render = bool(out["render"])
        except Exception:
            pass
    updated = apply_quick_edits(updated, request, assets, attached_ids)
    try:
        promo.PromoPlan.model_validate(updated)
    except Exception:
        updated = apply_quick_edits(base, request, assets, attached_ids)
    safety.require_safe_promo_plan(updated)
    return updated, reply, should_render


def analyze_chat_music(chat_id: int, asset_id: str, assets: AssetService) -> dict[str, Any]:
    """Detects BPM and bar-aligned chorus spans for an uploaded audio/video asset in the chat."""
    asset = assets.index(chat_id).require(asset_id, AssetKind.AUDIO, AssetKind.VIDEO)
    an = music.analyze_track(asset.path)
    return {
        "asset": f"asset:{asset.id}",
        "name": asset.name,
        "bpm": an.bpm,
        "duration": an.duration,
        "bar_sec": round(240.0 / max(40.0, float(an.bpm)), 4),
        "choruses": [{"start": c.start, "end": c.end, "rms_db": c.rms_db,
                      "start_bar": c.start_bar, "end_bar": c.end_bar} for c in an.choruses[:4]],
    }


def list_chat_captures(chat_id: int, storage: Storage) -> list[dict[str, Any]]:
    root = storage.chat_captures(chat_id)
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest_path = folder / "capture.json"
        if not manifest_path.is_file():
            continue
        try:
            m = capture.CaptureManifest.load(manifest_path)
            out.append({"name": folder.name, "ref": f"capture:{folder.name}", "url": m.url,
                        "frame_count": len(m.frames), "targets": m.targets, "version": m.version})
        except Exception:
            continue
    return out


def capture_chat_webpage(chat_id: int, url: str, storage: Storage, *, name: str = "", fixed_time: str | None = None,
                         selectors: dict[str, str] | None = None, allow_local: bool = False) -> dict[str, Any]:
    """Captures a live mobile webpage (440x810 @ 2.5x) into the chat's captures directory."""
    if not capture.available():
        raise ClippyError(key="error.capture_extra")
    slug = safe_name(name or re.sub(r"^https?://", "", url).split("/")[0] or "page")[:40]
    out_dir = storage.chat_captures(chat_id) / slug
    steps = [{"do": "mark", "name": str(k), "selector": str(v)} for k, v in (selectors or {}).items() if k and v]
    manifest = capture.capture_page(
        url, out_dir, steps=steps, fixed_time=fixed_time, allow_local=allow_local,
    )
    return {"name": slug, "ref": f"capture:{slug}", "url": manifest.url, "frame_count": len(manifest.frames),
            "targets": manifest.targets, "version": manifest.version}

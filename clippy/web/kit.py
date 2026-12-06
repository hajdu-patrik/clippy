"""The saved style kit: caption look, a logo, an intro and an outro that every new clip gets by itself. The kit's
files live in data/web/kit; a chat that uses them gets its own copies, so changing the kit later never breaks an
older clip."""

from __future__ import annotations

import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

from PIL import ImageFont

from ..captions import CAPTION_POSITIONS, CAPTION_SIZES, COLORS, PLAY_H, PLAY_W, CaptionStyle
from ..captions import caption_position as clamp_position
from ..captions import caption_size as clamp_size
from ..editing.assets import Asset, AssetKind, AssetService
from ..editing.operations.placement import POSITIONS as ANCHORS
from ..editing.operations.structure import SetIntro, SetOutro
from ..editing.operations.visual import AddOverlay
from ..editing.timeline import HIGHLIGHTS, CaptionLayer
from ..render import usable_fonts
from ..tools import ClippyError, atomic_write_text, write_json

POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
AUTO_FONT = "Arial Black"
PLAIN_STYLES = ("Regular", "Bold", "Italic", "Bold Italic")
MOVING = (AssetKind.VIDEO, AssetKind.IMAGE)
SLOTS = {"logo": (AssetKind.IMAGE,), "intro": MOVING, "outro": MOVING}
INTRO_IMAGE_SECONDS = 1.5
LOGO_WIDTHS = (0.08, 0.4)
LOGO_OPACITIES = (0.2, 1.0)
DEFAULT = {"font": "", "highlight": "", "uppercase": None, "caption_size": None, "caption_position": None,
           "position": "top-right", "width": 0.22, "opacity": 1.0, "logo": None, "intro": None, "outro": None}


@lru_cache(maxsize=64)
def _face(path: str, _stamp: int) -> tuple[str, float] | None:
    """The family name of a font file and the share of a caption size that its letters really take (the renderer sizes
    a caption by the font's whole line height, not by its em)."""
    try:
        font = ImageFont.truetype(path, 1000)
        ascent, descent = font.getmetrics()
        family, style = font.getname()
        name = family if style in PLAIN_STYLES else f"{family} {style}"
        return name, round(1000 / (ascent + descent), 3)
    except (OSError, ZeroDivisionError):
        return None


def fonts() -> list[dict]:
    """The fonts the renderer can really use on this system: its own, then the ones in the user's fonts folder."""
    found: dict[str, float] = {}
    for path in usable_fonts():
        if face := _face(str(path), path.stat().st_mtime_ns):
            found.setdefault(face[0], face[1])
    return [{"name": name, "em": em} for name, em in found.items()]


def _between(value, bounds: tuple[float, float], default: float) -> float:
    try:
        return max(bounds[0], min(bounds[1], float(value)))
    except (TypeError, ValueError):
        return default


def _hex(ass: str) -> str:
    blue, green, red = ass[-6:-4], ass[-4:-2], ass[-2:]
    return f"#{red}{green}{blue}".lower()


class KitAssets(AssetService):
    def folder(self, chat_id: int) -> Path:
        path = self.storage.web / "kit"
        path.mkdir(parents=True, exist_ok=True)
        return path


class StyleKit:
    def __init__(self, storage):
        self.storage = storage
        self.files = KitAssets(storage)
        self.path = self.files.folder(0) / "kit.json"

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        return {**DEFAULT, **{k: v for k, v in data.items() if k in DEFAULT}} if isinstance(data, dict) else dict(DEFAULT)

    def save(self, font: str = "", highlight: str = "", uppercase: bool | None = None,
             caption_size: int | None = None, caption_position: float | None = None, position: str = "top-right",
             width: float = 0.22, opacity: float = 1.0) -> dict:
        kit = self.load()
        kit.update(font=font if font in {f["name"] for f in fonts()} else "",
                   highlight=highlight if highlight in HIGHLIGHTS else "",
                   uppercase=uppercase if isinstance(uppercase, bool) else None,
                   caption_size=clamp_size(caption_size), caption_position=clamp_position(caption_position),
                   position=position if position in POSITIONS else "top-right",
                   width=_between(width, LOGO_WIDTHS, DEFAULT["width"]),
                   opacity=_between(opacity, LOGO_OPACITIES, DEFAULT["opacity"]))
        write_json(self.path, kit)
        return kit

    def put(self, slot: str, name: str, stream: BinaryIO) -> dict:
        asset = self.files.add(0, name, stream)
        if asset.kind not in SLOTS[slot]:
            self.files.remove(0, asset.id)
            raise ClippyError(key="error.kit_kind", slot=slot)
        kit = self.load()
        if kit.get(slot):
            self.files.remove(0, kit[slot]["asset"])
        kit[slot] = {"asset": asset.id, "name": asset.name}
        write_json(self.path, kit)
        return kit

    def remove(self, slot: str) -> dict:
        kit = self.load()
        if kit.get(slot):
            self.files.remove(0, kit[slot]["asset"])
            kit[slot] = None
            write_json(self.path, kit)
        return kit

    def render_options(self) -> dict:
        """The caption look for new clips (only what the kit sets)."""
        kit = self.load()
        out = {k: kit[k] for k in ("font", "highlight", "caption_size", "caption_position") if kit.get(k)}
        if isinstance(kit.get("uppercase"), bool):
            out["uppercase"] = kit["uppercase"]
        return out

    def _copy_into(self, chat_id: int, asset_id: str) -> Asset | None:
        asset = self.files.index(0).find(asset_id)
        if asset is None or not asset.path.is_file():
            return None
        folder = self.storage.chat_assets(chat_id)
        target = folder / asset.path.name
        if not target.is_file():
            shutil.copyfile(asset.path, target)
        copy = asset.model_copy(update={"path": target})
        atomic_write_text(folder / f"{asset.id}.json", copy.model_dump_json())
        return copy

    def operations(self, chat_id: int) -> list:
        """The edits that put the kit's logo, intro and outro on a clip of this chat (none when the kit has none).
        An intro image stays only briefly: a slow start loses viewers."""
        kit, ops = self.load(), []
        if kit.get("logo") and (logo := self._copy_into(chat_id, kit["logo"]["asset"])):
            ops.append(AddOverlay(asset=logo.id, position=kit["position"], width=kit["width"], opacity=kit["opacity"]))
        if kit.get("intro") and (intro := self._copy_into(chat_id, kit["intro"]["asset"])):
            still = intro.kind == AssetKind.IMAGE
            ops.append(SetIntro(asset=intro.id, duration=INTRO_IMAGE_SECONDS if still else None))
        if kit.get("outro") and (outro := self._copy_into(chat_id, kit["outro"]["asset"])):
            ops.append(SetOutro(asset=outro.id))
        return ops

    def asset_path(self, slot: str) -> Path | None:
        if slot not in SLOTS:
            return None
        entry = self.load().get(slot)
        if not entry or not entry.get("asset"):
            return None
        asset = self.files.index(0).find(entry["asset"])
        return asset.path if asset is not None and asset.path.is_file() else None

    def present(self) -> dict:
        kit = self.load()
        logo_url = f"/api/kit/asset/logo?v={kit['logo']['asset']}" if kit.get("logo") else None
        available = fonts()
        names = [f["name"] for f in available]
        return {**kit, "logo_url": logo_url, "fonts": available,
                "auto_font": AUTO_FONT if AUTO_FONT in names or not names else names[0],
                "highlights": list(HIGHLIGHTS), "colors": {name: _hex(COLORS[name]) for name in HIGHLIGHTS},
                "positions": list(POSITIONS), "anchors": {name: ANCHORS[name] for name in POSITIONS},
                "limits": {"caption_size": [*CAPTION_SIZES, CaptionStyle.size],
                           "caption_position": [*CAPTION_POSITIONS, CaptionLayer.model_fields["position"].default],
                           "width": [*LOGO_WIDTHS, DEFAULT["width"]], "opacity": [*LOGO_OPACITIES, DEFAULT["opacity"]]},
                "frame": [PLAY_W, PLAY_H]}

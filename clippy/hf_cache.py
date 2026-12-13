"""The models in the local Hugging Face cache, read from its folder names and file sizes alone."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

PREFIX = "models--"
MAX_MODELS = 500


def cache_dir(env: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub."""
    env = os.environ if env is None else env
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"]).expanduser()
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]).expanduser() / "hub"
    return (home or Path.home()) / ".cache" / "huggingface" / "hub"


def repo_name(folder: str) -> str:
    """`models--org--name` is the model `org/name`; a folder of a plain name has no organisation."""
    body = folder[len(PREFIX):]
    org, sep, name = body.partition("--")
    return f"{org}/{name}" if sep and org and name else body


def _folder_bytes(folder: Path) -> int:
    """The bytes a model takes: its blobs (every file once), or what the snapshots hold when there are none."""
    total = 0
    for sub in ("blobs", "snapshots"):
        try:
            for root, _dirs, files in os.walk(folder / sub):
                for name in files:
                    try:
                        total += (Path(root) / name).stat().st_size
                    except OSError:
                        continue
        except OSError:
            continue
        if total:
            break
    return total


def scan(directory: Path | None = None) -> tuple[bool, list[dict]]:
    """(whether the cache folder exists, its models by name as {name, bytes}); an unreadable folder is an empty one."""
    directory = directory or cache_dir()
    try:
        entries = sorted(os.scandir(directory), key=lambda e: e.name.lower())
    except OSError:
        return False, []
    models = [{"name": repo_name(e.name), "bytes": _folder_bytes(Path(e.path))}
              for e in entries if e.name.startswith(PREFIX) and len(e.name) > len(PREFIX) and e.is_dir()]
    return True, models[:MAX_MODELS]

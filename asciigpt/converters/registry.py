"""Converter registry: builds and caches converters from configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import config_hash, get_logger
from .asciinet import AsciiNetConverter
from .base import Converter
from .classic import ClassicConverter
from .grainrad import GrainradConverter
from .lineart import LineArtConverter

log = get_logger("converters")

TYPES: dict[str, type[Converter]] = {
    "asciinet": AsciiNetConverter,
    "classic": ClassicConverter,
    "grainrad": GrainradConverter,
    "lineart": LineArtConverter,
}

_CACHE: dict[str, Converter] = {}


def get_converter(name: str, config: dict[str, Any], repo_root: str | Path) -> Converter:
    repo_root = Path(repo_root)
    type_name = config.get("type")
    if type_name not in TYPES:
        raise ValueError(f"converter {name!r} has unknown type {type_name!r}; known: {sorted(TYPES)}")
    key = f"{name}:{type_name}:{config_hash(config)}:{repo_root}"
    if key not in _CACHE:
        _CACHE[key] = TYPES[type_name](name=name, config=config, repo_root=repo_root)
    return _CACHE[key]


def available_converters(config, repo_root: str | Path) -> list[dict[str, Any]]:
    rows = []
    for name in config.converters():
        cfg = config.converter(name)
        try:
            converter = get_converter(name, cfg, repo_root)
            rows.append({**converter.describe(), "checkpoint": cfg.get("checkpoint")})
        except Exception as exc:  # configuration errors should be visible, not fatal
            rows.append({"name": name, "type": cfg.get("type"), "available": False, "reason": f"{type(exc).__name__}: {exc}"})
    return rows

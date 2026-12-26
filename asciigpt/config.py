"""Configuration loading: defaults, YAML merge, per-converter sections.

Every converter and every category is configured independently (see
``configs/pipeline.yaml``). Unknown keys are preserved so converter
implementations can carry their own parameters.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .utils import config_hash

DEFAULTS: dict[str, Any] = {
    "paths": {
        "sources": "data/sources",
        "human_lineart": "data/human_lineart",
        "checkpoints": "data/checkpoints",
        "staging": "data/staging",
        "dataset": "data/dataset",
        "reports": "data/reports",
        "state": "data/state",
    },
    "category_defaults": {
        "converter": None,
        "caption_provider": "auto",
        "crop": "none",
        "cols": 100,
        "rows": None,
        "cell_aspect": 2.0,
        "rendering_mode": "classic_ascii",
    },
    "categories": {},
    "converters": {},
    "captions": {
        "provider": "auto",
        "min_words": 6,
        "max_words": 90,
        "require_subject": True,
        "allow_vlm": True,
        "vlm": {
            "model": "Salesforce/blip-image-captioning-base",
            "device": "cpu",
            "prompt": "a photograph of",
            "max_new_tokens": 40,
            "cache_dir": None,
        },
    },
    "quality": {
        "min_score": 0.5,
        "min_caption_words": 6,
        "require_caption": True,
        "require_license": True,
        "allowed_licenses": [
            "public_domain",
            "cc0",
            "cc_by_4_0",
            "cc_by_sa_4_0",
            "cc_by_nc_sa_4_0",
            "agpl_3_0",
            "project_authored",
            "user_owned",
            "research_only",
        ],
        "max_width": 200,
        "dim_tolerance": 2,
        "near_duplicate_hamming": 6,
        "min_ink_ratio": 0.02,
        "max_ink_ratio": 0.95,
        "max_blank_line_ratio": 0.5,
        "min_rows": 4,
        "min_tone_correlation": 0.35,
        "composite_weights": {
            "tone": 0.30,
            "structure": 0.25,
            "contrast": 0.15,
            "coverage": 0.10,
            "shading": 0.10,
            "recognisability": 0.10,
        },
    },
    "benchmark": {
        "base_converter": "asciinet_general",
        "finetuned_converter": "asciinet_face_finetuned",
        "min_delta": 0.02,
        "min_win_rate": 0.6,
    },
    "asciinet_finetune": {
        "init_from": None,
        "teacher": {
            "background": "light",
            "invert": "auto",
            "local_contrast": 0.6,
            "edge_sensitivity": 0.88,
            "fill": "match",
            "fade_background": True,
        },
    },
    "dataset": {
        "splits": {"train": 0.8, "val": 0.1, "test": 0.1},
        "seed": 1337,
        "id_prefixes": {
            "face": "portrait",
            "general_object": "object",
            "detailed_shading": "shading",
            "line_art": "lineart",
        },
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config:
    """Merged configuration with path resolution and config hashing."""

    def __init__(self, raw: dict[str, Any], repo_root: str | Path = "."):
        self.raw = raw
        self.repo_root = Path(repo_root).resolve()

    @classmethod
    def load(cls, path: str | Path | None = None, repo_root: str | Path = ".") -> "Config":
        raw: dict[str, Any] = {}
        if path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"config not found: {p}")
            with p.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        merged = _deep_merge(DEFAULTS, raw)
        return cls(merged, repo_root=repo_root)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"missing path config: {dotted}")
        p = Path(value)
        return p if p.is_absolute() else (self.repo_root / p)

    def section(self, name: str) -> dict[str, Any]:
        return copy.deepcopy(self.raw.get(name, {}))

    def category(self, name: str) -> dict[str, Any]:
        categories = self.raw.get("categories", {})
        if name not in categories:
            raise KeyError(f"unknown category '{name}' (configured: {sorted(categories)})")
        return _deep_merge(self.raw["category_defaults"], categories[name])

    def categories(self) -> list[str]:
        return list(self.raw.get("categories", {}))

    def converter(self, name: str) -> dict[str, Any]:
        converters = self.raw.get("converters", {})
        if name not in converters:
            raise KeyError(f"unknown converter '{name}' (configured: {sorted(converters)})")
        return copy.deepcopy(converters[name])

    def converters(self) -> list[str]:
        return list(self.raw.get("converters", {}))

    def hash(self) -> str:
        return config_hash(self.raw)


def load_config(path: str | Path | None = None, repo_root: str | Path = ".") -> Config:
    return Config.load(path, repo_root=repo_root)

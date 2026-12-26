from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.config import load_config  # noqa: E402
from asciigpt.sources import LICENSES, SourceItem, SourceManifest  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def gradient_image(tmp_path: Path) -> Path:
    """A horizontal luminance gradient with a soft blob, 240x160."""
    width, height = 240, 160
    x = np.linspace(0, 1, width)[None, :].repeat(height, 0)
    y = np.linspace(0, 1, height)[:, None].repeat(width, 1)
    blob = np.exp(-(((x - 0.5) ** 2 + (y - 0.4) ** 2) / 0.02))
    gray = np.clip(0.2 + 0.6 * x + 0.2 * blob, 0, 1)
    rgb = np.stack([gray, gray * 0.95, gray * 0.9], axis=-1)
    path = tmp_path / "gradient.png"
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
    return path


@pytest.fixture
def pipeline_config(tmp_path: Path, gradient_image: Path):
    """A minimal pipeline config writing everything into tmp_path."""
    sources = tmp_path / "sources"
    sources.mkdir()
    images = sources / "images"
    images.mkdir()
    Image.open(gradient_image).save(images / "gradient.png")
    manifest = SourceManifest(sources / "manifest.jsonl", tmp_path)
    manifest.upsert(
        SourceItem(
            id="object_gradient",
            path="sources/images/gradient.png",
            category="general_object",
            license="project_authored",
            license_url=LICENSES["project_authored"]["url"],
            attribution="test fixture",
        )
    )
    manifest.upsert(
        SourceItem(
            id="lineart_cat",
            path="sources/cat.txt",
            category="line_art",
            kind="ascii",
            license="project_authored",
            rendering_mode="line_art",
            caption="A small ASCII line drawing of a cat sitting upright with pointed ears and whiskers.",
        )
    )
    (sources / "cat.txt").write_text("  /\\_/\\\n ( o.o )\n  > ^ <\n /     \\\n \\_____/\n")
    manifest.save()
    (sources / "captions.jsonl").write_text(
        '{"id": "object_gradient", "caption": "A smooth horizontal gradient image with a soft bright blob in the upper middle, brighter on the right side."}\n'
    )
    config = {
        "paths": {
            "sources": str(sources),
            "checkpoints": str(tmp_path / "checkpoints"),
            "staging": str(tmp_path / "staging"),
            "dataset": str(tmp_path / "dataset"),
            "reports": str(tmp_path / "reports"),
            "state": str(tmp_path / "state"),
        },
        "categories": {
            "general_object": {
                "converter": "classic_test",
                "caption_provider": "auto",
                "crop": "center",
                "target_aspect": 1.0,
                "cols": 40,
            },
            "line_art": {
                "converter": "lineart_test",
                "caption_provider": "sidecar",
                "crop": "none",
            },
        },
        "converters": {
            "classic_test": {"type": "classic", "cols": 40, "cell_aspect": 2.0},
            "lineart_test": {"type": "lineart", "strict_charset": True},
        },
        "captions": {"allow_vlm": False, "provider": "auto"},
        "quality": {"min_score": 0.3, "min_tone_correlation": 0.2},
        "dataset": {"splits": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 7},
    }
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config))
    loaded = load_config(config_path, repo_root=tmp_path)
    loaded.config_path = config_path
    return loaded

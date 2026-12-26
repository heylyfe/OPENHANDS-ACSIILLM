from __future__ import annotations

import numpy as np

from asciigpt.captions.base import CaptionContext
from asciigpt.captions.heuristic import HeuristicCaptioner
from asciigpt.captions.sidecar import SidecarCaptions
from asciigpt.sources import SourceItem


def _context(tmp_path, category="face", **stats) -> CaptionContext:
    item = SourceItem(id="portrait_x", path="x.png", category=category, license="public_domain")
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    base_stats = {
        "width": 16, "height": 16, "brightness": 0.5, "contrast": 0.2,
        "border_edge_density": 0.0, "border_contrast": 0.0,
        "is_grayscale": True, "dominant_hues": {},
        "lighting": {"left_vs_right": 0.0},
    }
    base_stats.update(stats)
    return CaptionContext(
        item=item, image=image, category=category, repo_root=tmp_path,
        stats=base_stats, face_info={"face_detected": True, "face_box": [2, 2, 8, 8]},
    )


def test_sidecar_jsonl_caption_wins(tmp_path):
    index = tmp_path / "captions.jsonl"
    index.write_text('{"id": "portrait_x", "caption": "A curated portrait caption for testing."}\n')
    provider = SidecarCaptions([index])
    result = provider.caption(_context(tmp_path))
    assert result.text == "A curated portrait caption for testing."
    assert result.provider == "human_curated"


def test_sidecar_file_caption(tmp_path):
    (tmp_path / "x.png").write_bytes(b"")
    (tmp_path / "x.caption.txt").write_text("A caption stored next to the image file.\n")
    provider = SidecarCaptions([])
    result = provider.caption(_context(tmp_path))
    assert result.text == "A caption stored next to the image file."


def test_sidecar_returns_none_without_caption(tmp_path):
    assert SidecarCaptions([]).caption(_context(tmp_path)) is None


def test_heuristic_never_names_the_subject(tmp_path):
    result = HeuristicCaptioner().caption(_context(tmp_path))
    assert result.needs_review is True
    assert "portrait" in result.text.lower()
    assert result.provider == "heuristic"


def test_heuristic_reports_lighting_and_background(tmp_path):
    result = HeuristicCaptioner().caption(
        _context(tmp_path, contrast=0.4, brightness=0.2, border_edge_density=0.2)
    )
    text = result.text.lower()
    assert "high-contrast" in text
    assert "dark" in text
    assert "detailed background" in text


def test_heuristic_line_art_is_flagged(tmp_path):
    context = _context(tmp_path, category="line_art")
    result = HeuristicCaptioner().caption(context)
    assert result.needs_review is True
    assert "line-art" in result.text.lower()

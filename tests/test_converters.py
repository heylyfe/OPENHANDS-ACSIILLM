from __future__ import annotations

import numpy as np
import pytest

from asciigpt.converters.classic import ClassicConverter
from asciigpt.converters.grainrad import GRAINRAD_CHARSETS, grid_shape, render_grainrad
from asciigpt.converters.lineart import LineArtConverter
from asciigpt.converters.registry import get_converter
from asciigpt.sources import SourceItem


def _item(**kwargs) -> SourceItem:
    base = dict(id="t", path="x", category="general_object", license="project_authored")
    base.update(kwargs)
    return SourceItem(**base)


def test_classic_converter_is_deterministic(gradient_image):
    from asciigpt.imaging import load_image_rgb

    image = load_image_rgb(str(gradient_image))
    converter = ClassicConverter("classic", {"cols": 40}, ".")
    first = converter.convert(image, _item())
    second = converter.convert(image, _item())
    assert first.text == second.text
    assert first.width == 40
    assert first.ink_polarity == "light_on_dark"
    assert first.charset


def test_grainrad_grid_shape_matches_source_aspect():
    rows, cols = grid_shape((100, 200), rows=50)
    assert rows == 50
    assert cols == 100
    rows, cols = grid_shape((100, 200), cols=100, compensate_cell_aspect=True)
    assert rows == 25  # half the square-cell height keeps terminal proportions


def test_grainrad_maps_tone_monotonically():
    dark = np.zeros((40, 40, 3), dtype=np.uint8)
    bright = np.full((40, 40, 3), 255, dtype=np.uint8)
    dark_text, _, _ = render_grainrad(dark, cols=20, compensate_cell_aspect=True)
    bright_text, _, _ = render_grainrad(bright, cols=20, compensate_cell_aspect=True)
    ramp = GRAINRAD_CHARSETS["STANDARD"]
    assert set(dark_text.replace("\n", "")) == {ramp[0]}
    assert set(bright_text.replace("\n", "")) == {ramp[-1]}


def test_grainrad_rejects_unknown_charset():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        render_grainrad(image, cols=8, charset="NOPE")


def test_grainrad_unicode_mode_uses_blocks():
    image = np.full((20, 20, 3), 200, dtype=np.uint8)
    text, _, _ = render_grainrad(image, cols=10, charset="BLOCKS", compensate_cell_aspect=True)
    assert any(ch in "░▒▓█" for ch in text)


def test_lineart_imports_artwork_verbatim(tmp_path):
    path = tmp_path / "art.txt"
    artwork = " /\\_/\\\n( o.o )\n > ^ <\n"
    path.write_text(artwork)
    converter = LineArtConverter("lineart", {"strict_charset": True}, tmp_path)
    result = converter.convert(None, _item(path="art.txt", category="line_art", kind="ascii"))
    assert result.text == artwork.rstrip("\n")
    assert result.metadata["imported"] is True
    assert result.width == 7


def test_lineart_rejects_unicode_when_strict(tmp_path):
    path = tmp_path / "art.txt"
    path.write_text("███\n")
    converter = LineArtConverter("lineart", {"strict_charset": True}, tmp_path)
    with pytest.raises(ValueError):
        converter.convert(None, _item(path="art.txt", category="line_art", kind="ascii"))


def test_registry_returns_cached_instances(repo_root):
    config = {"type": "classic", "cols": 30}
    first = get_converter("classic_test", config, repo_root)
    second = get_converter("classic_test", config, repo_root)
    assert first is second


def test_registry_rejects_unknown_type(repo_root):
    with pytest.raises(ValueError):
        get_converter("bogus", {"type": "nope"}, repo_root)


def test_asciinet_converter_reports_missing_checkpoint(tmp_path):
    from asciigpt.converters.asciinet import AsciiNetConverter

    converter = AsciiNetConverter(
        "missing", {"type": "asciinet", "checkpoint": "data/checkpoints/nope.pt"}, tmp_path
    )
    available, reason = converter.available()
    assert not available
    assert "checkpoint not found" in reason


def test_finetune_cache_paths_are_per_split(tmp_path):
    from asciigpt.asciinet.finetune import cache_paths

    train = cache_paths(tmp_path, 128, "train")
    val = cache_paths(tmp_path, 128, "val")
    assert train[0] != val[0] and train[1] != val[1]
    assert "train" in train[0].name and "val" in val[0].name


def test_normalise_grid_pads_rows_and_drops_trailing_blanks():
    from asciigpt.converters.asciinet import normalise_grid

    text = normalise_grid("ab  \ncd\n\n\n", 6)
    assert text.split("\n") == ["ab    ", "cd    "]
    assert len(text.split("\n")[0]) == 6


def test_normalise_grid_truncates_overlong_rows():
    from asciigpt.converters.asciinet import normalise_grid

    assert normalise_grid("abcdefgh\nx", 4).split("\n") == ["abcd", "x   "]

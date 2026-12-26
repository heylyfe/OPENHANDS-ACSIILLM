from __future__ import annotations

import pytest

from asciigpt.ascii_art import crop_to_aspect, ink_grid, safe_ascii, unknown_chars
from asciigpt.schema import Example, ascii_dims


def test_ascii_dims_counts_longest_line():
    assert ascii_dims("ab\nabcd\n") == (4, 2)


def test_example_roundtrip():
    record = {
        "id": "portrait_000001",
        "category": "face",
        "caption": "A detailed portrait of an elderly man wearing glasses.",
        "ascii_output": " @@@ \n@@@\n",
        "source": "asciinet_face_finetuned",
        "rendering_mode": "classic_ascii",
        "width": 4,
        "height": 2,
        "quality_score": None,
    }
    example = Example.from_record(record)
    assert example.category == "face"
    assert example.to_record()["id"] == "portrait_000001"
    assert set(Example.from_record(record).to_record()) >= set(record)


def test_example_rejects_unknown_category():
    with pytest.raises(ValueError):
        Example.from_record(
            {
                "id": "x", "category": "sketch", "caption": "c", "ascii_output": "a",
                "source": "s", "rendering_mode": "classic_ascii", "width": 1, "height": 1,
                "quality_score": None,
            }
        )


def test_example_rejects_unknown_rendering_mode():
    with pytest.raises(ValueError):
        Example.from_record(
            {
                "id": "x", "category": "face", "caption": "c", "ascii_output": "a",
                "source": "s", "rendering_mode": "watercolour", "width": 1, "height": 1,
                "quality_score": None,
            }
        )


def test_safe_ascii_normalises_line_endings_and_tabs():
    assert safe_ascii("a\r\n\tb") == "a\n    b"


def test_unknown_chars_flags_undocumented_glyphs():
    assert unknown_chars("abc\n") == []
    assert unknown_chars("\u20ac\n") == ["\u20ac"]


def test_ink_grid_density():
    ink, unknown = ink_grid("@ \n @\n")
    assert unknown == 0
    assert ink.shape == (2, 2)
    assert ink[0, 0] > ink[0, 1]


def test_crop_to_aspect_keeps_requested_ratio():
    from PIL import Image

    image = Image.new("RGB", (200, 100))
    cropped = crop_to_aspect(image, 0.5)
    assert abs(cropped.width / cropped.height - 0.5) < 0.02

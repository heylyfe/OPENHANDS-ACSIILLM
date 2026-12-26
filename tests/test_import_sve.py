from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("import_sve", ROOT / "scripts" / "import_sve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(sve_id: str, art: str, *, score: int = 4, augmentation: str = "original") -> dict:
    return {
        "id": sve_id,
        "ascii_art": art,
        "augmentation": augmentation,
        "quality_score": score,
        "category": "Cat",
        "source": "test",
        "description": "desc",
    }


def test_select_candidates_filters_and_sorts():
    module = _load_script()
    rows = [
        _row("a", " /\\_/\\\n( o.o )\n", score=4),
        _row("b", "@@@@\n@@@@\n@@@@\n", score=5),
        _row("c", "x" * 90 + "\n", score=5),  # too wide
        _row("d", "abc\n", score=5),  # too short rows (still fits); rating sort puts it later
        _row("e", "unicode \u2588\n", score=5),  # not printable ASCII
        _row("a", " /\\_/\\\n( o.o )\n", score=4, augmentation="flip"),  # augmentation ignored
    ]
    picked = module.select_candidates(rows, min_quality=4, max_width=80, max_height=40)
    ids = [row["id"] for row in picked]
    assert ids == ["b", "d", "a"]
    assert "c" not in ids and "e" not in ids
    assert ids.count("a") == 1


def test_select_candidates_by_explicit_id_ignores_rating_floor():
    module = _load_script()
    rows = [
        _row("a", "abc\ndef\n", score=3),
        _row("b", "ghi\njkl\n", score=5),
    ]
    picked = module.select_candidates(rows, min_quality=5, ids=["a"])
    assert [row["id"] for row in picked] == ["a"]

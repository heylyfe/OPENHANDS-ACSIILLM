from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("import_sve", ROOT / "scripts" / "import_sve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_all_uses_sve_description_caption(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    module = _load_script()
    rows = [
        {
            "id": f"art_{i}",
            "ascii_art": f" /\\_/\\ \n( o.o )\n > ^ < \n" + ("_" * i) + "\n",
            "augmentation": "original",
            "quality_score": 3,
            "category": "Cat",
            "source": "test",
            "description": f"A small cat drawing number {i} sitting upright.",
        }
        for i in range(3)
    ]
    parquet = tmp_path / "sve.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    monkeypatch.setattr(module, "EXPECTED_SHA", hashlib.sha256(parquet.read_bytes()).hexdigest())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "import_sve.py",
            "--parquet",
            str(parquet),
            "--out",
            str(tmp_path / "out"),
            "--manifest",
            str(tmp_path / "manifest.jsonl"),
            "--all",
            "--min-quality",
            "0",
            "--canvas",
            "64x32",
        ],
    )
    assert module.main() == 0
    records = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert len(records) == 3
    for i, record in enumerate(sorted(records, key=lambda r: r["id"])):
        assert record["caption"] == f"A small cat drawing number {i} sitting upright."
        assert record["caption_source"] == "sve_description"
        assert record["license"] == "research_only"
        assert record["extra"]["caption_state"] == "source_description"
        assert record["extra"]["sve_id"] == f"art_{i}"
        text = (tmp_path / "out" / f"lineart_sve_art_{i}.txt").read_text()
        assert "( o.o )" in text
        assert "_" * i in text

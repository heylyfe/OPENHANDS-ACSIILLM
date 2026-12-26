from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("import_pickapic", ROOT / "scripts" / "import_pickapic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _art(seed: str = "x", rows: int = 6, width: int = 12) -> str:
    return "\n".join((seed * width)[:width] for _ in range(rows))


def _row(caption: str, art: str, uid: str = "uid-1") -> dict:
    return {"caption": caption, "asciiart": art, "best_image_uid": uid, "url": "https://example.test/a.png"}


def test_select_rows_applies_quality_and_safety_checks():
    module = _load_script()
    good = "A cat sits on a wooden chair beside a window."
    rows = [
        _row(good, _art("a")),
        _row("too short caption", _art("b")),
        _row(" ".join(["word"] * 95), _art("c")),
        _row("A nude portrait of a person standing in a room.", _art("d")),
        _row("A cat sits on a wooden chair beside a window.", _art("a")),  # duplicate art
        _row(good, "unicode \u2588 block\nline\nline\nline\nline\nline"),
        _row(good, "abc"),
        _row(good, "x\n" + (" " * 1000 + "\n") * 4 + " " * 1000 + "y"),
        _row("Lorem ipsum dolor sit amet consectetur adipiscing elit.", _art("e")),
    ]
    accepted, rejected = module.select_rows(rows)
    assert len(accepted) == 1
    assert accepted[0]["index"] == 0
    assert rejected["caption_too_short"] == 1
    assert rejected["caption_too_long"] == 1
    assert rejected["caption_unsafe"] == 1
    assert rejected["duplicate_art"] == 1
    assert rejected["non_printable_ascii"] == 1
    assert rejected["too_few_rows"] == 1
    assert rejected["too_little_ink"] == 1
    assert rejected["caption_placeholder"] == 1
    assert rejected["accepted_rows"] == 1


def test_import_rows_writes_ascii_files_and_provenance(tmp_path):
    module = _load_script()
    from asciigpt.sources import SourceManifest

    art = _art("z")
    accepted, _ = module.select_rows(
        [_row("A small robot waves from a city rooftop at night.", art, uid="abc")]
    )
    manifest = SourceManifest(tmp_path / "data/sources/manifest.jsonl", tmp_path)
    out_dir = tmp_path / "data/sources/pickapic/ascii"
    written = module.import_rows(accepted, manifest=manifest, out_dir=out_dir, repo_root=tmp_path)
    manifest.save()
    assert written == 1
    item = manifest.items("line_art")[0]
    assert item.id == "pickapic_00000"
    assert item.kind == "ascii"
    assert item.license == "research_only"
    assert item.caption == "A small robot waves from a city rooftop at night."
    assert item.caption_source == "source_caption"
    assert item.extra["dataset_revision"] == module.REVISION
    assert item.extra["pickapic_image_uid"] == "abc"
    assert item.extra["pickapic_image_url"] == "https://example.test/a.png"
    assert "not stated" in item.extra["source_license"]
    assert (out_dir / "pickapic_00000.txt").read_text() == art + "\n"
    record = json.loads((tmp_path / "data/sources/manifest.jsonl").read_text().splitlines()[0])
    assert record["extra"]["dataset_sha256"] == module.EXPECTED_SHA
    assert manifest.validate() == []

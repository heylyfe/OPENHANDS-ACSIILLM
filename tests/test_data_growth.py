from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from asciigpt.train_gpt import load_accepted_records, load_style_records


def load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_pickapic_style_and_row_builder(tmp_path):
    module = load_script("import_pickapic_images.py")
    assert module.classify_pickapic_style("A portrait of a smiling woman") == "portrait"
    assert module.classify_pickapic_style("Photo of a red bicycle in a garden") == "object"
    assert module.classify_pickapic_style("Abstract pastel colour field") == "shading"

    art = "/\\/\\\n\\  /\n /\\"
    ascii_row = {
        "id": "lineart_abc123",
        "category": "line_art",
        "caption": "Portrait of a smiling woman with a hat",
        "ascii_output": art,
        "provenance": {"source_url": "https://example.invalid/img/uid-1.png"},
    }
    hit = {
        "uid": "uid-1",
        "shard": "data/train-00000.parquet",
        "row_idx": 7,
        "match_col": "best_image_uid",
        "pickapic_caption": "Portrait of a smiling woman with a hat",
        "accepted_id": "lineart_abc123",
        "ascii_row": ascii_row,
    }
    row = module.build_image_row(hit, image_rel="data/sources/pickapic/images/uid-1.jpg")
    assert row["id"] == "pickapic_img_abc123"
    assert row["category"] == "face" and row["style"] == "portrait"
    assert row["source"] == "pickapic_image_pair"
    assert row["license"] == "research_only"
    assert row["source_image"] == "data/sources/pickapic/images/uid-1.jpg"
    prov = row["provenance"]
    assert prov["pickapic_image_uid"] == "uid-1"
    assert prov["pickapic_v1_revision"] == module.REVISION
    assert prov["pickapic_ascii_revision"] == module.ASCII_REVISION
    assert prov["pickapic_v1_shard"] == "data/train-00000.parquet"
    assert prov["source_item_id"] == row["id"]


def test_pickapic_choose_hits_skips_held_out_and_duplicates(tmp_path):
    module = load_script("import_pickapic_images.py")
    rows = [
        {"id": "lineart_a", "category": "line_art", "caption": "a face portrait", "ascii_output": "x", "provenance": {"source_url": "https://text-to-image-human-preferences.s3.us-east-2.amazonaws.com/images/uid-a.png"}},
        {"id": "lineart_b", "category": "line_art", "caption": "a red car object", "ascii_output": "y", "provenance": {"source_url": "https://text-to-image-human-preferences.s3.us-east-2.amazonaws.com/images/uid-b.png"}},
        {"id": "lineart_c", "category": "line_art", "caption": "a quiet landscape", "ascii_output": "z", "provenance": {"source_url": "https://text-to-image-human-preferences.s3.us-east-2.amazonaws.com/images/uid-c.png"}},
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    uid_map = module.load_pickapic_uid_map(dataset)
    assert set(uid_map) == {"uid-a", "uid-b", "uid-c"}
    hits = [
        {"uid": "uid-a", "accepted_id": "lineart_a"},
        {"uid": "uid-a", "accepted_id": "lineart_a"},  # duplicate UID
        {"uid": "uid-b", "accepted_id": "lineart_b"},
        {"uid": "uid-c", "accepted_id": "lineart_c"},
        {"uid": "missing", "accepted_id": "lineart_missing"},
    ]
    chosen = module.choose_hits(hits, uid_map, {"lineart_c"})
    assert [hit["uid"] for hit in chosen] == ["uid-a", "uid-b"]
    assert all("ascii_row" in hit for hit in chosen)


def test_image_loader_reads_explicit_style_for_new_rows(tmp_path):
    image = tmp_path / "img.jpg"
    image.write_bytes(b"not decoded by loader")
    rows = [
        {
            "id": "pickapic_img_a",
            "category": "face",
            "style": "portrait",
            "caption": "Portrait of a smiling woman with a hat",
            "ascii_output": "/\\/\\",
            "source_image": str(image),
            "source": "pickapic_image_pair",
            "provenance": {"source_item_id": "pickapic_img_a"},
        },
        {
            "id": "face_old",
            "category": "face",
            "caption": "An old face row without explicit style",
            "ascii_output": "@@",
            "source_image": str(image),
            "provenance": {"source_item_id": "face_old"},
        },
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    records, excluded = load_accepted_records(dataset, tmp_path)
    assert excluded["total_rows"] == 2 and excluded["no_source_image"] == 0
    assert records[0].style == "portrait"
    assert records[1].style == ""
    assert records[0].category == "face"


def test_apehex_import_filters_and_builds_captions():
    module = load_script("import_ascii_sources.py")
    art = "/\\_/\\\n( o.o )\n > ^ <\n/     \\"
    assert module.normalize_art("a\r\nb\r\n") == "a\nb"
    assert module.printable_ascii_art(art) == art
    assert module.printable_ascii_art("x\ny") is None
    assert module.printable_ascii_art(art + "\u00e9") is None
    assert module.apehex_style("People") == "portrait"
    assert module.apehex_style("Animals") == "object"
    assert module.apehex_style("Art and design") == "line_art"
    caption = module.apehex_caption("Animals,Bears", "Art by Joan G. Stark")
    assert "bear" in caption and "Joan G. Stark" in caption and "asciiart.eu" in caption
    assert module.safe_caption(caption)
    caption2 = module.apehex_caption("People,Knights", "A knight in armour by Jane Doe")
    assert "knight" in caption2.lower() and "Jane Doe" in caption2
    raw = [
        {"content": art, "labels": "Animals,Bears", "caption": "Art by Joan G. Stark"},
        {"content": art, "labels": "Animals,Bears", "caption": ""},  # duplicate art
        {"content": "tiny", "labels": "Animals,Bears", "caption": ""},  # too small
        {"content": art.replace("^", "x"), "labels": "People,Knights", "caption": ""},
    ]
    rows = module.build_apehex_rows(raw)
    assert len(rows) == 2
    assert {row["id"] for row in rows} == {"apehex_00000", "apehex_00003"}
    first = rows[0]
    assert first["category"] == "line_art" and first["style"] == "object"
    assert first["license"] == "agpl_3_0"
    assert first["provenance"]["dataset_id"] == module.APHEX_DATASET
    assert first["provenance"]["dataset_revision"] == module.APHEX_REVISION
    assert rows[1]["style"] == "portrait"
    assert rows[0]["metrics"]["unknown_chars"] == 0


def test_csplk_import_filters_bad_rows_and_uses_tags():
    module = load_script("import_ascii_sources.py")
    art = "@@@@@@\n@    @\n@    @\n@@@@@@"
    raw = [
        {"category": "people", "labels": ["portrait"], "title": "A smiling face", "artist": "Jane Doe", "caption": None, "kind": "art", "nsfw": False, "has_ansi": False, "text": art, "sha1": "one"},
        {"category": "people", "labels": ["portrait"], "title": "Adult only", "artist": None, "caption": None, "kind": "art", "nsfw": True, "has_ansi": False, "text": art.replace("@", "#"), "sha1": "nsfw"},
        {"category": "people", "labels": ["portrait"], "title": "ANSI", "artist": None, "caption": None, "kind": "art", "nsfw": False, "has_ansi": True, "text": art.replace("@", "%"), "sha1": "ansi"},
        {"category": "unwanted", "labels": [], "title": "Skip", "artist": None, "caption": None, "kind": "art", "nsfw": False, "has_ansi": False, "text": art.replace("@", "&"), "sha1": "cat"},
        {"category": "objects", "labels": ["cup", "mug"], "title": None, "artist": None, "caption": None, "kind": "art", "nsfw": False, "has_ansi": False, "text": art.replace("@", "O"), "sha1": "two"},
        {"category": "objects", "labels": ["cup"], "title": None, "artist": None, "caption": None, "kind": "art", "nsfw": False, "has_ansi": False, "text": art.replace("@", "O"), "sha1": "two"},  # duplicate art
    ]
    rows = module.build_csplk_rows(raw, limit=None)
    assert len(rows) == 2
    by_id = {row["id"]: row for row in rows}
    assert by_id["csplk_00000"]["style"] == "portrait"
    assert "A smiling face" in by_id["csplk_00000"]["caption"]
    assert "Jane Doe" in by_id["csplk_00000"]["caption"]
    assert by_id["csplk_00001"]["style"] == "object"
    assert "cup, mug" in by_id["csplk_00001"]["caption"]
    assert by_id["csplk_00000"]["license"] == "cc_by_nc_sa_4_0"
    assert by_id["csplk_00000"]["provenance"]["dataset_revision"] == module.CSPLK_REVISION


def test_amwhoi_parser_and_rows():
    module = load_script("import_ascii_sources.py")
    art = "  /\\_/\\\n ( o.o )\n  > ^ <\n /     \\"
    art2 = art.replace("o", "O")
    text = f"{art}\r\ntags:\r\ndescription:\r\n===EOF===\r\n\r\n{art2}\r\ntags:\r\ncat, animal\r\ndescription:\r\nA small sitting cat drawing with long whiskers\r\n===EOF===\r\n"
    pieces = module.parse_amwhoi_blocks(text)
    assert len(pieces) == 2
    assert pieces[1]["tags"] == ["cat", "animal"]
    assert "sitting cat" in pieces[1]["description"]
    rows = module.build_amwhoi_rows(text)
    assert len(rows) == 2
    assert all(row["license"] == "cc0" for row in rows)
    assert all(row["style"] == "line_art" for row in rows)
    assert "sitting cat" in rows[1]["caption"]
    assert all(module.safe_caption(row["caption"]) for row in rows)


def test_text_style_loader_reads_new_human_ascii_rows(tmp_path):
    art = "/\\_/\\\n( o.o )\n > ^ <\n/     \\"
    rows = [
        {
            "id": "apehex_00000",
            "category": "line_art",
            "style": "portrait",
            "caption": "Human-made ASCII art of a knight in the People / Knights category from asciiart.eu.",
            "ascii_output": art,
            "provenance": {"source_item_id": "apehex_00000"},
        },
        {
            "id": "lineart_old",
            "category": "line_art",
            "caption": "monkey eating banana in a theatre",
            "ascii_output": art,
            "provenance": {"source_item_id": "pickapic_00002"},
        },
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    records, excluded = load_style_records(dataset, tmp_path, categories=["line_art"])
    assert len(records) == 2 and excluded["empty_caption"] == 0
    styles = {record.id: record.style for record in records}
    assert styles["apehex_00000"] == "portrait"
    assert styles["lineart_old"] == "line_art"

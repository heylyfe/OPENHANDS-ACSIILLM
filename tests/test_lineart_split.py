from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from asciigpt.asciigpt_model import config_for_preset
from asciigpt.held_out import (
    LINEART_SPLIT_FILENAME,
    held_out_path,
    load_held_out_ids,
    write_held_out,
)
from asciigpt.train_gpt import (
    SampleRecord,
    load_recorded_split,
    run_training,
    split_by_recorded_ids,
)


def test_write_and_load_lineart_split_same_shape_as_portrait(tmp_path):
    class Config:
        def path(self, key):
            assert key == "paths.state"
            return tmp_path

    cfg = Config()
    payload = write_held_out(
        cfg,
        ["lineart_b", "lineart_a"],
        seed=1337,
        note="unit test",
        category="line_art",
        filename=LINEART_SPLIT_FILENAME,
    )
    assert payload["category"] == "line_art"
    assert payload["ids"] == ["lineart_a", "lineart_b"]
    assert payload["count"] == 2
    assert payload["seed"] == 1337
    assert set(payload) == {"category", "ids", "count", "seed", "created_at", "note"}
    assert held_out_path(cfg, LINEART_SPLIT_FILENAME) == tmp_path / "held_out_lineart.json"
    assert load_held_out_ids(cfg, LINEART_SPLIT_FILENAME) == ["lineart_a", "lineart_b"]
    assert load_held_out_ids(cfg) == []  # portrait split file is separate


def test_select_lineart_ids_is_deterministic_and_uses_only_eligible_rows():
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_lineart_heldout_split.py"
    spec = importlib.util.spec_from_file_location("make_lineart_split", script)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    rows = [
        {"id": f"lineart_{i}", "category": "line_art", "caption": f"drawing {i}", "ascii_output": "/\\"}
        for i in range(10)
    ]
    rows += [
        {"id": "face_0", "category": "face", "caption": "a face", "ascii_output": "@@"},
        {"id": "line_empty_cap", "category": "line_art", "caption": " ", "ascii_output": "/\\"},
        {"id": "line_empty_art", "category": "line_art", "caption": "text", "ascii_output": " "},
    ]
    selected = module.select_lineart_ids(rows, size=4, seed=1337)
    assert len(selected) == 4
    assert set(selected) <= {f"lineart_{i}" for i in range(10)}
    assert selected == sorted(selected)
    assert selected == module.select_lineart_ids(rows, size=4, seed=1337)
    assert set(selected) != set(module.select_lineart_ids(rows, size=4, seed=7))
    with pytest.raises(ValueError, match="eligible line_art"):
        module.select_lineart_ids(rows, size=11, seed=1337)


def test_split_by_recorded_ids_rejects_missing_and_source_overlap():
    records = [
        SampleRecord("line_a", "line_art", "caption", "", "src_a", "/\\"),
        SampleRecord("line_b", "line_art", "caption", "", "src_b", "/\\"),
        SampleRecord("line_c", "line_art", "caption", "", "src_c", "/\\"),
    ]
    train, val = split_by_recorded_ids(records, ["line_b"])
    assert [records[i].id for i in train] == ["line_a", "line_c"]
    assert [records[i].id for i in val] == ["line_b"]
    # A split may also list source keys instead of row ids.
    train, val = split_by_recorded_ids(records, ["src_c"])
    assert [records[i].id for i in val] == ["line_c"]
    with pytest.raises(ValueError, match="missing from the dataset"):
        split_by_recorded_ids(records, ["line_missing"])
    with pytest.raises(ValueError, match="no ids"):
        split_by_recorded_ids(records, [])
    duplicated = records + [
        SampleRecord("line_a_extra", "line_art", "caption", "", "src_a", "/\\")
    ]
    with pytest.raises(ValueError, match="overlaps source keys"):
        split_by_recorded_ids(duplicated, ["line_a"])
    with pytest.raises(ValueError, match="leaves no training rows"):
        split_by_recorded_ids(records[:1], ["line_a"])


def test_load_recorded_split_reads_dict_and_list(tmp_path):
    dict_path = tmp_path / "split.json"
    dict_path.write_text(json.dumps({"ids": ["a", 2]}), encoding="utf-8")
    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps(["x", "y"]), encoding="utf-8")
    assert load_recorded_split(dict_path) == ["a", "2"]
    assert load_recorded_split(list_path) == ["x", "y"]


def test_text_style_training_uses_recorded_split_file(tmp_path):
    rows = [
        {
            "id": f"line_{i}",
            "category": "line_art",
            "caption": f"simple drawing {i}",
            "ascii_output": "/\\\n\\/",
            "provenance": {"source_item_id": f"src_{i}"},
        }
        for i in range(6)
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    split_file = tmp_path / "held_out_lineart.json"
    split_file.write_text(json.dumps({"ids": ["line_1", "line_4"]}), encoding="utf-8")
    config = config_for_preset(
        "tiny",
        grid_cols=10,
        grid_rows=4,
        d_model=24,
        n_layers=1,
        n_heads=2,
        dim_feedforward=48,
        caption_dim=12,
        caption_max_len=6,
        conditioning="text_style",
    )
    report = run_training(
        dataset=dataset,
        repo_root=tmp_path,
        out_path=tmp_path / "split_model.pt",
        report_dir=tmp_path / "report",
        config=config,
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.1,
        sample_count=2,
        sample_temperature=0.9,
        sample_top_k=5,
        limit=None,
        overwrite=False,
        command="pytest recorded split",
        mode="text_style",
        categories=["line_art"],
        split_file=split_file,
        log=lambda *_: None,
    )
    assert report["split_source"] == "recorded_split_file"
    assert report["split_file"] == str(split_file)
    assert report["train_count"] == 4
    assert report["val_count"] == 2
    assert sorted(report["val_ids"]) == ["line_1", "line_4"]
    assert sorted(report["train_ids"]) == ["line_0", "line_2", "line_3", "line_5"]
    saved = torch.load(tmp_path / "split_model.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["conditioning"] == "text_style"
    # The held-out rows must not appear in the recorded training ids.
    assert not (set(report["val_ids"]) & set(report["train_ids"]))

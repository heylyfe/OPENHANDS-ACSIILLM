from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from asciigpt.asciigpt_model import config_for_preset
from asciigpt.train_gpt import run_training


def image_config():
    return config_for_preset(
        "tiny",
        grid_cols=8,
        grid_rows=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dim_feedforward=32,
        caption_dim=8,
        caption_max_len=4,
        conditioning="image_caption",
    )


def make_image_dataset(tmp_path: Path, heldout_ids: list[str]) -> tuple[Path, Path]:
    rows = []
    for index in range(4):
        Image.new("RGB", (8, 8), (30 * index, 60, 90)).save(tmp_path / f"img_{index}.png")
        rows.append(
            {
                "id": "held_example" if index == 3 else f"row_{index}",
                "category": "face" if index < 2 else "general_object",
                "caption": f"a simple test picture number {index}",
                "ascii_output": "/\\\n\\/",
                "source_image": f"img_{index}.png",
                "provenance": {"source_item_id": "held_source" if index == 1 else f"src_{index}"},
            }
        )
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    held_out = tmp_path / "held_out.json"
    held_out.write_text(
        json.dumps({"category": "face", "ids": heldout_ids, "count": len(heldout_ids)}),
        encoding="utf-8",
    )
    return dataset, held_out


def run_kwargs(dataset: Path, held_out: Path, out: Path, report: Path, tmp_path: Path, **extra):
    values = dict(
        dataset=dataset,
        repo_root=tmp_path,
        out_path=out,
        report_dir=report,
        config=image_config(),
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        sample_count=1,
        sample_temperature=0.9,
        sample_top_k=5,
        limit=None,
        overwrite=False,
        command="pytest held-out guard",
        log=lambda *_: None,
        held_out_file=held_out,
    )
    values.update(extra)
    return values


def test_image_training_refuses_held_out_rows_by_default(tmp_path):
    dataset, held_out = make_image_dataset(tmp_path, ["held_source", "held_example"])
    out = tmp_path / "model.pt"
    with pytest.raises(ValueError, match="held-out portrait rows"):
        run_training(**run_kwargs(dataset, held_out, out, tmp_path / "report", tmp_path))
    assert not out.exists()


def test_image_training_with_drop_held_out_excludes_matching_ids(tmp_path):
    dataset, held_out = make_image_dataset(tmp_path, ["held_source", "held_example"])
    out = tmp_path / "model.pt"
    report = run_training(
        **run_kwargs(dataset, held_out, out, tmp_path / "report", tmp_path, drop_held_out=True)
    )
    assert report["records_used"] == 2
    assert report["held_out_dropped"] == 2
    assert sorted(report["held_out_dropped_ids"]) == ["held_example", "row_1"]
    assert report["excluded"]["held_out_dropped"] == 2
    assert "row_1" not in report["train_ids"] + report["val_ids"]
    assert "held_example" not in report["train_ids"] + report["val_ids"]
    assert out.exists()
    assert report["samples"]


def test_image_training_held_out_file_must_exist(tmp_path):
    dataset, _ = make_image_dataset(tmp_path, [])
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="held-out file not found"):
        run_training(**run_kwargs(dataset, missing, tmp_path / "m.pt", tmp_path / "r", tmp_path))


def test_cli_exposes_held_out_guard_flags():
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_asciigpt.py"
    spec = importlib.util.spec_from_file_location("train_cli_guard", script)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    parser = module.build_parser()
    args = parser.parse_args([])
    assert args.held_out_file.endswith("data/state/held_out.json")
    assert args.drop_held_out is False
    dropped = parser.parse_args(["--drop-held-out"])
    assert dropped.drop_held_out is True

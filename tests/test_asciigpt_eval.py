from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from asciigpt.asciigpt_eval import (
    aggregate_metrics,
    evaluate_model_on_rows,
    grid_metrics,
)
from asciigpt.asciigpt_model import AsciiGPT, config_for_preset


def small_config(**overrides):
    values = dict(
        grid_cols=8,
        grid_rows=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dim_feedforward=32,
        caption_dim=8,
        caption_max_len=4,
        vocab_size=8,
    )
    values.update(overrides)
    return config_for_preset("tiny", **values)


def load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_grid_metrics_exact_and_partial():
    exact = grid_metrics(["A   ", "   B"], ["A   ", "   B"])
    assert exact["char_acc"] == 1.0
    assert exact["ink_acc"] == 1.0
    assert exact["ink_f1"] == 1.0
    assert exact["blank_acc"] == 1.0
    partial = grid_metrics(["A   ", "   B"], ["A   ", "   C"])
    assert partial["char_acc"] == pytest.approx(7 / 8)
    assert partial["ink_acc"] == pytest.approx(1 / 2)
    assert partial["ink_f1"] == pytest.approx(1.0)
    assert partial["blank_acc"] == pytest.approx(1.0)
    assert partial["target_ink_cells"] == 2
    assert partial["generated_ink_cells"] == 2
    missing_ink = grid_metrics(["A   ", "    "], ["A   ", "   C"])
    assert missing_ink["char_acc"] == pytest.approx(7 / 8)
    assert missing_ink["ink_acc"] == pytest.approx(1 / 2)
    assert missing_ink["ink_f1"] == pytest.approx(2 / 3)
    ink_on_blank = grid_metrics(["A   ", "   B"], ["    ", "   C"])
    assert ink_on_blank["blank_acc"] == pytest.approx(6 / 7)
    empty_target = grid_metrics(["   ", "   "], ["   ", "   "])
    assert empty_target["ink_acc"] == 0.0 and empty_target["ink_f1"] == 0.0
    with pytest.raises(ValueError):
        grid_metrics(["a"], ["a", "b"])


def test_aggregate_metrics_averages():
    mean = aggregate_metrics([{"char_acc": 0.5, "ink_acc": 0.2}, {"char_acc": 1.0, "ink_acc": 0.6}])
    assert mean["char_acc"] == pytest.approx(0.75)
    assert mean["ink_acc"] == pytest.approx(0.4)
    assert aggregate_metrics([]) == {}


def test_evaluate_image_model_on_rows(tmp_path):
    for i in range(2):
        Image.new("RGB", (8, 8), (40 * i, 90, 120)).save(tmp_path / f"{i}.png")
    model = AsciiGPT(small_config(conditioning="image_caption"))
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2, "drawing": 3}
    rows = [
        {"id": f"r{i}", "category": "face", "caption": "cat drawing",
         "image_path": str(tmp_path / f"{i}.png"), "target_text": "AB\nCD"}
        for i in range(2)
    ]
    result = evaluate_model_on_rows(
        model, vocab, rows, batch_size=2, decode_mode="argmax", include_text=True
    )
    assert result["decode_mode"] == "argmax"
    assert len(result["per_sample"]) == 2
    assert {sample["id"] for sample in result["per_sample"]} == {"r0", "r1"}
    for key in ("char_acc", "ink_acc", "ink_f1", "blank_acc"):
        assert 0.0 <= result["metrics"][key] <= 1.0
    assert "generated_text" in result["per_sample"][0]
    assert "target_text" in result["per_sample"][0]


def test_evaluate_text_style_model_on_rows():
    model = AsciiGPT(
        small_config(conditioning="text_style", style_vocab_size=1)
    )
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2}
    rows = [
        {"id": "l0", "caption": "cat", "target_text": "/\\\n\\/", "style": "line_art"},
        {"id": "l1", "caption": "cat", "target_text": "[]\n/\\", "style": "line_art"},
    ]
    result = evaluate_model_on_rows(
        model, vocab, rows, style_vocab={"line_art": 0}, batch_size=2, decode_mode="sample", seed=3
    )
    assert len(result["per_sample"]) == 2
    assert all("char_acc" in sample for sample in result["per_sample"])
    with pytest.raises(ValueError, match="missing from style_vocab"):
        evaluate_model_on_rows(
            model, vocab, rows, style_vocab={"portrait": 0}, batch_size=2, decode_mode="argmax"
        )


def test_eval_script_helpers_and_parser(tmp_path):
    module = load_script("evaluate_asciigpt_heldout.py")
    assert module.parse_checkpoint_arg("baseline=data/x.pt") == ("baseline", "data/x.pt")
    with pytest.raises(Exception):
        module.parse_checkpoint_arg("no_equals")
    parser = module.build_parser()
    args = parser.parse_args([])
    assert args.decode_mode == "sample" and args.temperature == 0.9 and args.top_k == 20
    assert args.checkpoint is None
    assert [name for name, _ in module.DEFAULT_CHECKPOINTS] == ["baseline", "improved"]
    assert parser.parse_args(["--checkpoint", "a=/tmp/a.pt"]).checkpoint == [("a", "/tmp/a.pt")]

    sources = tmp_path / "portraits"
    sources.mkdir()
    (sources / "captions.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "p1", "caption": "first one"}),
                json.dumps({"id": "p1", "caption": "second ignored"}),
                json.dumps({"id": "p2", "captions": [{"caption": "list first"}, "drop"]}),
                json.dumps({"id": "p3", "captions": ["string first"]}),
                json.dumps({"id": "p4", "caption": "  "}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captions = module.load_curated_captions(tmp_path)
    assert captions == {"p1": "first one", "p2": "list first", "p3": "string first"}

    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps({"id": "e1", "source_image": "x.png", "provenance": {"source_item_id": "p1"}}),
                json.dumps({"id": "e2", "source_image": None, "provenance": {"source_item_id": "p2"}}),
                json.dumps({"id": "e3", "source_image": "y.png", "provenance": {"source_item_id": "other"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert module.overlap_source_ids(dataset, ["p1", "p2", "p3"]) == ["p1"]

    cache = tmp_path / "cache.jsonl"
    cached_rows = [
        {"id": "p1", "caption": "c", "target_text": "A", "image_path": "x"},
        {"id": "p2", "caption": "c", "target_text": "B", "image_path": "y"},
    ]
    cache.write_text("\n".join(json.dumps(row) for row in cached_rows) + "\n", encoding="utf-8")
    # A matching cache returns rows before touching the converter config.
    assert module.build_heldout_rows(None, ["p2", "p1"], cache) == cached_rows

    checkpoint = tmp_path / "tiny.pt"
    model = AsciiGPT(small_config(conditioning="image_caption"))
    torch.save({"model_state": model.state_dict(), "config": model.config.to_dict(), "vocab": {"cat": 2}}, checkpoint)
    loaded, payload = module.load_model_checkpoint(checkpoint)
    assert loaded.config.conditioning == "image_caption"
    assert payload["vocab"] == {"cat": 2}

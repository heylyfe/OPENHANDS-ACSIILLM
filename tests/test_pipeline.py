from __future__ import annotations

import json

from asciigpt.pipeline.export import export_dataset
from asciigpt.pipeline.generate import generate
from asciigpt.pipeline.splits import assign_split, split_records
from asciigpt.pipeline.state import StateStore
from asciigpt.pipeline.validate import validate_candidates
from asciigpt.utils import read_jsonl


def test_split_assignment_is_deterministic():
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    first = [assign_split(f"id{i}", ratios, seed=1) for i in range(200)]
    second = [assign_split(f"id{i}", ratios, seed=1) for i in range(200)]
    assert first == second
    counts = {name: first.count(name) for name in ratios}
    assert counts["train"] > counts["val"]


def test_split_records_keeps_groups_together():
    records = [{"id": f"a{i}", "source_image": "same.jpg"} for i in range(5)]
    splits = split_records(records, {"train": 0.5, "val": 0.5, "test": 0.0}, group_key=lambda r: r["source_image"])
    assert len(splits["train"]) + len(splits["val"]) == 5
    assert not splits["test"]


def test_state_store_roundtrip(tmp_path):
    path = tmp_path / "state.jsonl"
    store = StateStore(path)
    key = StateStore.make_key("item", "conv", "hash", 64)
    store.mark(key, "done", example_id="x")
    reopened = StateStore(path)
    assert reopened.is_done(key)
    assert reopened.summary() == {"done": 1}


def test_generate_validate_export_end_to_end(pipeline_config):
    summary = generate(pipeline_config, allow_vlm=False)
    assert summary["categories"]["general_object"]["done"] == 1
    assert summary["categories"]["line_art"]["done"] == 1
    candidates = list(read_jsonl(pipeline_config.path("paths.staging") / "candidates.jsonl"))
    assert len(candidates) == 2

    validation = validate_candidates(pipeline_config)
    assert validation["accepted"] == 2, validation["rejection_reasons"]
    assert validation["rejected"] == 0

    stats = export_dataset(pipeline_config)
    assert stats["total"] == 2
    assert sum(stats["splits"].values()) == 2
    dataset = list(read_jsonl(pipeline_config.path("paths.dataset") / "dataset.jsonl"))
    assert {row["category"] for row in dataset} == {"general_object", "line_art"}
    for row in dataset:
        assert row["caption"]
        assert row["ascii_output"]
        assert row["source"]
        assert row["rendering_mode"] in {"classic_ascii", "line_art"}
        assert row["license"] == "project_authored"
        assert row["metrics"]
    assert (pipeline_config.path("paths.dataset") / "README.md").exists()
    assert len(list(read_jsonl(pipeline_config.path("paths.dataset") / "licenses.jsonl"))) == 2


def test_generate_is_resumable(pipeline_config):
    generate(pipeline_config, allow_vlm=False)
    again = generate(pipeline_config, allow_vlm=False)
    assert again["categories"]["general_object"]["skipped"] == 1
    candidates = list(read_jsonl(pipeline_config.path("paths.staging") / "candidates.jsonl"))
    assert len(candidates) == 2


def test_force_regenerates(pipeline_config):
    generate(pipeline_config, allow_vlm=False)
    forced = generate(pipeline_config, allow_vlm=False, force=True)
    assert forced["categories"]["general_object"]["done"] == 1
    candidates = list(read_jsonl(pipeline_config.path("paths.staging") / "candidates.jsonl"))
    assert len(candidates) == 4  # staging is append-only; validation dedupes by id


def test_validate_uses_latest_regenerated_candidate(pipeline_config):
    """A forced regeneration must replace the stale candidate during validation."""
    generate(pipeline_config, allow_vlm=False)
    captions = pipeline_config.path("paths.sources") / "captions.jsonl"
    captions.write_text(
        '{"id": "object_gradient", "caption": "A regenerated caption describing a smooth grey gradient with one bright soft blob in the upper middle of the frame."}\n'
    )
    generate(pipeline_config, allow_vlm=False, force=True)
    validation = validate_candidates(pipeline_config)
    assert validation["accepted"] == 2
    accepted = list(read_jsonl(pipeline_config.path("paths.dataset") / "accepted.jsonl"))
    row = next(r for r in accepted if r["category"] == "general_object")
    assert row["caption"].startswith("A regenerated caption")


def test_requirements_cap_opencv_below_five():
    """OpenCV 5 wheels lack the Haar cascade XML files FaceDetector needs."""
    from pathlib import Path

    requirements = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text()
    line = next(l for l in requirements.splitlines() if l.startswith("opencv-python-headless"))
    assert "<5" in line


def test_export_drops_malformed_rows(pipeline_config, tmp_path):
    accepted = tmp_path / "accepted.jsonl"
    accepted.write_text(
        json.dumps({"id": "bad", "category": "face", "caption": "", "ascii_output": "",
                    "source": "x", "rendering_mode": "classic_ascii", "width": 0, "height": 0,
                    "quality_score": None}) + "\n"
    )
    stats = export_dataset(pipeline_config, accepted_path=accepted, output_dir=tmp_path / "out")
    assert stats["total"] == 0
    assert stats["dropped_invalid"] >= 0


def test_small_datasets_still_get_val_and_test_examples():
    from asciigpt.pipeline.splits import split_records

    records = [{"id": f"item_{i}"} for i in range(12)]
    splits = split_records(records, {"train": 0.8, "val": 0.15, "test": 0.05}, seed=1337)
    assert splits["val"], "validation split must not be empty"
    assert splits["test"], "test split must not be empty"
    assert sum(len(v) for v in splits.values()) == 12
    # Same seed, same assignment: splits never reshuffle on regeneration.
    again = split_records(records, {"train": 0.8, "val": 0.15, "test": 0.05}, seed=1337)
    assert [r["id"] for r in again["test"]] == [r["id"] for r in splits["test"]]

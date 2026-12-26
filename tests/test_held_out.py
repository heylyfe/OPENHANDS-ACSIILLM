from __future__ import annotations

import json

from asciigpt.sources import SourceItem


class _Config:
    def __init__(self, root):
        self.root = root

    def path(self, name):
        assert name == "paths.state"
        return self.root


def _items(n):
    return [
        SourceItem(id=f"portrait_{i:03d}", path=f"images/{i}.jpg", category="face")
        for i in range(n)
    ]


def test_select_held_out_is_deterministic_and_respects_captions():
    from asciigpt.held_out import select_held_out

    items = _items(8)
    captioned = [item.id for item in items[2:]]
    picked = select_held_out(items, size=4, seed=1337, captioned_ids=captioned)
    again = select_held_out(items, size=4, seed=1337, captioned_ids=captioned)
    assert [item.id for item in picked] == [item.id for item in again]
    assert len(picked) == 4
    assert {item.id for item in picked} <= set(captioned)
    assert all(item.id != "portrait_000" for item in picked)


def test_select_held_out_requires_enough_eligible_items():
    import pytest
    from asciigpt.held_out import select_held_out

    with pytest.raises(ValueError, match="need 5 eligible"):
        select_held_out(_items(3), size=5)
    with pytest.raises(ValueError, match="need 3 eligible"):
        select_held_out(_items(6), size=3, captioned_ids=["portrait_001", "portrait_002"])


def test_write_and_load_held_out_roundtrip(tmp_path):
    from asciigpt.held_out import load_held_out_ids, write_held_out

    config = _Config(tmp_path)
    payload = write_held_out(config, ["b", "a"], seed=7, note="test")
    assert payload["count"] == 2
    assert payload["ids"] == ["a", "b"]
    assert (tmp_path / "held_out.json").exists()
    assert load_held_out_ids(config) == ["a", "b"]
    assert json.loads((tmp_path / "held_out.json").read_text())["seed"] == 7


def test_split_portrait_items_uses_recorded_split_and_rejects_overlap(tmp_path):
    import pytest
    from asciigpt.held_out import split_portrait_items, write_held_out

    config = _Config(tmp_path)
    items = _items(6)
    write_held_out(config, ["portrait_001", "portrait_003", "portrait_005"])
    train, val, source = split_portrait_items(config, items, seed=1337)
    assert source == "held_out_file"
    assert [item.id for item in val] == ["portrait_001", "portrait_003", "portrait_005"]
    assert [item.id for item in train] == ["portrait_000", "portrait_002", "portrait_004"]
    assert not ({item.id for item in train} & {item.id for item in val})

    write_held_out(config, ["portrait_999"])
    with pytest.raises(RuntimeError, match="missing from the face manifest"):
        split_portrait_items(config, items)


def test_split_portrait_items_falls_back_without_split_file(tmp_path):
    from asciigpt.held_out import split_portrait_items

    config = _Config(tmp_path)
    train, val, source = split_portrait_items(config, _items(10), seed=1337, val_fraction=0.2)
    assert source == "deterministic_seed"
    assert len(val) == 2
    assert len(train) == 8
    assert not ({item.id for item in train} & {item.id for item in val})


def test_benchmark_select_test_items_prefers_recorded_split(tmp_path):
    from asciigpt.pipeline.benchmark import select_test_items
    from asciigpt.sources import SourceManifest, SourceItem

    root = tmp_path
    sources = root / "data" / "sources"
    state = root / "data" / "state"
    state.mkdir(parents=True)
    (root / "data" / "sources" / "portraits" / "images").mkdir(parents=True)
    manifest = SourceManifest(sources / "manifest.jsonl", root)
    for i in range(6):
        path = f"data/sources/portraits/images/{i}.jpg"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(b"x")
        manifest.upsert(SourceItem(id=f"portrait_{i}", path=path, category="face"))
    manifest.save()
    (state / "held_out.json").write_text(json.dumps({"ids": ["portrait_0", "portrait_4"]}))

    class Config:
        repo_root = root

        def path(self, name):
            return {
                "paths.sources": sources,
                "paths.state": state,
                "paths.reports": root / "data" / "reports",
            }[name]

    chosen = select_test_items(Config())
    assert [item.id for item in chosen] == ["portrait_0", "portrait_4"]

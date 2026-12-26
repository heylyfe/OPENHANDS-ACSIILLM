

def test_pool_text_halves_the_grid_and_keeps_density():
    from asciigpt.ascii_art import ink_grid
    from asciigpt.asciinet.finetune import pool_text

    source = "\n".join("".join("@" if (r + c) % 2 else "." for c in range(8)) for r in range(8))
    pooled = pool_text(source, rows=4, cols=4, charset=" .:-=+*#%@")
    assert pooled.count("\n") + 1 == 4
    assert max(len(line) for line in pooled.split("\n")) == 4
    dense, _ = ink_grid("@")
    pooled_grid, _ = ink_grid(pooled)
    assert pooled_grid.max() <= dense.max()
    assert pooled_grid.min() >= 0.0


def test_pool_text_solid_block_stays_solid():
    from asciigpt.ascii_art import ink_grid
    from asciigpt.asciinet.finetune import pool_text

    pooled = pool_text("\n".join("@" * 6 for _ in range(6)), rows=3, cols=3, charset=" .:-=+*#%@")
    grid, _ = ink_grid(pooled)
    assert grid.shape == (3, 3)
    assert float(grid.min()) > 0.8


def test_teacher_mode_overrides_reach_the_cache_fingerprint(tmp_path):
    from asciigpt.asciinet.finetune import cache_paths

    npz, meta = cache_paths(tmp_path, 128, "train")
    assert npz.name == "portrait_cache_train_128c.npz"
    assert meta.name == "portrait_cache_train_128c.json"
    assert cache_paths(tmp_path, 128, "val")[0].name != npz.name


def test_cache_paths_separate_different_corpora(tmp_path):
    """Two runs over different portrait sets must not share a cache file.

    The npz is read lazily, so a run that started earlier keeps decompressing
    from the file mid-training; a later run over a different corpus rewriting the
    same path surfaced as BadZipFile at step 175 of a real run.
    """
    from asciigpt.asciinet.finetune import cache_paths

    first = cache_paths(tmp_path, 128, "train", "aaaa1111bbbb")
    second = cache_paths(tmp_path, 128, "train", "cccc2222dddd")
    assert first[0] != second[0]
    assert first[0] == cache_paths(tmp_path, 128, "train", "aaaa1111bbbb")[0]
    assert first[0].stem.startswith("portrait_cache_train_128c_")

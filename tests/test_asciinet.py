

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


def test_glyph_font_falls_back_to_setup_cached_font(tmp_path, monkeypatch):
    """Bare Linux containers have no system fonts; use the cached DejaVu copy."""
    import sys
    import types

    from asciigpt.asciinet import ensure_glyph_font

    fake_glyphs = types.ModuleType("asciiart.glyphs")

    def missing_font() -> str:
        raise FileNotFoundError("No monospace font found; pass font_path explicitly.")

    fake_glyphs.find_font = missing_font
    fake_pkg = types.ModuleType("asciiart")
    fake_pkg.glyphs = fake_glyphs
    monkeypatch.setitem(sys.modules, "asciiart", fake_pkg)
    monkeypatch.setitem(sys.modules, "asciiart.glyphs", fake_glyphs)
    cached = tmp_path / ".cache" / "fonts" / "DejaVuSansMono.ttf"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"font")
    assert ensure_glyph_font(tmp_path) == str(cached)
    assert fake_glyphs.find_font() == str(cached)


def test_glyph_font_missing_everywhere_explains_fix(tmp_path, monkeypatch):
    import sys
    import types

    import pytest

    from asciigpt.asciinet import ensure_glyph_font

    fake_glyphs = types.ModuleType("asciiart.glyphs")

    def missing_font() -> str:
        raise FileNotFoundError("No monospace font found")

    fake_glyphs.find_font = missing_font
    fake_pkg = types.ModuleType("asciiart")
    fake_pkg.glyphs = fake_glyphs
    monkeypatch.setitem(sys.modules, "asciiart", fake_pkg)
    monkeypatch.setitem(sys.modules, "asciiart.glyphs", fake_glyphs)
    with pytest.raises(FileNotFoundError, match="setup_asciinet.sh"):
        ensure_glyph_font(tmp_path)


def test_teacher_option_overrides_are_resolved():
    from asciigpt.asciinet.finetune import teacher_options_for

    class Config:
        def section(self, name):
            assert name == "asciinet_finetune"
            return {"teacher": {"local_contrast": 0.6, "edge_sensitivity": 0.88, "fade_background": True}}

    resolved = teacher_options_for(
        Config(), no_fade=True, local_contrast=0.8, edge_sensitivity=1.0, mode="pipeline"
    )
    assert resolved["fade_background"] is False
    assert resolved["local_contrast"] == 0.8
    assert resolved["edge_sensitivity"] == 1.0
    assert resolved["mode"] == "pipeline"
    assert teacher_options_for(Config())["fade_background"] is True


def test_finetune_cli_parses_teacher_overrides():
    from asciigpt.cli import build_parser

    args = build_parser().parse_args([
        "finetune", "--teacher-no-fade", "--teacher-local-contrast", "0.8",
        "--teacher-edge-sensitivity", "1.0", "--teacher-mode", "pipeline",
    ])
    assert args.teacher_no_fade is True
    assert args.teacher_local_contrast == 0.8
    assert args.teacher_edge_sensitivity == 1.0
    assert args.teacher_mode == "pipeline"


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

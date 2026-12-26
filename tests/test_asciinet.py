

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

    resolved = teacher_options_for(
        Config(), edge_sigma=1.0, min_edge_px=3, min_stroke_match=0.3, tone_weight=0.7
    )
    assert resolved["edge_sigma"] == 1.0
    assert resolved["min_edge_px"] == 3
    assert resolved["min_stroke_match"] == 0.3
    assert resolved["tone_weight"] == 0.7


def test_teacher_pipeline_options_pass_through():
    from asciigpt.asciinet.finetune import teacher_pipeline_options

    opts = teacher_pipeline_options({
        "edge_sigma": 1.0, "min_edge_px": 3, "min_stroke_match": 0.3,
        "tone_weight": 0.7, "fade_background": False,
    })
    assert opts["edge_sigma"] == 1.0
    assert opts["min_edge_px"] == 3
    assert opts["min_stroke_match"] == 0.3
    assert opts["tone_weight"] == 0.7
    assert opts["focus"] == "off"
    assert "fade_background" not in opts
    defaults = teacher_pipeline_options({})
    assert defaults["edge_sensitivity"] == 0.88
    assert defaults["min_stroke_match"] == 0.45


def test_benchmark_teacher_options_follow_the_latest_run(tmp_path):
    import json
    from asciigpt.pipeline.benchmark import finetune_run_teacher

    class Config:
        def path(self, name):
            assert name == "paths.reports"
            return tmp_path

        def section(self, name):
            assert name == "asciinet_finetune"
            return {"teacher": {"fade_background": True}}

    assert finetune_run_teacher(Config())["fade_background"] is True
    report_dir = tmp_path / "training"
    report_dir.mkdir()
    (report_dir / "asciinet_face_finetuned.json").write_text(
        json.dumps({"teacher": {"fade_background": False, "local_contrast": 0.6}})
    )
    assert finetune_run_teacher(Config())["fade_background"] is False


def test_edge_brightness_loss_is_zero_for_identical_and_grows_with_mismatch():
    import torch
    from asciigpt.asciinet.finetune import edge_brightness_loss

    torch.manual_seed(0)
    target = torch.rand(2, 10, 12)
    assert float(edge_brightness_loss(target, target)) == 0.0
    shifted = torch.roll(target, shifts=2, dims=2)
    loss = float(edge_brightness_loss(shifted, target))
    assert loss > 0.0
    assert loss > float(edge_brightness_loss(target * 0.98, target))


def test_edge_loss_cli_flag_parses():
    from asciigpt.cli import build_parser

    args = build_parser().parse_args(["finetune", "--edge-loss-weight", "0.5"])
    assert args.edge_loss_weight == 0.5


def test_edge_cell_weights_focus_contours():
    import numpy as np
    from asciigpt.asciinet.finetune import edge_cell_weights

    charset = " .:-=+*#%@"
    rows, cols = 12, 12
    ids = np.zeros((2, rows, cols), dtype=np.int16)
    ids[:, :, 6:] = len(charset) - 1  # a hard vertical density step
    ids[1, :, :] = 0  # flat grid has no edges
    weights = edge_cell_weights(ids, charset)
    assert weights.shape == ids.shape
    assert abs(float(weights.mean()) - 1.0) < 1e-5
    assert weights[0].max() > weights[0].min()
    assert float(weights[0][:, 5:7].mean()) > float(weights[0][:, :3].mean())
    assert float(np.ptp(weights[1])) < 1e-6


def test_finetune_cli_parses_teacher_overrides():
    from asciigpt.cli import build_parser

    args = build_parser().parse_args([
        "finetune", "--teacher-no-fade", "--teacher-local-contrast", "0.8",
        "--teacher-edge-sensitivity", "1.0", "--teacher-mode", "pipeline",
        "--teacher-edge-sigma", "1.0", "--teacher-min-edge-px", "3",
        "--teacher-min-stroke-match", "0.3", "--teacher-tone-weight", "0.7",
    ])
    assert args.teacher_no_fade is True
    assert args.teacher_local_contrast == 0.8
    assert args.teacher_edge_sensitivity == 1.0
    assert args.teacher_mode == "pipeline"
    assert args.teacher_edge_sigma == 1.0
    assert args.teacher_min_edge_px == 3
    assert args.teacher_min_stroke_match == 0.3
    assert args.teacher_tone_weight == 0.7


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

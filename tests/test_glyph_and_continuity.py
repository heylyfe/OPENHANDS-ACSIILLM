from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from asciigpt.asciigpt_model import (
    CHAR_TO_INDEX,
    N_CHARS,
    PAD_ID,
    AsciiGPT,
    AsciiGPTConfig,
    config_for_preset,
)
from asciigpt.train_gpt import (
    build_allowed_glyphs,
    continuity_loss,
    glyph_class_loss,
)


def load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def small_config(**overrides):
    values = dict(
        grid_cols=8,
        grid_rows=4,
        d_model=24,
        n_layers=2,
        n_heads=2,
        dim_feedforward=48,
        caption_dim=12,
        caption_max_len=6,
        vocab_size=16,
        style_vocab_size=2,
        patch_size=2,
        local_attention_radius=1,
    )
    values.update(overrides)
    return config_for_preset("tiny", **values)


def confident_logits(targets: torch.Tensor, vocab: int = N_CHARS, squeeze: float = 8.0):
    logits = torch.full((*targets.shape, vocab), -squeeze)
    logits.scatter_(2, targets.unsqueeze(-1), squeeze)
    return logits


def test_continuity_loss_prefers_matching_neighbour_ink():
    # 1x4 grid: target has two adjacent inked cells then two blank cells.
    targets = torch.tensor(
        [[
            CHAR_TO_INDEX[":"],
            CHAR_TO_INDEX["@"],
            CHAR_TO_INDEX[" "],
            CHAR_TO_INDEX[" "],
        ]]
    )
    good = confident_logits(targets)
    # Bad prediction: ink on cells 0 and 2 (isolated, not adjacent like target).
    bad_targets = targets.clone()
    bad_targets[0, 2] = CHAR_TO_INDEX["#"]
    bad = confident_logits(bad_targets)
    good_loss = float(continuity_loss(good, targets, grid_rows=1, grid_cols=4))
    bad_loss = float(continuity_loss(bad, targets, grid_rows=1, grid_cols=4))
    assert good_loss < bad_loss


def test_glyph_class_loss_prefers_same_ink_weight_class():
    targets = torch.tensor([[CHAR_TO_INDEX["@"], CHAR_TO_INDEX["@"]], [CHAR_TO_INDEX["@"], CHAR_TO_INDEX[" "]]])
    # '@' is heavy class; '.' and ' ' are light/blank.
    same_class = torch.full((2, 2, N_CHARS), -8.0)
    same_class[..., CHAR_TO_INDEX["@"]] = 8.0
    same_class[..., CHAR_TO_INDEX[" "]] = 8.0
    same_class[0, 0, CHAR_TO_INDEX[" "]] = -8.0
    same_class[0, 1, CHAR_TO_INDEX[" "]] = -8.0
    same_class[1, 0, CHAR_TO_INDEX[" "]] = -8.0
    wrong_class = torch.full((2, 2, N_CHARS), -8.0)
    wrong_class[..., CHAR_TO_INDEX["."]] = 8.0
    wrong_class[1, 1, CHAR_TO_INDEX["."]] = -8.0
    wrong_class[1, 1, CHAR_TO_INDEX[" "]] = 8.0
    good = float(glyph_class_loss(same_class, targets))
    bad = float(glyph_class_loss(wrong_class, targets))
    assert good < bad


def test_build_allowed_glyphs_picks_top_nonblank_types():
    targets = torch.tensor(
        [
            [0, CHAR_TO_INDEX["@"], CHAR_TO_INDEX["@"], CHAR_TO_INDEX["."], PAD_ID],
            [0, CHAR_TO_INDEX["@"], CHAR_TO_INDEX["|"], CHAR_TO_INDEX["."], CHAR_TO_INDEX["|"]],
            [0, CHAR_TO_INDEX["|"], CHAR_TO_INDEX["|"], PAD_ID, PAD_ID],
        ]
    )
    allowed = build_allowed_glyphs(targets, 2, [0, 1, 2])
    assert set(allowed) == {"@", "|"}
    assert " " not in allowed
    assert build_allowed_glyphs(targets, 0, [0, 1, 2]) == ""


def test_glyph_cap_limits_generated_chars_and_default_keeps_old_config():
    config = small_config(
        conditioning="text_style",
        decoder="masked_cell",
        grid_cols=8,
        grid_rows=4,
        use_pad_token=True,
        allowed_glyphs="@",
    )
    model = AsciiGPT(config)
    caption = torch.zeros((2, 6), dtype=torch.long)
    style = torch.zeros(2, dtype=torch.long)
    for mode in ("sample", "argmax"):
        generated = model.generate(
            None, caption, style_ids=style, decode_mode=mode, temperature=0.9, top_k=20
        )
        assert generated.shape == (2, 32)
        for value in generated.flatten().tolist():
            assert value in {0, CHAR_TO_INDEX["@"], PAD_ID}
    # Legacy config without allowed_glyphs still parses with no cap.
    legacy = AsciiGPTConfig.from_dict({"grid_cols": 8, "grid_rows": 4, "d_model": 24, "n_layers": 1, "n_heads": 2, "dim_feedforward": 48})
    assert legacy.allowed_glyphs == ""


def test_density_buckets_for_derived_target_text():
    module = load_script("import_converter_targets.py")
    blank = "\n".join([" " * 48] * 24)
    # 10% ink: 115 of 1152 cells in the first rows.
    lines = []
    for y in range(24):
        if y < 3:
            lines.append("@" * 38 + " " * 10)
        else:
            lines.append(" " * 48)
    ten_percent = "\n".join(lines)  # 114/1152 = 9.9%
    buckets = module.density_buckets([blank, ten_percent])
    assert buckets["0-10%"] == 2
    assert sum(buckets.values()) == 2
    assert module.density_for_text(blank) == 0.0
    dense = "\n".join(["@" * 48] * 24)
    assert module.density_buckets([dense])[">50%"] == 1

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from asciigpt.asciigpt_model import (
    N_CHARS,
    AsciiGPT,
    AsciiGPTConfig,
    config_for_preset,
)
from asciigpt.train_gpt import (
    DENSITY_BUCKET_LABELS,
    DENSITY_DEFAULT_BUCKET_WEIGHTS,
    EncodedData,
    _loss_and_accuracy,
    build_density_sampling_report,
    contour_loss,
    density_bucket_counts,
    ink_amount_loss,
    plan_density_balanced_epoch,
    sample_density_balanced_indices,
    train_epochs,
)
from asciigpt.train_gpt import encode_caption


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


def confident_logits(targets: torch.Tensor, vocab: int, squeeze: float = 10.0) -> torch.Tensor:
    logits = torch.full((*targets.shape, vocab), -squeeze)
    logits.scatter_(2, targets.unsqueeze(-1), squeeze)
    return logits


def test_density_bucket_counts_and_balanced_sampling_prefers_sparse_buckets():
    # 0-10%: 10 rows, 10-25%: 4 rows, 25-50%: 10 rows, >50%: 60 rows.
    densities = torch.tensor(
        [0.05] * 10 + [0.18] * 4 + [0.35] * 10 + [0.90] * 60, dtype=torch.float32
    )
    train_idx = list(range(10, 84))  # drops the sparse 0-10% rows from training
    counts = density_bucket_counts(densities, train_idx)
    assert counts == {"0-10%": 0, "10-25%": 4, "25-50%": 10, ">50%": 60}

    plan = plan_density_balanced_epoch(
        train_idx,
        densities,
        epoch_size=50,
        weights=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        max_row_repeats=2,
    )
    assert sum(int(item["draws"] or 0) for item in plan.values()) == 50
    assert plan["0-10%"]["draws"] == 0
    assert plan["10-25%"]["draws"] == 4 * 2  # capped at max_row_repeats
    assert plan["25-50%"]["draws"] == 20
    sparse_draws = plan["10-25%"]["draws"] + plan["25-50%"]["draws"]
    natural_sparse_share = (4 + 10) / len(train_idx)
    assert sparse_draws / 50 > natural_sparse_share  # sparse buckets are upweighted

    sampled = sample_density_balanced_indices(
        train_idx,
        densities,
        epoch_seed=123,
        epoch_size=50,
        weights=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        max_row_repeats=2,
    )
    assert len(sampled) == 50
    assert set(sampled) <= set(train_idx)
    row_counts: dict[int, int] = {}
    for index in sampled:
        row_counts[index] = row_counts.get(index, 0) + 1
    assert max(row_counts.values()) <= 2  # per-row repeat cap holds
    assert 0 not in row_counts and min(sampled) >= 10  # excluded rows are never drawn
    again = sample_density_balanced_indices(
        train_idx,
        densities,
        epoch_seed=123,
        epoch_size=50,
        weights=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        max_row_repeats=2,
    )
    assert sampled == again
    other = sample_density_balanced_indices(
        train_idx,
        densities,
        epoch_seed=124,
        epoch_size=50,
        weights=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        max_row_repeats=2,
    )
    assert sampled != other

    report = build_density_sampling_report(
        densities,
        train_idx,
        [0, 1, 11, 12],
        balanced=True,
        epoch_size=50,
        weights=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        max_row_repeats=2,
    )
    assert report is not None
    assert report["train_counts"] == counts  # counts before sampling
    assert report["effective_epoch_counts"] == {
        label: int(plan[label]["draws"] or 0) for label in DENSITY_BUCKET_LABELS
    }
    assert sum(report["effective_epoch_counts"].values()) == 50  # counts after sampling
    assert report["val_counts"] == {"0-10%": 2, "10-25%": 2, "25-50%": 0, ">50%": 0}


def test_density_plan_validates_inputs_and_unlimited_epoch():
    densities = torch.tensor([0.05, 0.18, 0.35, 0.90, 0.92])
    with pytest.raises(ValueError):
        plan_density_balanced_epoch([0, 1, 2], densities, epoch_size=10, weights=(1.0, 0.0))
    with pytest.raises(ValueError):
        plan_density_balanced_epoch([0, 1, 2], densities, epoch_size=10, max_row_repeats=0)
    with pytest.raises(ValueError):
        plan_density_balanced_epoch([], densities, epoch_size=10)
    sampled = sample_density_balanced_indices(
        [0, 1, 2, 3, 4], densities, epoch_seed=5, epoch_size=7
    )
    assert len(sampled) == 7
    assert set(sampled) <= {0, 1, 2, 3, 4}


def test_ink_amount_loss_matches_target_count():
    rows, cols = 2, 4
    n_cells = rows * cols
    target = torch.zeros((2, n_cells), dtype=torch.long)
    target[:, [1, 2]] = 5  # 2 ink cells per row, 8 blanks
    target[1, [4, 5]] = 95  # PAD cells count as blank
    target[1, [6, 7]] = 7  # row 1 has 4 ink cells in total

    # For the amount loss PAD and space are both blank, so PAD target cells are
    # predicted as spaces in the matching grid.
    matching_target = target.clone()
    matching_target[matching_target == 95] = 0
    matching = confident_logits(matching_target, N_CHARS + 1)
    assert float(ink_amount_loss(matching, target, pad_id=95)) < 1e-3

    all_ink = torch.full((2, n_cells, N_CHARS + 1), -10.0, requires_grad=True)
    with torch.no_grad():
        all_ink[:, :, 5] = 10.0
    over = float(ink_amount_loss(all_ink, target, pad_id=95).detach())
    # Row 0: 8 - 2 = 6 extra; row 1: 8 - 4 = 4 extra; mean gap 5/8 = 0.625.
    assert over == pytest.approx(5 / n_cells, abs=1e-3)

    all_blank = torch.full((2, n_cells, N_CHARS + 1), -10.0)
    all_blank[:, :, 0] = 10.0
    under = float(ink_amount_loss(all_blank, target, pad_id=95))
    # Row 0: 2 missing; row 1: 4 missing; mean gap 3/8 = 0.375.
    assert under == pytest.approx(3 / n_cells, abs=1e-3)
    assert over > under > float(ink_amount_loss(matching, target, pad_id=95))

    loss = ink_amount_loss(all_ink, target, pad_id=95)
    loss.backward()
    assert all_ink.grad is not None and all_ink.grad.abs().sum() > 0


def test_contour_loss_blurred_mask_punishes_mismatch():
    rows, cols = 8, 8
    n_cells = rows * cols
    target = torch.zeros((1, n_cells), dtype=torch.long)
    target_rows, target_cols = [], []
    for y in range(2, 6):
        for x in range(2, 6):
            target_rows.append(y)
            target_cols.append(x)
    target[0, [y * cols + x for y, x in zip(target_rows, target_cols)]] = 5
    matching = confident_logits(target, N_CHARS)
    assert float(contour_loss(matching, target, grid_rows=rows, grid_cols=cols)) < 1e-3

    all_blank = torch.full((1, n_cells, N_CHARS), -10.0, requires_grad=True)
    with torch.no_grad():
        all_blank[:, :, 0] = 10.0
    empty_loss = float(contour_loss(all_blank, target, grid_rows=rows, grid_cols=cols).detach())

    shifted = torch.zeros((1, n_cells), dtype=torch.long)
    shifted[0, [y * cols + x for y in range(2, 6) for x in range(3, 7)]] = 5
    shifted_loss = float(
        contour_loss(
            confident_logits(shifted, N_CHARS), target, grid_rows=rows, grid_cols=cols
        )
    )

    corner = torch.zeros((1, n_cells), dtype=torch.long)
    corner[0, [0, 1, 8, 9]] = 5
    corner_loss = float(
        contour_loss(
            confident_logits(corner, N_CHARS), target, grid_rows=rows, grid_cols=cols
        )
    )
    match_loss = float(contour_loss(matching, target, grid_rows=rows, grid_cols=cols))
    assert match_loss < shifted_loss < empty_loss
    assert match_loss < corner_loss
    assert float(contour_loss(matching, target, grid_rows=rows, grid_cols=cols, blur_kernel=1)) < 1e-3
    with pytest.raises(ValueError):
        contour_loss(matching, target, grid_rows=rows, grid_cols=cols, blur_kernel=4)

    loss = contour_loss(all_blank, target, grid_rows=rows, grid_cols=cols)
    loss.backward()
    assert all_blank.grad is not None and all_blank.grad.abs().sum() > 0


def test_ink_amount_and_contour_losses_wire_into_training_loss():
    rows, cols = 3, 4
    n_cells = rows * cols
    target = torch.zeros((2, n_cells), dtype=torch.long)
    target[:, [4, 5, 6]] = 5
    blank = torch.full((2, n_cells, N_CHARS), -10.0, requires_grad=True)
    with torch.no_grad():
        blank[:, :, 0] = 10.0
    base, _, _ = _loss_and_accuracy(blank, target, grid_rows=rows, grid_cols=cols)
    with_amount, _, _ = _loss_and_accuracy(
        blank, target, ink_amount_weight=0.5, grid_rows=rows, grid_cols=cols
    )
    with_contour, _, _ = _loss_and_accuracy(
        blank, target, contour_weight=0.3, grid_rows=rows, grid_cols=cols
    )
    assert float(with_amount.detach()) > float(base.detach())
    assert float(with_contour.detach()) > float(base.detach())
    combined, _, _ = _loss_and_accuracy(
        blank,
        target,
        structure_weight=0.1,
        blank_class_weight=0.5,
        blank_penalty_weight=0.05,
        ink_amount_weight=0.5,
        contour_weight=0.3,
        contour_blur_kernel=5,
        grid_rows=rows,
        grid_cols=cols,
    )
    combined.backward()
    assert blank.grad is not None and blank.grad.abs().sum() > 0


def test_spatial_latent_text_style_forward_and_legacy_load():
    torch.manual_seed(0)
    caption_only = small_config(
        conditioning="text_style",
        style_vocab_size=2,
        spatial_latent_blocks=0,
    )
    base = AsciiGPT(caption_only)
    assert base.spatial_latent is None and len(base.spatial_blocks) == 0

    latent_config = small_config(
        conditioning="text_style",
        style_vocab_size=2,
        spatial_latent_blocks=1,
    )
    model = AsciiGPT(latent_config)
    assert model.spatial_latent is not None
    assert model.spatial_latent.shape == (1, latent_config.n_cells, latent_config.d_model)
    assert len(model.spatial_blocks) == 1
    assert "spatial_latent" in model.state_dict()
    assert model.parameter_count() > base.parameter_count()

    captions = torch.randint(1, 16, (2, latent_config.caption_max_len))
    styles = torch.zeros(2, dtype=torch.long)
    targets = torch.randint(0, N_CHARS, (2, latent_config.n_cells))
    logits = model(None, captions, targets, style_ids=styles)
    assert logits.shape == (2, latent_config.n_cells, N_CHARS)
    changed_captions = captions.clone()
    changed_captions[:, 0] = 3
    changed_logits = model(None, changed_captions, targets, style_ids=styles)
    assert not torch.allclose(logits, changed_logits, atol=1e-5)
    loss = logits.sum()
    loss.backward()
    assert model.spatial_latent is not None and model.spatial_latent.grad is not None
    assert model.spatial_latent.grad.abs().sum() > 0
    assert model.spatial_blocks[0].local_attn.qkv.weight.grad is not None

    # Old text/style checkpoint config without the field keeps strict loading.
    legacy_payload = {
        k: v for k, v in caption_only.to_dict().items() if k != "spatial_latent_blocks"
    }
    restored_config = AsciiGPTConfig.from_dict(legacy_payload)
    assert restored_config.spatial_latent_blocks == 0
    reloaded = AsciiGPT(restored_config)
    reloaded.load_state_dict(base.state_dict(), strict=True)
    assert reloaded.spatial_latent is None


def test_early_stopping_stops_when_validation_does_not_improve():
    torch.manual_seed(0)
    config = small_config(
        conditioning="text_style",
        style_vocab_size=1,
        grid_cols=8,
        grid_rows=4,
    )
    model = AsciiGPT(config)
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2}
    n = 4
    targets = torch.zeros((n, config.n_cells), dtype=torch.long)
    targets[:, :8] = 4
    data = EncodedData(
        images=None,
        captions=torch.tensor([encode_caption("cat", vocab, config.caption_max_len)] * n),
        targets=targets,
        ids=[f"t{i}" for i in range(n)],
        categories=["line_art"] * n,
        captions_raw=["cat"] * n,
        targets_text=[""] * n,
        source_keys=[f"s{i}" for i in range(n)],
        vocab=vocab,
        styles=torch.zeros(n, dtype=torch.long),
        style_tags=["line_art"] * n,
        style_vocab={"line_art": 0},
        ink_density=torch.full((n,), 8 / config.n_cells),
    )
    # lr=0 leaves the model unchanged, so validation loss never improves.
    stopped = train_epochs(
        model,
        data,
        [0, 1, 2],
        [3],
        epochs=5,
        batch_size=2,
        lr=0.0,
        weight_decay=0.0,
        seed=1,
        early_stopping_patience=1,
        log=lambda *_: None,
    )
    assert stopped["stopped_early"] is True
    assert stopped["epochs_run"] == 2
    assert len(stopped["history"]) == 2
    assert stopped["best_epoch"] == 1
    assert stopped["history"][0]["val_ink_gap"] is not None

    full = train_epochs(
        model,
        data,
        [0, 1, 2],
        [3],
        epochs=3,
        batch_size=2,
        lr=0.0,
        weight_decay=0.0,
        seed=1,
        log=lambda *_: None,
    )
    assert full["stopped_early"] is False
    assert full["epochs_run"] == 3


def test_cli_exposes_balanced_sampling_and_new_loss_flags():
    module = load_script("train_asciigpt.py")
    parser = module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.ink_amount_weight == 0.5
    assert defaults.contour_loss_weight == 0.3
    assert defaults.contour_blur_kernel == 5
    assert defaults.balanced_density_sampling is False
    assert defaults.density_epoch_size is None
    assert defaults.density_bucket_weights == DENSITY_DEFAULT_BUCKET_WEIGHTS
    assert defaults.density_max_row_repeats is None
    assert defaults.early_stopping_patience is None
    assert defaults.spatial_latent_blocks == 0

    args = parser.parse_args(
        [
            "--ink-amount-weight", "0.7",
            "--contour-loss-weight", "0.4",
            "--contour-blur-kernel", "7",
            "--balanced-density-sampling",
            "--density-epoch-size", "256",
            "--density-bucket-weights", "0.4,0.3,0.2,0.1",
            "--density-max-row-repeats", "3",
            "--early-stopping-patience", "2",
            "--spatial-latent-blocks", "2",
        ]
    )
    assert args.ink_amount_weight == 0.7
    assert args.contour_loss_weight == 0.4
    assert args.contour_blur_kernel == 7
    assert args.balanced_density_sampling is True
    assert args.density_epoch_size == 256
    assert args.density_bucket_weights == (0.4, 0.3, 0.2, 0.1)
    assert args.density_max_row_repeats == 3
    assert args.early_stopping_patience == 2
    assert args.spatial_latent_blocks == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["--density-bucket-weights", "0.5,0.5"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--density-bucket-weights", "-1,0,0,2"])

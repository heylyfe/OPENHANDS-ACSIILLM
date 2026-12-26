from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from asciigpt.asciigpt_eval import (
    BlankCollapseError,
    check_blank_collapse,
    evaluate_model_on_rows,
)
from asciigpt.asciigpt_model import AsciiGPT, AsciiGPTConfig, LocalCellAttention, config_for_preset
from asciigpt.train_gpt import (
    SampleRecord,
    _loss_and_accuracy,
    blank_penalty_loss,
    load_accepted_records,
    load_style_records,
    structure_loss,
    train_epochs,
)
from asciigpt.asciigpt_model import N_CHARS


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
        patch_size=2,
        local_attention_radius=1,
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


def test_local_cell_attention_only_sees_nearby_cells():
    torch.manual_seed(0)
    attn = LocalCellAttention(8, 2, radius=1, grid_rows=4, grid_cols=4)
    assert attn.neighbor_index.shape == (16, 9)
    # Cell (0, 0) sees itself and its 3 in-grid neighbours; out-of-grid slots masked.
    valid = attn.neighbor_mask[0].tolist()
    assert sum(valid) == 4
    assert 0 in attn.neighbor_index[0][attn.neighbor_mask[0]].tolist()
    assert 1 in attn.neighbor_index[0][attn.neighbor_mask[0]].tolist()
    assert 4 in attn.neighbor_index[0][attn.neighbor_mask[0]].tolist()
    assert 5 in attn.neighbor_index[0][attn.neighbor_mask[0]].tolist()
    assert not bool(attn.neighbor_mask[0, 0]) or bool(attn.neighbor_mask.all())
    attn.eval()
    x = torch.randn(1, 16, 8)
    base = attn(x)
    changed = x.clone()
    changed[:, 0] += 2.0  # cell (0, 0)
    out = attn(changed)
    # Cells outside Chebyshev distance 1 from (0, 0) do not change.
    far = [10, 11, 14, 15, 12, 13, 9]
    assert torch.allclose(base[:, far], out[:, far], atol=1e-6)
    # The changed cell and its neighbours do change.
    near = [0, 1, 4, 5]
    assert not torch.allclose(base[:, near], out[:, near], atol=1e-6)
    loss = base.sum()
    loss.backward()
    assert attn.qkv.weight.grad is not None and attn.qkv.weight.grad.abs().sum() > 0


def test_masked_decoder_with_local_attention_and_legacy_checkpoint_load():
    torch.manual_seed(0)
    config = small_config(conditioning="image_caption", patch_window=1)
    model = AsciiGPT(config)
    assert all(block.local_attn is not None for block in model.decoder_blocks)
    legacy_config = small_config(conditioning="image_caption", local_attention_radius=0)
    legacy = AsciiGPT(legacy_config)
    assert all(block.local_attn is None for block in legacy.decoder_blocks)
    assert model.parameter_count() > legacy.parameter_count()

    images = torch.rand(2, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.randint(1, 16, (2, config.caption_max_len))
    targets = torch.randint(0, N_CHARS, (2, config.n_cells))
    logits = model(images, captions, targets)
    assert logits.shape == (2, config.n_cells, N_CHARS)
    loss = logits.sum()
    loss.backward()
    assert model.decoder_blocks[0].local_attn.qkv.weight.grad is not None

    # Old masked checkpoint config has no local_attention_radius field.
    payload = {"model_state": legacy.state_dict(), "config": {k: v for k, v in legacy_config.to_dict().items() if k != "local_attention_radius"}}
    restored = AsciiGPTConfig.from_dict(payload["config"])
    assert restored.local_attention_radius == 0
    reloaded = AsciiGPT(restored)
    reloaded.load_state_dict(payload["model_state"], strict=True)
    assert reloaded.decoder_blocks[0].local_attn is None


def test_structure_loss_punishes_broken_or_empty_silhouette():
    rows, cols = 4, 6
    n = rows * cols
    # Target has a small vertical ink bar in the middle.
    target = torch.zeros(2, n, dtype=torch.long)
    target[:, [8, 9, 14, 15]] = 5
    matching = torch.full((2, n, N_CHARS), -8.0)
    matching.scatter_(2, target.unsqueeze(-1), 8.0)
    blank = torch.full((2, n, N_CHARS), -8.0, requires_grad=True)
    with torch.no_grad():
        blank[:, :, 0] = 8.0
    mismatched = matching.clone()
    mismatched[:, [0, 1, 2, 3, 4, 5]] = -8.0
    mismatched[:, [0, 1, 2, 3, 4, 5], 7] = 8.0
    loss_match = structure_loss(matching, target, grid_rows=rows, grid_cols=cols)
    loss_blank = structure_loss(blank, target, grid_rows=rows, grid_cols=cols)
    loss_mismatch = structure_loss(mismatched, target, grid_rows=rows, grid_cols=cols)
    assert float(loss_match) < float(loss_blank)
    assert float(loss_match) < float(loss_mismatch)
    assert float(loss_match) >= 0.0
    penalty = blank_penalty_loss(blank, target)
    assert float(penalty) > 0.9
    loss, _, _ = _loss_and_accuracy(
        blank, target, structure_weight=0.1, blank_class_weight=0.5, blank_penalty_weight=0.1,
        grid_rows=rows, grid_cols=cols,
    )
    loss.backward()
    assert blank.grad is not None and blank.grad.abs().sum() > 0


def test_pad_cells_count_as_blank_in_structure_and_penalty():
    target = torch.tensor([[0, 1, 95, 1]])
    logits = torch.zeros(1, 4, N_CHARS + 1)
    # Target has ink at cells 1 and 3 only; cell 2 is PAD (blank).
    penalty = blank_penalty_loss(logits, target, pad_id=95)
    # Two ink target cells; blank probability is space (1/96) plus PAD (1/96).
    assert pytest.approx(float(penalty), abs=1e-6) == 2 / 96
    loss = structure_loss(logits, target, pad_id=95, grid_rows=1, grid_cols=4)
    assert float(loss) >= 0.0


def test_blank_class_weight_and_penalty_change_training_loop(tmp_path):
    torch.manual_seed(0)
    config = small_config(conditioning="text_style", style_vocab_size=1, grid_cols=8, grid_rows=4)
    model = AsciiGPT(config)
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2}
    n = 4
    targets = torch.zeros((n, config.n_cells), dtype=torch.long)
    targets[:, :8] = 4  # sparse ink targets
    from asciigpt.train_gpt import EncodedData, encode_caption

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
    )
    before = [p.detach().clone() for p in model.parameters()]
    result = train_epochs(
        model,
        data,
        [0, 1, 2],
        [3],
        epochs=1,
        batch_size=2,
        lr=0.05,
        weight_decay=0.0,
        seed=1,
        structure_loss_weight=0.1,
        blank_class_weight=0.5,
        blank_penalty_weight=0.2,
        log=lambda *_: None,
    )
    assert result["history"][0]["train_loss"] > 0
    assert any(not torch.allclose(a, b) for a, b in zip(before, model.parameters()))


def test_check_blank_collapse_fails_loudly_and_passes_healthy():
    healthy = check_blank_collapse({"blank_acc": 0.5, "ink_f1": 0.5})
    assert healthy["blank_collapse"] is False
    with pytest.raises(BlankCollapseError) as excinfo:
        check_blank_collapse({"blank_acc": 0.9, "ink_f1": 0.1})
    text = str(excinfo.value)
    assert "blank collapse" in text and "blank_acc=0.9000" in text and "ink_f1=0.1000" in text
    # High blank accuracy is fine when ink F1 is healthy, and vice versa.
    assert check_blank_collapse({"blank_acc": 0.9, "ink_f1": 0.5})["blank_collapse"] is False
    assert check_blank_collapse({"blank_acc": 0.5, "ink_f1": 0.1})["blank_collapse"] is False
    with pytest.raises(BlankCollapseError):
        check_blank_collapse(
            {"blank_acc": 0.6, "ink_f1": 0.2}, max_blank_acc=0.55, min_ink_f1=0.3
        )


def test_cli_exposes_local_attention_and_loss_flags():
    module = load_script("train_asciigpt.py")
    parser = module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.local_attention_radius == 1
    assert defaults.structure_loss_weight == 0.1
    assert defaults.blank_class_weight == 0.5
    assert defaults.blank_penalty_weight == 0.05
    args = parser.parse_args(
        [
            "--local-attention-radius", "2",
            "--structure-loss-weight", "0.2",
            "--blank-class-weight", "0.4",
            "--blank-penalty-weight", "0.15",
        ]
    )
    assert args.local_attention_radius == 2
    assert args.structure_loss_weight == 0.2
    assert args.blank_class_weight == 0.4
    assert args.blank_penalty_weight == 0.15
    eval_module = load_script("evaluate_asciigpt_heldout.py")
    eval_parser = eval_module.build_parser()
    eval_defaults = eval_parser.parse_args([])
    assert eval_defaults.no_blank_check is False
    assert eval_defaults.blank_check_acc == 0.70
    assert eval_defaults.blank_check_min_ink_f1 == 0.35


def test_eval_script_raises_blank_collapse_after_writing_summary(tmp_path, monkeypatch):
    module = load_script("evaluate_asciigpt_heldout.py")
    checkpoint = tmp_path / "text.pt"
    model = AsciiGPT(small_config(conditioning="text_style", style_vocab_size=1))
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": model.config.to_dict(),
            "vocab": {"<pad>": 0, "<unk>": 1},
            "style_vocab": {"line_art": 0},
        },
        checkpoint,
    )
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "line_a",
                "category": "line_art",
                "caption": "a cat drawing",
                "ascii_output": "/\\\n\\/",
                "style": "line_art",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    held_payload = {"category": "line_art", "ids": ["line_a"]}
    held_file = tmp_path / "held.json"
    held_file.write_text(json.dumps(held_payload), encoding="utf-8")
    config_file = tmp_path / "pipeline.yaml"
    config_stub = tmp_path / "config_stub.py"
    import types

    monkeypatch.setattr(module, "load_held_out_ids", lambda config, name: ["line_a"])
    stub_config = types.SimpleNamespace(path=lambda key: tmp_path)
    monkeypatch.setattr(module, "load_config", lambda path, repo_root=None: stub_config)
    fake_metrics = {
        "char_acc": 0.5,
        "ink_acc": 0.02,
        "ink_f1": 0.05,
        "blank_acc": 0.95,
        "target_ink_cells": 10.0,
        "generated_ink_cells": 1.0,
    }

    def fake_eval(*args, **kwargs):
        return {
            "metrics": dict(fake_metrics),
            "per_sample": [{"id": "line_a", **fake_metrics, "generated_text": " ", "target_text": "/"}],
        }

    monkeypatch.setattr(module, "evaluate_model_on_rows", fake_eval)
    args = module.build_parser().parse_args(
        [
            "--task", "lineart",
            "--training-dataset", str(dataset),
            "--checkpoint", f"new={checkpoint}",
            "--out-dir", str(tmp_path / "out"),
            "--batch-size", "1",
        ]
    )
    with pytest.raises(BlankCollapseError, match="blank collapse check failed"):
        module.run_lineart_evaluation(args)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["blank_collapse_failures"]
    assert summary["models"]["new"]["blank_check"]["overall"]["blank_collapse"] is True
    assert (tmp_path / "out" / "new.json").exists()


def test_blank_logit_penalty_changes_argmax_only():
    config = small_config(
        grid_cols=4,
        grid_rows=2,
        decoder="masked_cell",
        conditioning="text_style",
        style_vocab_size=2,
        use_pad_token=True,
        blank_logit_penalty=0.0,
    )
    model = AsciiGPT(config)
    logits = torch.full((1, config.n_cells, model.output_size), -5.0)
    logits[..., 0] = 4.0  # space wins the raw argmax
    logits[..., 2] = 2.0  # letter 'a' is second
    model._forward_masked = lambda images, caption_ids, style_ids: logits  # type: ignore[method-assign]
    captions = torch.ones((1, config.caption_max_len), dtype=torch.long)
    styles = torch.zeros((1,), dtype=torch.long)
    raw = model.generate(None, captions, style_ids=styles, decode_mode="argmax")
    assert torch.all(raw == 0)
    model.config.blank_logit_penalty = 3.0
    penalized = model.generate(None, captions, style_ids=styles, decode_mode="argmax")
    assert torch.all(penalized == 2)
    sampled = model.generate(
        None,
        captions,
        style_ids=styles,
        decode_mode="sample",
        temperature=0.9,
        top_k=20,
        generator=torch.Generator().manual_seed(0),
    )
    assert sampled.shape == (1, config.n_cells)

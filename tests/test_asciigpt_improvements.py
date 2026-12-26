from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from asciigpt.asciigpt_model import (
    N_CHARS,
    PAD_ID,
    AsciiGPT,
    AttentiveCaptionEncoder,
    CaptionEncoder,
    config_for_preset,
    decode_grid,
    encode_grid,
    resample_ascii_to_grid_with_mask,
)
from asciigpt.train_gpt import run_training


def small_config(**overrides):
    values = dict(
        grid_cols=10,
        grid_rows=4,
        d_model=24,
        n_layers=1,
        n_heads=2,
        dim_feedforward=48,
        caption_dim=12,
        caption_max_len=6,
        vocab_size=16,
    )
    values.update(overrides)
    return config_for_preset("tiny", **values)


def test_padding_mask_and_pad_token_encoding():
    lines, mask = resample_ascii_to_grid_with_mask("A", rows=4, cols=5)
    assert lines[1] == "  A  "
    assert mask[1][2] is False
    assert sum(sum(row) for row in mask) == 19
    encoded = encode_grid(lines, pad_mask=mask, use_pad_token=True)
    assert encoded.count(PAD_ID) == 19
    assert encoded[1 * 5 + 2] == ord("A") - 32
    assert decode_grid(torch.tensor(encoded), rows=4, cols=5) == lines
    # Without the flag, tests and old checkpoints keep the 95-char grid encoding.
    assert encode_grid(["A "]) == [ord("A") - 32, 0]
    empty_lines, empty_mask = resample_ascii_to_grid_with_mask("   \n", rows=2, cols=3)
    assert all(all(row) for row in empty_mask)
    assert encode_grid(empty_lines, pad_mask=empty_mask, use_pad_token=True) == [PAD_ID] * 6


def test_pad_token_model_shapes_ids_and_decode():
    torch.manual_seed(0)
    config = small_config(use_pad_token=True)
    model = AsciiGPT(config)
    assert model.output_size == N_CHARS + 1
    assert model.bos_id == N_CHARS + 1
    assert model.pad_id == PAD_ID
    images = torch.rand(2, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.randint(1, 16, (2, config.caption_max_len))
    targets = torch.randint(0, N_CHARS + 1, (2, config.n_cells))
    logits = model(images, captions, targets)
    assert logits.shape == (2, config.n_cells, N_CHARS + 1)
    loss = F.cross_entropy(logits.reshape(-1, N_CHARS + 1), targets.reshape(-1))
    loss.backward()
    generated = model.generate(images, captions)
    assert generated.shape == (2, config.n_cells)
    assert int(generated.min()) >= 0 and int(generated.max()) <= PAD_ID
    argmax = model.generate(images, captions, decode_mode="argmax")
    assert int(argmax.max()) <= PAD_ID
    # PAD in a generated grid renders as blank space, not a content character.
    grid = decode_grid(torch.full((config.n_cells,), PAD_ID, dtype=torch.long), config.grid_rows, config.grid_cols)
    assert all(line.strip() == "" for line in grid)


def test_attentive_caption_encoder_boosts_caption_and_handles_empty_rows():
    torch.manual_seed(0)
    legacy = AsciiGPT(small_config(caption_encoder="legacy"))
    attentive = AsciiGPT(small_config(caption_encoder="attentive"))
    assert isinstance(legacy.caption_encoder, CaptionEncoder)
    assert isinstance(attentive.caption_encoder, AttentiveCaptionEncoder)
    assert attentive.parameter_count() > legacy.parameter_count()
    assert float(F.softplus(attentive.caption_encoder.gain.detach())) > 1.5
    captions = torch.randint(1, 16, (2, 6))
    captions[1] = 0  # all-padding caption row must not create NaN
    encoded = attentive.caption_encoder(captions)
    assert encoded.shape == (2, attentive.config.d_model)
    assert torch.isfinite(encoded).all()
    images = torch.rand(2, 3, attentive.config.grid_rows, attentive.config.grid_cols) * 2 - 1
    targets = torch.randint(0, N_CHARS, (2, attentive.config.n_cells))
    logits = attentive(images, captions, targets)
    loss = F.cross_entropy(logits.reshape(-1, N_CHARS), targets.reshape(-1))
    loss.backward()
    assert attentive.caption_encoder.gain.grad is not None
    assert attentive.generate(images, captions, decode_mode="argmax").shape == (2, attentive.config.n_cells)


def test_decode_mode_defaults_and_argmax_option():
    torch.manual_seed(0)
    config = small_config()
    model = AsciiGPT(config)
    images = torch.rand(2, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.randint(1, 16, (2, config.caption_max_len))
    default = model.generate(images, captions)
    assert default.shape == (2, config.n_cells)
    argmax = model.generate(images, captions, decode_mode="argmax")
    greedy_alias = model.generate(images, captions, decode_mode="greedy")
    per_cell_alias = model.generate(images, captions, decode_mode="per_cell_argmax")
    legacy_greedy = model.generate(images, captions, temperature=0.0)
    assert torch.equal(argmax, greedy_alias)
    assert torch.equal(argmax, per_cell_alias)
    assert torch.equal(argmax, legacy_greedy)
    seed = torch.Generator().manual_seed(42)
    sampled_a = model.generate(images, captions, temperature=0.9, top_k=20, generator=seed)
    seed = torch.Generator().manual_seed(42)
    sampled_b = model.generate(
        images, captions, decode_mode="sample", temperature=0.9, top_k=20, generator=seed
    )
    assert torch.equal(sampled_a, sampled_b)
    with pytest.raises(ValueError, match="temperature"):
        model.generate(images, captions, decode_mode="sample", temperature=0.0)
    with pytest.raises(ValueError, match="decode_mode"):
        model.generate(images, captions, decode_mode="bogus")


def test_improved_image_training_smoke(tmp_path):
    for index in range(4):
        Image.new("RGB", (8, 8), (30 * index, 80, 120)).save(tmp_path / f"img_{index}.png")
    rows = [
        {
            "id": f"face_{i}",
            "category": "face",
            "caption": f"a simple portrait number {i}",
            "ascii_output": " /\\ \n/  \\\n|__|",
            "source_image": f"img_{i}.png",
            "provenance": {"source_item_id": f"src_{i}"},
        }
        for i in range(4)
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = small_config(
        conditioning="image_caption", caption_encoder="attentive", use_pad_token=True
    )
    out = tmp_path / "improved.pt"
    report_dir = tmp_path / "report"
    report = run_training(
        dataset=dataset,
        repo_root=tmp_path,
        out_path=out,
        report_dir=report_dir,
        config=config,
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        sample_count=2,
        sample_temperature=0.9,
        sample_top_k=5,
        decode_mode="argmax",
        limit=None,
        overwrite=False,
        command="pytest improved image smoke",
        log=lambda *_: None,
    )
    assert report["mode"] == "image_caption"
    assert report["config"]["use_pad_token"] is True
    assert report["config"]["caption_encoder"] == "attentive"
    assert report["training"]["history"][0]["val_pad_acc"] is not None
    assert report["sampling"]["mode"] == "argmax"
    assert report["sampling"]["use_pad_token"] is True
    saved = torch.load(out, map_location="cpu", weights_only=False)
    assert saved["model_state"]["head.weight"].shape[0] == N_CHARS + 1
    assert "caption_encoder.gru.weight_ih_l0" in saved["model_state"]
    assert "patch_encoder.embed.weight" in saved["model_state"]
    assert "style_embedding.weight" in saved["model_state"]
    assert not any(key.startswith("image_encoder.") for key in saved["model_state"])
    assert report["samples"]
    for sample in report["samples"]:
        for key in ("generated_path", "target_path", "greedy_path"):
            assert Path(sample[key]).exists()
        assert Path(sample["generated_path"]).read_text() == Path(sample["greedy_path"]).read_text()


def test_cli_accepts_mode_decode_and_improvement_flags():
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_asciigpt.py"
    spec = importlib.util.spec_from_file_location("train_asciigpt_cli", script)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    parser = module.build_parser()
    args = parser.parse_args(
        [
            "--mode", "text_style",
            "--pad-token",
            "--caption-encoder", "attentive",
            "--decode-mode", "argmax",
        ]
    )
    assert args.mode == "text_style"
    assert args.use_pad_token is True
    assert args.caption_encoder == "attentive"
    assert args.decode_mode == "argmax"
    defaults = parser.parse_args([])
    assert defaults.mode == "image_caption"
    assert defaults.decode_mode == "sample"
    assert defaults.sample_temperature == 0.9
    assert defaults.sample_top_k == 20

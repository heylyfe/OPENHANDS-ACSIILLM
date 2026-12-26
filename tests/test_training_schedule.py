from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from asciigpt.asciigpt_model import (
    N_CHARS,
    AsciiGPT,
    AsciiGPTConfig,
    CausalBlock,
    config_for_preset,
    encode_caption,
)
from asciigpt.train_gpt import EncodedData, run_training, train_epochs


def test_fused_causal_attention_matches_kv_cache_streaming():
    torch.manual_seed(0)
    block = CausalBlock(16, 2, 32)
    block.eval()
    x = torch.randn(2, 6, 16)
    mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    full, _ = block(x, causal_mask=mask)
    prefix = 3
    prefix_mask = torch.triu(torch.ones(prefix, prefix, dtype=torch.bool), diagonal=1)
    prefix_out, cache = block(x[:, :prefix], causal_mask=prefix_mask)
    pieces = [prefix_out[:, -1:]]
    for position in range(prefix, 6):
        step_out, cache = block(x[:, position : position + 1], past_kv=cache, causal_mask=None)
        pieces.append(step_out)
    streamed = torch.cat(pieces, dim=1)
    assert torch.allclose(streamed, full[:, prefix - 1 :], atol=1e-5)
    changed = x.clone()
    changed[:, -1] += 10.0
    full_changed, _ = block(changed, causal_mask=mask)
    assert torch.allclose(full[:, :-1], full_changed[:, :-1], atol=1e-5)


def _synthetic_batch():
    torch.manual_seed(0)
    config = AsciiGPTConfig(
        grid_cols=8,
        grid_rows=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dim_feedforward=32,
        caption_dim=8,
        caption_max_len=4,
        vocab_size=8,
        preset="smoke",
    )
    n = 8
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2}
    data = EncodedData(
        images=torch.rand(n, 3, config.grid_rows, config.grid_cols) * 2 - 1,
        captions=torch.tensor([encode_caption("cat cat", vocab, 4)] * n),
        targets=torch.randint(0, N_CHARS, (n, config.n_cells)),
        ids=[f"s{i}" for i in range(n)],
        categories=["synthetic"] * n,
        captions_raw=["cat cat"] * n,
        targets_text=[""] * n,
        source_keys=[f"key{i}" for i in range(n)],
        vocab=vocab,
    )
    return config, data


def test_cosine_schedule_and_best_val_selection():
    config, data = _synthetic_batch()
    model = AsciiGPT(config)
    logs: list[str] = []
    result = train_epochs(
        model,
        data,
        [0, 1, 2, 3, 4, 5],
        [6, 7],
        epochs=4,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=3,
        lr_schedule="cosine",
        min_lr_ratio=0.1,
        log=logs.append,
    )
    history = result["history"]
    lrs = [entry["lr"] for entry in history]
    assert all(entry["lr"] > 0 for entry in history)
    assert lrs[0] > lrs[1] > lrs[2] > lrs[3] > 0.0
    assert lrs[0] == pytest.approx(0.01)
    assert lrs[1] == pytest.approx(history[0]["lr_after"])
    assert lrs[3] >= 0.001
    best_epoch = min(history, key=lambda entry: (entry["val_loss"], entry["epoch"]))["epoch"]
    assert result["selected_metric"] == "val_loss"
    assert result["best_epoch"] == best_epoch
    assert result["best_val_loss"] == pytest.approx(min(entry["val_loss"] for entry in history))
    assert result["best_state"] is not None
    assert "lr=" in logs[0] and "best_epoch=" in logs[0]
    with pytest.raises(ValueError, match="lr_schedule"):
        train_epochs(
            AsciiGPT(config),
            data,
            [0, 1, 2, 3, 4, 5],
            [6, 7],
            epochs=1,
            batch_size=2,
            lr=0.01,
            weight_decay=0.0,
            seed=3,
            lr_schedule="bogus",
            log=lambda *_: None,
        )


def _write_image_dataset(tmp_path: Path, n: int = 6) -> Path:
    for index in range(n):
        Image.new("RGB", (8, 8), (20 * index, 80, 120)).save(tmp_path / f"img_{index}.png")
    rows = [
        {
            "id": f"face_{i}",
            "category": "face",
            "caption": f"a simple portrait number {i}",
            "ascii_output": " /\\ \\n/  \\\\\n|__|",
            "source_image": f"img_{i}.png",
            "provenance": {"source_item_id": f"src_{i}"},
        }
        for i in range(n)
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return dataset


def test_snapshots_and_resume_continue_epochs(tmp_path):
    dataset = _write_image_dataset(tmp_path)
    config = config_for_preset(
        "tiny",
        grid_cols=8,
        grid_rows=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dim_feedforward=32,
        caption_dim=8,
        caption_max_len=8,
        caption_encoder="attentive",
        use_pad_token=True,
    )
    shared = dict(
        dataset=dataset,
        repo_root=tmp_path,
        config=config,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        limit=None,
        overwrite=False,
        mode="image_caption",
        log=lambda *_: None,
    )
    snaps_one = tmp_path / "snaps_one"
    first = run_training(
        out_path=tmp_path / "first.pt",
        report_dir=tmp_path / "report_one",
        epochs=2,
        sample_count=2,
        sample_temperature=0.5,
        sample_top_k=10,
        decode_mode="sample",
        lr_schedule="cosine",
        min_lr_ratio=0.2,
        snapshot_dir=snaps_one,
        command="pytest first",
        **shared,
    )
    snapshots_one = sorted(snaps_one.glob("first_epoch_*.pt"))
    assert [path.name for path in snapshots_one] == [
        "first_epoch_01.pt",
        "first_epoch_02.pt",
    ]
    assert first["selection"]["best_epoch"] in (1, 2)
    assert first["hyperparameters"]["lr_schedule"] == "cosine"
    saved_first = torch.load(tmp_path / "first.pt", map_location="cpu", weights_only=False)
    assert saved_first["selected_epoch"] == first["selection"]["best_epoch"]
    assert saved_first["lr_schedule"] == "cosine"
    snap_one = torch.load(snapshots_one[0], map_location="cpu", weights_only=False)
    assert snap_one["epoch"] == 1
    assert "model_state" in snap_one and "optimizer_state" in snap_one
    assert snap_one["scheduler_state"] is not None
    assert snap_one["config"]["grid_cols"] == 8
    assert isinstance(snap_one["vocab"], dict) and len(snap_one["vocab"]) > 2

    snaps_two = tmp_path / "snaps_two"
    resumed = run_training(
        out_path=tmp_path / "resumed.pt",
        report_dir=tmp_path / "report_two",
        epochs=3,
        sample_count=2,
        sample_temperature=0.5,
        sample_top_k=10,
        decode_mode="confidence",
        confidence_threshold=0.7,
        lr_schedule="cosine",
        min_lr_ratio=0.2,
        snapshot_dir=snaps_two,
        resume_from=snapshots_one[0],
        command="pytest resumed",
        **shared,
    )
    history = resumed["training"]["history"]
    assert [entry["epoch"] for entry in history] == [1, 2, 3]
    assert resumed["hyperparameters"]["resume_from"] == str(snapshots_one[0])
    assert resumed["training"]["steps"] == 6
    assert len(resumed["snapshots"]) == 2
    assert [path.name for path in sorted(snaps_two.glob("resumed_epoch_*.pt"))] == [
        "resumed_epoch_02.pt",
        "resumed_epoch_03.pt",
    ]
    # Epoch 2 after resume must match the uninterrupted run (deterministic per-epoch shuffle).
    assert history[1]["train_loss"] == pytest.approx(first["training"]["history"][1]["train_loss"])
    assert history[1]["val_loss"] == pytest.approx(first["training"]["history"][1]["val_loss"])
    assert history[0]["lr"] == pytest.approx(first["training"]["history"][0]["lr"])
    assert history[2]["lr"] < history[1]["lr"]
    saved_resumed = torch.load(tmp_path / "resumed.pt", map_location="cpu", weights_only=False)
    assert resumed["sampling"]["mode"] == "confidence"
    assert resumed["sampling"]["confidence_threshold"] == 0.7
    assert "confidence hybrid" in (tmp_path / "report_two" / "report.md").read_text(encoding="utf-8")
    assert saved_resumed["epochs"] == 3
    assert saved_resumed["selected_epoch"] == resumed["selection"]["best_epoch"]
    assert len(saved_resumed["history"]) == 3
    with pytest.raises(ValueError, match="larger --epochs"):
        run_training(
            out_path=tmp_path / "too_few.pt",
            report_dir=tmp_path / "report_too_few",
            epochs=1,
            sample_count=0,
            sample_temperature=0.5,
            sample_top_k=10,
            decode_mode="sample",
            lr_schedule="cosine",
            min_lr_ratio=0.2,
            snapshot_dir=None,
            resume_from=snapshots_one[0],
            command="pytest too few",
            **shared,
        )
    with pytest.raises(FileExistsError, match="snapshots never overwrite"):
        run_training(
            out_path=tmp_path / "first.pt",
            report_dir=tmp_path / "report_duplicate_snap2",
            epochs=2,
            sample_count=0,
            sample_temperature=0.5,
            sample_top_k=10,
            decode_mode="sample",
            lr_schedule="cosine",
            min_lr_ratio=0.2,
            snapshot_dir=snaps_one,
            command="pytest duplicate snap2",
            **{**shared, "overwrite": True},
        )


def test_confidence_decode_hybrid_behavior():
    torch.manual_seed(0)
    config = config_for_preset(
        "tiny",
        grid_cols=8,
        grid_rows=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dim_feedforward=32,
        caption_dim=8,
        caption_max_len=4,
        vocab_size=10,
    )
    model = AsciiGPT(config)
    images = torch.rand(3, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.randint(0, 10, (3, 4))
    argmax = model.generate(images, captions, decode_mode="argmax")
    all_high = model.generate(
        images,
        captions,
        decode_mode="confidence",
        confidence_threshold=0.0,
        temperature=0.5,
        top_k=5,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.equal(argmax, all_high)
    default = model.generate(images, captions, decode_mode="confidence")
    assert default.shape == (3, config.n_cells)
    assert int(default.min()) >= 0 and int(default.max()) < N_CHARS
    alias = model.generate(images, captions, decode_mode="hybrid")
    assert alias.shape == (3, config.n_cells)
    with pytest.raises(ValueError, match="confidence_threshold"):
        model.generate(images, captions, decode_mode="confidence", confidence_threshold=1.5)
    with pytest.raises(ValueError, match="temperature"):
        model.generate(images, captions, decode_mode="confidence", temperature=0.0)
    with pytest.raises(ValueError, match="decode_mode"):
        model.generate(images, captions, decode_mode="bogus")


def test_cli_accepts_schedule_snapshot_resume_and_confidence_flags():
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_asciigpt.py"
    spec = importlib.util.spec_from_file_location("train_asciigpt_cli_schedule", script)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    parser = module.build_parser()
    args = parser.parse_args(
        [
            "--decode-mode",
            "confidence",
            "--confidence-threshold",
            "0.7",
            "--lr-schedule",
            "cosine",
            "--min-lr-ratio",
            "0.05",
            "--snapshot-dir",
            "data/checkpoints/snaps",
            "--resume-from",
            "data/checkpoints/snaps/run_epoch_02.pt",
        ]
    )
    assert args.decode_mode == "confidence"
    assert args.confidence_threshold == 0.7
    assert args.lr_schedule == "cosine"
    assert args.min_lr_ratio == 0.05
    assert args.snapshot_dir == "data/checkpoints/snaps"
    assert args.resume_from == "data/checkpoints/snaps/run_epoch_02.pt"
    defaults = parser.parse_args([])
    assert defaults.decode_mode == "sample"
    assert defaults.confidence_threshold == 0.6
    assert defaults.lr_schedule == "constant"
    assert defaults.min_lr_ratio == 0.1
    assert defaults.snapshot_dir is None
    assert defaults.resume_from is None

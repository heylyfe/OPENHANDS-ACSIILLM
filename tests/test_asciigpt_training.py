from __future__ import annotations

import torch

from asciigpt.asciigpt_model import (
    N_CHARS,
    AsciiGPT,
    AsciiGPTConfig,
    build_caption_vocab,
    config_for_preset,
    decode_grid,
    encode_caption,
    encode_grid,
    grid_to_text,
    resample_ascii_to_grid,
)
from asciigpt.train_gpt import (
    EncodedData,
    SampleRecord,
    split_sample_indices,
    train_epochs,
)


def test_resample_ascii_to_grid_pads_and_scales():
    centered = resample_ascii_to_grid("ab\ncd\n", rows=4, cols=6)
    assert len(centered) == 4 and all(len(line) == 6 for line in centered)
    assert "ab" in centered[1] and "cd" in centered[2]
    scaled = resample_ascii_to_grid("\n".join("x" * 20 for _ in range(10)), rows=4, cols=8)
    assert len(scaled) == 4 and all(len(line) == 8 for line in scaled)
    assert all(line == "x" * 8 for line in scaled)
    tiny = resample_ascii_to_grid("hello", rows=6, cols=4)
    assert len(tiny) == 6 and all(len(line) == 4 for line in tiny)
    encoded = encode_grid(resample_ascii_to_grid("A", rows=2, cols=3))
    assert len(encoded) == 6
    assert decode_grid(torch.tensor(encoded), rows=2, cols=3)[0].strip() == "A"


def test_caption_vocab_encoding_roundtrip():
    vocab = build_caption_vocab(["A cat sits on the mat.", "The cat sleeps."])
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    ids = encode_caption("cat unknownword mat", vocab, max_len=5)
    assert ids == [vocab["cat"], 1, vocab["mat"], 0, 0]


def test_asciigpt_forward_backward_and_generate_shapes():
    torch.manual_seed(0)
    config = config_for_preset(
        "tiny", grid_cols=12, grid_rows=6, d_model=32, n_layers=1, n_heads=2,
        dim_feedforward=64, caption_dim=16, caption_max_len=6, vocab_size=20,
    )
    model = AsciiGPT(config)
    assert model.parameter_count() > 100
    images = torch.rand(2, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.randint(0, 20, (2, 6))
    targets = torch.randint(0, N_CHARS, (2, config.n_cells))
    logits = model(images, captions, targets)
    assert logits.shape == (2, config.n_cells, N_CHARS)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, N_CHARS), targets.reshape(-1))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    generated = model.generate(images, captions)
    assert generated.shape == (2, config.n_cells)
    assert int(generated.min()) >= 0 and int(generated.max()) < N_CHARS
    sampled = model.generate(
        images, captions, temperature=0.9, top_k=5, generator=torch.Generator().manual_seed(0)
    )
    assert sampled.shape == (2, config.n_cells)
    assert int(sampled.min()) >= 0 and int(sampled.max()) < N_CHARS


def test_train_epochs_smoke_on_synthetic_batch(tmp_path):
    torch.manual_seed(0)
    config = AsciiGPTConfig(
        grid_cols=8, grid_rows=4, d_model=16, n_layers=1, n_heads=2,
        dim_feedforward=32, caption_dim=8, caption_max_len=4, vocab_size=8, preset="smoke",
    )
    n = 4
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
    model = AsciiGPT(config)
    logs: list[str] = []
    result = train_epochs(
        model, data, [0, 1, 2], [3], epochs=2, batch_size=2, lr=1e-2, weight_decay=0.0, seed=1, log=logs.append
    )
    assert result["steps"] == 4
    assert len(result["history"]) == 2
    assert len(result["step_losses"]) == 4
    assert all(entry["train_loss"] > 0 for entry in result["history"])
    assert result["history"][0]["val_loss"] is not None
    assert len(logs) == 2
    grid = decode_grid(torch.zeros(config.n_cells, dtype=torch.long), config.grid_rows, config.grid_cols)
    assert grid_to_text(grid) == "\n".join(" " * config.grid_cols for _ in range(config.grid_rows)).replace(" ", "")


def test_split_sample_indices_groups_by_source():
    records = [
        SampleRecord(f"id{i}", "face", "caption", "img", f"src{i // 2}", "")
        for i in range(6)
    ]
    train, val = split_sample_indices(records, val_fraction=0.34, seed=1337)
    assert len(val) % 2 == 0
    assert not ({records[i].source_key for i in train} & {records[i].source_key for i in val})
    assert sorted(train + val) == list(range(6))
    assert (train, val) == split_sample_indices(records, val_fraction=0.34, seed=1337)

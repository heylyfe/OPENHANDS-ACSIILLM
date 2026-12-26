"""Small caption -> ASCII character grid baseline (ASCII-GPT).

This is a deliberately small transformer decoder (default ~0.4M parameters)
that predicts a fixed ASCII grid. It has two conditioning modes selected by
``AsciiGPTConfig.conditioning``:

- ``image_caption`` (default): reads a resized source image and a caption.
- ``text_style``: reads only a caption and a style tag (for example
  ``line_art``, ``portrait`` or ``object``); no source image is used.

Two decoders are available via ``AsciiGPTConfig.decoder``:

- ``masked_cell`` (default): non-autoregressive per-cell decoder. Every grid
  cell (row, col) has its own query embedding and predicts its character in
  parallel. Image cells cross-attend only to image patches that overlap their
  own location (no global image pooling). Caption tokens (and a style token in
  text/style mode) are also in the attention memory.
- ``causal``: legacy autoregressive decoder kept so old checkpoints still load
  and evaluate. It uses the old pooled ``ImageEncoder`` vector.

It is a working training baseline for the dataset pipeline, not the proposed
500M model.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARSET = "".join(chr(code) for code in range(32, 127))  # 95 printable ASCII chars
CHAR_TO_INDEX = {ch: i for i, ch in enumerate(CHARSET)}
N_CHARS = len(CHARSET)
BOS_ID = N_CHARS
TOKEN_EMBED_SIZE = N_CHARS + 1
# Optional padding class used only when AsciiGPTConfig.use_pad_token is true.
# Legacy checkpoints keep the original 95-class head and 96-token embedding.
PAD_ID = N_CHARS
PAD_BOS_ID = N_CHARS + 1
PAD_TOKEN_EMBED_SIZE = N_CHARS + 2

# Smaller than the proposed 500M model on purpose: CPU/sandbox friendly.
PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "grid_cols": 48,
        "grid_rows": 24,
        "d_model": 96,
        "n_layers": 2,
        "n_heads": 4,
        "dim_feedforward": 192,
        "caption_dim": 64,
        "caption_max_len": 24,
        "dropout": 0.0,
    },
    "small": {
        "grid_cols": 64,
        "grid_rows": 32,
        "d_model": 160,
        "n_layers": 3,
        "n_heads": 4,
        "dim_feedforward": 320,
        "caption_dim": 96,
        "caption_max_len": 32,
        "dropout": 0.0,
    },
}


@dataclass
class AsciiGPTConfig:
    grid_cols: int = 48
    grid_rows: int = 24
    d_model: int = 96
    n_layers: int = 2
    n_heads: int = 4
    dim_feedforward: int = 192
    caption_dim: int = 64
    caption_max_len: int = 24
    dropout: float = 0.0
    vocab_size: int = 2
    conditioning: str = "image_caption"  # image_caption | text_style
    style_vocab_size: int = 2
    caption_encoder: str = "legacy"  # legacy | attentive
    use_pad_token: bool = False
    preset: str = "tiny"
    decoder: str = "masked_cell"  # masked_cell | causal (legacy)
    patch_size: int = 3
    patch_dim: int = 48
    patch_window: int = 1
    local_attention_radius: int = 1  # nearby-cell self-attention radius (0 disables)
    spatial_latent_blocks: int = 0  # learned caption-conditioned layout grid blocks (0 disables)
    blank_logit_penalty: float = 0.0  # subtract from space/PAD logits for argmax decode
    image_preprocessing: str = "matched"  # matched | legacy (raw RGB, old checkpoints)
    allowed_glyphs: str = ""  # optional cap on decoded glyph types; empty = all 95 chars

    @property
    def n_cells(self) -> int:
        return self.grid_cols * self.grid_rows

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AsciiGPTConfig":
        known = {f for f in cls.__dataclass_fields__}
        values = {k: v for k, v in payload.items() if k in known}
        # Old checkpoints predate the decoder field; they are causal models
        # that were trained on raw uncropped RGB images.
        if "decoder" not in payload:
            values["decoder"] = "causal"
        if "image_preprocessing" not in payload:
            values["image_preprocessing"] = "legacy"
        # Masked checkpoints created before local cell self-attention have no
        # local_attn weights; keep them loadable with the new field disabled.
        if "local_attention_radius" not in payload:
            values["local_attention_radius"] = 0
        # Old checkpoints predate the spatial latent grid.
        if "spatial_latent_blocks" not in payload:
            values["spatial_latent_blocks"] = 0
        # Old checkpoints have no glyph-type cap.
        if "allowed_glyphs" not in payload:
            values["allowed_glyphs"] = ""
        return cls(**values)


CONDITIONING_MODES = ("image_caption", "text_style")
DECODERS = ("masked_cell", "causal")


def config_for_preset(preset: str = "tiny", **overrides: Any) -> AsciiGPTConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    values = dict(PRESETS[preset])
    values.update({k: v for k, v in overrides.items() if v is not None})
    values["preset"] = preset
    return AsciiGPTConfig(**values)


TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize_caption(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def build_caption_vocab(captions: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for caption in captions:
        for token in tokenize_caption(caption):
            counts[token] = counts.get(token, 0) + 1
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token in ordered:
        vocab[token] = len(vocab)
    return vocab


def encode_caption(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(token, 1) for token in tokenize_caption(text)[:max_len]]
    return ids + [0] * (max_len - len(ids))


def resample_ascii_to_grid(text: str, rows: int, cols: int) -> list[str]:
    """Resize/pad ASCII text to a fixed rows x cols character grid."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")
    if not lines:
        lines = [""]
    h = len(lines)
    w = max((len(line) for line in lines), default=0)
    if h <= rows and w <= cols:
        top = (rows - h) // 2
        left = (cols - w) // 2
        grid = [[" "] * cols for _ in range(rows)]
        for y, line in enumerate(lines):
            for x, ch in enumerate(line):
                if 32 <= ord(ch) <= 126 and " " <= ch <= "~":
                    grid[top + y][left + x] = ch
        return ["".join(row) for row in grid]
    grid = []
    for y in range(rows):
        sy = min(h - 1, int((y + 0.5) * h / rows))
        line = lines[sy]
        row = []
        for x in range(cols):
            sx = min(len(line) - 1, int((x + 0.5) * w / cols)) if line else 0
            ch = line[sx] if line else " "
            row.append(ch if 32 <= ord(ch) <= 126 else " ")
        grid.append("".join(row))
    return grid


def grid_to_text(lines: list[str], *, rstrip: bool = True) -> str:
    if rstrip:
        return "\n".join(line.rstrip() for line in lines)
    return "\n".join(lines)


def resample_ascii_to_grid_with_mask(
    text: str, rows: int, cols: int
) -> tuple[list[str], list[list[bool]]]:
    """Resample ASCII to the fixed grid and mark padding cells.

    Padding cells are cells outside the rectangle that contains the artwork's
    non-space characters. The visible grid is identical to
    ``resample_ascii_to_grid``; the mask tells the model which blank cells are
    padding (target PAD class, rendered as a space) instead of real spaces
    inside the drawing.
    """
    lines = resample_ascii_to_grid(text, rows, cols)
    points = [(y, x) for y, line in enumerate(lines) for x, ch in enumerate(line) if ch != " "]
    if not points:
        return lines, [[True] * cols for _ in range(rows)]
    y0 = min(y for y, _ in points)
    y1 = max(y for y, _ in points)
    x0 = min(x for _, x in points)
    x1 = max(x for _, x in points)
    mask = [[not (y0 <= y <= y1 and x0 <= x <= x1) for x in range(cols)] for y in range(rows)]
    return lines, mask


def encode_grid(
    lines: list[str],
    *,
    pad_mask: list[list[bool]] | None = None,
    use_pad_token: bool = False,
) -> list[int]:
    out: list[int] = []
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            if use_pad_token and pad_mask is not None and pad_mask[y][x]:
                out.append(PAD_ID)
            else:
                out.append(CHAR_TO_INDEX.get(ch, 0))
    return out


def decode_grid(indices: torch.Tensor | list[int], rows: int, cols: int) -> list[str]:
    values = indices.tolist() if hasattr(indices, "tolist") else list(indices)
    # PAD_ID (95) and any invalid index render as a blank space, never as content.
    chars = [CHARSET[int(v)] if 0 <= int(v) < N_CHARS else " " for v in values]
    return ["".join(chars[y * cols : (y + 1) * cols]) for y in range(rows)]


class ImageEncoder(nn.Module):
    def __init__(self, d_model: int, in_channels: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(images))


class CaptionEncoder(nn.Module):
    def __init__(self, vocab_size: int, caption_dim: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, caption_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(caption_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, caption_ids: torch.Tensor) -> torch.Tensor:
        mask = (caption_ids != 0).unsqueeze(-1).to(self.embedding.weight.dtype)
        embedded = self.embedding(caption_ids)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = (embedded * mask).sum(dim=1) / counts
        return self.proj(pooled)

    def forward_tokens(self, caption_ids: torch.Tensor) -> torch.Tensor:
        """Per-token caption memory for the masked per-cell decoder."""
        embedded = self.embedding(caption_ids)
        return self.proj(embedded)


class AttentiveCaptionEncoder(nn.Module):
    """BiGRU + attention pooling caption encoder with a boosted caption gain.

    The legacy mean-pool encoder stays the default so old checkpoints still
    load exactly. New runs can opt in with ``caption_encoder="attentive"``.
    """

    def __init__(self, vocab_size: int, caption_dim: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, caption_dim, padding_idx=0)
        self.gru = nn.GRU(caption_dim, caption_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(2 * caption_dim, 1)
        self.proj = nn.Sequential(
            nn.Linear(4 * caption_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        # Caption gets more weight in the conditioning prefix than the legacy gain of 1.
        self.gain = nn.Parameter(torch.tensor(2.0))

    def forward(self, caption_ids: torch.Tensor) -> torch.Tensor:
        mask = caption_ids != 0
        embedded = self.embedding(caption_ids)
        hidden, _ = self.gru(embedded)
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        mean = (hidden * mask_f).sum(dim=1) / counts
        scores = self.attention(hidden).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1) * mask.to(hidden.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        attended = (hidden * weights.unsqueeze(-1)).sum(dim=1)
        pooled = torch.cat([attended, mean], dim=-1)
        return self.proj(pooled) * torch.nn.functional.softplus(self.gain)

    def forward_tokens(self, caption_ids: torch.Tensor) -> torch.Tensor:
        """Per-token GRU memory for the masked per-cell decoder.

        Uses the existing projection and gain weights so legacy checkpoints
        keep exactly the same parameter set.
        """
        mask = caption_ids != 0
        embedded = self.embedding(caption_ids)
        hidden, _ = self.gru(embedded)
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)
        counts = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (hidden * mask_f).sum(dim=1, keepdim=True) / counts
        mean = mean.expand(-1, hidden.shape[1], -1)
        pooled = torch.cat([hidden, mean], dim=-1)
        return self.proj(pooled) * torch.nn.functional.softplus(self.gain)


class CausalBlock(nn.Module):
    """Pre-norm causal transformer block with optional KV cache for generation."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, seq, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_cache = (k, v)
        if past_kv is None and causal_mask is not None and seq == k.shape[2] and seq > 1:
            # Training/prefill path: fused causal attention is much faster and
            # uses far less memory than materialising the seq x seq score matrix.
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.drop.p if self.training else 0.0,
                is_causal=True,
            )
            out = attended.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if causal_mask is not None:
                scores = scores.masked_fill(causal_mask[:seq, : k.shape[2]], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        x = x + self.drop(self.attn_out(out))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x, new_cache


class PatchEncoder(nn.Module):
    """Split the image into non-overlapping patches and embed each patch.

    There is no global pooling: the output is one token per patch, so the
    per-cell decoder can attend to the patches that overlap its own location.
    """

    def __init__(
        self,
        d_model: int,
        patch_size: int,
        patch_dim: int,
        grid_rows: int,
        grid_cols: int,
        in_channels: int = 3,
    ):
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be at least 1")
        if patch_dim < 1:
            raise ValueError("patch_dim must be at least 1")
        self.patch_size = int(patch_size)
        self.patch_rows = math.ceil(grid_rows / self.patch_size)
        self.patch_cols = math.ceil(grid_cols / self.patch_size)
        self.n_patches = self.patch_rows * self.patch_cols
        self.embed = nn.Conv2d(
            in_channels, patch_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.norm = nn.LayerNorm(patch_dim)
        self.proj = nn.Sequential(nn.GELU(), nn.Linear(patch_dim, d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h), mode="replicate")
        tokens = self.embed(images).flatten(2).transpose(1, 2)
        if tokens.shape[1] != self.n_patches:
            raise ValueError(
                f"image produced {tokens.shape[1]} patches; expected {self.n_patches} "
                f"for image {height}x{width} and patch_size {self.patch_size}"
            )
        tokens = self.proj(self.norm(tokens))
        return tokens + self.pos_embedding


class LocalCellAttention(nn.Module):
    """Self-attention between a cell and its nearby cells on the ASCII grid.

    Every grid cell attends to the (2r+1)x(2r+1) window around its own
    (row, col), including itself. Out-of-grid neighbours are masked out. This
    lets the parallel per-cell decoder compare its character choice with its
    neighbours instead of choosing each cell in isolation.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        radius: int,
        grid_rows: int,
        grid_cols: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        if radius < 1:
            raise ValueError("local attention radius must be at least 1")
        if grid_rows < 1 or grid_cols < 1:
            raise ValueError("local attention needs positive grid dimensions")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.radius = int(radius)
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        offsets: list[tuple[int, int]] = []
        offset_masks: list[list[list[bool]]] = []
        indices: list[list[int]] = []
        valid: list[list[bool]] = []
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                offsets.append((dy, dx))
                offset_masks.append(
                    [
                        [
                            0 <= y + dy < self.grid_rows and 0 <= x + dx < self.grid_cols
                            for x in range(self.grid_cols)
                        ]
                        for y in range(self.grid_rows)
                    ]
                )
        for y in range(self.grid_rows):
            for x in range(self.grid_cols):
                cell_indices: list[int] = []
                cell_valid: list[bool] = []
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < self.grid_rows and 0 <= nx < self.grid_cols:
                        cell_indices.append(ny * self.grid_cols + nx)
                        cell_valid.append(True)
                    else:
                        cell_indices.append(0)
                        cell_valid.append(False)
                indices.append(cell_indices)
                valid.append(cell_valid)
        self.offsets = offsets
        self.register_buffer(
            "neighbor_index", torch.tensor(indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "neighbor_mask", torch.tensor(valid, dtype=torch.bool), persistent=False
        )
        self.register_buffer(
            "offset_mask",
            torch.tensor(offset_masks, dtype=torch.bool),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_cells, _ = x.shape
        radius = self.radius
        rows, cols = self.grid_rows, self.grid_cols
        qkv = self.qkv(self.norm(x)).view(
            batch, n_cells, 3, self.n_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)  # (B, N, H, D_h)
        # Spatial-last layout makes the shifted-window attention cheap on CPU
        # (no N x K x H x D gather tensor).
        qg = q.permute(0, 2, 1, 3).reshape(batch, self.n_heads, rows, cols, self.head_dim)
        kg = k.permute(0, 2, 1, 3).reshape(batch, self.n_heads, rows, cols, self.head_dim)
        vg = v.permute(0, 2, 1, 3).reshape(batch, self.n_heads, rows, cols, self.head_dim)
        pad = (0, 0, radius, radius, radius, radius)
        k_pad = F.pad(kg, pad)
        v_pad = F.pad(vg, pad)
        scores: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for offset_index, (dy, dx) in enumerate(self.offsets):
            y0, x0 = radius + dy, radius + dx
            k_slice = k_pad[:, :, y0 : y0 + rows, x0 : x0 + cols, :]
            v_slice = v_pad[:, :, y0 : y0 + rows, x0 : x0 + cols, :]
            score = (qg * k_slice).sum(dim=-1) / math.sqrt(self.head_dim)
            valid = self.offset_mask[offset_index].to(x.device)
            score = score.masked_fill(~valid[None, None, :, :], -1e9)
            scores.append(score)
            values.append(v_slice)
        attn = torch.softmax(torch.stack(scores, dim=-1), dim=-1)
        attended = torch.zeros_like(qg)
        for offset_index, v_slice in enumerate(values):
            attended = attended + attn[..., offset_index].unsqueeze(-1) * v_slice
        attended = attended.permute(0, 2, 3, 1, 4).reshape(batch, n_cells, self.d_model)
        return x + self.drop(self.out_proj(attended))


class MaskedCrossBlock(nn.Module):
    """Per-cell cross-attention block with a boolean allowance mask.

    When ``local_attention_radius`` is positive, each cell first updates its
    query from nearby cells and then cross-attends to the image/caption memory.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        *,
        local_attention_radius: int = 0,
        grid_rows: int = 0,
        grid_cols: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)
        self.local_attn: LocalCellAttention | None = None
        if local_attention_radius and local_attention_radius > 0:
            self.local_attn = LocalCellAttention(
                d_model,
                n_heads,
                int(local_attention_radius),
                int(grid_rows),
                int(grid_cols),
                dropout,
            )

    def forward(
        self, queries: torch.Tensor, memory: torch.Tensor, allowed: torch.Tensor
    ) -> torch.Tensor:
        batch, n_cells, _ = queries.shape
        n_memory = memory.shape[1]
        if self.local_attn is not None:
            queries = self.local_attn(queries)
        q = self.q_proj(self.norm_q(queries)).view(
            batch, n_cells, self.n_heads, self.head_dim
        ).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(memory)).view(
            batch, n_memory, 2, self.n_heads, self.head_dim
        )
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # Boolean SDPA mask: True means the memory token is visible to the cell.
        mask = allowed[:, None, :, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, n_cells, self.d_model)
        queries = queries + self.drop(self.out_proj(attended))
        queries = queries + self.drop(self.mlp(self.norm_mlp(queries)))
        return queries


class AsciiGPT(nn.Module):
    def __init__(self, config: AsciiGPTConfig):
        super().__init__()
        if config.conditioning not in CONDITIONING_MODES:
            raise ValueError(
                f"unknown conditioning mode {config.conditioning!r}; "
                f"expected one of {sorted(CONDITIONING_MODES)}"
            )
        if config.decoder not in DECODERS:
            raise ValueError(
                f"unknown decoder {config.decoder!r}; expected one of {sorted(DECODERS)}"
            )
        self.config = config
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if config.caption_encoder not in ("legacy", "attentive"):
            raise ValueError(
                f"unknown caption_encoder {config.caption_encoder!r}; expected 'legacy' or 'attentive'"
            )
        if config.caption_encoder == "attentive":
            self.caption_encoder: CaptionEncoder | AttentiveCaptionEncoder = AttentiveCaptionEncoder(
                config.vocab_size, config.caption_dim, config.d_model, config.dropout
            )
        else:
            self.caption_encoder = CaptionEncoder(
                config.vocab_size, config.caption_dim, config.d_model, config.dropout
            )
        output_size = N_CHARS + (1 if config.use_pad_token else 0)
        self.output_size = output_size
        self.bos_id = output_size
        self.pad_id = PAD_ID if config.use_pad_token else None
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, output_size)
        self.image_encoder: ImageEncoder | None = None
        self.patch_encoder: PatchEncoder | None = None
        self.style_embedding: nn.Embedding | None = None
        if config.decoder == "causal":
            # Legacy autoregressive decoder kept for old checkpoints.
            if config.conditioning == "image_caption":
                self.image_encoder = ImageEncoder(config.d_model)
                self.style_embedding = None
            else:
                self.style_embedding = nn.Embedding(
                    max(1, int(config.style_vocab_size)), config.d_model
                )
            self.token_embedding = nn.Embedding(output_size + 1, config.d_model)
            self.pos_embedding = nn.Embedding(config.n_cells + 2, config.d_model)
            self.blocks = nn.ModuleList(
                [
                    CausalBlock(
                        config.d_model, config.n_heads, config.dim_feedforward, config.dropout
                    )
                    for _ in range(config.n_layers)
                ]
            )
            return
        if config.conditioning == "image_caption":
            self.patch_encoder = PatchEncoder(
                config.d_model,
                config.patch_size,
                config.patch_dim,
                config.grid_rows,
                config.grid_cols,
            )
        # Both masked modes can condition on a style tag. In image mode the
        # style separates converter styles (portrait/object/shading).
        self.style_embedding = nn.Embedding(
            max(1, int(config.style_vocab_size)), config.d_model
        )
        self.cell_query = nn.Parameter(torch.zeros(config.d_model))
        nn.init.normal_(self.cell_query, std=0.02)
        self.row_embedding = nn.Embedding(config.grid_rows, config.d_model)
        self.col_embedding = nn.Embedding(config.grid_cols, config.d_model)
        self.segment_embedding = nn.Embedding(3, config.d_model)
        if int(config.local_attention_radius) < 0:
            raise ValueError("local_attention_radius must be non-negative")
        if int(config.spatial_latent_blocks) < 0:
            raise ValueError("spatial_latent_blocks must be non-negative")
        self.decoder_blocks = nn.ModuleList(
            [
                MaskedCrossBlock(
                    config.d_model,
                    config.n_heads,
                    config.dim_feedforward,
                    config.dropout,
                    local_attention_radius=int(config.local_attention_radius),
                    grid_rows=config.grid_rows,
                    grid_cols=config.grid_cols,
                )
                for _ in range(config.n_layers)
            ]
        )
        # Optional spatial latent: a learned position grid that cross-attends to
        # the caption memory to build a layout before the per-cell decoder runs.
        self.spatial_latent: nn.Parameter | None = None
        self.spatial_blocks = nn.ModuleList()
        if int(config.spatial_latent_blocks) > 0:
            self.spatial_latent = nn.Parameter(
                torch.zeros(1, config.n_cells, config.d_model)
            )
            nn.init.normal_(self.spatial_latent, std=0.02)
            self.spatial_blocks = nn.ModuleList(
                [
                    MaskedCrossBlock(
                        config.d_model,
                        config.n_heads,
                        config.dim_feedforward,
                        config.dropout,
                        local_attention_radius=int(config.local_attention_radius),
                        grid_rows=config.grid_rows,
                        grid_cols=config.grid_cols,
                    )
                    for _ in range(int(config.spatial_latent_blocks))
                ]
            )
        if self.patch_encoder is not None:
            local_mask = self._build_local_patch_mask()
            self.register_buffer("local_patch_mask", local_mask, persistent=False)
        glyph_mask = torch.ones(output_size, dtype=torch.bool)
        allowed = str(config.allowed_glyphs or "")
        if allowed:
            glyph_mask = torch.zeros(output_size, dtype=torch.bool)
            glyph_mask[0] = True  # blank space always allowed
            for ch in allowed:
                index = CHAR_TO_INDEX.get(ch)
                if index is not None:
                    glyph_mask[index] = True
            if self.pad_id is not None and self.pad_id < output_size:
                glyph_mask[self.pad_id] = True
        self.register_buffer("glyph_mask", glyph_mask, persistent=False)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_local_patch_mask(self) -> torch.Tensor:
        """Mask (n_cells, n_patches): each cell sees only its local patch window."""
        assert self.patch_encoder is not None
        cfg = self.config
        patch_size = self.patch_encoder.patch_size
        patch_rows = self.patch_encoder.patch_rows
        patch_cols = self.patch_encoder.patch_cols
        radius = max(0, int(cfg.patch_window))
        mask = torch.zeros(cfg.n_cells, patch_rows * patch_cols, dtype=torch.bool)
        for y in range(cfg.grid_rows):
            patch_y = min(y // patch_size, patch_rows - 1)
            for x in range(cfg.grid_cols):
                patch_x = min(x // patch_size, patch_cols - 1)
                cell = y * cfg.grid_cols + x
                for dy in range(-radius, radius + 1):
                    ny = patch_y + dy
                    if not 0 <= ny < patch_rows:
                        continue
                    for dx in range(-radius, radius + 1):
                        nx = patch_x + dx
                        if 0 <= nx < patch_cols:
                            mask[cell, ny * patch_cols + nx] = True
        return mask

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
        return mask

    def _condition_tokens(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        style_ids: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two prefix vectors (position 0 and position 1)."""
        caption_vec = self.caption_encoder(caption_ids)
        if self.config.conditioning == "text_style":
            if style_ids is None:
                raise ValueError("text_style conditioning needs style_ids")
            if self.style_embedding is None:
                raise RuntimeError("text_style model has no style embedding")
            style_vec = self.style_embedding(style_ids.to(caption_ids.device))
            return (
                caption_vec.unsqueeze(1) + positions[0],
                style_vec.unsqueeze(1) + positions[1],
            )
        if images is None:
            raise ValueError("image_caption conditioning needs images")
        if self.image_encoder is None:
            raise RuntimeError("image_caption model has no image encoder")
        image_vec = self.image_encoder(images)
        return (
            image_vec.unsqueeze(1) + positions[0],
            caption_vec.unsqueeze(1) + positions[1],
        )

    def _masked_memory_and_mask(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        style_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return memory tokens (B, M, D) and cell allowance mask (B, N, M)."""
        batch = caption_ids.shape[0]
        n_cells = self.config.n_cells
        device = caption_ids.device
        segments = self.segment_embedding.weight
        caption_tokens = self.caption_encoder.forward_tokens(caption_ids) + segments[0]
        pieces = [caption_tokens]
        allowed = [
            (caption_ids != 0)[:, None, :].expand(batch, n_cells, caption_ids.shape[1])
        ]
        if self.config.conditioning == "text_style":
            if style_ids is None:
                raise ValueError("text_style conditioning needs style_ids")
        else:
            if images is None:
                raise ValueError("image_caption conditioning needs images")
            if self.patch_encoder is None:
                raise RuntimeError("image_caption model has no patch encoder")
        if self.style_embedding is not None and style_ids is not None:
            style_vec = self.style_embedding(style_ids.to(device)) + segments[1]
            pieces.append(style_vec.unsqueeze(1))
            allowed.append(torch.ones(batch, n_cells, 1, dtype=torch.bool, device=device))
        if self.config.conditioning == "image_caption":
            assert self.patch_encoder is not None
            patch_tokens = self.patch_encoder(images) + segments[2]
            pieces.append(patch_tokens)
            local = self.local_patch_mask.to(device).unsqueeze(0).expand(batch, -1, -1)
            allowed.append(local)
        return torch.cat(pieces, dim=1), torch.cat(allowed, dim=-1)

    def _masked_queries(self, batch: int, device: torch.device) -> torch.Tensor:
        cfg = self.config
        rows = self.row_embedding(torch.arange(cfg.grid_rows, device=device))
        cols = self.col_embedding(torch.arange(cfg.grid_cols, device=device))
        queries = (
            self.cell_query.view(1, 1, 1, -1)
            + rows.view(1, cfg.grid_rows, 1, -1)
            + cols.view(1, 1, cfg.grid_cols, -1)
        ).reshape(1, cfg.n_cells, cfg.d_model)
        return queries.expand(batch, -1, -1)

    def _forward_masked(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        style_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        memory, allowed = self._masked_memory_and_mask(images, caption_ids, style_ids)
        queries = self._masked_queries(caption_ids.shape[0], caption_ids.device)
        if self.spatial_latent is not None:
            batch = caption_ids.shape[0]
            layout = self.spatial_latent.expand(batch, -1, -1) + queries
            for block in self.spatial_blocks:
                layout = block(layout, memory, allowed)
            queries = queries + layout
        for block in self.decoder_blocks:
            queries = block(queries, memory, allowed)
        return self.head(self.norm(queries))

    def forward(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        style_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-cell logits: (B, n_cells, output_size).

        In ``masked_cell`` mode every cell is predicted in parallel from its own
        query, so the logits do not depend on ``targets``. In legacy ``causal``
        mode ``targets`` is the teacher-forced prefix.
        """
        if self.config.decoder == "masked_cell":
            return self._forward_masked(images, caption_ids, style_ids)
        batch = caption_ids.shape[0]
        n_cells = self.config.n_cells
        device = caption_ids.device
        positions = self.pos_embedding(torch.arange(n_cells + 2, device=device))
        bos = torch.full((batch, 1), self.bos_id, dtype=torch.long, device=device)
        prev = torch.cat([bos, targets[:, :-1]], dim=1)  # BOS, c0 .. c_{n-2}
        token_vec = self.token_embedding(prev) + positions[2 : 2 + n_cells]
        cond0, cond1 = self._condition_tokens(images, caption_ids, style_ids, positions)
        x = torch.cat([cond0, cond1, token_vec], dim=1)
        mask = self._causal_mask(n_cells + 2, device)
        for block in self.blocks:
            x, _ = block(x, causal_mask=mask)
        x = self.norm(x)
        return self.head(x[:, 2:, :])

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor | None = None,
        caption_ids: torch.Tensor | None = None,
        *,
        style_ids: torch.Tensor | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        decode_mode: str | None = None,
        confidence_threshold: float | None = None,
    ) -> torch.Tensor:
        """Decode the character grid.

        The ``masked_cell`` decoder predicts every cell in one parallel pass.
        The legacy ``causal`` decoder uses a KV cache loop.

        ``decode_mode="sample"`` (default) uses temperature 0.9 and top-k 20
        when those arguments are not given, so decoding does not collapse to a
        constant grid. ``decode_mode="argmax"`` (aliases ``greedy``,
        ``per_cell_argmax``) picks the top character independently at each
        cell. ``decode_mode="confidence"`` uses per-cell argmax on cells whose
        top softmax probability is at least ``confidence_threshold`` (default
        0.6) and low-temperature top-k sampling elsewhere (default temp 0.5,
        top-k 10). Passing ``temperature=0`` with no explicit mode keeps the
        old greedy call working.

        ``images`` and ``style_ids`` are optional only when the matching
        conditioning mode is active: image mode needs ``images``, text/style
        mode needs ``style_ids``. Returns character indices (B, n_cells).
        """
        self.eval()
        if caption_ids is None:
            raise ValueError("generate needs caption_ids")
        if decode_mode is None:
            decode_mode = "argmax" if (temperature is not None and float(temperature) <= 0) else "sample"
        mode = str(decode_mode).lower()
        if mode in ("greedy", "argmax", "per_cell_argmax"):
            mode = "argmax"
        elif mode in ("sample", "top_k", "topk", "top_k_temperature"):
            mode = "sample"
        elif mode in ("confidence", "hybrid", "mid"):
            mode = "confidence"
        else:
            raise ValueError(
                f"unknown decode_mode {decode_mode!r}; expected 'sample', 'argmax' or 'confidence'"
            )
        threshold = 0.6 if confidence_threshold is None else float(confidence_threshold)
        if mode == "confidence" and not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if mode in ("sample", "confidence"):
            if mode == "confidence":
                sample_temperature = 0.5 if temperature is None else float(temperature)
                sample_top_k = 10 if top_k is None else int(top_k)
            else:
                sample_temperature = 0.9 if temperature is None else float(temperature)
                sample_top_k = 20 if top_k is None else int(top_k)
            if sample_temperature <= 0:
                raise ValueError(
                    f"{mode} decode needs temperature > 0; use decode_mode='argmax'"
                )
        else:
            sample_temperature = 0.0
            sample_top_k = 0

        def sample_token(logits: torch.Tensor) -> torch.Tensor:
            shape = logits.shape[:-1]
            flat = logits.reshape(-1, logits.shape[-1])
            scaled = flat / max(sample_temperature, 1e-5)
            if sample_top_k > 0 and sample_top_k < scaled.shape[-1]:
                values, indices = torch.topk(scaled, sample_top_k, dim=-1)
                probs = torch.softmax(values, dim=-1)
                picked = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                chosen = indices.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
                return chosen.reshape(shape)
            probs = torch.softmax(scaled, dim=-1)
            chosen = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            return chosen.reshape(shape)

        def choose(logits: torch.Tensor) -> torch.Tensor:
            allowed_mask = getattr(self, "glyph_mask", None)
            if allowed_mask is not None and not bool(allowed_mask.all()):
                logits = logits.masked_fill(~allowed_mask.to(logits.device), -1e9)
            if mode == "argmax":
                bias = float(getattr(self.config, "blank_logit_penalty", 0.0) or 0.0)
                if bias > 0.0:
                    logits = logits.clone()
                    logits[..., 0] -= bias  # space
                    if self.pad_id is not None and self.pad_id < logits.shape[-1]:
                        logits[..., self.pad_id] -= bias
                return logits.argmax(dim=-1)
            if mode == "confidence":
                probs = torch.softmax(logits, dim=-1)
                max_probs, argmax_ids = probs.max(dim=-1)
                sampled = sample_token(logits)
                return torch.where(max_probs >= threshold, argmax_ids, sampled)
            return sample_token(logits)

        if self.config.decoder == "masked_cell":
            logits = self._forward_masked(images, caption_ids, style_ids)
            return choose(logits)

        batch = caption_ids.shape[0]
        n_cells = self.config.n_cells
        device = caption_ids.device
        positions = self.pos_embedding(torch.arange(n_cells + 2, device=device))
        bos = torch.full((batch, 1), self.bos_id, dtype=torch.long, device=device)
        cond0, cond1 = self._condition_tokens(images, caption_ids, style_ids, positions)
        prefix = torch.cat(
            [
                cond0,
                cond1,
                self.token_embedding(bos) + positions[2],
            ],
            dim=1,
        )
        mask = self._causal_mask(3, device)
        x = prefix
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for block in self.blocks:
            x, cache = block(x, causal_mask=mask)
            caches.append(cache)
        logits = self.head(self.norm(x)[:, -1, :])
        tokens = [choose(logits)]
        for step in range(1, n_cells):
            token_ids = tokens[-1].unsqueeze(1)
            pos_index = 2 + step
            x = self.token_embedding(token_ids) + positions[pos_index]
            new_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
            for layer, block in enumerate(self.blocks):
                x, cache = block(x, past_kv=caches[layer], causal_mask=None)
                new_caches.append(cache)
            caches = new_caches
            logits = self.head(self.norm(x)[:, -1, :])
            tokens.append(choose(logits))
        return torch.stack(tokens, dim=1)

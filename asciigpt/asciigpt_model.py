"""Small caption -> ASCII character grid baseline (ASCII-GPT).

This is a deliberately small transformer decoder (default ~0.4M parameters)
that predicts a fixed ASCII grid one character at a time. It has two
conditioning modes selected by ``AsciiGPTConfig.conditioning``:

- ``image_caption`` (default): reads a resized source image and a caption.
- ``text_style``: reads only a caption and a style tag (for example
  ``line_art``, ``portrait`` or ``object``); no source image is used.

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

    @property
    def n_cells(self) -> int:
        return self.grid_cols * self.grid_rows

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AsciiGPTConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


CONDITIONING_MODES = ("image_caption", "text_style")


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


class AsciiGPT(nn.Module):
    def __init__(self, config: AsciiGPTConfig):
        super().__init__()
        if config.conditioning not in CONDITIONING_MODES:
            raise ValueError(
                f"unknown conditioning mode {config.conditioning!r}; "
                f"expected one of {sorted(CONDITIONING_MODES)}"
            )
        self.config = config
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if config.caption_encoder not in ("legacy", "attentive"):
            raise ValueError(
                f"unknown caption_encoder {config.caption_encoder!r}; expected 'legacy' or 'attentive'"
            )
        if config.conditioning == "image_caption":
            self.image_encoder: ImageEncoder | None = ImageEncoder(config.d_model)
            self.style_embedding: nn.Embedding | None = None
        else:
            self.image_encoder = None
            self.style_embedding = nn.Embedding(max(1, int(config.style_vocab_size)), config.d_model)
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
        self.token_embedding = nn.Embedding(output_size + 1, config.d_model)
        self.pos_embedding = nn.Embedding(config.n_cells + 2, config.d_model)
        self.blocks = nn.ModuleList(
            [
                CausalBlock(config.d_model, config.n_heads, config.dim_feedforward, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, output_size)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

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

    def forward(
        self,
        images: torch.Tensor | None,
        caption_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        style_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits: (B, n_cells, 95)."""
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
        """Decode with KV cache.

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

        def sample_token(logits: torch.Tensor) -> torch.Tensor:
            scaled = logits / max(sample_temperature, 1e-5)
            if sample_top_k > 0 and sample_top_k < scaled.shape[-1]:
                values, indices = torch.topk(scaled, sample_top_k, dim=-1)
                probs = torch.softmax(values, dim=-1)
                picked = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                return indices.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
            probs = torch.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

        def choose(logits: torch.Tensor) -> torch.Tensor:
            if mode == "argmax":
                return logits.argmax(dim=-1)
            if mode == "confidence":
                probs = torch.softmax(logits, dim=-1)
                max_probs, argmax_ids = probs.max(dim=-1)
                sampled = sample_token(logits)
                return torch.where(max_probs >= threshold, argmax_ids, sampled)
            return sample_token(logits)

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

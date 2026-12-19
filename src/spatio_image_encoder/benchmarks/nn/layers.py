"""Transformer building blocks shared by the TSLib-derived baselines.

Ported from the Time-Series-Library (thuml, MIT licence):
``layers/SelfAttention_Family.py`` (FullAttention, AttentionLayer),
``layers/Transformer_EncDec.py`` (EncoderLayer, Encoder) and
``layers/Embed.py`` (PositionalEmbedding). Behaviour is unchanged; only the
unused options (masks, tau/delta, attention output) are dropped.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class FullAttention(nn.Module):
    def __init__(self, attention_dropout: float = 0.1, scale: float | None = None) -> None:
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        _, _, _, e = queries.shape
        scale = self.scale or 1.0 / math.sqrt(e)
        # fused kernel, same as dropout(softmax(scale * q k^T)) v; inputs are (B, L, H, E)
        out = F.scaled_dot_product_attention(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
            dropout_p=self.dropout.p if self.training else 0.0, scale=scale,
        )
        return out.transpose(1, 2).contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        d_keys = d_model // n_heads
        self.inner_attention = FullAttention(dropout)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        b, l, _ = queries.shape
        _, s, _ = keys.shape
        h = self.n_heads
        q = self.query_projection(queries).view(b, l, h, -1)
        k = self.key_projection(keys).view(b, s, h, -1)
        v = self.value_projection(values).view(b, s, h, -1)
        out = self.inner_attention(q, k, v).view(b, l, -1)
        return self.out_projection(out)


def _activation(name: str):
    return F.relu if name == "relu" else F.gelu


class EncoderLayer(nn.Module):
    """Post-norm self-attention + position-wise feed-forward (1x1 convs)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, dropout: float = 0.1,
                 activation: str = "gelu") -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = AttentionLayer(d_model, n_heads, dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attention(x, x, x))
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, layers: list[nn.Module], norm_layer: nn.Module | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x) if self.norm is not None else x


class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal position encoding; returns (1, length, d_model)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class Transpose(nn.Module):
    def __init__(self, *dims: int) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(*self.dims)


def normalize_window(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample, per-variable instance normalisation over time (Non-stationary Transformer).

    Args:
        x: (batch, time, variables).

    Returns:
        Normalised x, means and standard deviations, each (batch, 1, variables)
        for the statistics.
    """
    means = x.mean(1, keepdim=True).detach()
    x = x - means
    stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
    return x / stdev, means, stdev


def default_patch_len(lookback: int) -> int:
    """16 (the TSLib default) for long histories, about half the lookback for short ones."""
    return max(1, min(16, lookback // 2))

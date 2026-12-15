"""TimeXer (Wang et al., NeurIPS 2024), ported from the Time-Series-Library.

The target history is cut into patch tokens plus one learnable global token
per target. Self-attention runs over the target's patches and global token;
the global token then cross-attends to one token per exogenous variable
(each variable's whole lookback embedded linearly, as in iTransformer).
This is the current reference model for many exogenous variables.

Exogenous tokens are built from values alone, so the model cannot tell two
exogenous variables apart except by their content. ``identity_embedding=True``
adds a learned vector per exogenous variable (not in the original).

Setup matches TSLib's ``--features MS`` mode (endogenous = target,
exogenous = the other columns). Differences from TSLib: when the lookback
is not a multiple of the patch length, the oldest steps are dropped (TSLib's
``unfold`` drops the newest); the head predicts the requested horizons
directly; timestamp features are not used.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..data import BenchmarkData
from .layers import AttentionLayer, PositionalEmbedding, default_patch_len, normalize_window


class TimeXerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int | None, dropout: float, activation: str) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = AttentionLayer(d_model, n_heads, dropout)
        self.cross_attention = AttentionLayer(d_model, n_heads, dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        """x (B*k, P+1, d): target patches + global token; cross (B, N, d): exogenous tokens."""
        b, _, d = cross.shape
        x = self.norm1(x + self.dropout(self.self_attention(x, x, x)))

        glb = x[:, -1, :].unsqueeze(1)  # (B*k, 1, d)
        glb_q = glb.reshape(b, -1, d)  # (B, k, d)
        glb_attn = self.dropout(self.cross_attention(glb_q, cross, cross))
        glb_attn = glb_attn.reshape(-1, d).unsqueeze(1)  # (B*k, 1, d)
        glb = self.norm2(glb + glb_attn)

        y = x = torch.cat([x[:, :-1, :], glb], dim=1)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y)


class TimeXer(nn.Module):
    def __init__(
        self,
        n_exog: int,
        n_targets: int,
        lookback: int,
        n_horizons: int,
        patch_len: int | None = None,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_norm: bool = True,
        identity_embedding: bool = False,
    ) -> None:
        super().__init__()
        patch_len = patch_len or default_patch_len(lookback)
        if patch_len > lookback:
            raise ValueError(f"patch_len {patch_len} is longer than lookback {lookback}")
        self.n_targets = n_targets
        self.patch_len = patch_len
        self.patch_num = lookback // patch_len
        self.use_norm = use_norm
        # endogenous embedding
        self.en_value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_targets, 1, d_model))
        self.en_position_embedding = PositionalEmbedding(d_model)
        self.en_dropout = nn.Dropout(dropout)
        # exogenous (inverted) embedding
        self.ex_value_embedding = nn.Linear(lookback, d_model)
        self.ex_identity = nn.Parameter(0.02 * torch.randn(1, n_exog, d_model)) if identity_embedding else None
        self.ex_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [TimeXerLayer(d_model, n_heads, d_ff, dropout, activation) for _ in range(e_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2), nn.Linear(d_model * (self.patch_num + 1), n_horizons), nn.Dropout(dropout)
        )

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> TimeXer:
        return cls(data.n_exog, data.n_targets, data.lookback, data.n_horizons, **kwargs)

    def forward(self, x: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        """x (B, L, n_exog), y_hist (B, L, n_targets) -> (B, n_horizons, n_targets)."""
        k = self.n_targets
        if self.use_norm:
            z, means, stdev = normalize_window(torch.cat([x, y_hist], dim=-1))
            x, y_hist = z[:, :, :-k], z[:, :, -k:]
        b = y_hist.shape[0]

        en = y_hist.permute(0, 2, 1)[:, :, -self.patch_num * self.patch_len :]  # (B, k, P*patch_len)
        en = en.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)  # (B, k, P, patch_len)
        en = en.reshape(b * k, self.patch_num, self.patch_len)
        en = self.en_value_embedding(en) + self.en_position_embedding(en)
        en = en.reshape(b, k, self.patch_num, -1)
        en = torch.cat([en, self.glb_token.repeat(b, 1, 1, 1)], dim=2)
        en = self.en_dropout(en.reshape(b * k, self.patch_num + 1, -1))

        ex = self.ex_value_embedding(x.permute(0, 2, 1))  # (B, N, d)
        if self.ex_identity is not None:
            ex = ex + self.ex_identity
        ex = self.ex_dropout(ex)

        for layer in self.layers:
            en = layer(en, ex)
        en = self.norm(en)
        en = en.reshape(b, k, en.shape[-2], en.shape[-1]).permute(0, 1, 3, 2)  # (B, k, d, P+1)
        out = self.head(en).permute(0, 2, 1)  # (B, H, k)
        if self.use_norm:
            out = out * stdev[:, :, -k:] + means[:, :, -k:]
        return out

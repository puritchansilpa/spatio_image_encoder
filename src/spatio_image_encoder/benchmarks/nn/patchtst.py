"""PatchTST (Nie et al., ICLR 2023), ported from the Time-Series-Library.

Channel-independent: each series is split into overlapping patches that
become the tokens. Here it sees the target history only, so it measures how
far the target's own past goes; any gain of the other models over it is what
the exogenous variables add.

Differences from TSLib: patch length defaults to about half the lookback
for short histories (TSLib's 16 needs at least 16 steps), the head predicts
the requested horizons directly, and timestamp features are not used.
"""

from __future__ import annotations

import torch
from torch import nn

from ..data import BenchmarkData
from .layers import Encoder, EncoderLayer, PositionalEmbedding, Transpose, default_patch_len, normalize_window


class PatchTST(nn.Module):
    uses_exog = False

    def __init__(
        self,
        n_targets: int,
        lookback: int,
        n_horizons: int,
        patch_len: int | None = None,
        stride: int | None = None,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        patch_len = patch_len or default_patch_len(lookback)
        stride = stride or max(1, patch_len // 2)
        if patch_len > lookback + stride:
            raise ValueError(f"patch_len {patch_len} is too long for lookback {lookback}")
        self.n_targets = n_targets
        self.patch_len = patch_len
        self.stride = stride
        self.padding = nn.ReplicationPad1d((0, stride))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, dropout, activation) for _ in range(e_layers)],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2)),
        )
        n_patches = (lookback + stride - patch_len) // stride + 1
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2), nn.Linear(d_model * n_patches, n_horizons), nn.Dropout(dropout)
        )

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> PatchTST:
        return cls(data.n_targets, data.lookback, data.n_horizons, **kwargs)

    def forward(self, x: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        """Ignores x. y_hist (B, L, n_targets) -> (B, n_horizons, n_targets)."""
        z, means, stdev = normalize_window(y_hist)
        b, _, k = z.shape
        z = self.padding(z.permute(0, 2, 1))  # (B, k, L + stride)
        patches = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B, k, P, patch_len)
        patches = patches.reshape(b * k, patches.shape[2], patches.shape[3])
        tokens = self.embed_dropout(self.value_embedding(patches) + self.position_embedding(patches))
        out = self.encoder(tokens)  # (B*k, P, d)
        out = out.reshape(b, k, out.shape[-2], out.shape[-1]).permute(0, 1, 3, 2)  # (B, k, d, P)
        out = self.head(out).permute(0, 2, 1)  # (B, H, k)
        return out * stdev + means

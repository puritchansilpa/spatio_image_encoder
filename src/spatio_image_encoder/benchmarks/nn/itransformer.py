"""iTransformer (Liu et al., ICLR 2024), ported from the Time-Series-Library.

One token per variable: each variable's whole lookback is embedded by a
linear layer and the encoder attends across variables. Variables carry no
position, which makes it the "same information, no layout" comparison.

Tokens are built from values alone, so the model is permutation-equivariant
over variables: it cannot tell two variables apart except by their content.
``identity_embedding=True`` adds a learned vector per variable (not in the
original); that variant is the "raw tokens with identity embeddings"
control, and the faithful default is the published model.

Setup matches TSLib's ``--features MS`` mode: the tokens are the exogenous
variables followed by the target(s), and the output is read from the target
tokens. Differences from TSLib: the head predicts the requested horizons
directly instead of a 1..pred_len path, and timestamp features (``x_mark``)
are not used.
"""

from __future__ import annotations

import torch
from torch import nn

from ..data import BenchmarkData
from .layers import Encoder, EncoderLayer, normalize_window


class ITransformer(nn.Module):
    def __init__(
        self,
        n_exog: int,
        n_targets: int,
        lookback: int,
        n_horizons: int,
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
        self.n_targets = n_targets
        self.identity = (
            nn.Parameter(0.02 * torch.randn(1, n_exog + n_targets, d_model)) if identity_embedding else None
        )
        self.n_horizons = n_horizons
        self.use_norm = use_norm
        self.value_embedding = nn.Linear(lookback, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, dropout, activation) for _ in range(e_layers)],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.projection = nn.Linear(d_model, n_horizons)

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> ITransformer:
        return cls(data.n_exog, data.n_targets, data.lookback, data.n_horizons, **kwargs)

    def forward(self, x: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        """x (B, L, n_exog), y_hist (B, L, n_targets) -> (B, n_horizons, n_targets)."""
        z = torch.cat([x, y_hist], dim=-1)
        if self.use_norm:
            z, means, stdev = normalize_window(z)
        tokens = self.value_embedding(z.permute(0, 2, 1))  # (B, V, d)
        if self.identity is not None:
            tokens = tokens + self.identity
        tokens = self.embed_dropout(tokens)
        out = self.projection(self.encoder(tokens)).permute(0, 2, 1)  # (B, H, V)
        out = out[:, :, -self.n_targets :]
        if self.use_norm:
            out = out * stdev[:, :, -self.n_targets :] + means[:, :, -self.n_targets :]
        return out

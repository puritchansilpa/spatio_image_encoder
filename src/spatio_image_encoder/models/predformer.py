"""PredFormer (Tang et al., 2024) on the encoded frames.

A pure transformer: each frame is cut into ``patch_size x patch_size``
patches, embedded linearly with a fixed sinusoidal position over (time,
patch), and processed by layers of gated transformers (pre-norm attention
and SwiGLU feed-forward) that alternate attention over time (each patch
position across frames) and over space (all patches of one frame). The
default is the paper's best layout, Quadruplet-TSST: time, space, space, time
in every layer. Attention is global, so position enters only through the
position encoding: the backbone that relies least on neighbouring pixels.

This is our implementation of the architecture described in the paper and
the authors' code (github.com/yyyujintang/PredFormer, which ships no licence
file, so no code is copied). Differences: no frame decoder (the last frame's
patch tokens go to the shared forecast head), and no ``einops``/``timm``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..benchmarks.data import BenchmarkData
from .common import DropPath, ForecastHead, ImageForecaster


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)  # fused kernel; softmax(q k^T * scale) v
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden)
        self.fc1_x = nn.Linear(dim, hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1_g(x)) * self.fc1_x(x))))


class GatedTransformer(nn.Module):
    """``depth`` pre-norm blocks (attention, SwiGLU) with stochastic depth, then LayerNorm."""

    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, dropout: float,
                 attn_dropout: float, drop_path: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.LayerNorm(dim),
                        Attention(dim, heads, dim_head, attn_dropout),
                        nn.LayerNorm(dim),
                        SwiGLU(dim, mlp_dim, dropout),
                        DropPath(drop_path),
                        DropPath(drop_path),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for norm1, attn, norm2, ff, dp1, dp2 in self.layers:
            x = x + dp1(attn(norm1(x)))
            x = x + dp2(ff(norm2(x)))
        return self.norm(x)


class PredFormerLayer(nn.Module):
    """One layer of an attention pattern such as ``"tsst"`` (t = over time, s = over space)."""

    def __init__(self, pattern: str, **kwargs) -> None:
        super().__init__()
        if not pattern or set(pattern) - {"t", "s"}:
            raise ValueError("pattern must be a string of 't' and 's', e.g. 'tsst'")
        self.pattern = pattern
        self.blocks = nn.ModuleList([GatedTransformer(**kwargs) for _ in pattern])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, n, d = x.shape
        for kind, block in zip(self.pattern, self.blocks):
            if kind == "t":  # each patch position attends across time
                x = block(x.permute(0, 2, 1, 3).reshape(b * n, t, d)).view(b, n, t, d).permute(0, 2, 1, 3)
            else:  # each frame attends across its patches
                x = block(x.reshape(b * t, n, d)).view(b, t, n, d)
        return x


def sinusoidal_embedding(n_positions: int, dim: int) -> torch.Tensor:
    position = torch.arange(n_positions, dtype=torch.float32)[:, None]
    i = torch.arange(dim, dtype=torch.float32)[None, :]
    pe = position / torch.pow(10000.0, 2 * torch.div(i, 2, rounding_mode="floor") / dim)
    pe[:, 0::2] = torch.sin(pe[:, 0::2])
    pe[:, 1::2] = torch.cos(pe[:, 1::2])
    return pe


class PredFormerForecaster(ImageForecaster):
    def __init__(
        self,
        in_channels: int,
        static: torch.Tensor,
        seq_len: int,
        height: int,
        width: int,
        history_len: int,
        n_targets: int,
        n_horizons: int,
        patch_size: int = 4,
        dim: int = 128,
        heads: int = 4,
        dim_head: int = 32,
        scale_dim: int = 4,
        depth: int = 1,
        n_layers: int = 2,
        pattern: str = "tsst",
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        drop_path: float = 0.1,
        head_channels: int = 16,
        d_hidden: int = 256,
        head_dropout: float = 0.1,
    ) -> None:
        super().__init__(static)
        if height % patch_size or width % patch_size:
            raise ValueError(f"grid {height}x{width} is not divisible by patch_size {patch_size}")
        self.patch_size = patch_size
        self.grid = (height // patch_size, width // patch_size)
        n_patches = self.grid[0] * self.grid[1]
        self.to_patch_embedding = nn.Linear(in_channels * patch_size**2, dim)
        self.register_buffer("pos_embedding", sinusoidal_embedding(seq_len * n_patches, dim).view(1, seq_len, n_patches, dim),
                             persistent=False)
        block_args = dict(dim=dim, depth=depth, heads=heads, dim_head=dim_head, mlp_dim=dim * scale_dim,
                          dropout=dropout, attn_dropout=attn_dropout, drop_path=drop_path)
        self.blocks = nn.ModuleList([PredFormerLayer(pattern, **block_args) for _ in range(n_layers)])
        self.head = ForecastHead(dim, *self.grid, history_len, n_targets, n_horizons, head_channels, d_hidden,
                                 head_dropout)

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> PredFormerForecaster:
        return cls(**cls.shapes(data), **kwargs)

    def forward(self, frames: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        x = self.with_static(frames)
        b, t, c, h, w = x.shape
        p = self.patch_size
        gh, gw = self.grid
        patches = x.view(b, t, c, gh, p, gw, p).permute(0, 1, 3, 5, 4, 6, 2).reshape(b, t, gh * gw, p * p * c)
        tokens = self.to_patch_embedding(patches) + self.pos_embedding
        for block in self.blocks:
            tokens = block(tokens)
        last = tokens[:, -1].transpose(1, 2).reshape(b, -1, gh, gw)  # last frame's tokens as a map
        return self.head(last, y_hist)


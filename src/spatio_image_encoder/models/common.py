"""Pieces shared by the three image backbones, so they differ only in the backbone."""

from __future__ import annotations

import torch
from torch import nn

from ..benchmarks.data import BenchmarkData


class ForecastHead(nn.Module):
    """Turns a backbone feature map and the target history into forecasts.

    * Spatial branch: a 1x1 convolution shrinks the channels, then the map is
      flattened, not pooled, so the head knows *where* each feature is. Global
      pooling would throw away which variable is which; the layout is the
      point of the representation.
    * History branch: a linear embedding of the target history.
    * Both are concatenated and mapped to every horizon and target, plus a
      direct linear term from the target history (an autoregressive skip, as
      in LSTNet), so the backbone only has to learn what the target's own
      past does not explain.

    Output: (batch, n_horizons, n_targets).
    """

    def __init__(
        self,
        in_channels: int,
        height: int,
        width: int,
        history_len: int,
        n_targets: int,
        n_horizons: int,
        head_channels: int = 16,
        d_hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_targets = n_targets
        self.n_horizons = n_horizons
        self.reduce = nn.Sequential(nn.Conv2d(in_channels, head_channels, kernel_size=1), nn.GELU())
        self.spatial = nn.Linear(head_channels * height * width, d_hidden)
        self.history = nn.Linear(history_len * n_targets, d_hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_hidden, n_horizons * n_targets))
        self.autoregressive = nn.Linear(history_len * n_targets, n_horizons * n_targets)

    def forward(self, features: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        b = features.shape[0]
        hist = y_hist.reshape(b, -1)
        spatial = self.spatial(self.reduce(features).flatten(1))
        out = self.out(torch.cat([spatial, self.history(hist)], dim=-1)) + self.autoregressive(hist)
        return out.view(b, self.n_horizons, self.n_targets)


class ImageForecaster(nn.Module):
    """Base for models that read the encoded frames.

    Static channels (mask, coordinates, ...) are stored as a buffer and
    appended to every frame, so each backbone sees (B, T, C + S, H, W).
    """

    inputs = ("frames", "y_hist")
    uses_exog = True

    def __init__(self, static: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("static", torch.zeros(0) if static is None else torch.as_tensor(static, dtype=torch.float32))

    def with_static(self, frames: torch.Tensor) -> torch.Tensor:
        if self.static.numel() == 0:
            return frames
        b, t = frames.shape[:2]
        static = self.static.expand(b, t, *self.static.shape)
        return torch.cat([frames, static], dim=2)

    @staticmethod
    def shapes(data: BenchmarkData) -> dict:
        """Constructor arguments every image model takes from the data."""
        if data.frames is None:
            raise ValueError("image models need frames: build the data with make_benchmark_data(prepared)")
        _, channels, height, width = data.frames.shape
        static = data.static if data.static is not None else torch.zeros(0, height, width)
        return {
            "in_channels": channels + len(static),
            "static": torch.as_tensor(static, dtype=torch.float32),
            "seq_len": len(data.frame_offsets),
            "height": height,
            "width": width,
            "history_len": data.lookback,
            "n_targets": data.n_targets,
            "n_horizons": data.n_horizons,
        }


class DropPath(nn.Module):
    """Stochastic depth: drop the whole residual branch per sample while training."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep

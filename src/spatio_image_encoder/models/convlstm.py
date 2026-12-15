"""ConvLSTM (Shi et al., NeurIPS 2015) on the encoded frames.

The cell is ported from OpenSTL (``openstl/modules/convlstm_modules.py``,
Apache-2.0). As in OpenSTL, each frame is first folded into
``patch_size x patch_size`` blocks (space-to-depth), then a stack of ConvLSTM
cells reads the frames in order. The last layer's final hidden state goes to
the shared forecast head. Recurrent, with small local kernels: the backbone
that relies most on neighbouring pixels, so it should gain most from a good
layout.

Differences from OpenSTL: no frame decoder or scheduled sampling (we
regress the target, not future frames), and the forecast head replaces
``conv_last``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..benchmarks.data import BenchmarkData
from .common import ForecastHead, ImageForecaster


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channel: int, num_hidden: int, height: int, width: int, filter_size: int,
                 stride: int = 1, layer_norm: bool = False) -> None:
        super().__init__()
        self.num_hidden = num_hidden
        padding = filter_size // 2

        def conv(c_in: int, c_out: int) -> nn.Module:
            layers = [nn.Conv2d(c_in, c_out, kernel_size=filter_size, stride=stride, padding=padding, bias=False)]
            if layer_norm:
                layers.append(nn.LayerNorm([c_out, height, width]))
            return nn.Sequential(*layers)

        self.conv_x = conv(in_channel, num_hidden * 4)
        self.conv_h = conv(num_hidden, num_hidden * 4)

    def forward(self, x_t: torch.Tensor, h_t: torch.Tensor, c_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i_x, f_x, g_x, o_x = torch.split(self.conv_x(x_t), self.num_hidden, dim=1)
        i_h, f_h, g_h, o_h = torch.split(self.conv_h(h_t), self.num_hidden, dim=1)
        i_t = torch.sigmoid(i_x + i_h)
        f_t = torch.sigmoid(f_x + f_h)
        g_t = torch.tanh(g_x + g_h)
        c_new = f_t * c_t + i_t * g_t
        o_t = torch.sigmoid(o_x + o_h)
        return o_t * torch.tanh(c_new), c_new


class ConvLSTMForecaster(ImageForecaster):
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
        num_hidden: tuple[int, ...] = (64, 64, 64),
        filter_size: int = 5,
        patch_size: int = 2,
        layer_norm: bool = False,
        head_channels: int = 16,
        d_hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(static)
        if height % patch_size or width % patch_size:
            raise ValueError(f"grid {height}x{width} is not divisible by patch_size {patch_size}")
        self.patch_size = patch_size
        self.num_hidden = tuple(num_hidden)
        h, w = height // patch_size, width // patch_size
        frame_channels = in_channels * patch_size**2
        self.cells = nn.ModuleList(
            [
                ConvLSTMCell(frame_channels if i == 0 else self.num_hidden[i - 1], n_hid, h, w, filter_size, 1, layer_norm)
                for i, n_hid in enumerate(self.num_hidden)
            ]
        )
        self.head = ForecastHead(self.num_hidden[-1], h, w, history_len, n_targets, n_horizons,
                                 head_channels, d_hidden, dropout)

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> ConvLSTMForecaster:
        return cls(**cls.shapes(data), **kwargs)

    def forward(self, frames: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        x = self.with_static(frames)  # (B, T, C, H, W)
        b, t = x.shape[:2]
        x = F.pixel_unshuffle(x.flatten(0, 1), self.patch_size)
        x = x.view(b, t, *x.shape[1:])
        h = [x.new_zeros(b, n, *x.shape[-2:]) for n in self.num_hidden]
        c = [x.new_zeros(b, n, *x.shape[-2:]) for n in self.num_hidden]
        for step in range(t):
            inp = x[:, step]
            for i, cell in enumerate(self.cells):
                h[i], c[i] = cell(inp, h[i], c[i])
                inp = h[i]
        return self.head(h[-1], y_hist)

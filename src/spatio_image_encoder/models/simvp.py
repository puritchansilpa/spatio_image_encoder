"""SimVP with the gSTA translator (Gao et al., 2022; Tan et al., 2022) or TAU (Tan et al., CVPR 2023).

Ported from OpenSTL (``openstl/models/simvp_model.py`` and
``openstl/modules/simvp_modules.py``, Apache-2.0). Recurrence-free:

1. a convolutional encoder maps every frame to a downsampled feature map;
2. the translator stacks all frames' features along the channel axis and
   applies ``N_T`` blocks of large-kernel gated attention (``gsta``: 21x21
   effective kernel from a depth-wise and a dilated depth-wise convolution;
   ``tau``: the same plus squeeze-and-excitation over the stacked time
   channels), which lets distant pixels and all time steps interact;
3. the translator output goes to the shared forecast head.

Differences from OpenSTL: no frame decoder (we regress the target), and
``timm`` is not needed (DropPath and truncated-normal init are inlined).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..benchmarks.data import BenchmarkData
from .common import DropPath, ForecastHead, ImageForecaster

MODEL_TYPES = ("gsta", "tau")


class BasicConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1,
                 padding: int = 0, act_norm: bool = False) -> None:
        super().__init__()
        self.act_norm = act_norm
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU()
        nn.init.trunc_normal_(self.conv.weight, std=0.02)
        nn.init.constant_(self.conv.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return self.act(self.norm(y)) if self.act_norm else y


class ConvSC(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, downsampling: bool = False) -> None:
        super().__init__()
        stride = 2 if downsampling else 1
        padding = (kernel_size - stride + 1) // 2
        self.conv = BasicConv2d(c_in, c_out, kernel_size, stride, padding, act_norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def sampling_generator(n: int) -> list[bool]:
    return ([False, True] * (n // 2))[:n]


class Encoder(nn.Module):
    def __init__(self, c_in: int, c_hid: int, n_s: int, kernel_size: int) -> None:
        super().__init__()
        samplings = sampling_generator(n_s)
        self.enc = nn.Sequential(
            ConvSC(c_in, c_hid, kernel_size, downsampling=samplings[0]),
            *[ConvSC(c_hid, c_hid, kernel_size, downsampling=s) for s in samplings[1:]],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)


def _conv_init(m: nn.Module) -> None:
    if isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class MixMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, in_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(_conv_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


def _lka_kernels(kernel_size: int, dilation: int) -> tuple[int, int, int, int]:
    d_k = 2 * dilation - 1
    d_p = (d_k - 1) // 2
    dd_k = kernel_size // dilation + ((kernel_size // dilation) % 2 - 1)
    dd_p = dilation * (dd_k - 1) // 2
    return d_k, d_p, dd_k, dd_p


class AttentionModule(nn.Module):
    """Large-kernel attention with a gate (gSTA)."""

    def __init__(self, dim: int, kernel_size: int, dilation: int = 3) -> None:
        super().__init__()
        d_k, d_p, dd_k, dd_p = _lka_kernels(kernel_size, dilation)
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, dd_k, stride=1, padding=dd_p, groups=dim, dilation=dilation)
        self.conv1 = nn.Conv2d(dim, 2 * dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_g = self.conv1(self.conv_spatial(self.conv0(x)))
        f_x, g_x = torch.split(f_g, f_g.shape[1] // 2, dim=1)
        return torch.sigmoid(g_x) * f_x


class TemporalAttentionModule(nn.Module):
    """Large-kernel attention times squeeze-and-excitation over channels (TAU)."""

    def __init__(self, dim: int, kernel_size: int, dilation: int = 3, reduction: int = 16) -> None:
        super().__init__()
        d_k, d_p, dd_k, dd_p = _lka_kernels(kernel_size, dilation)
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, dd_k, stride=1, padding=dd_p, groups=dim, dilation=dilation)
        self.conv1 = nn.Conv2d(dim, dim, 1)
        red = max(dim // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // red, bias=False), nn.ReLU(True), nn.Linear(dim // red, dim, bias=False), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_x = self.conv1(self.conv_spatial(self.conv0(x)))
        b, c = x.shape[:2]
        se = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return se * f_x * x


class GatedAttention(nn.Module):
    """1x1 conv, GELU, attention module, 1x1 conv, with a shortcut."""

    def __init__(self, dim: int, module: nn.Module) -> None:
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = module
        self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x)))) + x


class MetaSubBlock(nn.Module):
    """gSTA (GASubBlock) or TAU (TAUSubBlock): attention and MLP with layer scale."""

    def __init__(self, dim: int, model_type: str, kernel_size: int = 21, mlp_ratio: float = 4.0, drop: float = 0.0,
                 drop_path: float = 0.1, init_value: float = 1e-2) -> None:
        super().__init__()
        module = AttentionModule(dim, kernel_size) if model_type == "gsta" else TemporalAttentionModule(dim, kernel_size)
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = GatedAttention(dim, module)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MixMlp(dim, int(dim * mlp_ratio), drop)
        self.layer_scale_1 = nn.Parameter(init_value * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(init_value * torch.ones(dim))
        if model_type == "gsta":  # OpenSTL's TAU block swaps in its attention after init, keeping PyTorch defaults
            for m in self.attn.modules():
                _conv_init(m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        return x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))


class MetaBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, model_type: str, mlp_ratio: float, drop: float, drop_path: float) -> None:
        super().__init__()
        self.block = MetaSubBlock(c_in, model_type, kernel_size=21, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        self.reduction = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduction(self.block(x))


class MidMetaNet(nn.Module):
    """Translator: N_T blocks over the time-stacked channels."""

    def __init__(self, channel_in: int, channel_hid: int, n_t: int, model_type: str, mlp_ratio: float = 4.0,
                 drop: float = 0.0, drop_path: float = 0.1) -> None:
        super().__init__()
        if n_t < 2:
            raise ValueError("N_T must be at least 2")
        dpr = [v.item() for v in torch.linspace(1e-2, drop_path, n_t)]
        layers = [MetaBlock(channel_in, channel_hid, model_type, mlp_ratio, drop, dpr[0])]
        layers += [MetaBlock(channel_hid, channel_hid, model_type, mlp_ratio, drop, dpr[i]) for i in range(1, n_t - 1)]
        layers.append(MetaBlock(channel_hid, channel_in, model_type, mlp_ratio, drop, drop_path))
        self.enc = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)


class SimVPForecaster(ImageForecaster):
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
        model_type: str = "gsta",
        hid_S: int = 32,
        hid_T: int = 128,
        N_S: int = 2,
        N_T: int = 4,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        spatio_kernel_enc: int = 3,
        head_channels: int = 16,
        d_hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(static)
        model_type = model_type.lower()
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        scale = 2 ** (N_S // 2)
        if height % scale or width % scale:
            raise ValueError(f"grid {height}x{width} is not divisible by the encoder's downsampling {scale}")
        self.hid_S = hid_S
        self.enc = Encoder(in_channels, hid_S, N_S, spatio_kernel_enc)
        self.hid = MidMetaNet(seq_len * hid_S, hid_T, N_T, model_type, mlp_ratio, drop, drop_path)
        self.head = ForecastHead(seq_len * hid_S, height // scale, width // scale, history_len, n_targets, n_horizons,
                                 head_channels, d_hidden, dropout)

    @classmethod
    def from_data(cls, data: BenchmarkData, **kwargs) -> SimVPForecaster:
        return cls(**cls.shapes(data), **kwargs)

    def forward(self, frames: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        x = self.with_static(frames)
        b, t = x.shape[:2]
        z = self.enc(x.flatten(0, 1))  # (B*T, hid_S, H', W')
        z = z.view(b, t * self.hid_S, *z.shape[-2:])
        return self.head(self.hid(z), y_hist)

"""MTGNN (Wu et al., KDD 2020) with a fixed similarity graph.

Ported from the authors' code (github.com/nnzhan/MTGNN, ``net.py`` and
``layer.py``, MIT licence): gated dilated-inception temporal convolutions
interleaved with mix-hop graph propagation in both edge directions, with
skip connections. Nodes are the exogenous variables followed by the
target(s); the forecast is read from the target nodes.

The graph is not learned here (``buildA_true=False`` in the original): it is
``similarity_graph(data)``, built from the same training correlations as the
image layout. So this model has the neighbourhood structure the layout
encodes, without pixels. Differences from the original: input has one
feature per node (no time-of-day channel); the output channels are the
requested horizons.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import BenchmarkData, similarity_graph


class MixProp(nn.Module):
    def __init__(self, c_in: int, c_out: int, gdep: int, alpha: float) -> None:
        super().__init__()
        self.mlp = nn.Conv2d((gdep + 1) * c_in, c_out, kernel_size=(1, 1))
        self.gdep = gdep
        self.alpha = alpha

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        adj = adj + torch.eye(adj.size(0), device=x.device)
        a = adj / adj.sum(1).view(-1, 1)
        h = x
        out = [h]
        for _ in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * torch.einsum("ncwl,vw->ncvl", h, a).contiguous()
            out.append(h)
        return self.mlp(torch.cat(out, dim=1))


class DilatedInception(nn.Module):
    kernel_set = (2, 3, 6, 7)

    def __init__(self, c_in: int, c_out: int, dilation: int) -> None:
        super().__init__()
        c_each = c_out // len(self.kernel_set)
        self.tconv = nn.ModuleList(
            [nn.Conv2d(c_in, c_each, (1, k), dilation=(1, dilation)) for k in self.kernel_set]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [conv(x) for conv in self.tconv]
        length = outs[-1].size(3)
        return torch.cat([o[..., -length:] for o in outs], dim=1)


class MTGNN(nn.Module):
    def __init__(
        self,
        n_exog: int,
        n_targets: int,
        lookback: int,
        n_horizons: int,
        adjacency: np.ndarray,
        gcn_depth: int = 2,
        dropout: float = 0.3,
        conv_channels: int = 32,
        residual_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        layers: int = 3,
        propalpha: float = 0.05,
        dilation_exponential: int = 1,
        layer_norm_affine: bool = True,
    ) -> None:
        super().__init__()
        n_nodes = n_exog + n_targets
        if adjacency.shape != (n_nodes, n_nodes):
            raise ValueError(f"adjacency must be ({n_nodes}, {n_nodes}), got {adjacency.shape}")
        if conv_channels % len(DilatedInception.kernel_set):
            raise ValueError("conv_channels must be divisible by 4")
        self.n_targets = n_targets
        self.dropout = dropout
        self.layers = layers
        self.seq_length = lookback
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.float32))

        kernel_size = 7
        if dilation_exponential > 1:
            rf = int(1 + (kernel_size - 1) * (dilation_exponential**layers - 1) / (dilation_exponential - 1))
        else:
            rf = layers * (kernel_size - 1) + 1
        self.receptive_field = rf
        length = max(lookback, rf)

        self.start_conv = nn.Conv2d(1, residual_channels, kernel_size=(1, 1))
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        dilation = 1
        for j in range(1, layers + 1):
            if dilation_exponential > 1:
                rf_j = int(1 + (kernel_size - 1) * (dilation_exponential**j - 1) / (dilation_exponential - 1))
            else:
                rf_j = 1 + j * (kernel_size - 1)
            self.filter_convs.append(DilatedInception(residual_channels, conv_channels, dilation))
            self.gate_convs.append(DilatedInception(residual_channels, conv_channels, dilation))
            self.skip_convs.append(nn.Conv2d(conv_channels, skip_channels, kernel_size=(1, length - rf_j + 1)))
            self.gconv1.append(MixProp(conv_channels, residual_channels, gcn_depth, propalpha))
            self.gconv2.append(MixProp(conv_channels, residual_channels, gcn_depth, propalpha))
            self.norm.append(
                nn.LayerNorm((residual_channels, n_nodes, length - rf_j + 1), elementwise_affine=layer_norm_affine)
            )
            dilation *= dilation_exponential

        self.skip0 = nn.Conv2d(1, skip_channels, kernel_size=(1, length))
        self.skipE = nn.Conv2d(residual_channels, skip_channels, kernel_size=(1, length - rf + 1))
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, n_horizons, kernel_size=(1, 1))

    @classmethod
    def from_data(cls, data: BenchmarkData, graph_k: int = 20, **kwargs) -> MTGNN:
        adjacency = similarity_graph(data, k=graph_k)
        return cls(data.n_exog, data.n_targets, data.lookback, data.n_horizons, adjacency, **kwargs)

    def forward(self, x: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        """x (B, L, n_exog), y_hist (B, L, n_targets) -> (B, n_horizons, n_targets)."""
        inp = torch.cat([x, y_hist], dim=-1).permute(0, 2, 1).unsqueeze(1)  # (B, 1, nodes, L)
        if self.seq_length < self.receptive_field:
            inp = F.pad(inp, (self.receptive_field - self.seq_length, 0, 0, 0))
        adj = self.adjacency

        h = self.start_conv(inp)
        skip = self.skip0(F.dropout(inp, self.dropout, training=self.training))
        for i in range(self.layers):
            residual = h
            h = torch.tanh(self.filter_convs[i](h)) * torch.sigmoid(self.gate_convs[i](h))
            h = F.dropout(h, self.dropout, training=self.training)
            skip = self.skip_convs[i](h) + skip
            h = self.gconv1[i](h, adj) + self.gconv2[i](h, adj.transpose(1, 0))
            h = h + residual[:, :, :, -h.size(3) :]
            h = self.norm[i](h)

        skip = self.skipE(h) + skip
        out = self.end_conv_2(F.relu(self.end_conv_1(F.relu(skip))))  # (B, H, nodes, 1)
        return out[:, :, -self.n_targets :, 0]

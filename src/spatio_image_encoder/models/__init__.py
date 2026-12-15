"""Image backbones that read the encoded frames (PyTorch).

Three backbones that rely on neighbouring pixels to different degrees, which
is what the layout controls:

* ``ConvLSTMForecaster``: recurrent, small local kernels (most local).
* ``SimVPForecaster``: recurrence-free, large-kernel gated attention
  (``model_type="gsta"``, SimVPv2) or TAU (``model_type="tau"``).
* ``PredFormerForecaster``: pure transformer, global attention (least local).

All three end in the same ``ForecastHead`` and train with the baselines'
``TorchForecaster`` and ``TrainConfig``, on the same windows, so results go
in one table. ``run_layout_control`` trains each on the similarity layout and
on the shuffled layout (the P0 go/no-go test).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..benchmarks.base import Forecaster
from ..benchmarks.data import make_benchmark_data
from ..benchmarks.nn.training import TorchForecaster, TrainConfig
from ..benchmarks.runner import run_benchmark
from ..pipeline import PreparedData, shuffled_layout
from .common import ForecastHead, ImageForecaster
from .convlstm import ConvLSTMForecaster
from .predformer import PredFormerForecaster
from .simvp import SimVPForecaster


def default_image_models(train: TrainConfig | None = None, include_tau: bool = False) -> dict[str, Forecaster]:
    """ConvLSTM, SimVP (gSTA) and PredFormer with the package defaults.

    Defaults are sized for short histories and a few thousand windows
    (a few hundred thousand to about a million parameters); report
    ``n_parameters`` next to the baselines'.
    """
    models: dict[str, Forecaster] = {
        "convlstm": TorchForecaster(ConvLSTMForecaster, train),
        "simvp": TorchForecaster(SimVPForecaster, train, model_type="gsta"),
        "predformer": TorchForecaster(PredFormerForecaster, train),
    }
    if include_tau:
        models["tau"] = TorchForecaster(SimVPForecaster, train, model_type="tau")
    return models


def run_layout_control(
    models: Mapping[str, Forecaster],
    prepared: PreparedData,
    x_exog: np.ndarray,
    seeds: Sequence[int] = (0,),
    shuffle_seeds: Sequence[int] = (1,),
    parts: Sequence[str] = ("val", "test"),
) -> list[dict]:
    """Train each image model on the similarity layout and on shuffled layouts.

    The shuffled layouts put the same variables on the same set of pixels at
    random (``shuffled_layout``), so only the placement differs. Rows are
    those of ``run_benchmark`` plus ``layout`` ("similarity" or
    "shuffled-<seed>"); model names get a ``+shuffled`` suffix for the
    control so ``results_table`` shows both.
    """
    rows = []
    for row in run_benchmark(models, make_benchmark_data(prepared), seeds=seeds, parts=parts):
        rows.append({**row, "layout": "similarity"})
    for s in shuffle_seeds:
        data = make_benchmark_data(shuffled_layout(prepared, x_exog, seed=s))
        for row in run_benchmark(models, data, seeds=seeds, parts=parts):
            rows.append({**row, "model": f"{row['model']}+shuffled", "layout": f"shuffled-{s}"})
    return rows


__all__ = [
    "ConvLSTMForecaster",
    "ForecastHead",
    "ImageForecaster",
    "PredFormerForecaster",
    "SimVPForecaster",
    "default_image_models",
    "run_layout_control",
]

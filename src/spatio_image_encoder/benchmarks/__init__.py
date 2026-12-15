"""Baselines scored on exactly the image model's windows.

Typical use::

    from spatio_image_encoder.benchmarks import (
        default_baselines, make_benchmark_data, results_table, run_benchmark,
    )

    data = make_benchmark_data(prepared)               # same windows as the image model
    rows = run_benchmark(default_baselines(), data, seeds=range(5))
    print(results_table(rows))

Score the image model on the same windows with
``evaluate(pred, data, "test")``: its ``prepared.windows["test"]`` has the
same anchors in the same order.

The neural baselines (``TimeXer``, ``ITransformer``, ``PatchTST``, ``MTGNN``)
need torch and live in ``spatio_image_encoder.benchmarks.nn``.
"""

from .base import Forecaster
from .classical import LagLightGBM, LagRidge, SeasonalNaive, lag_features
from .data import BenchmarkData, make_benchmark_data, similarity_graph
from .metrics import evaluate, forecast_errors
from .runner import default_baselines, results_table, run_benchmark, summarize

__all__ = [
    "BenchmarkData",
    "Forecaster",
    "LagLightGBM",
    "LagRidge",
    "SeasonalNaive",
    "default_baselines",
    "evaluate",
    "forecast_errors",
    "lag_features",
    "make_benchmark_data",
    "results_table",
    "run_benchmark",
    "similarity_graph",
    "summarize",
]

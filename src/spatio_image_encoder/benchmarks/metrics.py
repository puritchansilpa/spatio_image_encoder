"""Forecast error metrics on the scaled and original target scale."""

from __future__ import annotations

import numpy as np

from .data import BenchmarkData


def forecast_errors(pred: np.ndarray, true: np.ndarray, horizons: tuple[int, ...]) -> list[dict]:
    """MSE and MAE overall and per horizon.

    Args:
        pred, true: (n_windows, n_horizons, n_targets).
        horizons: Step counts matching axis 1.

    Returns:
        Rows with ``horizon`` ("all" or the step count), ``mse`` and ``mae``,
        averaged over windows and targets.
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError(f"prediction shape {pred.shape} does not match targets {true.shape}")
    err = pred - true
    rows = [{"horizon": "all", "mse": float(np.mean(err**2)), "mae": float(np.mean(np.abs(err)))}]
    if len(horizons) > 1:
        for i, h in enumerate(horizons):
            rows.append({"horizon": h, "mse": float(np.mean(err[:, i] ** 2)), "mae": float(np.mean(np.abs(err[:, i])))})
    return rows


def evaluate(pred_scaled: np.ndarray, data: BenchmarkData, part: str) -> list[dict]:
    """Score predictions for one split part on both scales.

    ``pred_scaled`` must follow ``data.ends[part]`` (the image model's windows
    have the same order), shape (n_windows, n_horizons, n_targets).
    ``scale="scaled"`` is the training z-score, comparable across datasets;
    ``scale="original"`` is the target's own unit.
    """
    true = data.targets(part)
    rows = []
    for scale, p, t in (
        ("scaled", pred_scaled, true),
        ("original", data.inverse_target(pred_scaled), data.inverse_target(true)),
    ):
        for row in forecast_errors(p, t, data.horizons):
            rows.append({"part": part, "scale": scale, **row})
    return rows

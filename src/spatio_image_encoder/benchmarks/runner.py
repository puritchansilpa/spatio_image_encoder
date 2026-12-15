"""Run a set of baselines over seeds and collect one results table."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .base import Forecaster
from .classical import LagLightGBM, LagRidge, SeasonalNaive
from .data import BenchmarkData
from .metrics import evaluate


def default_baselines(
    train=None,
    season: int = 1,
    d_model: int = 128,
    d_ff: int = 256,
    n_heads: int = 8,
    e_layers: int = 2,
    dropout: float = 0.1,
    include_torch: bool = True,
    include_controls: bool = True,
) -> dict[str, Forecaster]:
    """The five main baselines plus the two sanity floors.

    * ``seasonal_naive``, ``ridge``: sanity floors.
    * ``lightgbm``: strong tabular model on lag features.
    * ``timexer``: exogenous-variable transformer.
    * ``itransformer``: variable tokens without positions.
    * ``patchtst``: target history only.
    * ``mtgnn``: fixed similarity graph, no pixels.
    * ``itransformer_id`` (``include_controls``): iTransformer with a learned
      embedding per variable and no per-window normalisation. The published
      iTransformer and TimeXer cannot tell exogenous variables apart except
      by their values, while the image gives each one a fixed position; this
      control separates "knows which variable is which" from "knows which
      variables are similar".

    The three transformers share one size (``d_model``, ``d_ff``, ``n_heads``,
    ``e_layers``). The defaults are smaller than the TSLib defaults
    (512 / 2048), which overfit short histories; tune them with the same
    budget as the image backbones and report parameter counts.

    Args:
        train: A ``TrainConfig`` shared by the neural models.
        season: Season length for the naive baseline (1 = last value).
        include_torch: Leave out the neural models (no torch needed).
    """
    models: dict[str, Forecaster] = {
        "seasonal_naive": SeasonalNaive(season=season),
        "ridge": LagRidge(),
        "lightgbm": LagLightGBM(),
    }
    if not include_torch:
        return models
    from .nn import MTGNN, ITransformer, PatchTST, TimeXer, TorchForecaster

    size = {"d_model": d_model, "d_ff": d_ff, "n_heads": n_heads, "e_layers": e_layers, "dropout": dropout}
    models["timexer"] = TorchForecaster(TimeXer, train, **size)
    models["itransformer"] = TorchForecaster(ITransformer, train, **size)
    models["patchtst"] = TorchForecaster(PatchTST, train, **size)
    models["mtgnn"] = TorchForecaster(MTGNN, train)
    if include_controls:
        models["itransformer_id"] = TorchForecaster(
            ITransformer, train, identity_embedding=True, use_norm=False, **size
        )
    return models


def run_benchmark(
    models: Mapping[str, Forecaster],
    data: BenchmarkData,
    seeds: Sequence[int] = (0,),
    parts: Iterable[str] = ("val", "test"),
    return_predictions: bool = False,
) -> list[dict] | tuple[list[dict], dict]:
    """Fit each model once per seed and score it.

    Each (model, seed) gets a fresh ``clone`` of the given model. Rows carry
    ``model``, ``seed``, ``uses_exog``, ``fit_seconds``, ``n_parameters``
    (neural models), ``part``, ``scale``, ``horizon``, ``mse`` and ``mae``.

    With ``return_predictions``, also returns ``{(model, seed, part): pred}``
    with scaled predictions in ``data.ends[part]`` order.
    """
    rows: list[dict] = []
    predictions: dict = {}
    for name, template in models.items():
        for seed in seeds:
            model = template.clone(seed)
            started = time.perf_counter()
            model.fit(data)
            fit_seconds = time.perf_counter() - started
            meta = {"model": name, "seed": seed, "uses_exog": model.uses_exog, "fit_seconds": round(fit_seconds, 3)}
            if hasattr(model, "n_parameters"):
                meta["n_parameters"] = model.n_parameters
            for part in parts:
                pred = model.predict(data, part)
                if return_predictions:
                    predictions[(name, seed, part)] = pred
                for row in evaluate(pred, data, part):
                    rows.append({**meta, **row})
    return (rows, predictions) if return_predictions else rows


def summarize(rows: Sequence[dict], part: str = "test", scale: str = "scaled", horizon="all") -> list[dict]:
    """Mean and std over seeds per model, sorted by MSE."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row["part"] == part and row["scale"] == scale and row["horizon"] == horizon:
            groups.setdefault(row["model"], []).append(row)
    out = []
    for name, group in groups.items():
        mse = np.array([r["mse"] for r in group])
        mae = np.array([r["mae"] for r in group])
        out.append(
            {
                "model": name,
                "uses_exog": group[0]["uses_exog"],
                "n_seeds": len(group),
                "mse": float(mse.mean()),
                "mse_std": float(mse.std()),
                "mae": float(mae.mean()),
                "mae_std": float(mae.std()),
                "n_parameters": group[0].get("n_parameters"),
            }
        )
    return sorted(out, key=lambda r: r["mse"])


def results_table(rows: Sequence[dict], part: str = "test", scale: str = "scaled", horizon="all") -> str:
    """A Markdown table of ``summarize`` for notebooks and the README."""
    lines = [
        f"| model | exog | MSE ({scale}) | MAE ({scale}) | params | seeds |",
        "|---|---|---|---|---|---|",
    ]
    for r in summarize(rows, part, scale, horizon):
        params = f"{r['n_parameters']:,}" if r["n_parameters"] is not None else "-"
        lines.append(
            f"| {r['model']} | {'yes' if r['uses_exog'] else 'no'} | {r['mse']:.4f} ± {r['mse_std']:.4f} "
            f"| {r['mae']:.4f} ± {r['mae_std']:.4f} | {params} | {r['n_seeds']} |"
        )
    return "\n".join(lines)

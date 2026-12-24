"""Hyperparameter search for every model, with the same budget for each.

The procedure (see the README, "Tuning"):

1. Choose the layout without any model: ``tune_layout`` (training rows only).
   Its near-best grid sizes become candidates for step 2
   (``candidate_resolutions``).
2. ``tune``: Optuna TPE search per model on the validation MSE (scaled,
   averaged over horizons), with poor trials stopped early by Hyperband.
   Image models also search the encoder settings that interact with the
   model: grid size, channel set and splat. To save trials, search those
   once with the cheapest backbone and pass ``fixed=encoder_params(...)``
   to the others.
3. ``rerun_top``: re-run the best few trials with several seeds and pick the
   best mean; configurations within one seed-std of it count as tied and
   the smaller model wins.
4. ``run_final``: train the chosen configurations with more seeds and score
   ``test``, once.

The shuffled-layout control must not simply reuse the similarity layout's
winner, which would favour the similarity layout. Either give it its own
search (``tune(..., layout="shuffled")``, same budget), or, cheaper, re-run
the similarity study's top trials on the shuffled layout and let it pick
its best (``rerun_top(study, problem, layout="shuffled")``).

Only ``run_final`` reads the ``test`` windows. Validation windows are the
same for every encoder setting (the derivative warm-up only trims the start
of ``train``), so scores are comparable across trials and models.

Needs ``optuna`` (``pip install -e ".[tuning]"``); the neural models need torch.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import tempfile
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .benchmarks.base import Forecaster
from .benchmarks.classical import DEFAULT_EXOG_LAGS, LagLightGBM, LagRidge
from .benchmarks.data import BenchmarkData, make_benchmark_data
from .benchmarks.metrics import evaluate
from .benchmarks.runner import run_benchmark
from .config import EncoderConfig, LayoutConfig
from .coordination import Claims, alive, locked, owner_id
from .encoder import SpatialTimeSeriesEncoder
from .pipeline import PreparedData, prepare_data, shuffled_layout
from .windows import ChronologicalSplit, WindowSpec

LAYOUTS = ("similarity", "shuffled")

#: Dynamic channel sets the image models choose from.
CHANNEL_SETS: dict[str, tuple[str, ...]] = {
    "value": ("value",),
    "value+velocity": ("value", "velocity"),
    "value+velocity+acceleration": ("value", "velocity", "acceleration"),
}

#: How each variable is drawn: (splat, gaussian_sigma).
SPLATS: dict[str, tuple[str, float]] = {
    "point": ("point", 1.0),
    "gaussian-0.5": ("gaussian", 0.5),
    "gaussian-1.0": ("gaussian", 1.0),
}

#: Variable sizes for ablations (``enc.size``): render settings per name.
SIZES: dict[str, dict] = {
    "point": {"splat": "point"},
    "disk-uniform": {"splat": "disk", "size_strategy": "uniform"},
    "disk-volatility": {"splat": "disk", "size_strategy": "volatility"},
    "disk-cross_correlation": {"splat": "disk", "size_strategy": "cross_correlation"},
    "disk-fft": {"splat": "disk", "size_strategy": "fft"},
    "gaussian-0.5": {"splat": "gaussian", "gaussian_sigma": 0.5},
    "gaussian-1.0": {"splat": "gaussian", "gaussian_sigma": 1.0},
}

#: Static channel sets for ablations (``enc.static``).
STATIC_SETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "mask": ("mask",),
    "default": ("mask", "coord_x", "coord_y"),
    "all": ("mask", "coord_x", "coord_y", "variance", "target_corr"),
}

#: Exogenous lag sets for the lag-feature models.
LAG_SETS: dict[str, tuple[int, ...]] = {
    "default": tuple(DEFAULT_EXOG_LAGS),
    "short": (0, 1, 2, 3),
    "sparse": (0, 1, 6, 24),
}


# --------------------------------------------------------------------- data


def resolution_key(resolution: Sequence[int]) -> str:
    return f"{int(resolution[0])}x{int(resolution[1])}"


def parse_resolution(key: str) -> tuple[int, int]:
    h, w = key.split("x")
    return int(h), int(w)


def encoder_config(base: EncoderConfig, params: Mapping[str, Any]) -> EncoderConfig:
    """``base`` with the ``enc.*`` entries of ``params`` applied.

    Keys: ``enc.resolution`` ("32x32"), ``enc.splat`` (``SPLATS``),
    ``enc.size`` (``SIZES``), ``enc.channels`` (``CHANNEL_SETS``),
    ``enc.static`` (``STATIC_SETS``) and ``enc.layout`` (a layout method).
    ``enc.exog`` does not change the encoder; ``TuningProblem.data`` reads it.
    """
    render, channels, layout = base.render, base.channels, base.layout
    if "enc.layout" in params:
        layout = replace(layout, method=params["enc.layout"])
    if "enc.size" in params:
        render = replace(render, **SIZES[params["enc.size"]])
    if "enc.static" in params:
        channels = replace(channels, static=STATIC_SETS[params["enc.static"]])
    if "enc.resolution" in params:
        render = replace(render, resolution=parse_resolution(params["enc.resolution"]))
    if "enc.splat" in params:
        splat, sigma = SPLATS[params["enc.splat"]]
        render = replace(render, splat=splat, gaussian_sigma=sigma)
    if "enc.channels" in params:
        channels = replace(channels, dynamic=CHANNEL_SETS[params["enc.channels"]])
    return replace(base, layout=layout, render=render, channels=channels)


class TuningProblem:
    """The data, split and windows every trial uses; encodes and caches on demand.

    Args:
        x_exog: Exogenous variables, (time, n_variables).
        y: Target, (time,) or (time, n_targets).
        spec: Window shape, the same for every model.
        split: Chronological split.
        encoder: Base encoder settings, typically ``tune_layout(...).config``.
        resolutions: Grid sizes the image models may choose from; default
            the base resolution only. See ``candidate_resolutions``.
        coordinates: For layout method ``given``.
        check_leakage: Passed to ``prepare_data`` (see ``load_wind``).
        cache_size: Encoded datasets kept in memory (each is
            time x channels x H x W float32).
    """

    def __init__(
        self,
        x_exog: np.ndarray,
        y: np.ndarray,
        spec: WindowSpec,
        split: ChronologicalSplit,
        encoder: EncoderConfig | None = None,
        resolutions: Sequence[Sequence[int]] | None = None,
        coordinates: np.ndarray | None = None,
        check_leakage: bool = True,
        cache_size: int = 4,
    ) -> None:
        self.x_exog = np.asarray(x_exog, dtype=np.float64)
        self.y = np.asarray(y)
        self.spec = spec
        self.split = split
        self.encoder = encoder or EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation"))
        self.resolutions = tuple(
            (int(r[0]), int(r[1])) for r in (resolutions or [self.encoder.render.resolution])
        )
        self.coordinates = coordinates
        self.check_leakage = check_leakage
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, tuple[PreparedData, BenchmarkData]] = OrderedDict()

    @property
    def n_exog(self) -> int:
        return self.x_exog.shape[1]

    def prepared(self, params: Mapping[str, Any] | None = None, layout: str = "similarity",
                 shuffle_seed: int = 1) -> PreparedData:
        return self._get(params or {}, layout, shuffle_seed)[0]

    def data(self, params: Mapping[str, Any] | None = None, layout: str = "similarity",
             shuffle_seed: int = 1) -> BenchmarkData:
        """Benchmark data for the encoder settings in ``params`` (``enc.*`` keys)."""
        return self._get(params or {}, layout, shuffle_seed)[1]

    def _get(self, params: Mapping[str, Any], layout: str, shuffle_seed: int) -> tuple[PreparedData, BenchmarkData]:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        config = encoder_config(self.encoder, params)
        blank = params.get("enc.exog", "on") == "off"
        key = (repr(config), layout, shuffle_seed if layout == "shuffled" else None, blank)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if blank:
            # exogenous ablation: identical model and windows, frames carry no information
            prepared, data = self._get({k: v for k, v in params.items() if k != "enc.exog"}, layout, shuffle_seed)
            entry = (prepared, replace(data, frames=np.zeros_like(data.frames)))
        elif layout == "shuffled":
            base = self._get(params, "similarity", shuffle_seed)[0]
            prepared = shuffled_layout(base, self.x_exog, seed=shuffle_seed)
        else:
            encoder = SpatialTimeSeriesEncoder(config)
            prepared = prepare_data(self.x_exog, self.y, encoder, self.spec, self.split, coordinates=self.coordinates,
                                    check_leakage=self.check_leakage)
        if not blank:
            entry = (prepared, make_benchmark_data(prepared))
        self._cache[key] = entry
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return entry


def candidate_resolutions(layout_tuning, k: int = 3) -> tuple[tuple[int, int], ...]:
    """The ``k`` smallest grids whose layout quality is within ``tune_layout``'s tolerance of the best."""
    rows = [r for r in layout_tuning.table if r.get("feasible")]
    criterion, tolerance = layout_tuning.criterion, layout_tuning.tolerance
    best = max(r[criterion] for r in rows)
    close = sorted({tuple(r["resolution"]) for r in rows if r[criterion] >= best - tolerance},
                   key=lambda r: r[0] * r[1])
    return tuple(close[:k]) or (tuple(layout_tuning.selected["resolution"]),)


# ------------------------------------------------------------- search spaces


@dataclass(frozen=True)
class ModelSpace:
    """How one model is searched and built.

    ``suggest(trial, problem)`` draws the trial's parameters; ``build(params,
    train)`` turns a flat parameter dict (``trial.params``) into an unfitted
    model. Keys starting ``enc.`` are encoder settings and ``train.`` are
    optimiser settings; the rest are the model's own.
    """

    name: str
    suggest: Callable[[Any, TuningProblem], None]
    build: Callable[[Mapping[str, Any], Any], Forecaster]
    image: bool = False
    neural: bool = True


def _train_config(params: Mapping[str, Any], train):
    from .benchmarks.nn.training import TrainConfig

    train = train or TrainConfig()
    return replace(train, lr=params.get("train.lr", train.lr),
                   weight_decay=params.get("train.weight_decay", train.weight_decay))


def _suggest_train(trial) -> None:
    trial.suggest_float("train.lr", 3e-4, 3e-3, log=True)
    trial.suggest_categorical("train.weight_decay", [0.0, 1e-5, 1e-4, 1e-3])


def _suggest_encoder(trial, problem: TuningProblem) -> None:
    trial.suggest_categorical("enc.resolution", [resolution_key(r) for r in problem.resolutions])
    trial.suggest_categorical("enc.channels", list(CHANNEL_SETS))
    trial.suggest_categorical("enc.splat", list(SPLATS))


def _suggest_head(trial) -> None:
    trial.suggest_categorical("head_channels", [4, 8, 16])
    trial.suggest_categorical("d_hidden", [64, 128, 256])
    trial.suggest_float("dropout", 0.0, 0.3)


def _divisors(problem: TuningProblem, choices: Sequence[int]) -> list[int]:
    ok = [c for c in choices if all(h % c == 0 and w % c == 0 for h, w in problem.resolutions)]
    if not ok:
        raise ValueError(f"no choice in {list(choices)} divides every candidate resolution {problem.resolutions}")
    return ok


def _head(params: Mapping[str, Any]) -> dict:
    return {"head_channels": params["head_channels"], "d_hidden": params["d_hidden"], "dropout": params["dropout"]}


def _image_suggest(model_suggest: Callable[[Any, TuningProblem], None]) -> Callable[[Any, TuningProblem], None]:
    def suggest(trial, problem: TuningProblem) -> None:
        _suggest_encoder(trial, problem)
        _suggest_train(trial)
        _suggest_head(trial)
        model_suggest(trial, problem)

    return suggest


def _convlstm_suggest(trial, problem: TuningProblem) -> None:
    trial.suggest_categorical("hidden", [32, 64])
    trial.suggest_categorical("layers", [2, 3])
    trial.suggest_categorical("filter_size", [3, 5])
    trial.suggest_categorical("patch_size", _divisors(problem, [2, 4]))


def _convlstm_build(params: Mapping[str, Any], train) -> Forecaster:
    from .benchmarks.nn.training import TorchForecaster
    from .models import ConvLSTMForecaster

    return TorchForecaster(
        ConvLSTMForecaster, _train_config(params, train),
        num_hidden=(params["hidden"],) * params["layers"], filter_size=params["filter_size"],
        patch_size=params["patch_size"], **_head(params),
    )


def _simvp_suggest(trial, problem: TuningProblem) -> None:
    _divisors(problem, [2])  # the encoder downsamples by 2
    trial.suggest_categorical("hid_S", [16, 32, 64])
    trial.suggest_categorical("hid_T", [64, 128, 256])
    trial.suggest_categorical("N_T", [2, 4, 6])
    trial.suggest_categorical("mlp_ratio", [2.0, 4.0, 8.0])
    trial.suggest_categorical("drop_path", [0.0, 0.1, 0.2])


def _simvp_builder(model_type: str) -> Callable[[Mapping[str, Any], Any], Forecaster]:
    def build(params: Mapping[str, Any], train) -> Forecaster:
        from .benchmarks.nn.training import TorchForecaster
        from .models import SimVPForecaster

        return TorchForecaster(
            SimVPForecaster, _train_config(params, train), model_type=model_type,
            hid_S=params["hid_S"], hid_T=params["hid_T"], N_T=params["N_T"], mlp_ratio=params["mlp_ratio"],
            drop_path=params["drop_path"], **_head(params),
        )

    return build


def _predformer_suggest(trial, problem: TuningProblem) -> None:
    trial.suggest_categorical("patch_size", _divisors(problem, [2, 4]))
    trial.suggest_categorical("dim", [64, 128, 192])
    trial.suggest_categorical("heads", [2, 4])
    trial.suggest_categorical("n_layers", [1, 2, 3])
    trial.suggest_float("drop_path", 0.0, 0.2)


def _predformer_build(params: Mapping[str, Any], train) -> Forecaster:
    from .benchmarks.nn.training import TorchForecaster
    from .models import PredFormerForecaster

    return TorchForecaster(
        PredFormerForecaster, _train_config(params, train),
        patch_size=params["patch_size"], dim=params["dim"], heads=params["heads"], n_layers=params["n_layers"],
        drop_path=params["drop_path"], dropout=params["dropout"], attn_dropout=params["dropout"],
        head_dropout=params["dropout"], head_channels=params["head_channels"], d_hidden=params["d_hidden"],
    )


def _transformer_suggest(trial, problem: TuningProblem) -> None:
    _suggest_train(trial)
    trial.suggest_categorical("d_model", [64, 128, 256])
    trial.suggest_categorical("n_heads", [4, 8])
    trial.suggest_categorical("e_layers", [1, 2, 3])
    trial.suggest_float("dropout", 0.0, 0.3)


def _transformer_builder(cls_name: str, **fixed) -> Callable[[Mapping[str, Any], Any], Forecaster]:
    def build(params: Mapping[str, Any], train) -> Forecaster:
        from .benchmarks import nn as baselines

        cls = getattr(baselines, cls_name)
        return baselines.TorchForecaster(
            cls, _train_config(params, train), d_model=params["d_model"], d_ff=2 * params["d_model"],
            n_heads=params["n_heads"], e_layers=params["e_layers"], dropout=params["dropout"], **fixed,
        )

    return build


def _mtgnn_suggest(trial, problem: TuningProblem) -> None:
    _suggest_train(trial)
    ks = [k for k in (10, 20, 40) if k < problem.n_exog] or [max(1, problem.n_exog - 1)]
    trial.suggest_categorical("graph_k", ks)
    trial.suggest_categorical("conv_channels", [16, 32, 64])
    trial.suggest_categorical("end_channels", [64, 128, 256])
    trial.suggest_categorical("layers", [2, 3, 4])
    trial.suggest_categorical("gcn_depth", [1, 2, 3])
    trial.suggest_float("dropout", 0.0, 0.5)


def _mtgnn_build(params: Mapping[str, Any], train) -> Forecaster:
    from .benchmarks.nn import MTGNN, TorchForecaster

    c = params["conv_channels"]
    return TorchForecaster(
        MTGNN, _train_config(params, train), graph_k=params["graph_k"], conv_channels=c, residual_channels=c,
        skip_channels=2 * c, end_channels=params["end_channels"], layers=params["layers"],
        gcn_depth=params["gcn_depth"], dropout=params["dropout"],
    )


def _lightgbm_suggest(trial, problem: TuningProblem) -> None:
    trial.suggest_categorical("exog_lags", list(LAG_SETS))
    trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
    trial.suggest_categorical("num_leaves", [15, 31, 63, 127])
    trial.suggest_categorical("min_child_samples", [10, 20, 50, 100])
    trial.suggest_float("subsample", 0.5, 1.0)
    trial.suggest_float("colsample_bytree", 0.2, 1.0)
    trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)


def _lightgbm_build(params: Mapping[str, Any], train) -> Forecaster:
    keys = ("learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda")
    return LagLightGBM(params={k: params[k] for k in keys}, exog_lags=LAG_SETS[params["exog_lags"]])


def _ridge_suggest(trial, problem: TuningProblem) -> None:
    trial.suggest_categorical("exog_lags", list(LAG_SETS))  # the penalty is chosen inside fit, per horizon


def _ridge_build(params: Mapping[str, Any], train) -> Forecaster:
    return LagRidge(exog_lags=LAG_SETS[params["exog_lags"]])


SEARCH_SPACES: dict[str, ModelSpace] = {
    "convlstm": ModelSpace("convlstm", _image_suggest(_convlstm_suggest), _convlstm_build, image=True),
    "simvp": ModelSpace("simvp", _image_suggest(_simvp_suggest), _simvp_builder("gsta"), image=True),
    "tau": ModelSpace("tau", _image_suggest(_simvp_suggest), _simvp_builder("tau"), image=True),
    "predformer": ModelSpace("predformer", _image_suggest(_predformer_suggest), _predformer_build, image=True),
    "timexer": ModelSpace("timexer", _transformer_suggest, _transformer_builder("TimeXer")),
    "itransformer": ModelSpace("itransformer", _transformer_suggest, _transformer_builder("ITransformer")),
    "itransformer_id": ModelSpace(
        "itransformer_id", _transformer_suggest,
        _transformer_builder("ITransformer", identity_embedding=True, use_norm=False),
    ),
    "patchtst": ModelSpace("patchtst", _transformer_suggest, _transformer_builder("PatchTST")),
    "mtgnn": ModelSpace("mtgnn", _mtgnn_suggest, _mtgnn_build),
    "lightgbm": ModelSpace("lightgbm", _lightgbm_suggest, _lightgbm_build, neural=False),
    "ridge": ModelSpace("ridge", _ridge_suggest, _ridge_build, neural=False),
}

IMAGE_MODELS = tuple(name for name, s in SEARCH_SPACES.items() if s.image)
BASELINE_MODELS = tuple(name for name, s in SEARCH_SPACES.items() if not s.image)


def search_train_config(**overrides):
    """Shorter training for search trials: 30 epochs, patience 5 (the final run uses the full budget)."""
    from .benchmarks.nn.training import TrainConfig

    return TrainConfig(**{"epochs": 30, "patience": 5, **overrides})


def build_model(name: str, params: Mapping[str, Any], train=None) -> Forecaster:
    """An unfitted model from a search space's flat parameters."""
    return _space(name).build(params, train)


def _space(name: str) -> ModelSpace:
    if name not in SEARCH_SPACES:
        raise ValueError(f"no search space for {name!r}; choose from {sorted(SEARCH_SPACES)}")
    return SEARCH_SPACES[name]


# ------------------------------------------------------------------- search


def _score(model: Forecaster, data: BenchmarkData) -> tuple[float, dict]:
    rows = [r for r in evaluate(model.predict(data, "val"), data, "val") if r["scale"] == "scaled"]
    by_horizon = {str(r["horizon"]): r["mse"] for r in rows}
    return by_horizon["all"], by_horizon


def _n_parameters(model: Forecaster) -> int | None:
    try:
        return int(model.n_parameters)
    except (AttributeError, RuntimeError):
        return None


def evaluate_config(
    name: str,
    params: Mapping[str, Any],
    problem: TuningProblem,
    layout: str = "similarity",
    shuffle_seed: int = 1,
    train=None,
    seed: int = 0,
    epoch_callback: Callable[[int, float], None] | None = None,
) -> dict:
    """Fit one configuration with one seed; return its validation scores."""
    space = _space(name)
    if layout != "similarity" and not space.image:
        raise ValueError(f"{name} does not read the frames, so the layout does not apply")
    data = problem.data(params if space.image else {}, layout, shuffle_seed)
    model = space.build(params, train).clone(seed)
    if epoch_callback is not None and hasattr(model, "epoch_callback"):
        model.epoch_callback = epoch_callback
    started = time.perf_counter()
    model.fit(data)
    seconds = time.perf_counter() - started
    score, by_horizon = _score(model, data)
    history = getattr(model, "history_", None)
    return {
        "val_mse": score,
        "val_mse_by_horizon": by_horizon,
        "n_parameters": _n_parameters(model),
        "best_epoch": None if history is None else history.best_epoch,
        "fit_seconds": round(seconds, 2),
    }


def tune(
    name: str,
    problem: TuningProblem,
    n_trials: int = 40,
    layout: str = "similarity",
    shuffle_seed: int = 1,
    train=None,
    storage: str | None = None,
    study_name: str | None = None,
    sampler_seed: int = 0,
    model_seed: int = 0,
    timeout: float | None = None,
    pruner=None,
    fixed: Mapping[str, Any] | None = None,
    catch: tuple[type[BaseException], ...] = (RuntimeError,),
):
    """Search one model's hyperparameters on the validation windows.

    ``n_trials`` is the study's total budget: with ``storage`` (for example
    ``"sqlite:////kaggle/working/tuning.db"``) a study that was interrupted
    resumes and only runs the trials still missing. Trials left ``RUNNING``
    by a killed session are not counted.

    Neural trials train with ``train`` (default ``search_train_config()``:
    30 epochs, patience 5) and report each epoch's best validation MSE so
    far. The default pruner is Hyperband (successive halving from 3 epochs,
    keeping about a third at each rung), so most poor trials stop after a
    few epochs; pass ``optuna.pruners.MedianPruner()`` for a gentler one.
    ``fixed`` pins parameters (e.g. ``encoder_params(selection)``) so the
    search spends its trials on the rest. Several processes may run the same
    study at once (one per GPU): trials are counted under a lock, so together
    they stop at ``n_trials``; trials still running in another live process
    count towards it. ``catch`` keeps the study going
    when a trial fails (``RuntimeError`` covers CUDA out-of-memory); the
    failure is logged and the trial is tried again with new parameters
    (failures beyond ``n_trials`` count, so a model that always fails stops).
    A batch that does not fit in GPU memory is split during training, so
    out-of-memory failures should be rare.

    Returns:
        The ``optuna.Study``; ``study.user_attrs`` records the model and layout
        so ``rerun_top`` can continue from it.
    """
    import optuna

    space = _space(name)
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if layout != "similarity" and not space.image:
        raise ValueError(f"{name} does not read the frames, so the layout does not apply")
    if train is None and space.neural:
        train = search_train_config()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(seed=sampler_seed, multivariate=True, group=True)
        if fixed:
            sampler = optuna.samplers.PartialFixedSampler(dict(fixed), sampler)
    if pruner is None:
        max_epochs = train.epochs if train is not None else "auto"
        pruner = optuna.pruners.HyperbandPruner(min_resource=3, max_resource=max_epochs, reduction_factor=3)
    lock = _db_lock(storage)
    if isinstance(storage, str):
        storage = open_storage(storage)
    attrs = {"model": name, "layout": layout, "shuffle_seed": shuffle_seed, "fixed": dict(fixed or {})}
    with locked(lock):  # workers starting together must not create the study (or the database) twice
        study = optuna.create_study(
            study_name=study_name or f"{name}-{layout}",
            storage=storage,
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            load_if_exists=True,
        )
        for key, value in attrs.items():
            if key in study.user_attrs and study.user_attrs[key] != value:
                raise ValueError(f"study {study.study_name!r} was created with {key}={study.user_attrs[key]!r}")
            study.set_user_attr(key, value)

    def objective(trial) -> float:
        space.suggest(trial, problem)
        best = [math.inf]

        def report(epoch: int, val: float) -> None:
            best[0] = min(best[0], val)
            trial.report(best[0], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruned at epoch {epoch}")

        result = evaluate_config(name, trial.params, problem, layout, shuffle_seed, train, model_seed, report)
        for key in ("n_parameters", "best_epoch", "fit_seconds", "val_mse_by_horizon"):
            trial.set_user_attr(key, result[key])
        return result["val_mse"]

    started = time.perf_counter()
    while timeout is None or time.perf_counter() - started < timeout:
        with locked(lock):
            finished, running = study_progress(study, n_trials)
            if finished + running >= n_trials:
                break
            if timeout is not None and time.perf_counter() - started + trial_seconds(study) > timeout:
                break  # the next trial would probably not finish in time
            trial = study.ask()
            trial.set_user_attr("worker", owner_id())
        try:
            value = objective(trial)
        except optuna.TrialPruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        except catch as error:
            reason = repr(error)[:300]
            del error  # drop the traceback, which holds the failed model's GPU memory
            optuna.logging.get_logger(__name__).warning(f"trial {trial.number} failed: {reason}")
            trial.set_user_attr("failed", reason)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        except BaseException:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            raise
        else:
            study.tell(trial, value)
        _free_memory()
    return study


def _free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _db_lock(storage) -> Path:
    """A lock file next to a SQLite database (shared by the processes using it)."""
    url = getattr(storage, "url", storage)
    if isinstance(url, str) and url.startswith("sqlite:///"):
        db = Path(url[len("sqlite:///"):])
        return db.with_name(f".{db.name}")
    return Path(tempfile.gettempdir()) / f"sie-study-{os.getpid()}-{id(storage)}"


_STORAGES: dict = {}


def open_storage(url: str):
    """An Optuna storage for ``url``, opened once per process; SQLite waits up to 2 min for a busy database."""
    import optuna

    key = (os.getpid(), url)
    if key not in _STORAGES:
        kwargs = {"engine_kwargs": {"connect_args": {"timeout": 120}}} if url.startswith("sqlite") else {}
        with locked(_db_lock(url)):  # the first process creates the tables
            _STORAGES[key] = optuna.storages.RDBStorage(url, **kwargs)
    return _STORAGES[key]


def trial_seconds(study, quantile: float = 0.75) -> float:
    """A cautious guess of one trial's duration: the ``quantile`` of finished trials' durations (0 if none)."""
    import optuna

    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    durations = [(t.datetime_complete - t.datetime_start).total_seconds() for t in study.get_trials(deepcopy=False)
                 if t.state in finished and t.datetime_start and t.datetime_complete]
    complete = [(t.datetime_complete - t.datetime_start).total_seconds() for t in study.get_trials(deepcopy=False)
                if t.state == optuna.trial.TrialState.COMPLETE and t.datetime_start and t.datetime_complete]
    pool = complete or durations
    return float(np.quantile(pool, quantile)) if pool else 0.0


def study_progress(study, n_trials: int | None = None) -> tuple[int, int]:
    """(finished trials, trials running in a live process).

    A trial left running by a killed session counts as neither. With
    ``n_trials``, failed trials (e.g. out of memory) are tried again: only
    failures beyond ``n_trials`` count as finished, so a model that always
    fails still stops.
    """
    import optuna

    state = optuna.trial.TrialState
    trials = study.get_trials(deepcopy=False)
    failed = sum(t.state == state.FAIL for t in trials)
    finished = sum(t.state in (state.COMPLETE, state.PRUNED) for t in trials)
    finished += failed if n_trials is None else max(0, failed - n_trials)
    running = sum(t.state == optuna.trial.TrialState.RUNNING and alive(t.user_attrs.get("worker")) for t in trials)
    return finished, running


# --------------------------------------------------------------- selection


@dataclass
class Selection:
    """The configuration chosen for one model and layout after re-running the top trials.

    Attributes:
        model, layout, shuffle_seed: What was tuned.
        params: The chosen flat parameters (``build_model(model, params)``).
        table: One row per re-run trial: ``trial``, ``search_mse``,
            ``val_mse_mean``, ``val_mse_std``, ``n_parameters``, ``params``,
            ``chosen``.
        seeds: Seeds of the re-run.
    """

    model: str
    layout: str
    params: dict
    table: list[dict] = field(default_factory=list)
    seeds: tuple[int, ...] = ()
    shuffle_seed: int = 1

    @property
    def label(self) -> str:
        return self.model if self.layout == "similarity" else f"{self.model}+shuffled"

    def summary(self) -> str:
        lines = [
            f"**{self.label}**: re-run of the top {len(self.table)} trials with seeds {list(self.seeds)}",
            "",
            "| trial | search MSE | val MSE (mean ± std) | params | chosen |",
            "|---|---|---|---|---|",
        ]
        for r in self.table:
            n = "-" if r["n_parameters"] is None else f"{r['n_parameters']:,}"
            lines.append(
                f"| {r['trial']} | {r['search_mse']:.4f} | {r['val_mse_mean']:.4f} ± {r['val_mse_std']:.4f} "
                f"| {n} | {'**→**' if r['chosen'] else ''} |"
            )
        return "\n".join(lines)


def top_trials(study, k: int = 3) -> list:
    """The ``k`` completed trials with the lowest validation MSE."""
    import optuna

    trials = [t for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
              if t.value is not None and math.isfinite(t.value)]
    return sorted(trials, key=lambda t: t.value)[:k]


def rerun_top(study, problem: TuningProblem, k: int = 3, seeds: Sequence[int] = (0, 1, 2), train=None,
              layout: str | None = None, shuffle_seed: int | None = None, store: str | Path | None = None,
              before_each: Callable[[], Any] | None = None) -> Selection | None:
    """Re-run the best ``k`` trials with ``seeds`` and choose one.

    The winner has the lowest mean validation MSE, except that any
    configuration within one seed-std of it counts as tied, and among tied
    configurations the one with fewer parameters is chosen. Training uses
    ``train`` (default ``search_train_config()``), as in the search.

    ``layout`` overrides the study's layout: ``layout="shuffled"`` on a
    similarity study is the cheap shuffled-layout control (the control picks
    the best of the same ``k`` candidates on its own frames).

    With ``store`` (a folder) every (trial, seed) fit is saved as it finishes,
    so an interrupted re-run resumes, and processes sharing the folder split
    the fits; the call then returns None while fits held by another process
    are unfinished. ``before_each(seconds)`` is called before every fit with
    a guess of its duration (e.g. to stop when it would not finish in time).
    """
    name = study.user_attrs["model"]
    layout = layout or study.user_attrs.get("layout", "similarity")
    if shuffle_seed is None:
        shuffle_seed = study.user_attrs.get("shuffle_seed", 1)
    space = _space(name)
    if train is None and space.neural:
        train = search_train_config()
    trials = top_trials(study, k)
    if not trials:
        raise ValueError(f"study {study.study_name!r} has no completed trial")

    def fit(trial, seed) -> dict:
        if before_each is not None:  # gets the trial's own search time as a guess of this fit's time
            before_each(float(trial.user_attrs.get("fit_seconds") or 0.0))
        return evaluate_config(name, trial.params, problem, layout, shuffle_seed, train, seed)

    if store is None:
        runs_by_trial = {t.number: [fit(t, s) for s in seeds] for t in trials}
    else:
        runs_by_trial = _stored_reruns(study, trials, seeds, layout, shuffle_seed, train, Path(store), fit)
        if runs_by_trial is None:
            return None

    table = []
    for trial in trials:
        runs = runs_by_trial[trial.number]
        scores = [r["val_mse"] for r in runs]
        table.append({
            "trial": trial.number,
            "search_mse": float(trial.value),
            "val_mse_mean": float(np.mean(scores)),
            "val_mse_std": float(np.std(scores)),
            "n_parameters": runs[0]["n_parameters"],
            "params": dict(trial.params),
            "chosen": False,
        })
    best = min(table, key=lambda r: r["val_mse_mean"])
    tied = [r for r in table if r["val_mse_mean"] <= best["val_mse_mean"] + best["val_mse_std"]]
    chosen = min(tied, key=lambda r: (r["n_parameters"] if r["n_parameters"] is not None else math.inf,
                                      r["val_mse_mean"]))
    chosen["chosen"] = True
    return Selection(name, layout, dict(chosen["params"]), table, tuple(seeds), shuffle_seed)


def _stored_reruns(study, trials, seeds, layout, shuffle_seed, train, store: Path, fit) -> dict | None:
    """The re-run fits, from ``store/reruns.jsonl`` where saved; runs and saves the missing ones it can claim."""
    store.mkdir(parents=True, exist_ok=True)
    path, claims = store / "reruns.jsonl", Claims(store / "claims")
    setup = hashlib.sha1(repr((layout, shuffle_seed, train)).encode()).hexdigest()[:10]

    def key(trial, seed) -> str:
        return f"{study.study_name}|{trial.number}|{seed}|{setup}"

    def saved() -> dict:
        if not path.exists():
            return {}
        out = {}
        for line in path.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                out[item["key"]] = item["result"]
        return out

    results = saved()
    for trial in trials:
        for seed in seeds:
            k = key(trial, seed)
            if k in results or not claims.claim(k):
                continue
            try:
                results = saved()
                if k in results:
                    continue
                result = fit(trial, seed)
                with locked(path):
                    with open(path, "a") as f:
                        f.write(json.dumps({"key": k, "result": result}, default=float) + "\n")
                results[k] = result
            finally:
                claims.release(k)
    results = saved()
    if any(key(t, s) not in results for t in trials for s in seeds):
        return None
    return {t.number: [results[key(t, s)] for s in seeds] for t in trials}


def run_final(
    selections: Sequence[Selection],
    problem: TuningProblem,
    seeds: Sequence[int] = range(5),
    train=None,
    parts: Sequence[str] = ("val", "test"),
    return_predictions: bool = False,
):
    """Train every chosen configuration with ``seeds`` and score ``parts``.

    This is the only step that reads ``test``; run it once. Neural models
    train with ``train`` (default ``TrainConfig()``: 100 epochs, patience
    10) using the tuned learning rate and weight decay. Rows are those of
    ``run_benchmark`` with ``layout`` added; shuffled-layout models are
    named ``<model>+shuffled``.
    """
    rows, predictions = [], {}
    for sel in selections:
        space = _space(sel.model)
        data = problem.data(sel.params if space.image else {}, sel.layout, sel.shuffle_seed)
        model = space.build(sel.params, train)
        out = run_benchmark({sel.label: model}, data, seeds=seeds, parts=parts, return_predictions=return_predictions)
        if return_predictions:
            out, preds = out
            predictions.update(preds)
        rows += [{**r, "layout": sel.layout} for r in out]
    return (rows, predictions) if return_predictions else rows


def encoder_params(selection: Selection | Mapping[str, Any]) -> dict:
    """The ``enc.*`` part of a selection or parameter dict, for ``tune(..., fixed=...)``."""
    params = selection.params if isinstance(selection, Selection) else selection
    return {k: v for k, v in params.items() if k.startswith("enc.")}


def reuse(selection: Selection, model: str) -> Selection:
    """``selection``'s parameters for another model with the same search space.

    For controls that share an architecture: ``reuse(itransformer_sel,
    "itransformer_id")`` and ``reuse(simvp_sel, "tau")``. Say so when
    reporting; they were not tuned on their own.
    """
    _space(model)
    if not any({selection.model, model} <= pair for pair in REUSABLE):
        raise ValueError(f"{model} is not a control of {selection.model}; choose from {REUSABLE}")
    return replace(selection, model=model, table=[])


#: Models that share an architecture and search space, so a control may reuse the other's choice.
REUSABLE = ({"simvp", "tau"}, {"itransformer", "itransformer_id"})


def save_selections(path: str | Path, selections: Sequence[Selection]) -> None:
    """Write the chosen configurations to JSON (for the final run in another session)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps([asdict(s) for s in selections], indent=1))
    os.replace(tmp, path)


def load_selections(path: str | Path) -> list[Selection]:
    items = json.loads(Path(path).read_text())
    return [Selection(**{**s, "seeds": tuple(s.get("seeds", ()))}) for s in items]


def trials_table(study) -> list[dict]:
    """Every trial of a study as rows (number, state, value, params, user attributes)."""
    return [
        {"trial": t.number, "state": t.state.name, "val_mse": t.value, **t.params, **t.user_attrs}
        for t in study.get_trials(deepcopy=False)
    ]


__all__ = [
    "BASELINE_MODELS",
    "CHANNEL_SETS",
    "IMAGE_MODELS",
    "LAG_SETS",
    "LAYOUTS",
    "REUSABLE",
    "SEARCH_SPACES",
    "SPLATS",
    "ModelSpace",
    "Selection",
    "TuningProblem",
    "build_model",
    "encoder_params",
    "reuse",
    "candidate_resolutions",
    "encoder_config",
    "evaluate_config",
    "load_selections",
    "rerun_top",
    "open_storage",
    "study_progress",
    "trial_seconds",
    "run_final",
    "save_selections",
    "search_train_config",
    "top_trials",
    "trials_table",
    "tune",
]

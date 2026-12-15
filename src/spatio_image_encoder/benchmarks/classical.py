"""Non-neural baselines: seasonal naive, ridge and LightGBM on lag features."""

from __future__ import annotations

import inspect
from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import Ridge

from .base import Forecaster
from .data import BenchmarkData

DEFAULT_EXOG_LAGS = (0, 1, 2, 3, 6, 12, 24, 48)


def lag_features(
    data: BenchmarkData,
    part: str,
    exog_lags: Sequence[int] | None = DEFAULT_EXOG_LAGS,
    exog_window_mean: bool = True,
    use_exog: bool = True,
) -> np.ndarray:
    """Flat feature matrix for tabular models, (n_windows, n_features).

    Features, all observed at or before t:

    * every target lag 0 .. lookback - 1, plus the window mean and std;
    * if ``use_exog``: each exogenous variable at ``exog_lags`` (lags at or
      beyond the lookback are skipped), plus its window mean.
    """
    x_win, y_win = data.windows(part)  # (n, L, N), (n, L, k); last row is t
    n, lookback = y_win.shape[:2]
    feats = [
        y_win[:, ::-1, :].reshape(n, -1),  # lag 0 first
        y_win.mean(axis=1),
        y_win.std(axis=1),
    ]
    if use_exog:
        lags = sorted({lag for lag in (exog_lags or ()) if 0 <= lag < lookback})
        if lags:
            feats.append(x_win[:, [lookback - 1 - lag for lag in lags], :].reshape(n, -1))
        if exog_window_mean:
            feats.append(x_win.mean(axis=1))
    return np.concatenate(feats, axis=1).astype(np.float32)


class SeasonalNaive(Forecaster):
    """Repeat the value one season before each target (``season=1``: last value).

    Reads the scaled target series directly, so the season may be longer
    than the lookback; only values at or before t are used.
    """

    uses_exog = False

    def __init__(self, season: int = 1, seed: int = 0) -> None:
        super().__init__(seed)
        if season < 1:
            raise ValueError("season must be positive")
        self.season = season

    def fit(self, data: BenchmarkData) -> SeasonalNaive:
        return self

    def predict(self, data: BenchmarkData, part: str) -> np.ndarray:
        h = np.asarray(data.horizons)
        back = self.season * np.ceil(h / self.season).astype(np.int64)
        idx = data.ends[part][:, None] + h[None, :] - back[None, :]
        if idx.size and idx.min() < 0:
            raise ValueError("season reaches before the start of the series for the first windows")
        return data.y[idx].astype(np.float64)


class LagRidge(Forecaster):
    """Ridge regression on lag features.

    ``alpha`` is chosen per horizon and target on the validation windows from
    ``alphas``; the model is fitted on train only, like the early-stopped
    networks.
    """

    def __init__(
        self,
        alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
        exog_lags: Sequence[int] | None = DEFAULT_EXOG_LAGS,
        use_exog: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(seed)
        self.alphas = tuple(alphas)
        self.exog_lags = exog_lags
        self.uses_exog = use_exog
        self.model_: Ridge | None = None
        self.alpha_: np.ndarray | None = None

    def _features(self, data: BenchmarkData, part: str) -> np.ndarray:
        return lag_features(data, part, self.exog_lags, use_exog=self.uses_exog)

    def fit(self, data: BenchmarkData) -> LagRidge:
        x_tr = self._features(data, "train")
        y_tr = data.targets("train").reshape(len(x_tr), -1)
        x_va = self._features(data, "val")
        y_va = data.targets("val").reshape(len(x_va), -1)
        # One alpha per output (horizon x target): short horizons usually
        # want the exogenous lags shrunk much harder than long ones.
        scores = np.empty((len(self.alphas), y_tr.shape[1]))
        for a, alpha in enumerate(self.alphas):
            model = Ridge(alpha=alpha).fit(x_tr, y_tr)
            pred = model.predict(x_va).reshape(len(x_va), -1)
            scores[a] = np.mean((pred - y_va) ** 2, axis=0) if len(x_va) else 0.0
        self.alpha_ = np.asarray(self.alphas)[scores.argmin(axis=0)]
        self.model_ = Ridge(alpha=self.alpha_).fit(x_tr, y_tr)
        return self

    def predict(self, data: BenchmarkData, part: str) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        x = self._features(data, part)
        return self.model_.predict(x).reshape(len(x), data.n_horizons, data.n_targets)


class LagLightGBM(Forecaster):
    """LightGBM on lag features, one direct model per horizon and target.

    Each model stops early on the validation windows. ``params`` override
    the LightGBM defaults below.
    """

    DEFAULT_PARAMS = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 1.0,
        "verbose": -1,
    }

    def __init__(
        self,
        params: dict | None = None,
        early_stopping_rounds: int = 100,
        exog_lags: Sequence[int] | None = DEFAULT_EXOG_LAGS,
        use_exog: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(seed)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.early_stopping_rounds = early_stopping_rounds
        self.exog_lags = exog_lags
        self.uses_exog = use_exog
        self.models_: list | None = None

    def _features(self, data: BenchmarkData, part: str) -> np.ndarray:
        return lag_features(data, part, self.exog_lags, use_exog=self.uses_exog)

    def fit(self, data: BenchmarkData) -> LagLightGBM:
        try:
            import lightgbm as lgb
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImportError("LagLightGBM needs lightgbm: pip install 'spatio-image-encoder[benchmarks]'") from err
        x_tr = self._features(data, "train")
        y_tr = data.targets("train").reshape(len(x_tr), -1)
        x_va = self._features(data, "val")
        y_va = data.targets("val").reshape(len(x_va), -1)
        new_eval_api = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters  # lightgbm >= 4.7
        self.models_ = []
        for j in range(y_tr.shape[1]):
            model = lgb.LGBMRegressor(random_state=self.seed, **self.params)
            target, val_target = np.ascontiguousarray(y_tr[:, j]), np.ascontiguousarray(y_va[:, j])
            if len(x_va):
                evals = (
                    {"eval_X": (x_va,), "eval_y": (val_target,)}
                    if new_eval_api
                    else {"eval_set": [(x_va, val_target)]}
                )
                stop = lgb.early_stopping(self.early_stopping_rounds, verbose=False)
                model.fit(x_tr, target, callbacks=[stop], **evals)
            else:
                model.fit(x_tr, target)
            self.models_.append(model)
        return self

    def predict(self, data: BenchmarkData, part: str) -> np.ndarray:
        if self.models_ is None:
            raise RuntimeError("call fit() first")
        x = self._features(data, part)
        out = np.stack([m.predict(x) for m in self.models_], axis=1)
        return out.reshape(len(x), data.n_horizons, data.n_targets)

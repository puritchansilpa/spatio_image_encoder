"""Benchmark inputs that line up exactly with the image model's windows.

Every baseline is fitted and scored on the same anchor times t as the image
model (``prepared.windows[part].ends``), with the same target scaling and the
same exogenous values (``prepared.x_scaled``, the numbers the ``value``
channel draws). Only the input format differs: a (lookback, n_variables)
matrix instead of frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..pipeline import PreparedData
from ..windows import PARTS, ChronologicalSplit


@dataclass
class BenchmarkData:
    """Column-format view of a ``PreparedData``.

    Attributes:
        x: Scaled exogenous variables, (time, n_exog).
        y: Scaled target, (time, n_targets).
        ends: Anchor times t per split part, identical to the image windows.
        lookback: Rows of history each sample sees, t - lookback + 1 .. t.
        horizons: Steps ahead of t to predict.
        split: The chronological split.
        target_mean, target_std: Training statistics of the target.
        frames: The image model's encoded frames, (time, channels, H, W), or
            None. Shared with ``PreparedData``, not copied.
        static: Static channels, (n_static, H, W), or None.
        frame_offsets: Rows of each sample's frames relative to t, oldest
            first (``spec.frame_indices(0)``).
    """

    x: np.ndarray
    y: np.ndarray
    ends: dict[str, np.ndarray]
    lookback: int
    horizons: tuple[int, ...]
    split: ChronologicalSplit
    target_mean: np.ndarray
    target_std: np.ndarray
    frames: np.ndarray | None = None
    static: np.ndarray | None = None
    frame_offsets: np.ndarray | None = None

    @property
    def n_exog(self) -> int:
        return self.x.shape[1]

    @property
    def n_targets(self) -> int:
        return self.y.shape[1]

    @property
    def n_horizons(self) -> int:
        return len(self.horizons)

    def history_index(self, part: str) -> np.ndarray:
        """Row indices of each sample's history, (n_windows, lookback), oldest first."""
        ends = self.ends[part]
        return ends[:, None] - self.lookback + 1 + np.arange(self.lookback)[None, :]

    def target_index(self, part: str) -> np.ndarray:
        """Row indices of each sample's targets, (n_windows, n_horizons)."""
        return self.ends[part][:, None] + np.asarray(self.horizons)[None, :]

    def windows(self, part: str) -> tuple[np.ndarray, np.ndarray]:
        """Materialised inputs: x (n, lookback, n_exog) and y history (n, lookback, n_targets)."""
        idx = self.history_index(part)
        return self.x[idx], self.y[idx]

    def targets(self, part: str) -> np.ndarray:
        """Scaled targets, (n_windows, n_horizons, n_targets)."""
        return self.y[self.target_index(part)]

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Undo the target scaling; the last axis must be n_targets."""
        return np.asarray(y_scaled) * self.target_std + self.target_mean


def make_benchmark_data(prepared: PreparedData, lookback: int | None = None) -> BenchmarkData:
    """Build baseline inputs on the same windows as ``prepared``.

    Args:
        prepared: Output of ``prepare_data``.
        lookback: History length for the baselines. Defaults to the target
            history of the image model (``spec.history_len``), which is also
            the span its frames cover. It may not reach before the earliest
            shared anchor; to give baselines a longer history, raise
            ``WindowSpec.target_history`` so every model shares the anchors.
    """
    spec = prepared.spec
    lookback = spec.history_len if lookback is None else int(lookback)
    if lookback < 1:
        raise ValueError("lookback must be positive")
    ends = {part: np.asarray(prepared.windows[part].ends, dtype=np.int64) for part in PARTS}
    earliest = min((e.min() for e in ends.values() if e.size), default=lookback - 1)
    if earliest < lookback - 1:
        raise ValueError(
            f"lookback {lookback} reaches before row 0 for the first window (t = {earliest}). "
            "Set WindowSpec.target_history to at least the lookback so all models share the same windows."
        )
    data = BenchmarkData(
        x=np.asarray(prepared.x_scaled, dtype=np.float32),
        y=np.asarray(prepared.y_scaled, dtype=np.float32),
        ends=ends,
        lookback=lookback,
        horizons=tuple(spec.horizons),
        split=prepared.split,
        target_mean=np.asarray(prepared.target_mean),
        target_std=np.asarray(prepared.target_std),
        frames=prepared.frames,
        static=prepared.static,
        frame_offsets=np.asarray(spec.frame_indices(0), dtype=np.int64),
    )
    for part in PARTS:
        if ends[part].size and not np.isfinite(data.y[data.history_index(part)]).all():
            raise ValueError(
                f"target history has missing values in some {part} windows at lookback {lookback}; "
                "set WindowSpec.target_history to the lookback so those windows are dropped for every model"
            )
    return data


def similarity_graph(data: BenchmarkData, k: int = 20) -> np.ndarray:
    """Fixed variable graph from training correlations, for graph baselines.

    Nodes are the exogenous variables followed by the targets (the order the
    graph models use). Each node keeps edges to its ``k`` most strongly
    correlated other nodes, weighted by absolute Pearson correlation over the
    training rows. This is the same information the layout is built from,
    without pixels.

    Returns:
        Adjacency, (n_exog + n_targets, n_exog + n_targets), float32, zero
        diagonal, not symmetrised (row i lists i's neighbours).
    """
    train = slice(0, data.split.train_end)
    series = np.concatenate([data.x[train], data.y[train]], axis=1).astype(np.float64)
    series = series[np.isfinite(series).all(axis=1)]
    n = series.shape[1]
    std = series.std(axis=0)
    centred = (series - series.mean(axis=0)) / np.where(std > 0, std, 1.0)
    corr = np.abs(centred.T @ centred) / max(series.shape[0], 1)
    corr[:, std == 0] = 0.0
    np.fill_diagonal(corr, 0.0)
    k = min(k, n - 1)
    adjacency = np.zeros_like(corr)
    if k > 0:
        top = np.argpartition(-corr, k - 1, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        adjacency[rows, top] = corr[rows, top]
    return adjacency.astype(np.float32)

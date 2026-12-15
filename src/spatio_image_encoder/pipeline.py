"""End-to-end preparation: split, fit on train, encode, window."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .encoder import SpatialTimeSeriesEncoder
from .windows import PARTS, ChronologicalSplit, FrameWindows, WindowSpec, window_ends


class TargetLeakageError(ValueError):
    """The target can be read off the exogenous variables at the same timestep."""


@dataclass
class PreparedData:
    """Everything a training script needs, fitted on training rows only.

    Attributes:
        encoder: The fitted encoder.
        frames: Encoded frames for the whole series, (time, channels, H, W).
        static: Static channels, (n_static, H, W).
        x_scaled: Exogenous values as the ``value`` channel sees them, before
            rendering, (time, n_variables). For baselines that take columns.
        y_scaled: Target scaled with training mean and std, (time, n_targets).
        target_mean, target_std: Training statistics for undoing the scaling.
        split: The chronological split.
        spec: The window shape.
        windows: ``FrameWindows`` for ``train``, ``val`` and ``test``.
    """

    encoder: SpatialTimeSeriesEncoder
    frames: np.ndarray
    static: np.ndarray
    x_scaled: np.ndarray
    y_scaled: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    split: ChronologicalSplit
    spec: WindowSpec
    windows: dict[str, FrameWindows]

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Undo the target scaling; the last axis must be n_targets."""
        return np.asarray(y_scaled) * self.target_std + self.target_mean


def prepare_data(
    x_exog: np.ndarray,
    y: np.ndarray,
    encoder: SpatialTimeSeriesEncoder,
    spec: WindowSpec,
    split: ChronologicalSplit,
    coordinates: np.ndarray | None = None,
    check_leakage: bool = True,
) -> PreparedData:
    """Split chronologically, fit on train only, encode and window.

    Args:
        x_exog: Exogenous variables only, (time, n_variables). The target and
            any column it is computed from must not be in here; its history
            is a separate input (``y_hist``).
        y: Target, (time,) or (time, n_targets).
        encoder: An unfitted encoder; it is fitted in place.
        spec: Window shape.
        split: Chronological split over the rows.
        coordinates: Variable positions for layout method ``given``.
        check_leakage: Raise ``TargetLeakageError`` if the training target is
            (almost) a linear function of the same-timestep exogenous
            variables, as when predicting total farm power from the turbine
            power columns.
    """
    x = np.asarray(x_exog, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] != split.n:
        raise ValueError("x_exog and y must be 2D with split.n rows each")

    train = slice(0, split.train_end)
    if check_leakage:
        check_target_not_in_exog(x[train], y[train])

    encoder.fit(x[train], y[train], coordinates=coordinates)
    frames = encoder.transform(x)

    target_mean = np.nanmean(y[train], axis=0)
    target_std = np.nanstd(y[train], axis=0)
    target_std = np.where(target_std > 0, target_std, 1.0)
    y_scaled = (y - target_mean) / target_std

    valid = np.isfinite(y_scaled).all(axis=1)
    windows = {
        part: FrameWindows(frames, y_scaled, window_ends(split, part, spec, encoder.warmup, valid), spec)
        for part in PARTS
    }
    return PreparedData(
        encoder=encoder,
        frames=frames,
        static=encoder.static_channels(),
        x_scaled=encoder.scale(x).astype(np.float32),
        y_scaled=y_scaled,
        target_mean=target_mean,
        target_std=target_std,
        split=split,
        spec=spec,
        windows=windows,
    )


def reencode(prepared: PreparedData, encoder: SpatialTimeSeriesEncoder, x_exog: np.ndarray) -> PreparedData:
    """The same data and windows, with frames from another fitted encoder.

    For layout controls: the split, target scaling, anchors and exogenous
    values stay identical, only the frames change.
    """
    frames = encoder.transform(np.asarray(x_exog, dtype=np.float64))
    if frames.shape[0] != prepared.frames.shape[0]:
        raise ValueError("x_exog must be the series prepared was built from")
    windows = {part: FrameWindows(frames, prepared.y_scaled, w.ends, prepared.spec) for part, w in prepared.windows.items()}
    return replace(prepared, encoder=encoder, frames=frames, static=encoder.static_channels(), windows=windows)


def shuffled_layout(prepared: PreparedData, x_exog: np.ndarray, seed: int = 1) -> PreparedData:
    """``prepared`` with the shuffled-layout control: same pixels, variables placed at random."""
    return reencode(prepared, prepared.encoder.with_shuffled_layout(seed), x_exog)


def check_target_not_in_exog(x_train: np.ndarray, y_train: np.ndarray, r2_threshold: float = 0.999) -> None:
    """Raise if any target column is explained by the exogenous columns at the same step.

    Checks each target with an ordinary least-squares fit on the training
    rows (with intercept). A near-perfect fit means the image already contains
    the target, so the exogenous-versus-endogenous comparison is invalid.
    """
    ok = np.isfinite(x_train).all(axis=1) & np.isfinite(y_train).all(axis=1)
    x, y = x_train[ok], y_train[ok]
    if x.shape[0] <= x.shape[1] + 1:
        return  # too few complete rows to judge
    design = np.column_stack([x, np.ones(x.shape[0])])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    total = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - (resid**2).sum(axis=0) / np.where(total > 0, total, 1.0)
    leaking = np.flatnonzero(r2 >= r2_threshold)
    if leaking.size:
        raise TargetLeakageError(
            f"target column(s) {leaking.tolist()} are a linear function of the exogenous variables "
            f"(training R^2 = {np.round(r2[leaking], 5).tolist()}). Remove the columns the target is "
            "built from, or pass check_leakage=False if this is intended."
        )

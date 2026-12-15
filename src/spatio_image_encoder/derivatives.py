"""Causal Savitzky-Golay derivatives.

``scipy.signal.savgol_filter`` fits each polynomial on a window centred on the
current sample, so the value at time t uses t+1, ..., t+window//2. That leaks
the future into velocity and acceleration. Here the polynomial is fitted on
the trailing window ``x[t - window + 1 : t + 1]`` and evaluated at its last
point, so the output at t uses only samples up to t.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs


def causal_savgol(
    x: np.ndarray,
    window: int,
    polyorder: int,
    deriv: int,
    delta: float = 1.0,
) -> np.ndarray:
    """Derivative of a trailing-window polynomial fit, evaluated at each step.

    Args:
        x: Array of shape (time, n_variables) or (time,).
        window: Number of samples in each fit, including the current one.
        polyorder: Polynomial order, less than ``window``.
        deriv: Derivative order (0 smooths, 1 is velocity, 2 acceleration).
        delta: Spacing between samples.

    Returns:
        Array of the same shape as ``x``. The first ``window - 1`` rows are
        NaN because a full window of history does not exist yet.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"x must be 1D or 2D, got shape {x.shape}")
    if not 0 <= polyorder < window:
        raise ValueError("need 0 <= polyorder < window")
    if deriv > polyorder:
        raise ValueError("deriv must not exceed polyorder")

    out = np.full_like(x, np.nan)
    if x.shape[0] >= window:
        coeffs = savgol_coeffs(window, polyorder, deriv=deriv, delta=delta, pos=window - 1, use="dot")
        windows = sliding_window_view(x, window, axis=0)  # (time - window + 1, n_variables, window)
        out[window - 1 :] = windows @ coeffs
    return out[:, 0] if squeeze else out


def causal_forward_fill(x: np.ndarray, fill_value: float | np.ndarray = 0.0) -> np.ndarray:
    """Replace each NaN with the last observed value in its column.

    Values before the first observation are set to ``fill_value``. Only past
    values are used, so the result at t never depends on later rows.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {x.shape}")
    missing = np.isnan(x)
    if not missing.any():
        return x.copy()
    rows = np.where(~missing, np.arange(x.shape[0])[:, None], -1)
    np.maximum.accumulate(rows, axis=0, out=rows)
    filled = x[np.clip(rows, 0, None), np.arange(x.shape[1])]
    never_seen = rows < 0
    if never_seen.any():
        fill = np.broadcast_to(np.asarray(fill_value, dtype=np.float64), (x.shape[1],))
        filled[never_seen] = np.broadcast_to(fill, x.shape)[never_seen]
    return filled

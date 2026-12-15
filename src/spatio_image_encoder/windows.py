"""Chronological splits and forecasting windows.

A sample is anchored at time t, the last observed step:

* frames: encoded exogenous frames at t - span, ..., t (``seq_len`` frames,
  ``frame_skip`` apart), where span = (seq_len - 1) * frame_skip;
* y_hist: the target's own history at t - history_len + 1, ..., t;
* target: the target at t + h for each h in ``horizons``.

A window belongs to the split part that holds both t and t + max(horizons),
so no training sample sees a validation or test target. Inputs may reach back
into earlier parts: those values were observed before t, and every fitted
quantity comes from training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class WindowSpec:
    """Shape of each forecasting sample.

    Attributes:
        seq_len: Number of frames per sample.
        frame_skip: Steps between consecutive frames.
        horizons: Steps ahead of t to predict, predicted jointly. The
            default (1, 6, 24) is the project standard (10 min, 1 h and 4 h
            for 10-minute data); use tuple(range(1, 25)) for a full path.
        target_history: Length of the target-history input. Defaults to the
            span the frames cover, (seq_len - 1) * frame_skip + 1.
    """

    seq_len: int = 12
    frame_skip: int = 1
    horizons: tuple[int, ...] = (1, 6, 24)
    target_history: int | None = None

    def __post_init__(self) -> None:
        if self.seq_len < 1 or self.frame_skip < 1:
            raise ValueError("seq_len and frame_skip must be positive")
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("horizons must be positive step counts")
        if self.target_history is not None and self.target_history < 1:
            raise ValueError("target_history must be positive")

    @property
    def span(self) -> int:
        return (self.seq_len - 1) * self.frame_skip

    @property
    def history_len(self) -> int:
        return self.target_history if self.target_history is not None else self.span + 1

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)

    def frame_indices(self, t: int) -> np.ndarray:
        return t - self.span + np.arange(self.seq_len) * self.frame_skip

    def history_indices(self, t: int) -> np.ndarray:
        return np.arange(t - self.history_len + 1, t + 1)

    def target_indices(self, t: int) -> np.ndarray:
        return t + np.asarray(self.horizons)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Contiguous train, validation and test ranges over ``n`` rows."""

    n: int
    train_end: int
    val_end: int

    def __post_init__(self) -> None:
        if not 0 < self.train_end <= self.val_end <= self.n:
            raise ValueError("need 0 < train_end <= val_end <= n")

    @classmethod
    def from_ratios(cls, n: int, train: float = 0.7, val: float = 0.15) -> ChronologicalSplit:
        if not 0 < train < 1 or not 0 <= val < 1 or train + val > 1:
            raise ValueError("ratios must be in (0, 1) and sum to at most 1")
        train_end = int(n * train)
        return cls(n=n, train_end=train_end, val_end=train_end + int(n * val))

    def bounds(self, part: str) -> tuple[int, int]:
        if part == "train":
            return 0, self.train_end
        if part == "val":
            return self.train_end, self.val_end
        if part == "test":
            return self.val_end, self.n
        raise ValueError(f"unknown part {part!r}; choose from {PARTS}")


def window_ends(
    split: ChronologicalSplit,
    part: str,
    spec: WindowSpec,
    warmup: int = 0,
    valid_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Anchor times t of every complete window in one split part.

    Args:
        split: The chronological split.
        part: ``train``, ``val`` or ``test``.
        spec: Window shape.
        warmup: Leading rows of the series whose frames are undefined (for
            example the derivative window), never used as inputs.
        valid_rows: Optional boolean mask over rows; windows whose target or
            target history touches an invalid row (such as a missing target)
            are dropped.
    """
    start, end = split.bounds(part)
    first = max(start, warmup + spec.span, spec.history_len - 1)
    ends = np.arange(first, end - spec.max_horizon)
    if valid_rows is not None and ends.size:
        valid_rows = np.asarray(valid_rows, dtype=bool)
        hist = ends[:, None] - np.arange(spec.history_len)[None, :]
        targ = ends[:, None] + np.asarray(spec.horizons)[None, :]
        keep = valid_rows[hist].all(axis=1) & valid_rows[targ].all(axis=1)
        ends = ends[keep]
    return ends


class FrameWindows:
    """Indexable forecasting samples over pre-encoded frames.

    ``windows[i]`` returns a dict of NumPy arrays:

    * ``frames``: (seq_len, channels, height, width)
    * ``y_hist``: (history_len, n_targets), scaled target history
    * ``target``: (n_horizons, n_targets), scaled future target
    * ``t``: the anchor index, for aligning predictions with timestamps

    Frames are sliced on access, so memory holds one copy of the series.
    """

    def __init__(self, frames: np.ndarray, y_scaled: np.ndarray, ends: np.ndarray, spec: WindowSpec) -> None:
        if frames.shape[0] != y_scaled.shape[0]:
            raise ValueError("frames and y_scaled must have the same number of rows")
        self.frames = frames
        self.y_scaled = y_scaled
        self.ends = np.asarray(ends, dtype=np.int64)
        self.spec = spec

    def __len__(self) -> int:
        return self.ends.size

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        t = int(self.ends[i])
        spec = self.spec
        return {
            "frames": self.frames[spec.frame_indices(t)],
            "y_hist": self.y_scaled[spec.history_indices(t)],
            "target": self.y_scaled[spec.target_indices(t)],
            "t": np.int64(t),
        }

    def targets(self) -> np.ndarray:
        """All targets at once, shape (n_windows, n_horizons, n_targets)."""
        idx = self.ends[:, None] + np.asarray(self.spec.horizons)[None, :]
        return self.y_scaled[idx]

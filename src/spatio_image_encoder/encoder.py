"""Turn a multivariate time series into a sequence of multichannel images."""

from __future__ import annotations

import copy

import numpy as np

from .config import EncoderConfig
from .derivatives import causal_forward_fill, causal_savgol
from .layout import Layout, fit_layout
from .render import Raster, build_raster, coordinate_channels

_DERIVATIVE_ORDER = {"velocity": 1, "acceleration": 2}


class SpatialTimeSeriesEncoder:
    """Encodes each timestep of the exogenous variables as one image.

    Fit on training rows only. ``fit`` learns, from training data alone, the
    per-variable scaling, the layout, the derivative scales and any static
    attributes. ``transform`` then maps any rows to frames using only those
    fitted values and past samples, so a frame at time t never depends on
    data after t.

    Frames are float32 with shape (time, channels, height, width), in the
    channel order of ``config.channels.dynamic``. Static channels (occupancy
    mask, coordinates, per-variable attributes) are the same for every frame
    and come from ``static_channels``.

    Example:
        >>> enc = SpatialTimeSeriesEncoder(EncoderConfig()).fit(x[:train_end], y[:train_end])
        >>> frames = enc.transform(x)            # (time, 3, 32, 32)
        >>> static = enc.static_channels()       # (3, 32, 32)
    """

    def __init__(self, config: EncoderConfig | None = None) -> None:
        self.config = config or EncoderConfig()
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.layout_: Layout | None = None
        self.raster_: Raster | None = None
        self.radii_: np.ndarray | None = None
        self.derivative_scale_: dict[str, np.ndarray] = {}
        self.static_values_: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray | None = None,
        coordinates: np.ndarray | None = None,
    ) -> SpatialTimeSeriesEncoder:
        """Learn the encoding from training rows.

        Args:
            x_train: Exogenous variables, shape (time, n_variables). NaN marks
                missing values.
            y_train: Target over the same rows, shape (time,) or (time,
                n_targets). Needed only for ``target_corr`` or the
                ``cross_correlation`` size strategy.
            coordinates: Variable positions for layout method ``given``.
        """
        cfg = self.config
        x = _as_2d(x_train, "x_train")
        y = None if y_train is None else _as_2d(y_train, "y_train")
        if y is not None and y.shape[0] != x.shape[0]:
            raise ValueError("x_train and y_train must have the same number of rows")
        if x.shape[0] <= cfg.channels.warmup + 1:
            raise ValueError("not enough training rows for the derivative window")

        self.mean_ = np.nanmean(x, axis=0)
        self.std_ = np.nanstd(x, axis=0)
        bad = np.flatnonzero(~np.isfinite(self.std_) | (self.std_ == 0))
        if bad.size:
            raise ValueError(f"columns {bad.tolist()} are constant or empty in the training rows; drop them first")
        z = causal_forward_fill(self._standardize(x), 0.0)

        render_cfg = cfg.render
        self.layout_ = fit_layout(
            z,
            cfg.layout,
            render_cfg.resolution,
            margin=render_cfg.effective_margin(),
            coordinates=coordinates,
        )
        self.radii_ = self._fit_radii(x, z, y) if render_cfg.splat == "disk" else None
        self.raster_ = build_raster(self.layout_, render_cfg, self.radii_)

        self.derivative_scale_ = {}
        for name, order in _DERIVATIVE_ORDER.items():
            if name in cfg.channels.dynamic:
                d = causal_savgol(z, cfg.channels.sg_window, cfg.channels.sg_polyorder, order)
                scale = np.nanstd(d, axis=0)
                self.derivative_scale_[name] = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)

        self.static_values_ = {}
        if "variance" in cfg.channels.static:
            log_var = np.log(self.std_**2)
            spread = log_var.std()
            self.static_values_["variance"] = (log_var - log_var.mean()) / (spread if spread > 0 else 1.0)
        if "target_corr" in cfg.channels.static:
            if y is None:
                raise ValueError("static channel 'target_corr' needs y_train")
            self.static_values_["target_corr"] = _abs_corr_with_target(x, y)
        return self

    # ------------------------------------------------------------ transform

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Encode rows as frames of shape (time, channels, height, width).

        Derivatives need ``sg_window - 1`` earlier rows, so pass a contiguous
        stretch of the series that starts at least ``warmup`` rows before the
        first frame you use. Encoding the whole series at once is safe: every
        operation is causal and uses only fitted values.
        """
        self._check_fitted()
        x = _as_2d(x, "x")
        if x.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"expected {self.mean_.shape[0]} variables, got {x.shape[1]}")
        cfg = self.config.channels
        z_raw = self._standardize(x)
        missing = np.isnan(z_raw)
        z = causal_forward_fill(z_raw, 0.0)

        channels = []
        for name in cfg.dynamic:
            if name == "value":
                values = z
            elif name == "missing":
                values = missing.astype(np.float64)
            else:
                d = causal_savgol(z, cfg.sg_window, cfg.sg_polyorder, _DERIVATIVE_ORDER[name])
                values = np.nan_to_num(d / self.derivative_scale_[name], nan=0.0)
            if cfg.clip is not None and name != "missing":
                values = np.clip(values, -cfg.clip, cfg.clip)
            channels.append(self.raster_.render(values))
        return np.stack(channels, axis=1)

    def scale(self, x: np.ndarray) -> np.ndarray:
        """The values the ``value`` channel draws, before rendering, shape (time, n_variables).

        Z-scored with the training statistics, forward-filled (0 before the
        first observation) and clipped like the frames. Baselines that take
        the variables as columns use this, so they see the same numbers as
        the image.
        """
        self._check_fitted()
        x = _as_2d(x, "x")
        if x.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"expected {self.mean_.shape[0]} variables, got {x.shape[1]}")
        z = causal_forward_fill(self._standardize(x), 0.0)
        clip = self.config.channels.clip
        return np.clip(z, -clip, clip) if clip is not None else z

    def fit_transform(self, x_train: np.ndarray, y_train: np.ndarray | None = None, **kwargs) -> np.ndarray:
        return self.fit(x_train, y_train, **kwargs).transform(x_train)

    def static_channels(self) -> np.ndarray:
        """Frame-independent channels, shape (n_static, height, width)."""
        self._check_fitted()
        maps = []
        coord_x, coord_y = coordinate_channels(self.raster_.resolution)
        for name in self.config.channels.static:
            if name == "mask":
                maps.append(self.raster_.occupancy)
            elif name == "coord_x":
                maps.append(coord_x)
            elif name == "coord_y":
                maps.append(coord_y)
            else:
                maps.append(self.raster_.render_static(self.static_values_[name]))
        if not maps:
            return np.zeros((0, *self.raster_.resolution), dtype=np.float32)
        return np.stack(maps).astype(np.float32)

    def layout_quality(self, x_train: np.ndarray, metric: str = "abs_correlation", k: int = 10):
        """Score the fitted layout against the training similarity (see ``layout_quality``).

        Pass the same training rows used in ``fit``. The shuffled copy from
        ``with_shuffled_layout`` gives the random-placement reference.
        """
        from .layout_quality import layout_quality

        self._check_fitted()
        return layout_quality(self.layout_, self.scale(x_train), metric=metric, k=k)

    # ------------------------------------------------------------- controls

    def with_shuffled_layout(self, seed: int) -> SpatialTimeSeriesEncoder:
        """A copy whose variables are randomly reassigned to the same positions.

        Everything else (scaling, derivative scales, static values, radii)
        stays with its variable. Use it for the shuffled-layout control.
        """
        self._check_fitted()
        shuffled = copy.deepcopy(self)
        shuffled.layout_ = self.layout_.shuffled(seed)
        shuffled.raster_ = build_raster(shuffled.layout_, self.config.render, self.radii_)
        return shuffled

    # ------------------------------------------------------------ properties

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self.config.channels.dynamic

    @property
    def static_channel_names(self) -> tuple[str, ...]:
        return self.config.channels.static

    @property
    def warmup(self) -> int:
        """Leading rows of any transformed stretch whose derivatives are undefined."""
        return self.config.channels.warmup

    # -------------------------------------------------------------- helpers

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def _check_fitted(self) -> None:
        if self.raster_ is None:
            raise RuntimeError("call fit() before using the encoder")

    def _fit_radii(self, x: np.ndarray, z: np.ndarray, y: np.ndarray | None) -> np.ndarray:
        render_cfg = self.config.render
        strategy = render_cfg.size_strategy
        if strategy == "uniform":
            score = np.zeros(x.shape[1])
        elif strategy == "volatility":
            score = self.std_**2
        elif strategy == "cross_correlation":
            if y is None:
                raise ValueError("size strategy 'cross_correlation' needs y_train")
            score = _abs_corr_with_target(x, y)
        else:  # fft: slower dominant oscillation -> larger disk
            spectrum = np.abs(np.fft.rfft(z, axis=0))
            spectrum[0] = 0.0
            score = 1.0 / np.maximum(spectrum.argmax(axis=0), 1)
        span = score.max() - score.min()
        unit = (score - score.min()) / span if span > 0 else np.zeros_like(score)
        radii = render_cfg.min_radius + unit * (render_cfg.max_radius - render_cfg.min_radius)
        return np.rint(radii).astype(np.int64)


def _as_2d(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {a.shape}")
    return a


def _abs_corr_with_target(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Largest absolute Pearson correlation of each column with any target column."""
    best = np.zeros(x.shape[1])
    for k in range(y.shape[1]):
        target = y[:, k]
        for i in range(x.shape[1]):
            ok = np.isfinite(x[:, i]) & np.isfinite(target)
            if ok.sum() > 2 and x[ok, i].std() > 0 and target[ok].std() > 0:
                best[i] = max(best[i], abs(np.corrcoef(x[ok, i], target[ok])[0, 1]))
    return best

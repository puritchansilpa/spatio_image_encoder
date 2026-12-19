"""Configuration objects for the spatial encoder.

Every setting that changes the representation lives here, so an experiment is
fully described by one ``EncoderConfig`` (plus the data split and window spec).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

LAYOUT_METHODS = ("tsne", "umap", "kpca", "pca", "random", "grid", "given")
COLLISION_MODES = ("resolve", "allow")
SPLAT_MODES = ("point", "disk", "gaussian")
SIZE_STRATEGIES = ("uniform", "volatility", "cross_correlation", "fft")
DYNAMIC_CHANNELS = ("value", "velocity", "acceleration", "missing")
STATIC_CHANNELS = ("mask", "coord_x", "coord_y", "variance", "target_corr")


@dataclass(frozen=True)
class LayoutConfig:
    """How variables are placed on the 2D grid.

    Attributes:
        method: ``tsne``, ``umap``, ``kpca`` or ``pca`` embed the variables
            (columns) by similarity, as in DeepInsight. ``random`` places them
            uniformly at random. ``grid`` places them on a regular grid in
            column order, ignoring similarity (the "reshape the vector into
            an image" ablation). ``given`` uses coordinates supplied to
            ``fit`` (for example turbine positions).
        metric: Distance between variables for ``tsne`` and ``umap``. Any
            metric scikit-learn accepts, such as ``correlation`` or ``cosine``,
            or ``abs_correlation`` (1 - |r|), which treats a variable and its
            sign-flipped copy as identical.
        perplexity: t-SNE perplexity. Clamped below the number of variables.
        umap_n_neighbors, umap_min_dist: UMAP settings.
        kpca_kernel, kpca_gamma: Kernel PCA settings.
        rotate: Rotate the embedding so its minimum-area bounding rectangle
            is axis-aligned before scaling to the grid (DeepInsight).
        collisions: ``resolve`` gives every variable its own pixel by optimal
            assignment to the nearest free pixels. ``allow`` keeps rounded
            positions, so variables can share a pixel; shared pixels are then
            averaged, never overwritten.
        seed: Random seed for the embedding and for ``random`` layouts.
    """

    method: str = "tsne"
    metric: str = "correlation"
    perplexity: float = 30.0
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    kpca_kernel: str = "rbf"
    kpca_gamma: float | None = None
    rotate: bool = True
    collisions: str = "resolve"
    seed: int = 0

    def __post_init__(self) -> None:
        _check_choice("method", self.method, LAYOUT_METHODS)
        _check_choice("collisions", self.collisions, COLLISION_MODES)


@dataclass(frozen=True)
class RenderConfig:
    """How each variable is drawn on its pixel(s).

    Attributes:
        resolution: Grid size as (height, width).
        splat: ``point`` draws one pixel per variable. ``disk`` draws a disk
            whose radius comes from ``size_strategy``; where disks overlap the
            pixel belongs to the smallest disk (painter's rule, small on top).
            ``gaussian`` spreads each variable with a Gaussian kernel and
            shows the weighted average where kernels overlap.
        size_strategy: Disk radius per variable, used only with ``disk``.
        min_radius, max_radius: Radius range in pixels for ``disk``.
        gaussian_sigma: Kernel width in pixels for ``gaussian``.
        margin: Empty border in pixels. Defaults to ``max_radius`` for
            ``disk``, ``ceil(2 * sigma)`` for ``gaussian`` and 0 for ``point``.
    """

    resolution: tuple[int, int] = (32, 32)
    splat: str = "point"
    size_strategy: str = "uniform"
    min_radius: int = 1
    max_radius: int = 3
    gaussian_sigma: float = 1.0
    margin: int | None = None

    def __post_init__(self) -> None:
        _check_choice("splat", self.splat, SPLAT_MODES)
        _check_choice("size_strategy", self.size_strategy, SIZE_STRATEGIES)
        if len(self.resolution) != 2 or min(self.resolution) < 2:
            raise ValueError(f"resolution must be (height, width) >= 2, got {self.resolution}")
        if not 0 <= self.min_radius <= self.max_radius:
            raise ValueError("need 0 <= min_radius <= max_radius")
        if self.gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be positive")

    def effective_margin(self) -> int:
        if self.margin is not None:
            return self.margin
        if self.splat == "disk":
            return self.max_radius
        if self.splat == "gaussian":
            return math.ceil(2 * self.gaussian_sigma)
        return 0


@dataclass(frozen=True)
class ChannelConfig:
    """Which channels each frame carries.

    Dynamic channels change every timestep and are stored per frame. Static
    channels are the same for every frame (the layout is fixed), so they are
    returned once by ``SpatialTimeSeriesEncoder.static_channels`` and the model
    concatenates them.

    Attributes:
        dynamic: Any of ``value``, ``velocity``, ``acceleration``, ``missing``.
        static: Any of ``mask`` (occupancy), ``coord_x``, ``coord_y``
            (CoordConv), ``variance`` (log train variance per variable) and
            ``target_corr`` (absolute train correlation with the target).
        sg_window: Savitzky-Golay window for the causal derivatives.
        sg_polyorder: Polynomial order of the Savitzky-Golay fit.
        clip: Clip z-scored channel values to [-clip, clip]. ``None`` disables.
    """

    dynamic: tuple[str, ...] = ("value", "velocity", "acceleration")
    static: tuple[str, ...] = ("mask", "coord_x", "coord_y")
    sg_window: int = 5
    sg_polyorder: int = 2
    clip: float | None = 5.0

    def __post_init__(self) -> None:
        for name in self.dynamic:
            _check_choice("dynamic channel", name, DYNAMIC_CHANNELS)
        for name in self.static:
            _check_choice("static channel", name, STATIC_CHANNELS)
        if not self.dynamic:
            raise ValueError("at least one dynamic channel is required")
        if len(set(self.dynamic)) != len(self.dynamic) or len(set(self.static)) != len(self.static):
            raise ValueError("channel names must not repeat")
        if self.uses_derivatives:
            if self.sg_window < 2:
                raise ValueError("sg_window must be at least 2")
            if not 1 <= self.sg_polyorder < self.sg_window:
                raise ValueError("need 1 <= sg_polyorder < sg_window")
            if "acceleration" in self.dynamic and self.sg_polyorder < 2:
                raise ValueError("acceleration needs sg_polyorder >= 2")

    @property
    def uses_derivatives(self) -> bool:
        return "velocity" in self.dynamic or "acceleration" in self.dynamic

    @property
    def warmup(self) -> int:
        """Leading timesteps whose derivatives are undefined."""
        return self.sg_window - 1 if self.uses_derivatives else 0


@dataclass(frozen=True)
class EncoderConfig:
    """Full description of the representation."""

    layout: LayoutConfig = field(default_factory=LayoutConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"unknown {name} {value!r}; choose from {choices}")

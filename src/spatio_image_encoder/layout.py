"""Placing variables on a 2D grid.

The layout treats each variable (column) as a point described by its training
history, embeds those points in 2D so that similar variables land close
together (DeepInsight), rotates the cloud so its minimum-area bounding
rectangle is axis-aligned, scales it to the pixel grid and, optionally, gives
every variable its own pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError

from .config import LayoutConfig


@dataclass(frozen=True)
class Layout:
    """Fitted positions of the variables on the grid.

    Attributes:
        positions: Continuous (row, col) position of each variable in pixel
            units, shape (n_variables, 2).
        pixels: Integer (row, col) pixel of each variable, shape (n_variables, 2).
        resolution: Grid size as (height, width).
        rounding_collision_rate: Fraction of variables that shared a pixel
            with another variable after plain rounding, before any collision
            resolution. Reported so the cost of a resolution is visible.
    """

    positions: np.ndarray
    pixels: np.ndarray
    resolution: tuple[int, int]
    rounding_collision_rate: float

    @property
    def n_variables(self) -> int:
        return self.pixels.shape[0]

    def collision_report(self) -> dict[str, float]:
        """Summary of how many variables share pixels in this layout."""
        _, counts = np.unique(_pixel_ids(self.pixels, self.resolution), return_counts=True)
        return {
            "n_variables": float(self.n_variables),
            "n_pixels_used": float(counts.size),
            "occupancy": counts.size / float(np.prod(self.resolution)),
            "collision_rate": collision_rate(self.pixels, self.resolution),
            "max_variables_per_pixel": float(counts.max()),
            "rounding_collision_rate": self.rounding_collision_rate,
        }

    def shuffled(self, seed: int) -> Layout:
        """Same set of positions, randomly reassigned to variables.

        This is the shuffled-layout control: identical pixels and collision
        pattern, but which variable sits where no longer reflects similarity.
        """
        perm = np.random.default_rng(seed).permutation(self.n_variables)
        return Layout(
            positions=self.positions[perm].copy(),
            pixels=self.pixels[perm].copy(),
            resolution=self.resolution,
            rounding_collision_rate=self.rounding_collision_rate,
        )


def fit_layout(
    z_train: np.ndarray,
    config: LayoutConfig,
    resolution: tuple[int, int],
    margin: int = 0,
    coordinates: np.ndarray | None = None,
) -> Layout:
    """Fit a layout from standardized training data.

    Args:
        z_train: Standardized training data, shape (time, n_variables), no NaN.
        config: Layout settings.
        resolution: Grid size as (height, width).
        margin: Empty border in pixels.
        coordinates: Positions to use when ``config.method == "given"``,
            shape (n_variables, 2), in any units.
    """
    raw = embed_variables(z_train, config, coordinates)
    if config.method == "grid":
        raw = regular_grid(raw.shape[0], resolution)  # match the image's aspect; never rotated
    elif config.rotate:
        raw = align_to_axes(raw)
    positions = scale_to_grid(raw, resolution, margin)
    rounded = np.rint(positions).astype(np.int64)
    rounding_rate = collision_rate(rounded, resolution)
    if config.collisions == "resolve":
        pixels = assign_unique_pixels(positions, resolution, margin)
    else:
        pixels = rounded
    return Layout(positions=positions, pixels=pixels, resolution=tuple(resolution), rounding_collision_rate=rounding_rate)


def embed_variables(
    z_train: np.ndarray,
    config: LayoutConfig,
    coordinates: np.ndarray | None = None,
) -> np.ndarray:
    """2D coordinates for each variable, in arbitrary units."""
    n_variables = z_train.shape[1]
    method = config.method

    if method == "given":
        if coordinates is None:
            raise ValueError("layout method 'given' needs coordinates")
        coords = np.asarray(coordinates, dtype=np.float64)
        if coords.shape != (n_variables, 2):
            raise ValueError(f"coordinates must have shape ({n_variables}, 2), got {coords.shape}")
        return coords.copy()
    if coordinates is not None:
        raise ValueError(f"coordinates are only used with method 'given', not {method!r}")

    if method == "random":
        return np.random.default_rng(config.seed).uniform(size=(n_variables, 2))
    if method == "grid":
        return regular_grid(n_variables)

    if n_variables < 3:
        raise ValueError(f"method {method!r} needs at least 3 variables")
    features = np.ascontiguousarray(z_train.T)  # variables are the points being embedded
    metric = config.metric
    if method in ("tsne", "umap") and metric == "abs_correlation":
        features = abs_correlation_distance(features)
        metric = "precomputed"

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(config.perplexity, (n_variables - 1) / 3.0)
        mapper = TSNE(
            n_components=2,
            perplexity=max(perplexity, 1.0),
            metric=metric,
            init="random" if metric == "precomputed" else "pca",
            learning_rate="auto",
            random_state=config.seed,
        )
    elif method == "umap":
        try:
            import umap
        except ImportError as err:
            raise ImportError("layout method 'umap' needs umap-learn: pip install umap-learn") from err
        mapper = umap.UMAP(
            n_components=2,
            n_neighbors=min(config.umap_n_neighbors, n_variables - 1),
            min_dist=config.umap_min_dist,
            metric=metric,
            random_state=config.seed,
        )
    elif method == "kpca":
        from sklearn.decomposition import KernelPCA

        mapper = KernelPCA(n_components=2, kernel=config.kpca_kernel, gamma=config.kpca_gamma, random_state=config.seed)
    elif method == "pca":
        from sklearn.decomposition import PCA

        mapper = PCA(n_components=2, random_state=config.seed)
    else:  # guarded by LayoutConfig
        raise ValueError(f"unknown layout method {method!r}")
    return np.asarray(mapper.fit_transform(features), dtype=np.float64)


def abs_correlation_distance(features: np.ndarray) -> np.ndarray:
    """Distance 1 - |Pearson correlation| between rows (variables).

    A variable and its sign-flipped copy carry the same information, so this
    places them together, whereas ``correlation`` distance puts them as far
    apart as possible.
    """
    corr = np.nan_to_num(np.corrcoef(features), nan=0.0)
    dist = np.clip(1.0 - np.abs(corr), 0.0, None)
    np.fill_diagonal(dist, 0.0)
    return dist


def align_to_axes(points: np.ndarray) -> np.ndarray:
    """Rotate points so their minimum-area bounding rectangle is axis-aligned.

    The minimum-area rectangle has one side on an edge of the convex hull, so
    it is enough to try each hull edge's angle. Degenerate inputs (fewer than
    three points, or all points on a line) are returned unchanged.
    """
    if points.shape[0] < 3:
        return points.copy()
    try:
        hull = points[ConvexHull(points).vertices]
    except QhullError:
        return points.copy()
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    best_angle, best_area = 0.0, np.inf
    for angle in angles:
        rotated = hull @ _rotation(-angle).T
        area = np.prod(rotated.max(axis=0) - rotated.min(axis=0))
        if area < best_area - 1e-12:
            best_angle, best_area = angle, area
    return points @ _rotation(-best_angle).T


def regular_grid(n_variables: int, resolution: tuple[int, int] = (1, 1)) -> np.ndarray:
    """(row, col) of variable i on an evenly filled grid, row-major in column order.

    The grid has about the image's aspect ratio, so after scaling the
    variables are evenly spaced and neighbours in the input order are
    neighbours in the image.
    """
    height, width = resolution
    cols = max(1, int(np.ceil(np.sqrt(n_variables * width / height))))
    rows = int(np.ceil(n_variables / cols))
    i = np.arange(n_variables)
    del rows  # the first row is full, so the column extent is 0..cols-1 even if the last row is short
    return np.column_stack([i // cols, i % cols]).astype(np.float64)


def scale_to_grid(points: np.ndarray, resolution: tuple[int, int], margin: int = 0) -> np.ndarray:
    """Map each axis linearly onto [margin, size - 1 - margin] pixel units."""
    out = np.empty_like(points, dtype=np.float64)
    for axis, size in enumerate(resolution):
        low, high = margin, size - 1 - margin
        if high < low:
            raise ValueError(f"margin {margin} leaves no room on a grid of size {size}")
        values = points[:, axis]
        span = values.max() - values.min()
        if span <= 0:
            out[:, axis] = (low + high) / 2.0
        else:
            out[:, axis] = low + (values - values.min()) / span * (high - low)
    return out


def assign_unique_pixels(positions: np.ndarray, resolution: tuple[int, int], margin: int = 0) -> np.ndarray:
    """Give every variable its own pixel, moving each as little as possible.

    Solves the assignment of variables to pixels inside the margin that
    minimizes the total squared displacement (Hungarian algorithm). Memory is
    n_variables x n_pixels, which is small for grids up to about 128 x 128.
    """
    rows = np.arange(margin, resolution[0] - margin)
    cols = np.arange(margin, resolution[1] - margin)
    grid = np.stack(np.meshgrid(rows, cols, indexing="ij"), axis=-1).reshape(-1, 2)
    if positions.shape[0] > grid.shape[0]:
        raise ValueError(
            f"{positions.shape[0]} variables do not fit in {grid.shape[0]} free pixels; "
            "increase the resolution, reduce the margin or use collisions='allow'"
        )
    cost = ((positions[:, None, :] - grid[None, :, :]) ** 2).sum(axis=-1)
    var_idx, pix_idx = linear_sum_assignment(cost)
    pixels = np.empty((positions.shape[0], 2), dtype=np.int64)
    pixels[var_idx] = grid[pix_idx]
    return pixels


def collision_rate(pixels: np.ndarray, resolution: tuple[int, int]) -> float:
    """Fraction of variables that share their pixel with another variable."""
    if pixels.shape[0] == 0:
        return 0.0
    ids = _pixel_ids(pixels, resolution)
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return float(np.mean(counts[inverse] > 1))


def _pixel_ids(pixels: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    return pixels[:, 0] * resolution[1] + pixels[:, 1]


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])

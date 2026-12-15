"""How faithful a layout is, and choosing layout settings from training data alone.

A layout is good when variables that behave alike sit close together on the
grid, without the grid forcing them far from where the 2D embedding put them.
``layout_quality`` measures that; ``tune_layout`` picks the grid size and the
embedding's neighbourhood setting (t-SNE perplexity, UMAP neighbours) that
keep the most structure, and derives a splat size from the resulting spacing.

Everything here uses training rows of the exogenous variables only, never the
target, so tuning cannot leak validation or test information. It optimises
faithfulness of the layout to the correlation structure, which is not the
same as forecast accuracy: compare a few settings around the tuned ones by
validation loss as well (README, P3 ablations).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from sklearn.manifold import trustworthiness as _trustworthiness

from .config import EncoderConfig, LayoutConfig
from .derivatives import causal_forward_fill
from .layout import (
    Layout,
    abs_correlation_distance,
    align_to_axes,
    assign_unique_pixels,
    collision_rate,
    embed_variables,
    scale_to_grid,
)

CRITERIA = ("trustworthiness", "knn_recall")

# The setting that sets the embedding's neighbourhood size, searched by default.
DEFAULT_LAYOUT_GRID = {
    "tsne": {"perplexity": (5.0, 10.0, 30.0, 50.0)},
    "umap": {"umap_n_neighbors": (5, 10, 15, 30)},
}
DEFAULT_RESOLUTIONS = ((16, 16), (24, 24), (32, 32), (48, 48), (64, 64))


@dataclass(frozen=True)
class LayoutQuality:
    """Faithfulness and geometry of one layout.

    Attributes:
        k: Neighbourhood size used for the neighbour-based scores.
        trustworthiness: Venna & Kaski (2001), in [0, 1]. Penalises variables
            that are grid neighbours without being similar. 1 is perfect.
        knn_recall: Mean fraction of each variable's ``k`` most similar
            variables that are also among its ``k`` nearest on the grid.
            Random placement gives about k / n_variables.
        neighbour_abs_corr: Mean |correlation| between each variable and its
            ``k`` nearest grid neighbours.
        baseline_abs_corr: Mean |correlation| over all pairs; the value
            ``neighbour_abs_corr`` would have under a random layout.
        mean_displacement, max_displacement: Distance in pixels between where
            the scaled embedding put each variable and the pixel it got
            (rounding plus collision resolution). Large values mean the grid
            is too small and similar variables were pushed apart.
        rounding_collision_rate: Fraction of variables that would share a
            pixel after plain rounding.
        collision_rate: Fraction that share a pixel in the final layout.
        occupancy: Fraction of grid pixels holding a variable.
        nn_spacing: Median distance in pixels from a variable to its nearest
            other variable on the grid.
        suggested_sigma: Gaussian splat width, half the spacing: the point
            midway between neighbours gets about 0.6 of each one's weight.
        suggested_radius: Disk radius at which neighbouring disks touch.
    """

    k: int
    trustworthiness: float
    knn_recall: float
    neighbour_abs_corr: float
    baseline_abs_corr: float
    mean_displacement: float
    max_displacement: float
    rounding_collision_rate: float
    collision_rate: float
    occupancy: float
    nn_spacing: float
    suggested_sigma: float
    suggested_radius: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def variable_distances(z_train: np.ndarray, metric: str = "abs_correlation") -> np.ndarray:
    """Distance between variables (columns) used to judge a layout, (n, n)."""
    features = np.ascontiguousarray(np.asarray(z_train, dtype=np.float64).T)
    if metric == "abs_correlation":
        return abs_correlation_distance(features)
    from sklearn.metrics import pairwise_distances

    dist = pairwise_distances(features, metric=metric)
    np.fill_diagonal(dist, 0.0)
    return np.nan_to_num(dist, nan=float(np.nanmax(dist)))


def layout_quality(
    layout: Layout,
    z_train: np.ndarray,
    metric: str = "abs_correlation",
    k: int = 10,
    distances: np.ndarray | None = None,
) -> LayoutQuality:
    """Score a fitted layout against the variables' training similarity.

    Args:
        layout: The layout to judge.
        z_train: Standardized training data, (time, n_variables), no NaN
            (``encoder.scale(x_train)`` gives it).
        metric: Similarity the layout should preserve. ``abs_correlation``
            (default) treats sign-flipped variables as similar; use
            ``correlation`` when signs matter. Keep it fixed when comparing
            layouts.
        k: Neighbourhood size, clamped below n_variables / 2.
        distances: Precomputed ``variable_distances`` (speeds up tuning).
    """
    n = layout.n_variables
    if n < 4:
        raise ValueError("need at least 4 variables to judge a layout")
    k = int(max(1, min(k, (n - 1) // 2)))
    dist = variable_distances(z_train, metric) if distances is None else distances
    if dist.shape != (n, n):
        raise ValueError(f"distances must be ({n}, {n})")
    pixels = layout.pixels.astype(np.float64)
    grid_dist = np.sqrt(((pixels[:, None, :] - pixels[None, :, :]) ** 2).sum(-1))

    trust = float(_trustworthiness(dist, pixels, n_neighbors=k, metric="precomputed"))
    data_nn = _nearest(dist, k)
    grid_nn = _nearest(grid_dist, k)
    recall = float(np.mean([np.intersect1d(a, b).size / k for a, b in zip(data_nn, grid_nn)]))

    abs_corr = np.abs(np.nan_to_num(np.corrcoef(np.asarray(z_train, dtype=np.float64).T), nan=0.0))
    off_diag = ~np.eye(n, dtype=bool)
    neighbour_corr = float(np.mean(np.take_along_axis(abs_corr, grid_nn, axis=1)))
    baseline_corr = float(abs_corr[off_diag].mean())

    displacement = np.sqrt(((layout.positions - pixels) ** 2).sum(-1))
    nearest_other = np.where(off_diag, grid_dist, np.inf).min(axis=1)
    spacing = float(np.median(nearest_other)) if np.isfinite(nearest_other).any() else 0.0
    return LayoutQuality(
        k=k,
        trustworthiness=trust,
        knn_recall=recall,
        neighbour_abs_corr=neighbour_corr,
        baseline_abs_corr=baseline_corr,
        mean_displacement=float(displacement.mean()),
        max_displacement=float(displacement.max()),
        rounding_collision_rate=float(layout.rounding_collision_rate),
        collision_rate=collision_rate(layout.pixels, layout.resolution),
        occupancy=float(np.unique(layout.pixels, axis=0).shape[0] / np.prod(layout.resolution)),
        nn_spacing=spacing,
        suggested_sigma=max(0.5, spacing / 2.0),
        suggested_radius=max(1, int(math.floor(spacing / 2.0 + 0.5))),
    )


@dataclass
class LayoutTuning:
    """Result of ``tune_layout``.

    Attributes:
        config: The base config with the chosen grid size, layout setting,
            margin and (for ``gaussian`` / ``disk`` splats) splat size.
        quality: Quality of the chosen layout at the base seed.
        table: One row per candidate (layout setting x resolution), scores
            averaged over seeds, with ``feasible`` False where the variables
            do not fit.
        selected: The chosen row of ``table``.
        criterion, tolerance: How the choice was made.
    """

    config: EncoderConfig
    quality: LayoutQuality
    table: list[dict] = field(default_factory=list)
    selected: dict = field(default_factory=dict)
    criterion: str = "trustworthiness"
    tolerance: float = 0.01

    def summary(self) -> str:
        """Markdown table of the candidates, best first; the chosen one is marked."""
        rows = sorted(
            (r for r in self.table if r["feasible"]), key=lambda r: (-r[self.criterion], r["n_pixels"])
        )
        params = [key for key in self.selected.get("params", {})]
        head = ["", *params, "resolution", self.criterion, "± seeds", "knn_recall", "mean displacement", "occupancy"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in rows:
            mark = "**→**" if r is self.selected else ""
            cells = [mark, *(str(r["params"][p]) for p in params), "x".join(map(str, r["resolution"])),
                     f"{r[self.criterion]:.4f}", f"{r[self.criterion + '_std']:.4f}", f"{r['knn_recall']:.3f}",
                     f"{r['mean_displacement']:.2f}", f"{r['occupancy']:.2f}"]
            lines.append("| " + " | ".join(cells) + " |")
        skipped = [r for r in self.table if not r["feasible"]]
        if skipped:
            lines.append(f"\nSkipped (more variables than free pixels): "
                         f"{sorted({'x'.join(map(str, r['resolution'])) for r in skipped})}")
        return "\n".join(lines)


def tune_layout(
    x_train: np.ndarray,
    base: EncoderConfig | None = None,
    resolutions: Sequence[tuple[int, int]] = DEFAULT_RESOLUTIONS,
    layout_grid: Mapping[str, Sequence] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    criterion: str = "trustworthiness",
    metric: str = "abs_correlation",
    k: int = 10,
    tolerance: float = 0.01,
    coordinates: np.ndarray | None = None,
) -> LayoutTuning:
    """Choose grid size, embedding neighbourhood and splat size from training data.

    For every combination of ``layout_grid`` values and seed, the variables
    are embedded once; each embedding is then placed on every candidate grid
    and scored with ``layout_quality``. Scores are averaged over seeds.

    Choice: among candidates whose mean ``criterion`` is within ``tolerance``
    of the best, take the smallest grid (fewer empty pixels, cheaper models),
    then the highest score. The splat size then follows from the chosen
    layout's spacing (``suggested_sigma`` / ``suggested_radius``).

    Args:
        x_train: Training rows of the exogenous variables, (time, n_variables).
            NaN allowed. Never pass validation or test rows.
        base: Settings to start from; method, metric, rotation, collisions,
            splat type and channels are kept.
        resolutions: Candidate grid sizes.
        layout_grid: ``LayoutConfig`` field -> values to search. Defaults to
            perplexity (5, 10, 30, 50) for t-SNE and n_neighbors (5, 10, 15,
            30) for UMAP; nothing for other methods.
        seeds: Embedding seeds to average over (t-SNE and UMAP are random).
        criterion: ``trustworthiness`` or ``knn_recall``.
        metric: Similarity the layout is judged against (see
            ``layout_quality``); independent of the metric the embedding uses.
        k: Neighbourhood size for the scores.
        tolerance: Score margin within which a smaller grid is preferred.
        coordinates: For method ``given``.
    """
    base = base or EncoderConfig()
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    z = _standardize(x_train)
    distances = variable_distances(z, metric)
    grid = dict(DEFAULT_LAYOUT_GRID.get(base.layout.method, {}) if layout_grid is None else layout_grid)
    for name in grid:
        if not hasattr(base.layout, name):
            raise ValueError(f"LayoutConfig has no field {name!r}")
    names = list(grid)
    combos = list(itertools.product(*(grid[name] for name in names))) or [()]
    if base.layout.method in ("pca", "kpca", "given"):
        seeds = seeds[:1]  # deterministic: one embedding is enough
    margin = base.render.effective_margin()

    table: list[dict] = []
    for combo in combos:
        params = dict(zip(names, combo))
        embeddings = []
        for seed in seeds:
            layout_cfg = replace(base.layout, seed=seed, **params)
            raw = embed_variables(z, layout_cfg, coordinates)
            embeddings.append(align_to_axes(raw) if layout_cfg.rotate else raw)
        for resolution in resolutions:
            resolution = (int(resolution[0]), int(resolution[1]))
            free = max(resolution[0] - 2 * margin, 0) * max(resolution[1] - 2 * margin, 0)
            row = {"params": params, "resolution": resolution, "n_pixels": resolution[0] * resolution[1]}
            if base.layout.collisions == "resolve" and z.shape[1] > free:
                table.append({**row, "feasible": False})
                continue
            scores = [
                layout_quality(_place(raw, resolution, margin, base.layout.collisions), z, metric, k, distances)
                for raw in embeddings
            ]
            summary = {key: float(np.mean([getattr(s, key) for s in scores])) for key in _AVERAGED}
            summary[criterion + "_std"] = float(np.std([getattr(s, criterion) for s in scores]))
            table.append({**row, "feasible": True, **summary})

    feasible = [r for r in table if r["feasible"]]
    if not feasible:
        raise ValueError("no candidate resolution has room for every variable; add larger resolutions")
    best = max(r[criterion] for r in feasible)
    close = [r for r in feasible if r[criterion] >= best - tolerance]
    selected = min(close, key=lambda r: (r["n_pixels"], -r[criterion]))

    layout_cfg = replace(base.layout, **selected["params"])
    raw = embed_variables(z, layout_cfg, coordinates)
    chosen = _place(align_to_axes(raw) if layout_cfg.rotate else raw, selected["resolution"], margin,
                    layout_cfg.collisions)
    quality = layout_quality(chosen, z, metric, k, distances)

    render = replace(base.render, resolution=selected["resolution"], margin=margin)
    if render.splat == "gaussian":
        render = replace(render, gaussian_sigma=round(quality.suggested_sigma, 2))
    elif render.splat == "disk":
        render = replace(render, max_radius=max(quality.suggested_radius, render.min_radius))
    config = replace(base, layout=layout_cfg, render=render)
    return LayoutTuning(config=config, quality=quality, table=table, selected=selected, criterion=criterion,
                        tolerance=tolerance)


_AVERAGED = (
    "trustworthiness",
    "knn_recall",
    "neighbour_abs_corr",
    "baseline_abs_corr",
    "mean_displacement",
    "max_displacement",
    "rounding_collision_rate",
    "occupancy",
    "nn_spacing",
)


def _place(raw: np.ndarray, resolution: tuple[int, int], margin: int, collisions: str) -> Layout:
    positions = scale_to_grid(raw, resolution, margin)
    rounded = np.rint(positions).astype(np.int64)
    pixels = assign_unique_pixels(positions, resolution, margin) if collisions == "resolve" else rounded
    return Layout(positions=positions, pixels=pixels, resolution=resolution,
                  rounding_collision_rate=collision_rate(rounded, resolution))


def _nearest(dist: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k nearest other points (stable order on ties)."""
    d = dist.astype(np.float64, copy=True)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def _standardize(x_train: np.ndarray) -> np.ndarray:
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x_train must be (time, n_variables)")
    std = np.nanstd(x, axis=0)
    bad = np.flatnonzero(~np.isfinite(std) | (std == 0))
    if bad.size:
        raise ValueError(f"columns {bad.tolist()} are constant or empty in the training rows; drop them first")
    return causal_forward_fill((x - np.nanmean(x, axis=0)) / std, 0.0)

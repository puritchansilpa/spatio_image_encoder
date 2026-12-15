"""Drawing variables onto the pixel grid.

Rendering is a fixed linear map from variables to pixels, stored as a sparse
(pixels x variables) matrix. Building it once at fit time makes every frame a
single matrix product, and the map is explicit: each pixel is a weighted
average of the variables drawn there, so shared pixels average rather than
overwrite, and no anti-aliasing blends values into the background.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .config import RenderConfig
from .layout import Layout


@dataclass(frozen=True)
class Raster:
    """Fitted map from variables to pixels.

    Attributes:
        weights: Sparse matrix of shape (height * width, n_variables). Each
            occupied row sums to 1; empty rows are all zero.
        occupancy: How much of each pixel is covered by variables, in [0, 1],
            shape (height, width). 1 means fully occupied, 0 means background.
        resolution: Grid size as (height, width).
    """

    weights: sparse.csr_matrix
    occupancy: np.ndarray
    resolution: tuple[int, int]

    def render(self, values: np.ndarray) -> np.ndarray:
        """Draw values of shape (time, n_variables) as frames (time, height, width)."""
        values = np.asarray(values, dtype=np.float32)
        frames = self.weights @ values.T  # (pixels, time)
        return np.ascontiguousarray(frames.T, dtype=np.float32).reshape(values.shape[0], *self.resolution)

    def render_static(self, per_variable: np.ndarray) -> np.ndarray:
        """Draw one value per variable as a single (height, width) map."""
        return self.render(np.asarray(per_variable, dtype=np.float32)[None, :])[0]


def build_raster(layout: Layout, config: RenderConfig, radii: np.ndarray | None = None) -> Raster:
    """Build the variable-to-pixel map for a layout.

    Args:
        layout: Fitted layout.
        config: Rendering settings.
        radii: Integer disk radius per variable, required for ``disk``.
    """
    height, width = layout.resolution
    if config.splat == "point":
        pix = _flat(layout.pixels, width)
        var = np.arange(layout.n_variables)
        weight = np.ones(var.size)
        coverage = None
    elif config.splat == "disk":
        if radii is None:
            raise ValueError("disk rendering needs a radius per variable")
        pix, var = _disk_ownership(layout, np.asarray(radii, dtype=np.int64))
        weight = np.ones(var.size)
        coverage = None
    else:
        pix, var, weight = _gaussian_footprints(layout, config.gaussian_sigma)
        coverage = np.zeros(height * width)
        np.maximum.at(coverage, pix, weight)

    matrix = sparse.csr_matrix((weight, (pix, var)), shape=(height * width, layout.n_variables))
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    matrix = sparse.diags(scale) @ matrix
    if coverage is None:
        coverage = (row_sums > 0).astype(np.float64)
    return Raster(
        weights=matrix.tocsr().astype(np.float32),
        occupancy=coverage.reshape(height, width).astype(np.float32),
        resolution=(height, width),
    )


def coordinate_channels(resolution: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """CoordConv channels: x (column) and y (row) position scaled to [-1, 1]."""
    height, width = resolution
    rows = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    cols = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y, x = np.meshgrid(rows, cols, indexing="ij")
    return x, y


def _flat(pixels: np.ndarray, width: int) -> np.ndarray:
    return pixels[:, 0] * width + pixels[:, 1]


def _disk_ownership(layout: Layout, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels covered by each disk, each pixel owned by the smallest covering disk.

    This is the painter's rule of the original template (large disks drawn
    first, small ones on top). Ties go to the nearer centre, then the lower
    variable index.
    """
    height, width = layout.resolution
    pix_list, var_list, radius_list, dist_list = [], [], [], []
    for i, (center, r) in enumerate(zip(layout.pixels, radii)):
        offsets = np.arange(-r, r + 1)
        dr, dc = np.meshgrid(offsets, offsets, indexing="ij")
        inside = dr**2 + dc**2 <= r**2
        rows = center[0] + dr[inside]
        cols = center[1] + dc[inside]
        valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        pix_list.append(rows[valid] * width + cols[valid])
        var_list.append(np.full(valid.sum(), i))
        radius_list.append(np.full(valid.sum(), r))
        dist_list.append(dr[inside][valid] ** 2 + dc[inside][valid] ** 2)
    pix = np.concatenate(pix_list)
    var = np.concatenate(var_list)
    order = np.lexsort((var, np.concatenate(dist_list), np.concatenate(radius_list), pix))
    pix, var = pix[order], var[order]
    first = np.ones(pix.size, dtype=bool)
    first[1:] = pix[1:] != pix[:-1]
    return pix[first], var[first]


def _gaussian_footprints(layout: Layout, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian weights around each variable's pixel, truncated at 3 sigma."""
    height, width = layout.resolution
    reach = int(np.ceil(3 * sigma))
    offsets = np.arange(-reach, reach + 1)
    dr, dc = np.meshgrid(offsets, offsets, indexing="ij")
    dist2 = (dr**2 + dc**2).ravel()
    kernel = np.exp(-dist2 / (2 * sigma**2))
    keep = dist2 <= (3 * sigma) ** 2
    dr, dc, kernel = dr.ravel()[keep], dc.ravel()[keep], kernel[keep]

    rows = layout.pixels[:, :1] + dr[None, :]
    cols = layout.pixels[:, 1:] + dc[None, :]
    var = np.broadcast_to(np.arange(layout.n_variables)[:, None], rows.shape)
    weight = np.broadcast_to(kernel[None, :], rows.shape)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return rows[valid] * width + cols[valid], var[valid], weight[valid]

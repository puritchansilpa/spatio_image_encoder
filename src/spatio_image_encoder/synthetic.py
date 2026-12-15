"""Synthetic data with known structure, for the go/no-go test and for sanity checks.

Two generators:

* ``make_clustered_exogenous``: exogenous variables are noisy copies of a few
  latent processes (clusters). The target follows some clusters, each with
  its own lead, one of them through a non-linear power curve. The true
  grouping and leads are known, so it tests whether a layout that groups
  clusters helps and whether models find the right variables per horizon.
* ``make_moving_front``: sensors scattered on a 2D field that a disturbance
  crosses at constant speed (like weather over a wind farm). The target sits
  at the downstream edge, so each sensor leads it by its distance upwind.
  Relevance depends on position, which is where a spatial layout should help;
  the true coordinates are returned for the ``given`` layout and for
  comparing a learned layout with geography.

Both are stationary and fast; every random choice comes from ``seed``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticSeries:
    """Clustered data and its ground truth.

    Attributes:
        x: Exogenous variables, (n_steps, n_variables), columns shuffled.
        y: Target, (n_steps,).
        cluster: Latent cluster of each column, (n_variables,).
        informative: Clusters the target depends on.
        leads: Steps by which each informative cluster leads the target.
        nonlinear: Informative clusters that enter through the power curve.
        noise_scale: Noise standard deviation of each column relative to its
            signal, (n_variables,).
    """

    x: np.ndarray
    y: np.ndarray
    cluster: np.ndarray
    informative: tuple[int, ...]
    leads: tuple[int, ...]
    nonlinear: tuple[int, ...]
    noise_scale: np.ndarray


@dataclass(frozen=True)
class MovingFrontSeries:
    """Moving-front data and its ground truth.

    Attributes:
        x: Sensor readings, (n_steps, n_sensors).
        y: Target, (n_steps,).
        coordinates: Sensor positions in the unit square, (n_sensors, 2) as
            (row, col); pass to ``fit`` with layout method ``given``.
        lead: Steps by which each sensor sees the front before the target
            does, (n_sensors,). 0 at the downstream edge.
        target_position: Where the target is measured, (2,).
        relevance: Overlap of each sensor's lane mix with the target's,
            (n_sensors,), in [0, 1]. Sensors far from the target's lane are
            distractors.
    """

    x: np.ndarray
    y: np.ndarray
    coordinates: np.ndarray
    lead: np.ndarray
    target_position: np.ndarray
    relevance: np.ndarray


def power_curve(u: np.ndarray) -> np.ndarray:
    """Wind-turbine-like response to a unit-variance input.

    Zero below about -1 standard deviation (cut-in), cubic in between,
    constant above +1.5 (rated power). Monotone but strongly non-linear,
    so a linear model captures only part of it.
    """
    return np.clip((np.asarray(u) + 1.0) / 2.5, 0.0, 1.0) ** 3


def make_clustered_exogenous(
    n_steps: int = 8000,
    n_clusters: int = 8,
    vars_per_cluster: int = 25,
    informative: Sequence[int] = (0, 1, 2),
    leads: Sequence[int] = (1, 6, 24),
    nonlinear: Sequence[int] = (1,),
    weights: Sequence[float] | None = None,
    phi: float = 0.95,
    cluster_corr: float = 0.3,
    noise: float = 1.0,
    noise_range: tuple[float, float] = (0.5, 2.0),
    noise_ar_max: float = 0.8,
    target_noise: float = 0.5,
    target_ar: float = 0.9,
    mixed_signs: bool = True,
    seed: int = 0,
) -> SyntheticSeries:
    """Generate clustered exogenous variables and a target they lead.

    Latents: one AR(1) process per cluster (coefficient ``phi``, unit
    variance). Neighbouring clusters share shocks with correlation
    ``cluster_corr ** |i - j|``, so the layout has gradients between
    clusters rather than isolated islands.

    Columns: ``loading * latent(t) + noise_j * e_j(t)``. Loadings are in
    [0.5, 1.5], negated at random with ``mixed_signs``. Each column has its
    own noise level (``noise`` times a factor in ``noise_range``) and its own
    noise persistence (AR coefficient in [0, ``noise_ar_max``]), so columns
    differ in quality and texture, as real sensors do.

    Target: ``sum_j w_j * h_j(latent_j(t - lead_j)) + target_noise * a(t)``
    over the informative clusters. ``h_j`` is the identity, or the
    standardized ``power_curve`` for clusters in ``nonlinear``. ``a`` is a
    unit-variance AR(1) with coefficient ``target_ar``, so the target's own
    history also carries information. ``weights`` (``w_j``) default to random
    values in [0.5, 1]; at long horizons the faster clusters' futures are
    unpredictable, so raise the long-lead cluster's weight to give long
    horizons more exogenous signal. With the defaults, a 1-step forecast
    can use all three informative clusters, a 6-step forecast clusters 1 and
    2, and a 24-step forecast only cluster 2; the slow latents (``phi``)
    keep some predictability beyond each lead.
    """
    informative = tuple(int(c) for c in informative)
    leads = tuple(int(lag) for lag in leads)
    nonlinear = tuple(int(c) for c in nonlinear)
    if len(leads) != len(informative):
        raise ValueError("leads must give one lead per informative cluster")
    if not set(informative) <= set(range(n_clusters)):
        raise ValueError("informative clusters must be in range(n_clusters)")
    if not set(nonlinear) <= set(informative):
        raise ValueError("nonlinear clusters must be informative")
    if min(leads, default=0) < 0:
        raise ValueError("leads must be non-negative")
    rng = np.random.default_rng(seed)
    max_lead = max(leads, default=0)

    idx = np.arange(n_clusters)
    mix = np.linalg.cholesky(cluster_corr ** np.abs(idx[:, None] - idx[None, :]))
    shocks = rng.standard_normal((n_steps + max_lead, n_clusters)) @ mix.T * np.sqrt(1 - phi**2)
    latent = np.empty_like(shocks)
    latent[0] = rng.standard_normal(n_clusters) @ mix.T
    for t in range(1, latent.shape[0]):
        latent[t] = phi * latent[t - 1] + shocks[t]

    cluster = np.repeat(np.arange(n_clusters), vars_per_cluster)
    n_vars = cluster.size
    loading = rng.uniform(0.5, 1.5, size=n_vars)
    if mixed_signs:
        loading *= rng.choice([-1.0, 1.0], size=n_vars)
    noise_scale = noise * rng.uniform(*noise_range, size=n_vars)
    eps = _ar1_unit(rng, n_steps, rng.uniform(0.0, noise_ar_max, size=n_vars))
    x = latent[max_lead:, cluster] * loading + eps * noise_scale

    drawn = rng.uniform(0.5, 1.0, size=len(informative))
    weights = drawn if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(informative),):
        raise ValueError("weights must give one weight per informative cluster")
    y = target_noise * _ar1_unit(rng, n_steps, np.array([target_ar]))[:, 0]
    for w, c, lead in zip(weights, informative, leads):
        driver = latent[max_lead - lead : max_lead - lead + n_steps, c]
        if c in nonlinear:
            whole = power_curve(latent[:, c])
            driver = (power_curve(driver) - whole.mean()) / whole.std()
        y = y + w * driver

    perm = rng.permutation(n_vars)
    return SyntheticSeries(
        x=x[:, perm],
        y=y,
        cluster=cluster[perm],
        informative=informative,
        leads=leads,
        nonlinear=nonlinear,
        noise_scale=noise_scale[perm],
    )


def make_moving_front(
    n_steps: int = 8000,
    n_sensors: int = 200,
    transit_steps: float = 36.0,
    direction_deg: float = 0.0,
    n_lanes: int = 8,
    lane_width: float = 0.15,
    phi: float = 0.97,
    noise: float = 0.5,
    noise_range: tuple[float, float] = (0.5, 2.0),
    noise_ar_max: float = 0.8,
    target_noise: float = 0.3,
    target_ar: float = 0.9,
    nonlinear: bool = True,
    seed: int = 0,
) -> MovingFrontSeries:
    """Generate sensors on a field crossed by a moving disturbance.

    Sensors are scattered uniformly in the unit square. A disturbance moves
    across it in direction ``direction_deg`` (0 = along the column axis) and
    takes ``transit_steps`` to cross from the most upwind sensor to the most
    downwind one (frozen turbulence: a sensor reads the field that reaches
    points further downwind later). Across the flow, the field is a smooth
    mix of ``n_lanes`` independent AR(1) signals (Gaussian weights of width
    ``lane_width`` times the field's cross-flow extent), so sensors in the
    same lane are correlated and distant lanes are not.

    The target is measured at the centre of the downstream edge:
    ``power_curve`` of the field there (standardized; linear if
    ``nonlinear=False``) plus AR(1) noise. A sensor ``d`` steps upwind leads
    it by ``d`` steps, so for a horizon h the useful sensors are those in the
    target's lane at least h steps upwind. Sensor readings are the field plus
    noise with a per-sensor gain, level and persistence, as in
    ``make_clustered_exogenous``.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(size=(n_sensors, 2))
    angle = np.deg2rad(direction_deg)
    flow = np.array([np.sin(angle), np.cos(angle)])  # (row, col) components
    across = np.array([np.cos(angle), -np.sin(angle)])
    along_raw = coords @ flow
    cross = coords @ across
    along = (along_raw - along_raw.min()) / np.ptp(along_raw)
    delay = transit_steps * along  # when the front reaches each sensor, after the most upwind one
    lead = transit_steps - delay

    centres = np.linspace(cross.min(), cross.max(), n_lanes)
    width = lane_width * np.ptp(cross)
    target_cross = (cross.min() + cross.max()) / 2.0

    def lane_weights(q: np.ndarray) -> np.ndarray:
        w = np.exp(-0.5 * ((np.atleast_1d(q)[:, None] - centres[None, :]) / width) ** 2)
        return w / np.linalg.norm(w, axis=1, keepdims=True)  # lanes are independent: unit variance

    pad = int(np.ceil(transit_steps)) + 2
    lanes = _ar1_unit(rng, n_steps + pad, np.full(n_lanes, phi))
    sensor_w = lane_weights(cross)
    target_w = lane_weights(np.array([target_cross]))[0]

    # The field at the downstream edge at time t is lanes[t]; a sensor `lead`
    # steps upwind reads what reaches the edge `lead` steps later.
    t = np.arange(n_steps)
    x = np.empty((n_steps, n_sensors))
    for i in range(n_sensors):
        x[:, i] = _interp_rows(lanes, t + lead[i]) @ sensor_w[i]
    gain = rng.uniform(0.8, 1.2, size=n_sensors)
    noise_scale = noise * rng.uniform(*noise_range, size=n_sensors)
    eps = _ar1_unit(rng, n_steps, rng.uniform(0.0, noise_ar_max, size=n_sensors))
    x = x * gain + eps * noise_scale

    field_at_target = lanes[:n_steps] @ target_w
    if nonlinear:
        whole = power_curve(lanes @ target_w)
        signal = (power_curve(field_at_target) - whole.mean()) / whole.std()
    else:
        signal = field_at_target
    y = signal + target_noise * _ar1_unit(rng, n_steps, np.array([target_ar]))[:, 0]

    return MovingFrontSeries(
        x=x,
        y=y,
        coordinates=coords,
        lead=lead,
        target_position=flow * along_raw.max() + across * target_cross,
        relevance=sensor_w @ target_w,
    )


def _ar1_unit(rng: np.random.Generator, n_steps: int, phi: np.ndarray) -> np.ndarray:
    """Independent unit-variance AR(1) columns with coefficients ``phi``, (n_steps, len(phi))."""
    phi = np.asarray(phi, dtype=np.float64)
    shocks = rng.standard_normal((n_steps, phi.size)) * np.sqrt(1 - phi**2)
    out = np.empty((n_steps, phi.size))
    out[0] = rng.standard_normal(phi.size)
    for t in range(1, n_steps):
        out[t] = phi * out[t - 1] + shocks[t]
    return out


def _interp_rows(a: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Rows of ``a`` at fractional positions, by linear interpolation."""
    lo = np.floor(positions).astype(np.int64)
    frac = (positions - lo)[:, None]
    hi = np.minimum(lo + 1, a.shape[0] - 1)
    return a[lo] * (1.0 - frac) + a[hi] * frac

"""Synthetic data with known similarity structure, for the go/no-go test.

Exogenous variables are noisy copies of a few latent AR(1) processes
(clusters). The target follows a subset of clusters with a known lead, so a
layout that groups each cluster should help, and the true grouping is known.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticSeries:
    """Generated data and its ground truth.

    Attributes:
        x: Exogenous variables, (n_steps, n_variables), columns shuffled.
        y: Target, (n_steps,).
        cluster: Latent cluster of each column, (n_variables,).
        informative: Clusters the target depends on.
        lead: Steps by which the informative clusters lead the target.
    """

    x: np.ndarray
    y: np.ndarray
    cluster: np.ndarray
    informative: tuple[int, ...]
    lead: int


def make_clustered_exogenous(
    n_steps: int = 5000,
    n_clusters: int = 8,
    vars_per_cluster: int = 25,
    informative: tuple[int, ...] = (0, 1),
    lead: int = 6,
    phi: float = 0.95,
    noise: float = 1.0,
    target_noise: float = 0.3,
    mixed_signs: bool = True,
    seed: int = 0,
) -> SyntheticSeries:
    """Generate clustered exogenous variables and a target they lead.

    Each column is ``loading * latent_k(t) + noise * e(t)``. The target is
    ``sum_k w_k * latent_k(t - lead) + target_noise * e(t)`` over the
    informative clusters, so with horizon ``lead`` the current exogenous
    frame carries the signal, spread across a whole cluster of noisy columns.
    With ``mixed_signs`` each loading is randomly negated, so a cluster holds
    both correlated and anti-correlated columns.
    """
    if not set(informative) <= set(range(n_clusters)):
        raise ValueError("informative clusters must be in range(n_clusters)")
    rng = np.random.default_rng(seed)
    latent = np.zeros((n_steps + lead, n_clusters))
    shocks = rng.standard_normal(latent.shape) * np.sqrt(1 - phi**2)
    for t in range(1, latent.shape[0]):
        latent[t] = phi * latent[t - 1] + shocks[t]

    cluster = np.repeat(np.arange(n_clusters), vars_per_cluster)
    loading = rng.uniform(0.5, 1.5, size=cluster.size)
    if mixed_signs:
        loading *= rng.choice([-1.0, 1.0], size=cluster.size)
    x = latent[lead:, cluster] * loading + noise * rng.standard_normal((n_steps, cluster.size))

    weights = rng.uniform(0.5, 1.0, size=len(informative))
    y = latent[: n_steps, list(informative)] @ weights + target_noise * rng.standard_normal(n_steps)

    perm = rng.permutation(cluster.size)
    return SyntheticSeries(x=x[:, perm], y=y, cluster=cluster[perm], informative=tuple(informative), lead=lead)

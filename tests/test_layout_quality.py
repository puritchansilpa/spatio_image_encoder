import numpy as np
import pytest

from spatio_image_encoder import (
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    SpatialTimeSeriesEncoder,
    layout_quality,
    make_clustered_exogenous,
    tune_layout,
)
from spatio_image_encoder.layout import Layout


@pytest.fixture(scope="module")
def synthetic():
    data = make_clustered_exogenous(n_steps=1500, n_clusters=6, vars_per_cluster=10, seed=0)
    return data.x[:1000], data


@pytest.fixture(scope="module")
def fitted(synthetic):
    x_train, _ = synthetic
    cfg = EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation", perplexity=10),
                        render=RenderConfig(resolution=(16, 16)))
    return SpatialTimeSeriesEncoder(cfg).fit(x_train)


def test_similarity_layout_beats_shuffled(synthetic, fitted):
    x_train, _ = synthetic
    good = fitted.layout_quality(x_train)
    shuffled = fitted.with_shuffled_layout(seed=1).layout_quality(x_train)
    assert good.trustworthiness > shuffled.trustworthiness + 0.2
    assert good.knn_recall > 0.5 > shuffled.knn_recall
    assert good.neighbour_abs_corr > 2 * good.baseline_abs_corr
    assert shuffled.neighbour_abs_corr == pytest.approx(shuffled.baseline_abs_corr, rel=0.5)


def test_geometry_on_a_known_grid():
    rng = np.random.default_rng(0)
    rows, cols = np.meshgrid(np.arange(0, 12, 3), np.arange(0, 12, 3), indexing="ij")
    pixels = np.stack([rows.ravel(), cols.ravel()], axis=1)  # 16 variables, spacing 3
    layout = Layout(positions=pixels + 0.25, pixels=pixels, resolution=(12, 12), rounding_collision_rate=0.0)
    q = layout_quality(layout, rng.standard_normal((200, 16)), k=3)
    assert q.nn_spacing == 3.0
    assert q.suggested_sigma == 1.5
    assert q.suggested_radius == 2
    assert q.mean_displacement == pytest.approx(np.sqrt(2) * 0.25)
    assert q.occupancy == pytest.approx(16 / 144)
    assert q.collision_rate == 0.0


def test_tune_layout_picks_within_tolerance_and_skips_infeasible(synthetic):
    x_train, _ = synthetic  # 60 variables
    base = EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation"),
                         render=RenderConfig(splat="gaussian"))
    result = tune_layout(x_train, base, resolutions=((6, 6), (12, 12), (24, 24)),
                         layout_grid={"perplexity": (5.0, 15.0)}, seeds=(0, 1))
    feasible = [r for r in result.table if r["feasible"]]
    assert {r["resolution"] for r in result.table if not r["feasible"]} == {(6, 6)}  # 60 vars > free pixels
    best = max(r["trustworthiness"] for r in feasible)
    assert result.selected["trustworthiness"] >= best - result.tolerance
    assert result.config.render.resolution == result.selected["resolution"]
    assert result.config.layout.perplexity == result.selected["params"]["perplexity"]
    assert result.config.render.gaussian_sigma == pytest.approx(round(result.quality.suggested_sigma, 2))
    assert "**→**" in result.summary()
    # the tuned config builds an encoder
    SpatialTimeSeriesEncoder(result.config).fit(x_train)


def test_large_tolerance_prefers_smallest_grid(synthetic):
    x_train, _ = synthetic
    base = EncoderConfig(layout=LayoutConfig(method="pca"))
    result = tune_layout(x_train, base, resolutions=((32, 32), (10, 10), (16, 16)), tolerance=1.0)
    assert result.selected["resolution"] == (10, 10)
    assert len(result.table) == 3  # pca: no layout grid, one seed


def test_tune_layout_uses_training_rows_only(synthetic):
    x_train, _ = synthetic
    base = EncoderConfig(layout=LayoutConfig(method="pca"))
    a = tune_layout(x_train, base, resolutions=((12, 12),))
    b = tune_layout(x_train.copy(), base, resolutions=((12, 12),))
    assert a.selected["trustworthiness"] == b.selected["trustworthiness"]
    with pytest.raises(ValueError, match="constant"):
        tune_layout(np.column_stack([x_train, np.ones(len(x_train))]), base)

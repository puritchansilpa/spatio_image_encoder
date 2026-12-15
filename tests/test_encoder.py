import numpy as np
import pytest

from spatio_image_encoder import (
    ChannelConfig,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    SpatialTimeSeriesEncoder,
    make_clustered_exogenous,
)


def _config(**channels):
    return EncoderConfig(
        layout=LayoutConfig(method="pca"),
        render=RenderConfig(resolution=(16, 16)),
        channels=ChannelConfig(**channels),
    )


@pytest.fixture(scope="module")
def data():
    return make_clustered_exogenous(n_steps=400, n_clusters=4, vars_per_cluster=10, seed=0)


def test_shapes_and_channel_order(data):
    cfg = _config(dynamic=("value", "velocity", "acceleration", "missing"), static=("mask", "coord_x", "coord_y"))
    enc = SpatialTimeSeriesEncoder(cfg).fit(data.x[:300])
    frames = enc.transform(data.x)
    assert frames.shape == (400, 4, 16, 16) and frames.dtype == np.float32
    assert enc.static_channels().shape == (3, 16, 16)
    assert enc.channel_names == ("value", "velocity", "acceleration", "missing")


def test_transform_is_causal(data):
    """Frames up to t are identical whether or not later rows are passed in."""
    enc = SpatialTimeSeriesEncoder(_config()).fit(data.x[:300])
    full = enc.transform(data.x)
    np.testing.assert_allclose(enc.transform(data.x[:250]), full[:250], atol=1e-6)


def test_fit_ignores_rows_after_training(data):
    a = SpatialTimeSeriesEncoder(_config()).fit(data.x[:300])
    changed = data.x.copy()
    changed[300:] *= 50
    b = SpatialTimeSeriesEncoder(_config()).fit(changed[:300])
    np.testing.assert_allclose(a.mean_, b.mean_, rtol=1e-12)
    np.testing.assert_array_equal(a.layout_.pixels, b.layout_.pixels)


def test_value_channel_matches_train_zscore(data):
    enc = SpatialTimeSeriesEncoder(_config(dynamic=("value",), clip=None)).fit(data.x[:300])
    frames = enc.transform(data.x[:5])
    r, c = enc.layout_.pixels[0]
    expected = (data.x[:5, 0] - data.x[:300, 0].mean()) / data.x[:300, 0].std()
    np.testing.assert_allclose(frames[:, 0, r, c], expected, rtol=1e-5)


def test_mask_matches_occupied_pixels(data):
    enc = SpatialTimeSeriesEncoder(_config()).fit(data.x[:300])
    mask = enc.static_channels()[0]
    assert mask.sum() == data.x.shape[1]  # collisions resolved: one pixel each
    assert (enc.transform(data.x[:10])[:, 0][:, mask == 0] == 0).all()


def test_missing_values_are_flagged_and_forward_filled(data):
    x = data.x.copy()
    x[350, 3] = np.nan
    enc = SpatialTimeSeriesEncoder(_config(dynamic=("value", "missing"))).fit(x[:300])
    frames = enc.transform(x)
    r, c = enc.layout_.pixels[3]
    assert frames[350, 1, r, c] == 1.0 and frames[349, 1, r, c] == 0.0
    assert frames[350, 0, r, c] == frames[349, 0, r, c]


def test_shuffled_layout_control(data):
    enc = SpatialTimeSeriesEncoder(_config()).fit(data.x[:300])
    shuffled = enc.with_shuffled_layout(seed=1)
    np.testing.assert_array_equal(enc.static_channels(), shuffled.static_channels())
    assert not np.allclose(enc.transform(data.x[:20]), shuffled.transform(data.x[:20]))


def test_static_attributes_need_target(data):
    cfg = _config(static=("mask", "variance", "target_corr"))
    with pytest.raises(ValueError, match="needs y_train"):
        SpatialTimeSeriesEncoder(cfg).fit(data.x[:300])
    static = SpatialTimeSeriesEncoder(cfg).fit(data.x[:300], data.y[:300]).static_channels()
    assert static.shape == (3, 16, 16) and static[2].max() <= 1.0


def test_constant_column_is_rejected(data):
    x = data.x.copy()
    x[:, 5] = 1.0
    with pytest.raises(ValueError, match=r"columns \[5\]"):
        SpatialTimeSeriesEncoder(_config()).fit(x[:300])


def test_disk_rendering_with_size_strategy(data):
    cfg = EncoderConfig(
        layout=LayoutConfig(method="pca", collisions="allow"),
        render=RenderConfig(resolution=(32, 32), splat="disk", size_strategy="volatility", min_radius=0, max_radius=2),
    )
    enc = SpatialTimeSeriesEncoder(cfg).fit(data.x[:300])
    assert enc.radii_.min() >= 0 and enc.radii_.max() <= 2
    assert enc.transform(data.x[:5]).shape == (5, 3, 32, 32)


@pytest.mark.parametrize(
    ("metric", "mixed_signs"),
    [("abs_correlation", True), ("correlation", False)],
)
def test_tsne_layout_groups_clusters(metric, mixed_signs):
    """Signed metrics can only group a cluster whose columns share a sign."""
    data = make_clustered_exogenous(
        n_steps=600, n_clusters=4, vars_per_cluster=15, noise=0.5, mixed_signs=mixed_signs, seed=1
    )
    cfg = EncoderConfig(
        layout=LayoutConfig(method="tsne", perplexity=10, metric=metric),
        render=RenderConfig(resolution=(24, 24)),
    )
    pix = SpatialTimeSeriesEncoder(cfg).fit(data.x[:400]).layout_.pixels.astype(float)
    dist = np.linalg.norm(pix[:, None] - pix[None, :], axis=-1)
    same = data.cluster[:, None] == data.cluster[None, :]
    off_diag = ~np.eye(len(pix), dtype=bool)
    assert dist[same & off_diag].mean() < 0.5 * dist[~same].mean()

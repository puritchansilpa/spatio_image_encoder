import numpy as np
import pytest

from spatio_image_encoder import (
    ChronologicalSplit,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    SpatialTimeSeriesEncoder,
    TargetLeakageError,
    WindowSpec,
    make_clustered_exogenous,
    prepare_data,
    window_ends,
)


@pytest.fixture(scope="module")
def prepared():
    data = make_clustered_exogenous(n_steps=500, n_clusters=4, vars_per_cluster=10, seed=0)
    enc = SpatialTimeSeriesEncoder(EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(16, 16))))
    spec = WindowSpec(seq_len=6, frame_skip=2, horizons=(1, 6))
    split = ChronologicalSplit.from_ratios(500, 0.6, 0.2)
    return data, prepare_data(data.x, data.y, enc, spec, split)


def test_windows_never_cross_split_boundaries(prepared):
    _, p = prepared
    for part in ("train", "val", "test"):
        start, end = p.split.bounds(part)
        ends = p.windows[part].ends
        assert ends.min() >= start
        assert (ends + p.spec.max_horizon).max() < end


def test_first_window_skips_derivative_warmup(prepared):
    _, p = prepared
    assert p.windows["train"].ends[0] - p.spec.span >= p.encoder.warmup


def test_sample_contents_line_up(prepared):
    data, p = prepared
    item = p.windows["val"][3]
    t = int(item["t"])
    assert item["frames"].shape == (6, 3, 16, 16)
    np.testing.assert_array_equal(item["frames"], p.frames[[t - 10, t - 8, t - 6, t - 4, t - 2, t]])
    assert item["y_hist"].shape == (11, 1) and item["target"].shape == (2, 1)
    np.testing.assert_allclose(p.inverse_target(item["target"])[:, 0], data.y[[t + 1, t + 6]])
    np.testing.assert_allclose(p.inverse_target(item["y_hist"])[-1, 0], data.y[t])


def test_target_scaling_uses_train_only(prepared):
    data, p = prepared
    assert p.target_mean[0] == pytest.approx(data.y[: p.split.train_end].mean())


def test_leakage_check_catches_sum_of_inputs():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 20))
    y = x[:, :5].sum(axis=1)  # like total farm power from turbine power columns
    enc = SpatialTimeSeriesEncoder(EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8))))
    with pytest.raises(TargetLeakageError):
        prepare_data(x, y, enc, WindowSpec(seq_len=4), ChronologicalSplit.from_ratios(300))


def test_invalid_targets_drop_windows():
    split = ChronologicalSplit(n=100, train_end=60, val_end=80)
    spec = WindowSpec(seq_len=3, horizons=(2,))
    valid = np.ones(100, dtype=bool)
    valid[30] = False
    ends = window_ends(split, "train", spec, valid_rows=valid)
    assert 28 not in ends and 30 not in ends and 31 not in ends  # target, own row, history
    assert 27 in ends and 33 in ends


def test_torch_adapter(prepared):
    torch = pytest.importorskip("torch")
    from spatio_image_encoder.torch_data import TorchFrameWindows

    _, p = prepared
    batch = next(iter(torch.utils.data.DataLoader(TorchFrameWindows(p.windows["train"]), batch_size=4)))
    assert batch["frames"].shape == (4, 6, 3, 16, 16) and batch["frames"].dtype == torch.float32

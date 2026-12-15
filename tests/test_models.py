import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spatio_image_encoder import (  # noqa: E402
    ChronologicalSplit,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    SpatialTimeSeriesEncoder,
    WindowSpec,
    make_moving_front,
    prepare_data,
    reencode,
    shuffled_layout,
)
from spatio_image_encoder.benchmarks import SeasonalNaive, evaluate, make_benchmark_data  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TorchForecaster, TrainConfig  # noqa: E402
from spatio_image_encoder.models import (  # noqa: E402
    ConvLSTMForecaster,
    PredFormerForecaster,
    SimVPForecaster,
    default_image_models,
    run_layout_control,
)

SMALL = {
    "convlstm": (ConvLSTMForecaster, {"num_hidden": (16, 16), "head_channels": 4, "d_hidden": 32}),
    "simvp": (SimVPForecaster, {"hid_S": 8, "hid_T": 32, "N_T": 2, "head_channels": 4, "d_hidden": 32}),
    "tau": (SimVPForecaster, {"model_type": "tau", "hid_S": 8, "hid_T": 32, "N_T": 2, "head_channels": 4, "d_hidden": 32}),
    "predformer": (PredFormerForecaster, {"dim": 32, "heads": 2, "dim_head": 16, "n_layers": 1, "head_channels": 4, "d_hidden": 32}),
}


def _prepare(n_steps=900, n_sensors=40, resolution=(16, 16), seq_len=8):
    raw = make_moving_front(n_steps=n_steps, n_sensors=n_sensors, seed=0)
    enc = SpatialTimeSeriesEncoder(EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=resolution)))
    spec = WindowSpec(seq_len=seq_len, horizons=(1, 6))
    return raw, prepare_data(raw.x, raw.y, enc, spec, ChronologicalSplit.from_ratios(n_steps, 0.6, 0.2))


@pytest.fixture(scope="module")
def setup():
    raw, prepared = _prepare()
    return raw, prepared, make_benchmark_data(prepared)


def _batch(data, part="val", n=6):
    ends = data.ends[part][:n]
    frames = torch.as_tensor(data.frames[ends[:, None] + data.frame_offsets])
    y_hist = torch.as_tensor(data.y[data.history_index(part)[:n]])
    return frames, y_hist


@pytest.mark.parametrize("name", list(SMALL))
def test_output_shape_and_backward(setup, name):
    _, _, data = setup
    cls, kwargs = SMALL[name]
    net = cls.from_data(data, **kwargs)
    frames, y_hist = _batch(data)
    out = net(frames, y_hist)
    assert out.shape == (len(frames), data.n_horizons, data.n_targets)
    out.square().mean().backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)


def test_frames_end_at_the_forecast_origin(setup):
    _, prepared, data = setup
    assert data.frame_offsets.max() == 0
    assert len(data.frame_offsets) == prepared.spec.seq_len
    frames, _ = _batch(data, n=1)
    np.testing.assert_array_equal(frames[0, -1].numpy(), data.frames[data.ends["val"][0]])


@pytest.mark.parametrize("name", list(SMALL))
def test_predictions_do_not_depend_on_other_windows(setup, name):
    # eval mode, no batch statistics: a window's forecast is the same alone or in a batch
    _, _, data = setup
    cls, kwargs = SMALL[name]
    torch.manual_seed(0)
    net = cls.from_data(data, **kwargs).eval()
    frames, y_hist = _batch(data)
    with torch.no_grad():
        full = net(frames, y_hist)
        one = net(frames[:1], y_hist[:1])
    torch.testing.assert_close(full[:1], one, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", list(SMALL))
def test_models_see_where_pixels_are(setup, name):
    # moving one pixel's content elsewhere must change the forecast (no global pooling)
    _, _, data = setup
    cls, kwargs = SMALL[name]
    torch.manual_seed(0)
    net = cls.from_data(data, **kwargs).eval()
    frames, y_hist = _batch(data, n=2)
    moved = frames.clone()
    moved[..., 0, :, :] = torch.roll(moved[..., 0, :, :], shifts=(5, 3), dims=(-2, -1))
    with torch.no_grad():
        assert not torch.allclose(net(frames, y_hist), net(moved, y_hist))


def test_static_channels_are_fed(setup):
    _, _, data = setup
    assert data.static is not None and len(data.static) > 0
    cls, kwargs = SMALL["convlstm"]
    net = cls.from_data(data, **kwargs).eval()
    frames, y_hist = _batch(data, n=2)
    with torch.no_grad():
        before = net(frames, y_hist)
        net.static.mul_(-1.0)
        after = net(frames, y_hist)
    assert not torch.allclose(before, after)


def test_shuffled_layout_keeps_windows_and_values(setup):
    raw, prepared, _ = setup
    shuffled = shuffled_layout(prepared, raw.x, seed=3)
    for part in ("train", "val", "test"):
        np.testing.assert_array_equal(shuffled.windows[part].ends, prepared.windows[part].ends)
    np.testing.assert_allclose(shuffled.x_scaled, prepared.x_scaled)
    a, b = prepared.encoder.layout_, shuffled.encoder.layout_
    assert sorted(map(tuple, a.pixels)) == sorted(map(tuple, b.pixels))
    assert not np.array_equal(a.pixels, b.pixels)
    assert not np.allclose(shuffled.frames, prepared.frames)


def test_reencode_with_same_encoder_is_identity(setup):
    raw, prepared, _ = setup
    again = reencode(prepared, prepared.encoder, raw.x)
    np.testing.assert_allclose(again.frames, prepared.frames, rtol=1e-6, atol=1e-6)


def test_default_image_models_build(setup):
    _, _, data = setup
    models = default_image_models(TrainConfig(epochs=1), include_tau=True)
    assert set(models) == {"convlstm", "simvp", "predformer", "tau"}
    for model in models.values():
        net = model.model_cls.from_data(data, **model.model_kwargs)
        frames, y_hist = _batch(data, n=2)
        assert net(frames, y_hist).shape == (2, data.n_horizons, data.n_targets)


def test_layout_control_rows(setup):
    raw, prepared, _ = setup
    cls, kwargs = SMALL["convlstm"]
    models = {"convlstm": TorchForecaster(cls, TrainConfig(epochs=1, max_train_batches=2), **kwargs)}
    rows = run_layout_control(models, prepared, raw.x, seeds=(0,), shuffle_seeds=(1,), parts=("test",))
    assert {r["layout"] for r in rows} == {"similarity", "shuffled-1"}
    assert {r["model"] for r in rows} == {"convlstm", "convlstm+shuffled"}


def test_image_model_learns_the_moving_front():
    _, prepared = _prepare(n_steps=1600, n_sensors=64)
    data = make_benchmark_data(prepared)
    cls, kwargs = SMALL["convlstm"]
    train = TrainConfig(epochs=25, batch_size=32, lr=3e-3, patience=5)
    model = TorchForecaster(cls, train, seed=0, **kwargs).fit(data)
    naive = SeasonalNaive().fit(data)

    def mse(m):
        rows = evaluate(m.predict(data, "test"), data, "test")
        return {r["horizon"]: r["mse"] for r in rows if r["scale"] == "scaled"}

    learned, base = mse(model), mse(naive)
    assert learned[6] < 0.8 * base[6], (learned, base)

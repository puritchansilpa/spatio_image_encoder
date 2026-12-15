import dataclasses

import numpy as np
import pytest

from spatio_image_encoder import (
    ChronologicalSplit,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    SpatialTimeSeriesEncoder,
    WindowSpec,
    make_clustered_exogenous,
    prepare_data,
)
from spatio_image_encoder.benchmarks import (
    LagRidge,
    SeasonalNaive,
    default_baselines,
    evaluate,
    lag_features,
    make_benchmark_data,
    results_table,
    run_benchmark,
    similarity_graph,
)


def _prepare(n_steps=1200, horizons=(1, 6), seq_len=12, target_history=None, n_clusters=4, vars_per_cluster=8):
    data = make_clustered_exogenous(n_steps=n_steps, n_clusters=n_clusters, vars_per_cluster=vars_per_cluster, seed=0)
    enc = SpatialTimeSeriesEncoder(
        EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(16, 16)))
    )
    spec = WindowSpec(seq_len=seq_len, horizons=horizons, target_history=target_history)
    split = ChronologicalSplit.from_ratios(n_steps, 0.6, 0.2)
    return data, prepare_data(data.x, data.y, enc, spec, split)


@pytest.fixture(scope="module")
def setup():
    raw, prepared = _prepare()
    return raw, prepared, make_benchmark_data(prepared)


# ---------------------------------------------------------------- data


def test_benchmark_windows_match_image_windows(setup):
    _, prepared, data = setup
    for part in ("train", "val", "test"):
        np.testing.assert_array_equal(data.ends[part], prepared.windows[part].ends)
        np.testing.assert_allclose(data.targets(part), prepared.windows[part].targets(), rtol=1e-6)


def test_benchmark_x_is_what_the_value_channel_draws(setup):
    raw, prepared, data = setup
    np.testing.assert_allclose(data.x, prepared.encoder.scale(raw.x), rtol=1e-6, atol=1e-6)
    assert data.lookback == prepared.spec.history_len


def test_lookback_longer_than_shared_windows_raises(setup):
    _, prepared, _ = setup
    with pytest.raises(ValueError, match="target_history"):
        make_benchmark_data(prepared, lookback=500)


def test_longer_lookback_via_target_history():
    _, prepared = _prepare(target_history=24)
    data = make_benchmark_data(prepared, lookback=24)
    assert data.windows("train")[0].shape[1] == 24


def test_similarity_graph_uses_training_rows_only(setup):
    _, _, data = setup
    adj = similarity_graph(data, k=5)
    n = data.n_exog + data.n_targets
    assert adj.shape == (n, n)
    assert np.all(np.diag(adj) == 0)
    assert np.all((adj > 0).sum(axis=1) <= 5)
    changed = dataclasses.replace(data, x=data.x.copy(), y=data.y.copy())
    changed.x[data.split.train_end :] = np.random.default_rng(1).normal(size=changed.x[data.split.train_end :].shape)
    np.testing.assert_array_equal(similarity_graph(changed, k=5), adj)


def test_similarity_graph_links_same_cluster(setup):
    raw, _, data = setup
    adj = similarity_graph(data, k=3)[: data.n_exog, : data.n_exog]
    rows, cols = np.nonzero(adj)
    assert np.mean(raw.cluster[rows] == raw.cluster[cols]) > 0.9


# ----------------------------------------------------------- classical


def test_seasonal_naive(setup):
    _, _, data = setup
    pred = SeasonalNaive(season=1).predict(data, "test")
    last = data.y[data.ends["test"]]
    np.testing.assert_allclose(pred[:, 0], last)
    np.testing.assert_allclose(pred[:, 1], last)
    weekly = SeasonalNaive(season=4).predict(data, "test")  # h=1 -> t-3, h=6 -> t+6-8 = t-2
    np.testing.assert_allclose(weekly[:, 0], data.y[data.ends["test"] - 3])
    np.testing.assert_allclose(weekly[:, 1], data.y[data.ends["test"] - 2])


def test_lag_features_are_causal(setup):
    _, _, data = setup
    feats = lag_features(data, "val")
    cutoff = int(data.ends["val"][len(data.ends["val"]) // 2])
    changed = dataclasses.replace(data, x=data.x.copy(), y=data.y.copy())
    changed.x[cutoff + 1 :] += 100.0
    changed.y[cutoff + 1 :] += 100.0
    keep = data.ends["val"] <= cutoff
    np.testing.assert_array_equal(lag_features(changed, "val")[keep], feats[keep])
    np.testing.assert_allclose(feats[:, 0], data.y[data.ends["val"], 0])  # lag 0 first


def _mse_at(pred, data, horizon):
    rows = evaluate(pred, data, "test")
    return next(r["mse"] for r in rows if r["scale"] == "scaled" and r["horizon"] == horizon)


def test_ridge_uses_exogenous_signal(setup):
    """At 6 steps the lead-6 and lead-24 clusters are informative; the target history alone is not enough."""
    _, _, data = setup
    naive = _mse_at(SeasonalNaive().predict(data, "test"), data, 6)
    with_exog = _mse_at(LagRidge().fit(data).predict(data, "test"), data, 6)
    without = _mse_at(LagRidge(use_exog=False).fit(data).predict(data, "test"), data, 6)
    assert with_exog < 0.85 * min(without, naive)


def test_ridge_alpha_is_chosen_per_horizon(setup):
    _, _, data = setup
    model = LagRidge().fit(data)
    assert model.alpha_.shape == (data.n_horizons * data.n_targets,)


def test_lightgbm_beats_naive(setup):
    pytest.importorskip("lightgbm")
    from spatio_image_encoder.benchmarks import LagLightGBM

    _, _, data = setup
    model = LagLightGBM(params={"n_estimators": 300}).fit(data)
    pred = model.predict(data, "test")
    assert pred.shape == data.targets("test").shape
    naive = evaluate(SeasonalNaive().predict(data, "test"), data, "test")[0]["mse"]
    assert evaluate(pred, data, "test")[0]["mse"] < naive


def test_evaluate_reports_both_scales(setup):
    _, _, data = setup
    rows = evaluate(data.targets("test"), data, "test")
    assert {r["scale"] for r in rows} == {"scaled", "original"}
    assert {r["horizon"] for r in rows} == {"all", 1, 6}
    assert all(r["mse"] == 0 and r["mae"] == 0 for r in rows)


# --------------------------------------------------------------- neural

SMALL = {"d_model": 16, "d_ff": 32, "n_heads": 2, "e_layers": 1, "dropout": 0.0}


def _torch_models():
    torch = pytest.importorskip("torch")
    from spatio_image_encoder.benchmarks.nn import MTGNN, ITransformer, PatchTST, TimeXer

    return torch, {
        "timexer": (TimeXer, SMALL),
        "itransformer": (ITransformer, SMALL),
        "patchtst": (PatchTST, SMALL),
        "mtgnn": (MTGNN, {"conv_channels": 8, "residual_channels": 8, "skip_channels": 8, "end_channels": 8, "graph_k": 4}),
    }


@pytest.mark.parametrize("name", ["timexer", "itransformer", "patchtst", "mtgnn"])
@pytest.mark.parametrize("n_targets", [1, 2])
def test_network_output_shape(setup, name, n_targets):
    torch, models = _torch_models()
    _, _, data = setup
    if n_targets == 2:
        data = dataclasses.replace(data, y=np.repeat(data.y, 2, axis=1), target_mean=np.zeros(2), target_std=np.ones(2))
    cls, kwargs = models[name]
    net = cls.from_data(data, **kwargs).eval()
    x, y_hist = data.windows("val")
    out = net(torch.as_tensor(x[:5]), torch.as_tensor(y_hist[:5]))
    assert out.shape == (5, data.n_horizons, n_targets)


@pytest.mark.parametrize("name", ["timexer", "itransformer", "patchtst", "mtgnn"])
def test_network_predictions_are_causal(setup, name):
    _, models = _torch_models()
    from spatio_image_encoder.benchmarks.nn import TorchForecaster, TrainConfig

    _, _, data = setup
    cls, kwargs = models[name]
    model = TorchForecaster(cls, TrainConfig(epochs=1, max_train_batches=2, device="cpu"), **kwargs).fit(data)
    pred = model.predict(data, "test")
    cutoff = int(data.ends["test"][len(data.ends["test"]) // 2])
    changed = dataclasses.replace(data, x=data.x.copy(), y=data.y.copy())
    changed.x[cutoff + 1 :] = 50.0
    changed.y[cutoff + 1 :] = 50.0
    keep = data.ends["test"] <= cutoff
    np.testing.assert_allclose(model.predict(changed, "test")[keep], pred[keep], rtol=1e-5, atol=1e-6)


def test_patchtst_ignores_exogenous(setup):
    torch, models = _torch_models()
    from spatio_image_encoder.benchmarks.nn import PatchTST

    _, _, data = setup
    net = PatchTST.from_data(data, **SMALL).eval()
    x, y_hist = (torch.as_tensor(a[:4]) for a in data.windows("val"))
    torch.testing.assert_close(net(x, y_hist), net(torch.randn_like(x), y_hist))


@pytest.mark.parametrize("name", ["timexer", "itransformer"])
def test_variable_tokens_are_permutation_equivariant(setup, name):
    """Published iTransformer/TimeXer cannot tell exogenous variables apart by identity."""
    torch, models = _torch_models()
    _, _, data = setup
    cls, kwargs = models[name]
    x, y_hist = (torch.as_tensor(a[:4]) for a in data.windows("val"))
    perm = torch.randperm(x.shape[-1], generator=torch.Generator().manual_seed(0))
    faithful = cls.from_data(data, **kwargs).eval()
    torch.testing.assert_close(faithful(x[..., perm], y_hist), faithful(x, y_hist), rtol=1e-4, atol=1e-5)
    with_identity = cls.from_data(data, identity_embedding=True, **kwargs).eval()
    with torch.no_grad():  # the 0.02-scale initial vectors barely move an untrained net
        for name_, param in with_identity.named_parameters():
            if "identity" in name_:
                param.normal_()
    assert not torch.allclose(with_identity(x[..., perm], y_hist), with_identity(x, y_hist), atol=1e-4)


def test_timexer_learns_from_exogenous_lead():
    """A 6-step forecast needs the lead-6 and lead-24 clusters.

    Synthetic columns are shuffled and look alike, so the identity-embedding
    variant is used: the published model cannot tell which ones matter.
    """
    _, models = _torch_models()
    from spatio_image_encoder.benchmarks.nn import TimeXer, TorchForecaster, TrainConfig

    _, prepared = _prepare(n_steps=4000, horizons=(6,))
    data = make_benchmark_data(prepared)
    cfg = TrainConfig(epochs=60, patience=10, device="cpu")
    model = TorchForecaster(TimeXer, cfg, identity_embedding=True, use_norm=False, **SMALL).fit(data)

    def mse(m):
        return evaluate(m.predict(data, "test"), data, "test")[0]["mse"]

    target_only = mse(LagRidge(use_exog=False).fit(data))
    with_exog = mse(LagRidge().fit(data))
    assert mse(model) < 0.9 * min(target_only, mse(SeasonalNaive()))  # it uses the exogenous variables
    assert mse(model) < 1.15 * with_exog  # and about as well as ridge does
    assert model.history_.best_epoch >= 0


def test_run_benchmark_table(setup):
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    from spatio_image_encoder.benchmarks.nn import TrainConfig

    _, _, data = setup
    models = default_baselines(train=TrainConfig(epochs=1, max_train_batches=2, device="cpu"), d_model=16, d_ff=32)
    models["lightgbm"].params["n_estimators"] = 20
    models["mtgnn"].model_kwargs.update(conv_channels=8, residual_channels=8, skip_channels=8, end_channels=8)
    rows = run_benchmark(models, data, seeds=(0, 1), parts=("test",))
    assert {r["model"] for r in rows} == set(models)
    assert all(m.model_ is None for m in models.values() if hasattr(m, "model_"))  # templates stay unfitted
    table = results_table(rows)
    assert table.count("\n") == len(models) + 1
    assert "patchtst | no" in table


def test_default_baselines_without_torch():
    models = default_baselines(include_torch=False)
    assert set(models) == {"seasonal_naive", "ridge", "lightgbm"}

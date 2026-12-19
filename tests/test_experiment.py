import csv

import numpy as np
import pytest

pytest.importorskip("torch")

from spatio_image_encoder import ChronologicalSplit, EncoderConfig, LayoutConfig, RenderConfig, WindowSpec  # noqa: E402
from spatio_image_encoder.benchmarks import SeasonalNaive, results_table  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TrainConfig  # noqa: E402
from spatio_image_encoder.datasets import load_wind  # noqa: E402
from spatio_image_encoder.experiment import (  # noqa: E402
    Job,
    default_jobs,
    layout_control_table,
    main,
    read_results,
    run_experiment,
)
from spatio_image_encoder.tuning import Selection, TuningProblem  # noqa: E402

TINY = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")


def write_wind_csv(path, n=500, n_turbines=12, n_masts=2, seed=0):
    """A small file in the layout of the wind CSV: Time, Turbine<i>_Power/_Speed, Mast<j>_Speed/_Direction."""
    rng = np.random.default_rng(seed)
    wind = 8 + np.cumsum(rng.normal(0, 0.3, n))
    header = ["Time"]
    cols = []
    for i in range(1, n_turbines + 1):
        speed = np.clip(wind + rng.normal(0, 0.5, n) + 0.1 * i, 0, None)
        power = np.clip(((speed - 3) / 9), 0, 1) ** 3
        header += [f"Turbine{i}_Power", f"Turbine{i}_Speed"]
        cols += [power, speed]
    for j in range(1, n_masts + 1):
        header += [f"Mast{j}_Speed", f"Mast{j}_Direction"]
        cols += [wind + rng.normal(0, 0.3, n), (200 + np.cumsum(rng.normal(0, 3, n))) % 360]
    times = np.datetime64("2020-01-01T00:00") + np.arange(n) * np.timedelta64(1, "h")
    order = rng.permutation(n)  # rows out of order: the loader sorts by time
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for t in order:
            w.writerow([str(times[t]).replace("T", " ")] + [f"{c[t]:.5f}" for c in cols])
    return header


@pytest.fixture(scope="module")
def wind_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("wind") / "Wind Spatio-Temporal Dataset - Filled.csv"
    write_wind_csv(path)
    return path


def test_load_wind_splits_exogenous_and_target(wind_csv):
    wind = load_wind(wind_csv)
    assert wind.n_turbines == 12 and wind.n_masts == 2
    assert wind.x.shape == (500, 12 + 2 + 2 * 2)  # turbine speeds, mast speeds, direction sin/cos
    assert not any("Power" in c for c in wind.columns)
    assert wind.check_leakage
    assert np.all(np.diff(wind.time) == np.timedelta64(60, "m"))
    sin, cos = wind.x[:, wind.columns.index("Mast1_Direction_sin")], wind.x[:, wind.columns.index("Mast1_Direction_cos")]
    np.testing.assert_allclose(sin**2 + cos**2, 1.0, atol=1e-9)
    with open(wind_csv) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["Time"])
    total = [sum(float(r[f"Turbine{i}_Power"]) for i in range(1, 13)) for r in rows]
    np.testing.assert_allclose(wind.y, total, atol=1e-4)
    assert "12 turbines" in wind.summary()


def test_load_wind_with_power_turns_leakage_check_off(wind_csv):
    wind = load_wind(wind_csv, exog="speed+power")
    assert wind.x.shape[1] == 18 + 12 and not wind.check_leakage
    np.testing.assert_allclose(wind.x[:, -12:].sum(axis=1), wind.y, atol=1e-9)
    with pytest.raises(ValueError):
        load_wind(wind_csv, exog="power")


@pytest.fixture(scope="module")
def problem(wind_csv):
    wind = load_wind(wind_csv)
    enc = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8)))
    return TuningProblem(wind.x, wind.y, WindowSpec(seq_len=6, horizons=(1, 6)),
                         ChronologicalSplit.from_ratios(len(wind.y), 0.6, 0.2), enc, check_leakage=wind.check_leakage)


def test_default_jobs_cover_baselines_backbones_and_control():
    labels = [j.label for j in default_jobs(TINY)]
    for name in ("seasonal_naive", "ridge", "lightgbm", "timexer", "itransformer", "patchtst", "mtgnn",
                 "itransformer_id", "convlstm", "simvp", "predformer",
                 "convlstm+shuffled", "simvp+shuffled", "predformer+shuffled"):
        assert name in labels
    shuffled = [j for j in default_jobs(TINY) if j.label.endswith("+shuffled")]
    assert all(j.layout == "shuffled" for j in shuffled)
    sel = Selection("ridge", "similarity", {"exog_lags": "short"})
    ridge = next(j for j in default_jobs(TINY, selections=[sel]) if j.label == "ridge")
    assert ridge.model.exog_lags == (0, 1, 2, 3)


def test_every_job_trains_on_wind_data(problem, tmp_path):
    jobs = default_jobs(TINY)
    rows = run_experiment(problem, tmp_path, jobs, seeds=(0,), log=lambda s: None, dataset="wind")
    labels = {j.label for j in jobs}
    assert {r["model"] for r in rows} == labels
    test = [r for r in rows if r["part"] == "test" and r["scale"] == "scaled" and r["horizon"] == "all"]
    assert len(test) == len(labels) and all(np.isfinite(r["mse"]) for r in test)
    assert all(r["dataset"] == "wind" for r in rows)
    assert (tmp_path / "predictions" / "simvp+shuffled__seed0.npz").exists()
    assert "simvp" in results_table(rows)
    table = layout_control_table(rows)
    assert all(name in table for name in ("convlstm", "simvp", "predformer"))


def test_experiment_resumes_and_refuses_other_setups(problem, tmp_path):
    jobs = [Job("seasonal_naive", SeasonalNaive()), Job("ridge", default_jobs(TINY, image_models=())[1].model)]
    messages = []
    run_experiment(problem, tmp_path, jobs[:1], seeds=(0, 1), log=messages.append)
    rows = run_experiment(problem, tmp_path, jobs, seeds=(0, 1, 2), log=messages.append)
    assert any("2 of 6 runs already" in m for m in messages)
    assert len({(r["model"], r["seed"]) for r in rows}) == 6
    other = TuningProblem(problem.x_exog[:-1], problem.y[:-1], problem.spec,
                          ChronologicalSplit.from_ratios(len(problem.y) - 1, 0.6, 0.2), problem.encoder)
    with pytest.raises(ValueError, match="different"):
        run_experiment(other, tmp_path, jobs, seeds=(0,), log=lambda s: None)


def test_max_hours_stops_before_a_run_that_would_not_fit(problem, tmp_path):
    jobs = [Job("seasonal_naive", SeasonalNaive())]
    run_experiment(problem, tmp_path, jobs, seeds=(0,), log=lambda s: None)
    messages = []
    rows = run_experiment(problem, tmp_path, jobs, seeds=(0, 1), max_hours=0.0, log=messages.append)
    assert any("stopping" in m for m in messages)
    assert {r["seed"] for r in rows} == {0}  # seed 1 was not started


def test_read_results_types(problem, tmp_path):
    run_experiment(problem, tmp_path, [Job("seasonal_naive", SeasonalNaive())], seeds=(0,), log=lambda s: None)
    rows = read_results(tmp_path / "results.csv")
    r = rows[0]
    assert isinstance(r["mse"], float) and isinstance(r["seed"], int) and r["n_parameters"] is None
    assert {row["horizon"] for row in rows} == {"all", 1, 6}


def test_command_line(wind_csv, tmp_path, capsys):
    main(["--dataset", "wind", "--csv", str(wind_csv), "--out", str(tmp_path), "--seeds", "1", "--seq-len", "6",
          "--horizons", "1,6", "--resolution", "8", "--models", "seasonal_naive,ridge", "--epochs", "1"])
    out = capsys.readouterr().out
    assert "ridge" in out and "horizon 6" in out


def test_command_line_uci(tmp_path, capsys):
    from test_datasets import write_air_quality_csv, write_appliances_csv

    app, aq = tmp_path / "energydata_complete.csv", tmp_path / "AirQualityUCI.csv"
    write_appliances_csv(app)
    write_air_quality_csv(aq)
    for name, path, extra in (("appliances", app, ["--freq", "10min"]), ("air_quality", aq, ["--target", "NO2(GT)"])):
        main(["--dataset", name, "--csv", str(path), "--out", str(tmp_path / name), "--seeds", "1", "--seq-len", "6",
              "--horizons", "1,6", "--resolution", "8", "--models", "seasonal_naive,ridge,simvp,simvp+shuffled",
              "--epochs", "1", *extra])
        out = capsys.readouterr().out
        assert out.startswith(name) and "| simvp+shuffled |" in out
        assert "| simvp |" in out.split("layout control")[1]  # the paired similarity-vs-shuffled row

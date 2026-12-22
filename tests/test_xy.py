import csv

import numpy as np
import pytest

from spatio_image_encoder import ChronologicalSplit, WindowSpec
from spatio_image_encoder.datasets import load_dataset, load_xy

STATIONS = ("Aotizhongxin", "Guanyuan", "Dongsi")
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def write_station_pair(folder, n=600, seed=0):
    """X_raw.csv / y_raw.csv in the layout of a multi-station hourly table, with gaps and a compass column."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 50 + 30 * np.sin(2 * np.pi * t / 24) + np.cumsum(rng.normal(0, 3, n))
    hours = np.datetime64("2013-03-01T00:00") + t * np.timedelta64(1, "h")
    calendar = [[str(h.astype(object).year), str(h.astype(object).month), str(h.astype(object).day),
                 str(h.astype(object).hour)] for h in hours]
    x_head, y_head = ["No", "year", "month", "day", "hour"], ["No", "year", "month", "day", "hour"]
    x_cols, y_cols = [], []
    for k, station in enumerate(STATIONS):
        pm25 = np.clip(base * (1 + 0.1 * k) + rng.normal(0, 8, n), 1, None)
        pm10 = pm25 * 1.3 + rng.normal(0, 10, n)
        temp = 10 + 8 * np.sin(2 * np.pi * (t - 6) / 24) + rng.normal(0, 1, n)
        wd = [COMPASS[i] for i in rng.integers(0, 8, n)]
        x_head += [f"PM10_{station}", f"TEMP_{station}", f"wd_{station}", f"EMPTY_{station}"]
        x_cols += [list(pm10), list(temp), wd, [""] * n]
        y_head.append(f"PM2.5_{station}")
        y_cols.append(list(pm25))
    with open(folder / "X_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(x_head)
        for i in range(n):
            row = [str(i + 1), *calendar[i]]
            for col in x_cols:
                v = col[i]
                row.append("" if (isinstance(v, float) and i % 97 == 5) else (v if isinstance(v, str) else f"{v:.2f}"))
            w.writerow(row)
    with open(folder / "y_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(y_head)
        for i in range(n):
            w.writerow([str(i + 1), *calendar[i]] + ["NA" if i == 300 else f"{col[i]:.1f}" for col in y_cols])
    return folder / "X_raw.csv", folder / "y_raw.csv"


def test_station_pair_is_cleaned(tmp_path):
    x_path, y_path = write_station_pair(tmp_path)
    data = load_xy(x_path, y_path)
    assert data.y.shape == (600, 3) and data.target == ", ".join(f"PM2.5_{s}" for s in STATIONS)
    assert data.step == "60 min" and str(data.time[0]).startswith("2013-03-01T00:00")
    assert "No" not in data.columns and "year" not in data.columns
    assert {"wd_Guanyuan_sin", "wd_Guanyuan_cos", "PM10_Guanyuan", "TEMP_Guanyuan"} <= set(data.columns)
    assert not any(c.startswith("EMPTY") for c in data.columns)  # all missing: dropped
    assert len(data.columns) == 3 * 4
    assert np.isnan(data.y[300]).all()
    one = load_xy(x_path, y_path, target="PM2.5_Guanyuan")
    assert one.y.shape == (600,)
    summary = data.summary()
    assert "compass column" in summary and "dropped" in summary
    with pytest.raises(ValueError):
        load_xy(x_path, y_path, target="PM2.5_Nowhere")


def test_plain_pair_without_time(tmp_path):
    rng = np.random.default_rng(1)
    np.savetxt(tmp_path / "X.csv", rng.normal(size=(200, 5)), delimiter=",", header="a,b,c,d,e", comments="")
    np.savetxt(tmp_path / "y.csv", rng.normal(size=(200, 1)), delimiter=",", header="target", comments="")
    data = load_dataset("xy", tmp_path / "X.csv", y_path=tmp_path / "y.csv")
    assert data.x.shape == (200, 5) and data.y.shape == (200,) and data.step == "row"
    np.savetxt(tmp_path / "y.csv", rng.normal(size=(150, 1)), delimiter=",", header="target", comments="")
    with pytest.raises(ValueError, match="rows"):
        load_xy(tmp_path / "X.csv", tmp_path / "y.csv")


def test_multi_target_runs_through_the_models(tmp_path):
    pytest.importorskip("torch")
    from spatio_image_encoder import EncoderConfig, LayoutConfig, RenderConfig
    from spatio_image_encoder.benchmarks.nn.training import TrainConfig
    from spatio_image_encoder.experiment import default_jobs, run_experiment
    from spatio_image_encoder.tuning import TuningProblem

    data = load_xy(*write_station_pair(tmp_path))
    problem = TuningProblem(data.x, data.y, WindowSpec(seq_len=6, horizons=(1, 6)),
                            ChronologicalSplit.from_ratios(len(data.y), 0.6, 0.2),
                            EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8))),
                            check_leakage=data.check_leakage)
    tiny = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
    wanted = {"seasonal_naive", "ridge", "lightgbm", "itransformer", "mtgnn", "simvp", "simvp+shuffled"}
    jobs = [j for j in default_jobs(tiny, image_models=("simvp",)) if j.label in wanted]
    rows = run_experiment(problem, tmp_path / "out", jobs, seeds=(0,), log=lambda *_: None)
    assert {r["model"] for r in rows} == wanted
    assert all(np.isfinite(r["mse"]) for r in rows)


def test_command_line_xy(tmp_path, capsys):
    pytest.importorskip("torch")
    from spatio_image_encoder.experiment import main

    x_path, _ = write_station_pair(tmp_path)
    main(["--dataset", "xy", "--csv", str(x_path), "--target", "PM2.5_Guanyuan,PM2.5_Dongsi", "--out",
          str(tmp_path / "out"), "--seeds", "1", "--seq-len", "6", "--horizons", "1,6", "--resolution", "8",
          "--models", "seasonal_naive,ridge", "--epochs", "1"])
    out = capsys.readouterr().out
    assert "target PM2.5_Guanyuan, PM2.5_Dongsi" in out and "| ridge |" in out


def test_wind_error_points_to_xy(tmp_path):
    from spatio_image_encoder.datasets import find_wind_csv

    write_station_pair(tmp_path, n=50)
    with pytest.raises(FileNotFoundError, match='DATASET = "xy"'):
        find_wind_csv(tmp_path)

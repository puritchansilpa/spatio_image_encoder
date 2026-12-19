import csv

import numpy as np
import pytest

from spatio_image_encoder import ChronologicalSplit, EncoderConfig, LayoutConfig, RenderConfig, WindowSpec, prepare_data
from spatio_image_encoder.datasets import (
    APPLIANCES_WEATHER,
    load_air_quality,
    load_appliances,
    load_dataset,
)
from spatio_image_encoder.encoder import SpatialTimeSeriesEncoder

APPLIANCES_HEADER = ["date", "Appliances", "lights"] + [f"{k}{i}" for i in range(1, 10) for k in ("T", "RH_")] + [
    "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "rv1", "rv2"]
AQ_HEADER = ["Date", "Time", "CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "C6H6(GT)", "PT08.S2(NMHC)", "NOx(GT)",
             "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]


def write_appliances_csv(path, hours=60, seed=0):
    """The layout of energydata_complete.csv: quoted values, 10-minute rows, weather interpolated between hours."""
    rng = np.random.default_rng(seed)
    n = hours * 6 + 1
    times = np.datetime64("2016-01-11T17:00") + np.arange(n) * np.timedelta64(10, "m")
    hourly = rng.normal(5, 2, (hours + 1, 6))
    weather = np.array([[np.interp(k / 6, np.arange(hours + 1), hourly[:, j]) for j in range(6)] for k in range(n)])
    indoor = 20 + np.cumsum(rng.normal(0, 0.1, (n, 18)), axis=0)
    appliances = np.round(np.exp(rng.normal(4, 0.6, n)), 0) + 10
    lights = rng.choice([0, 10, 20], n)
    rv = rng.uniform(0, 50, n)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(APPLIANCES_HEADER)
        for k in range(n):
            vals = [f"{appliances[k]:4.0f}", lights[k], *indoor[k], *weather[k], rv[k], rv[k]]
            w.writerow([str(times[k]).replace("T", " ") + ":00"] + [str(v) for v in vals])
    return times, hourly, appliances


def write_air_quality_csv(path, n=400, seed=0):
    """The layout of AirQualityUCI.csv: ';' separated, decimal commas, -200 missing, empty trailing columns and rows."""
    rng = np.random.default_rng(seed)
    times = np.datetime64("2004-03-10T18") + np.arange(n) * np.timedelta64(1, "h")
    co = np.abs(2 + np.cumsum(rng.normal(0, 0.2, n)))
    vals = {
        "CO(GT)": co, "PT08.S1(CO)": 1000 + 100 * co + rng.normal(0, 20, n), "NMHC(GT)": rng.uniform(50, 300, n),
        "C6H6(GT)": 5 * co + rng.normal(0, 1, n), "PT08.S2(NMHC)": 900 + 50 * co + rng.normal(0, 5, n), "NOx(GT)": 100 * co + rng.normal(0, 10, n),
        "PT08.S3(NOx)": 1100 - 60 * co + rng.normal(0, 5, n), "NO2(GT)": 50 + 20 * co + rng.normal(0, 5, n), "PT08.S4(NO2)": 1500 + rng.normal(0, 50, n),
        "PT08.S5(O3)": 1000 + 80 * co + rng.normal(0, 5, n), "T": 15 + rng.normal(0, 3, n), "RH": 50 + rng.normal(0, 10, n),
        "AH": 0.8 + rng.normal(0, 0.1, n),
    }
    vals["NMHC(GT)"][40:] = -200          # mostly missing, as in the real file
    vals["CO(GT)"][rng.choice(n, 30, replace=False)] = -200
    vals["T"][100:110] = -200             # a sensor outage
    skip = set(range(200, 205))           # five hours absent from the file
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(";".join(AQ_HEADER) + ";;\n")
        for k in range(n):
            if k in skip:
                continue
            t = times[k].astype(object)
            row = [t.strftime("%d/%m/%Y"), t.strftime("%H.%M.%S")]
            row += [(f"{vals[c][k]:.1f}" if vals[c][k] != -200 else "-200").replace(".", ",") for c in AQ_HEADER[2:]]
            f.write(";".join(row) + ";;\n")
        f.write(";" * 16 + "\n" + ";" * 16 + "\n")
    return times, vals


@pytest.fixture(scope="module")
def appliances_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("app") / "energydata_complete.csv"
    return path, write_appliances_csv(path)


@pytest.fixture(scope="module")
def air_quality_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("aq") / "AirQualityUCI.csv"
    return path, write_air_quality_csv(path)


def test_appliances_holds_weather_and_drops_duplicate(appliances_csv):
    path, (times, hourly, appliances) = appliances_csv
    d = load_appliances(path)
    assert "rv2" not in d.columns and "rv1" in d.columns and "Appliances" not in d.columns
    assert d.x.shape == (len(times), 26)
    for j, name in enumerate(APPLIANCES_WEATHER):
        col = d.x[:, d.columns.index(name)]
        np.testing.assert_allclose(col, np.repeat(hourly[:, j], 6)[: len(times)], atol=1e-9)  # last reading, never the next
    np.testing.assert_allclose(d.y, np.log1p(appliances))
    np.testing.assert_allclose(d.inverse_target(d.y), appliances)
    raw = load_appliances(path, target_transform=None, include_lights=False, include_random=False)
    np.testing.assert_allclose(raw.y, appliances)
    assert "lights" not in raw.columns and "rv1" not in raw.columns


def test_appliances_hourly_uses_only_the_past_hour(appliances_csv):
    path, (times, hourly, appliances) = appliances_csv
    d = load_appliances(path, freq="1h", target_transform=None)
    assert len(d.y) == len(hourly) - 1 and d.time[0] == times[0] + np.timedelta64(1, "h")
    np.testing.assert_allclose(d.y, appliances[1:].reshape(-1, 6).mean(axis=1))
    np.testing.assert_allclose(d.x[:, d.columns.index("T_out")], hourly[1:, 0])


def test_air_quality_cleaning(air_quality_csv):
    path, (times, vals) = air_quality_csv
    d = load_air_quality(path)
    assert len(d.time) == len(times) and np.all(np.diff(d.time) == np.timedelta64(1, "h"))
    assert "NMHC(GT)" not in d.columns and "CO(GT)" not in d.columns
    assert len(d.columns) == 11  # 13 value columns - target - NMHC(GT)
    assert np.isnan(d.y).sum() == 30 + 5
    assert np.isnan(d.x[100:110, d.columns.index("T")]).all()
    assert np.isnan(d.x[200:205]).all()
    ok = ~np.isnan(d.y)
    np.testing.assert_allclose(d.y[ok], np.round(vals["CO(GT)"], 1)[ok], atol=1e-9)
    assert (d.x[~np.isnan(d.x)] != -200).all()
    sensors = load_air_quality(path, exog="sensors", target="NO2(GT)")
    assert sensors.columns == ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]
    with pytest.raises(ValueError):
        load_air_quality(path, target="NMHC(GT)")


def test_missing_column_decision_uses_only_early_rows(tmp_path):
    path = tmp_path / "AirQualityUCI.csv"
    times, vals = write_air_quality_csv(path, n=400)
    # NMHC(GT) is observed only in the first 40 rows: missing on 90% of the first 70% -> dropped
    assert "NMHC(GT)" not in load_air_quality(path).columns
    assert "NMHC(GT)" in load_air_quality(path, max_missing=0.95).columns


@pytest.mark.parametrize("name", ["appliances", "air_quality"])
def test_loaded_data_goes_through_prepare_data(name, appliances_csv, air_quality_csv):
    path = appliances_csv[0] if name == "appliances" else air_quality_csv[0]
    d = load_dataset(name, path)
    n = len(d.y)
    split = ChronologicalSplit.from_ratios(n, 0.6, 0.2)
    enc = SpatialTimeSeriesEncoder(EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8))))
    prepared = prepare_data(d.x, d.y, enc, WindowSpec(seq_len=6, horizons=(1, 6)), split, check_leakage=d.check_leakage)
    assert np.isfinite(prepared.frames).all() and np.isfinite(prepared.x_scaled).all()
    train = prepared.y_scaled[: split.train_end]
    assert abs(np.nanmean(train)) < 1e-9 and abs(np.nanstd(train) - 1) < 1e-9  # normalised on train only
    for part in ("train", "val", "test"):
        w = prepared.windows[part]
        assert len(w.ends) > 0 and np.isfinite(w.targets()).all()
        assert all(np.isfinite(w[i]["y_hist"]).all() for i in range(0, len(w.ends), 7))

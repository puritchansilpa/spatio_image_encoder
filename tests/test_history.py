import csv

import numpy as np
import pytest

pytest.importorskip("torch")

from spatio_image_encoder import (  # noqa: E402
    ChronologicalSplit,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    WindowSpec,
    make_moving_front,
)
from spatio_image_encoder.benchmarks import SeasonalNaive  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TrainConfig  # noqa: E402
from spatio_image_encoder.experiment import (  # noqa: E402
    RESULT_FIELDS,
    Job,
    cost_summary,
    cost_table,
    default_jobs,
    read_results,
    run_experiment,
)
from spatio_image_encoder.history import (  # noqa: E402
    history_sweep,
    history_table,
    layout_gap_by_history,
    read_sweep,
    reference_scale,
    truncate_history,
)
from spatio_image_encoder.tuning import TuningProblem  # noqa: E402

TINY = TrainConfig(epochs=2, max_train_batches=2, batch_size=32, device="cpu")
QUIET = {"log": lambda *_: None}


@pytest.fixture(scope="module")
def problem():
    n = 800
    raw = make_moving_front(n_steps=n, n_sensors=20, seed=0)
    enc = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(12, 12)))
    return TuningProblem(raw.x, raw.y, WindowSpec(seq_len=6, horizons=(1, 6)), ChronologicalSplit.from_ratios(n, 0.6, 0.2), enc)


def _jobs():
    image = {j.label: j for j in default_jobs(TINY, baselines=False, image_models=("simvp",))}
    ridge = next(j for j in default_jobs(TINY, image_models=()) if j.label == "ridge")
    return [Job("seasonal_naive", SeasonalNaive()), ridge, image["simvp"], image["simvp+shuffled"]]


def test_truncate_keeps_val_and_test(problem):
    same, start = truncate_history(problem, 1.0)
    assert same is problem and start == 0
    short, start = truncate_history(problem, 0.25)
    assert short.split.train_end == 120 and start == 360
    assert short.split.val_end - short.split.train_end == problem.split.val_end - problem.split.train_end
    assert short.split.n - short.split.val_end == problem.split.n - problem.split.val_end
    np.testing.assert_array_equal(short.x_exog, problem.x_exog[start:])
    assert not short.check_leakage
    full, cut = problem.data({}, "similarity", None), short.data({}, "similarity", None)
    for part in ("val", "test"):
        np.testing.assert_array_equal(cut.ends[part] + start, full.ends[part])
    assert len(cut.ends["train"]) < len(full.ends["train"])
    with pytest.raises(ValueError):
        truncate_history(problem, 0.01)  # 5 rows: not one window
    with pytest.raises(ValueError):
        truncate_history(problem, 1.5)


def test_reference_scale_is_the_full_history_scaling(problem, tmp_path):
    mean, std = reference_scale(problem)
    rows = run_experiment(problem, tmp_path, [Job("seasonal_naive", SeasonalNaive())], seeds=(0,),
                          reference=(mean, std), **QUIET)
    pick = {(r["scale"], r["part"], r["horizon"]): r["mse"] for r in rows}
    assert pick[("reference", "test", "all")] == pytest.approx(pick[("scaled", "test", "all")])


def test_sweep_resumes_and_reuses_the_benchmark(problem, tmp_path):
    jobs = _jobs()
    bench = tmp_path / "bench"
    run_experiment(problem, bench, jobs, seeds=(0,), **QUIET)  # an earlier benchmark: no reference rows
    rows = history_sweep(problem, tmp_path / "sweep", jobs, fractions=(1.0, 0.3), seeds=(0, 1), full_dir=bench, **QUIET)
    assert {r["fraction"] for r in rows} == {1.0, 0.3}
    full = [r for r in rows if r["fraction"] == 1.0 and r["scale"] == "reference"]
    assert {(r["model"], r["seed"]) for r in full} == {(j.label, s) for j in jobs for s in (0, 1)}
    assert not (tmp_path / "sweep" / "frac_1").exists()  # fraction 1 went to the benchmark folder
    windows = {r["fraction"]: r["train_windows"] for r in rows}
    assert windows[0.3] < windows[1.0]

    messages = []
    again = history_sweep(problem, tmp_path / "sweep", jobs, fractions=(1.0, 0.3), seeds=(0, 1), full_dir=bench,
                          log=messages.append)
    assert len(again) == len(rows)
    assert not any("[1/" in m for m in messages)  # nothing retrained
    assert len(read_sweep(tmp_path / "sweep", (1.0, 0.3), bench)) == len(rows)

    table = history_table(rows)
    assert "| simvp |" in table and "shortest / full" in table and "x |" in table
    gap = layout_gap_by_history(rows)
    assert "| simvp |" in gap and "/2)" in gap
    assert "horizon" not in history_table(rows, horizon=6)  # per-horizon table works


def test_sweep_stops_at_max_hours(problem, tmp_path):
    messages = []
    history_sweep(problem, tmp_path, _jobs()[:1], fractions=(1.0, 0.3), seeds=(0,), max_hours=0.0,
                  log=messages.append)
    assert any("stopping" in m for m in messages)


def test_runs_record_their_cost(problem, tmp_path):
    jobs = _jobs()[:3]
    rows = run_experiment(problem, tmp_path, jobs, seeds=(0,), **QUIET)
    simvp = next(r for r in rows if r["model"] == "simvp" and r["part"] == "test")
    assert simvp["epochs"] == 2 and simvp["predict_seconds"] > 0 and simvp["n_windows"] > 0
    assert simvp["device"] == "cpu" and simvp["peak_gpu_mb"] is None
    naive = next(r for r in rows if r["model"] == "seasonal_naive")
    assert naive["epochs"] is None
    summary = {e["model"]: e for e in cost_summary(rows)}
    assert summary["simvp"]["seconds_per_epoch"] > 0 and summary["simvp"]["ms_per_1k_windows"] > 0
    assert summary["seasonal_naive"]["seconds_per_epoch"] is None
    table = cost_table(rows)
    assert "| simvp |" in table and "ms / 1k windows" in table


def test_results_from_an_older_version_still_append(problem, tmp_path):
    old = RESULT_FIELDS[: RESULT_FIELDS.index("best_epoch") + 1]
    run_experiment(problem, tmp_path, [Job("seasonal_naive", SeasonalNaive())], seeds=(0,), **QUIET)
    rows = read_results(tmp_path / "results.csv")
    with open(tmp_path / "results.csv", "w", newline="") as f:  # rewrite it with the old columns
        writer = csv.DictWriter(f, fieldnames=old, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    run_experiment(problem, tmp_path, [Job("seasonal_naive", SeasonalNaive())], seeds=(0, 1), **QUIET)
    rows = read_results(tmp_path / "results.csv")
    assert {r["seed"] for r in rows} == {0, 1}
    assert all(r["predict_seconds"] is None for r in rows)  # old columns kept, no misaligned values
    assert "| seasonal_naive |" in cost_table(rows)


def test_command_line_history(tmp_path, capsys):
    from spatio_image_encoder.experiment import main

    main(["--dataset", "moving_front", "--n-steps", "600", "--out", str(tmp_path), "--seeds", "1", "--seq-len", "6",
          "--horizons", "1,6", "--resolution", "16", "--epochs", "1", "--models", "seasonal_naive,ridge",
          "--history", "1,0.3"])
    out = capsys.readouterr().out
    assert "history sweep" in out and "| ridge |" in out and "0.3 (" in out


def test_figures_draw(problem, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spatio_image_encoder.plots import plot_cost, plot_history

    jobs = _jobs()
    rows = history_sweep(problem, tmp_path, jobs, fractions=(1.0, 0.3), seeds=(0,), **QUIET)
    ax = plot_history(rows, ["simvp", "simvp+shuffled", "ridge", "seasonal_naive"])
    assert len(ax.get_lines()) >= 4
    plt.close("all")
    full = [r for r in rows if r["fraction"] == 1.0]
    ax = plot_cost(full)
    assert {t.get_text() for t in ax.texts} >= {"simvp", "simvp+shuffled", "ridge"}
    plt.close("all")
    with pytest.raises(ValueError):
        plot_history(rows, [f"m{i}" for i in range(9)])

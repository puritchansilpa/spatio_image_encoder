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
from spatio_image_encoder.ablation import GROUPS, ablation_jobs, ablation_plan, ablation_table  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TrainConfig  # noqa: E402
from spatio_image_encoder.experiment import read_results, run_experiment  # noqa: E402
from spatio_image_encoder.layout import regular_grid  # noqa: E402
from spatio_image_encoder.tuning import TuningProblem, encoder_config  # noqa: E402

TINY = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
BASE = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(16, 16)))


@pytest.fixture(scope="module")
def problem():
    n = 500
    raw = make_moving_front(n_steps=n, n_sensors=30, seed=0)
    return TuningProblem(raw.x, raw.y, WindowSpec(seq_len=6, horizons=(1, 6)),
                         ChronologicalSplit.from_ratios(n, 0.6, 0.2), BASE)


def test_regular_grid_is_row_major_and_unique():
    pos = regular_grid(10, (16, 16))
    assert pos.shape == (10, 2)
    assert len({tuple(p) for p in pos}) == 10
    assert pos[:4].tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]  # 4 columns for 10 variables on a square


def test_grid_layout_keeps_column_order(problem):
    prepared = problem.prepared({"enc.layout": "grid"}, "similarity", None)
    pixels = prepared.encoder.layout_.pixels
    assert len({tuple(p) for p in pixels}) == len(pixels)
    flat = pixels[:, 0] * 1000 + pixels[:, 1]
    assert np.all(np.diff(flat) > 0)  # variable i comes before variable i+1 in reading order


def test_encoder_config_ablation_keys():
    cfg = encoder_config(BASE, {"enc.layout": "grid", "enc.size": "disk-volatility", "enc.static": "none"})
    assert cfg.layout.method == "grid"
    assert (cfg.render.splat, cfg.render.size_strategy) == ("disk", "volatility")
    assert cfg.channels.static == ()
    with pytest.raises(KeyError):
        encoder_config(BASE, {"enc.size": "huge"})


def test_blank_frames_keep_windows_and_static_channels(problem):
    full = problem.data({}, "similarity", None)
    blank = problem.data({"enc.exog": "off"}, "similarity", None)
    assert not np.any(blank.frames) and np.any(full.frames)
    assert blank.frames.shape == full.frames.shape
    np.testing.assert_array_equal(blank.static, full.static)
    for part in ("train", "val", "test"):
        np.testing.assert_array_equal(blank.ends[part], full.ends[part])
    np.testing.assert_array_equal(blank.y, full.y)


def test_plan_skips_duplicates_and_reports():
    plan = ablation_plan(BASE, 30)
    names = [a.name for a in plan.ablations]
    assert names[0] == "full"
    assert "layout:pca" in plan.skipped  # the reference already uses PCA
    assert "channels:value+velocity+acceleration" in plan.skipped  # the default dynamic channels
    assert "static:default" in plan.skipped
    assert {"layout:grid", "layout:shuffled", "exog:off", "static:none"} <= set(names)
    assert {a.group for a in plan.ablations} <= set(GROUPS) | {"reference"}
    assert "ablations" in plan.summary()
    only = ablation_plan(BASE, 30, names=["layout:grid"])
    assert [a.name for a in only.ablations] == ["full", "layout:grid"]
    with pytest.raises(ValueError):
        ablation_plan(BASE, 30, groups=["nope"])
    with pytest.raises(ValueError):
        ablation_plan(BASE, 30, names=["layout:nope"])


def test_plan_skips_sizes_that_do_not_fit():
    tight = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8)))
    plan = ablation_plan(tight, 60, groups=["size"])
    assert any("do not fit" in why for why in plan.skipped.values())


def test_ablation_run_and_table(problem, tmp_path):
    names = ["layout:grid", "layout:shuffled", "static:none", "exog:off", "size:gaussian-0.5"]
    plan = ablation_plan(BASE, problem.x_exog.shape[1], names=names)
    jobs = ablation_jobs(plan, ("simvp",), TINY)
    assert jobs[0].label == "simvp@full"
    assert {j.label for j in jobs[1:]} == {f"simvp@{n}" for n in names}
    run_experiment(problem, tmp_path, jobs, seeds=range(2), log=lambda *_: None)
    rows = read_results(tmp_path / "results.csv")
    assert {r["model"] for r in rows} == {j.label for j in jobs}
    assert (tmp_path / "predictions" / "simvp@layout-grid__seed0.npz").exists()
    table = ablation_table(rows, "simvp")
    assert {r["uses_exog"] for r in rows if r["model"] == "simvp@exog:off"} == {False}
    assert {r["uses_exog"] for r in rows if r["model"] == "simvp@full"} == {True}
    assert "**full**" in table and "| layout:grid |" in table and "/2 |" in table
    # tuned parameters (enc.* entries ignored) replace the defaults
    tuned = ablation_jobs(plan, ("simvp",), TINY, model_params={"simvp": {
        "hid_S": 16, "hid_T": 32, "N_T": 2, "mlp_ratio": 2.0, "drop_path": 0.0, "head_channels": 8, "d_hidden": 32,
        "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 32, "enc.resolution": "32x32"}})
    assert tuned[0].model is not jobs[0].model


def test_command_line_ablation(tmp_path, capsys):
    from spatio_image_encoder.experiment import main

    main(["--dataset", "moving_front", "--n-steps", "500", "--out", str(tmp_path), "--seeds", "1", "--seq-len", "6",
          "--horizons", "1,6", "--resolution", "16", "--epochs", "1", "--ablation-names", "layout:grid,exog:off"])
    out = capsys.readouterr().out
    assert "3 ablations" in out and "| layout:grid |" in out and "| exog:off |" in out and "horizon 6" in out

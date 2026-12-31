import pytest

pytest.importorskip("torch")

from spatio_image_encoder import ChronologicalSplit, EncoderConfig, LayoutConfig, RenderConfig, WindowSpec, make_moving_front  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TrainConfig  # noqa: E402
from spatio_image_encoder.campaign import CampaignSettings, campaign_plan, campaign_report, run_campaign  # noqa: E402
from spatio_image_encoder.experiment import read_results  # noqa: E402

TINY = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
N = 600
RAW = make_moving_front(n_steps=N, n_sensors=20, seed=0)
SPEC = WindowSpec(seq_len=6, horizons=(1, 6))
SPLIT = ChronologicalSplit.from_ratios(N, 0.6, 0.2)
ENC = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(12, 12)))
SETTINGS = CampaignSettings(
    seeds=(0, 1), image_models=("simvp",), only=("seasonal_naive", "ridge", "simvp", "simvp+shuffled"), train=TINY,
    history_fractions=(1.0, 0.3), history_seeds=(0,), ablation_names=("layout:grid", "exog:off"), ablation_seeds=(0,),
)


def test_campaign_runs_the_chosen_tasks_and_resumes(tmp_path):
    messages = []
    status = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("benchmark", "history", "ablation"),
                          settings=SETTINGS, encoder=ENC, log=messages.append)
    assert status.finished and status.state["tune"] == "not chosen"
    root = tmp_path / "default"
    bench = read_results(root / "benchmark" / "results.csv")
    assert {(r["model"], r["seed"]) for r in bench} == {(m, s) for m in SETTINGS.only for s in (0, 1)}
    assert (root / "history" / "frac_0.3" / "results.csv").exists()
    assert not (root / "history" / "frac_1").exists()  # the 100% point is the benchmark folder
    abl = read_results(root / "ablation" / "results.csv")
    assert {r["model"] for r in abl} == {"simvp@full", "simvp@layout:grid", "simvp@exog:off"}
    # order: seed 0 of the benchmark comes before the history sweep and the ablations
    first = next(i for i, m in enumerate(messages) if "history sweep" in m)
    assert any("benchmark: seed 0" in m for m in messages[:first])

    report = campaign_report(tmp_path, horizons=(1, 6))
    for heading in ("## Benchmark", "Layout control", "### Cost", "## History sweep", "## Ablations", "horizon 6"):
        assert heading in report

    messages = []
    again = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("benchmark", "history", "ablation"),
                         settings=SETTINGS, encoder=ENC, log=messages.append)
    assert again.finished
    assert not any(m.startswith("[1/") for m in messages)  # nothing retrained


def test_only_one_task(tmp_path):
    status = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("ablation",), settings=SETTINGS, encoder=ENC,
                          log=lambda *_: None)
    assert status.state == {"tune": "not chosen", "benchmark": "not chosen", "history": "not chosen", "ablation": "done"}
    assert not (tmp_path / "default" / "benchmark").exists()
    with pytest.raises(ValueError):
        run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("nope",), settings=SETTINGS)


def test_out_of_time_stops_cleanly(tmp_path):
    status = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("benchmark", "ablation"), settings=SETTINGS,
                          encoder=ENC, max_hours=0.0, log=lambda *_: None)
    assert not status.finished
    assert status.state["benchmark"] == "incomplete" and status.state["ablation"] == "incomplete"
    assert "run again" in status.summary()


def test_tuning_feeds_every_task(tmp_path):
    pytest.importorskip("optuna")
    settings = CampaignSettings(
        seeds=(0,), image_models=("simvp",), only=("ridge", "simvp", "simvp+shuffled"), train=TINY,
        trials={"simvp": 2, "ridge": 1}, top_k=1, rerun_seeds=(0,), search_train=TINY,
        history_fractions=(1.0, 0.3), history_seeds=(0,), ablation_names=("exog:off",), ablation_seeds=(0,),
    )
    status = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, settings=settings, log=lambda *_: None)
    assert status.finished and status.state["tune"] == "done"
    assert (tmp_path / "tuning" / "selections.json").exists() and (tmp_path / "tuning" / "layout.pkl").exists()
    assert (tmp_path / "tuned" / "benchmark" / "results.csv").exists() and not (tmp_path / "default").exists()
    report = campaign_report(tmp_path)
    assert "## Tuned settings" in report and "simvp+shuffled" in report

    # without "tune" in the tasks, the saved selections are still used
    status = run_campaign(RAW.x, RAW.y, SPEC, SPLIT, tmp_path, tasks=("benchmark",), settings=settings,
                          log=lambda *_: None)
    assert status.finished and status.root == tmp_path / "tuned"


def test_plan_counts_runs():
    text = campaign_plan(("tune", "benchmark", "history", "ablation"), SETTINGS, n_exog=20, encoder=ENC)
    assert "benchmark  4 jobs x 2 seeds = 8 runs" in text
    assert "history    4 jobs x 1 shorter fractions x 1 seeds = 4 runs" in text
    assert "ablation   3 configurations x 1 backbones x 1 seeds = 3 runs" in text
    assert "tune" in text


def test_settings_copied_from_another_dataset(tmp_path):
    pytest.importorskip("optuna")
    import json

    from spatio_image_encoder.campaign import transfer_selections
    from spatio_image_encoder.tuning import load_selections

    settings = CampaignSettings(
        seeds=(0,), image_models=("simvp",), only=("ridge", "simvp", "simvp+shuffled"), train=TINY,
        trials={"simvp": 2, "ridge": 1}, top_k=1, rerun_seeds=(0,), search_train=TINY,
    )
    source = tmp_path / "first"
    assert run_campaign(RAW.x, RAW.y, SPEC, SPLIT, source, tasks=("tune",), settings=settings,
                        log=lambda *_: None).finished
    other = make_moving_front(n_steps=N, n_sensors=9, seed=3)  # another dataset, fewer variables
    copied = CampaignSettings(**{**settings.__dict__, "tuned_from": str(source)})
    assert "copied from" in campaign_plan(("tune", "benchmark"), copied, n_exog=9)
    lines = []
    status = run_campaign(other.x, other.y, SPEC, SPLIT, tmp_path / "second", tasks=("tune", "benchmark"),
                          settings=copied, log=lines.append)
    assert status.finished and status.root == tmp_path / "second" / "tuned"
    assert not (tmp_path / "second" / "tuning" / "tuning.db").exists()  # no trials
    assert any("settings copied from" in line for line in lines)
    mine = {s.label: s.params for s in load_selections(tmp_path / "second" / "tuning" / "selections.json")}
    theirs = {s.label: s.params for s in load_selections(source / "tuning" / "selections.json")}
    assert mine.keys() == theirs.keys() and mine["ridge"] == theirs["ridge"]
    assert {k: v for k, v in mine["simvp"].items() if k != "enc.resolution"} == \
        {k: v for k, v in theirs["simvp"].items() if k != "enc.resolution"}
    assert "not tuned here" in campaign_report(tmp_path / "second")
    rows = read_results(tmp_path / "second" / "tuned" / "benchmark" / "results.csv")
    assert {r["model"] for r in rows} == {"ridge", "simvp", "simvp+shuffled"}
    assert json.loads((source / "tuning" / "selections.json").read_text())  # the source is untouched
    assert transfer_selections(load_selections(source / "tuning" / "selections.json"), (16, 16))[1].params.get(
        "enc.resolution", "16x16") == "16x16"


def test_fetch_tuned_settings(tmp_path, monkeypatch):
    import sys
    import types

    from spatio_image_encoder.campaign import fetch_tuned_settings

    source = tmp_path / "v9" / "all_other" / "tuning"
    source.mkdir(parents=True)
    (source / "selections.json").write_text("[]")
    inputs, working = tmp_path / "input", tmp_path / "working"
    inputs.mkdir()
    with pytest.raises(FileNotFoundError, match="TUNED_FROM_NOTEBOOK"):
        fetch_tuned_settings("all_other", None, inputs, working, log=lambda *_: None)
    for returns in ("file", "folder"):
        calls = []

        def download(handle, path=None, returns=returns):
            calls.append(handle)
            return tmp_path / "v9" / (path if returns == "file" else "")

        monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(notebook_output_download=download))
        keep = fetch_tuned_settings("all_other", "me/run-all/versions/9", inputs, working, log=lambda *_: None)
        assert keep == working / "all_other" / "tuning" / "selections.json" and keep.read_text() == "[]"
        assert calls == ["me/run-all/versions/9"]
        assert fetch_tuned_settings("all_other", "me/run-all/versions/9", inputs, working) == keep and len(calls) == 1
        keep.unlink()

    def missing(handle, path=None):
        raise RuntimeError("404")

    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(notebook_output_download=missing))
    with pytest.raises(FileNotFoundError, match="check that this version"):
        fetch_tuned_settings("all_other", "me/run-all/versions/8", inputs, working)
    (inputs / "nb" / "all_other" / "tuning").mkdir(parents=True)
    (inputs / "nb" / "all_other" / "tuning" / "selections.json").write_text("[1]")
    assert fetch_tuned_settings("all_other", "me/run-all/versions/8", inputs, working, log=lambda *_: None).read_text() == "[1]"


def test_packaged_beijing_settings(tmp_path):
    from spatio_image_encoder.campaign import fetch_tuned_settings, transfer_selections
    from spatio_image_encoder.tuning import build_model, load_selections

    keep = fetch_tuned_settings("all_xy", None, tmp_path / "input", tmp_path / "working", log=lambda *_: None)
    assert keep == tmp_path / "working" / "all_xy" / "tuning" / "selections.json"
    chosen = load_selections(keep)
    assert [s.label for s in chosen] == ["simvp", "simvp+shuffled", "convlstm", "convlstm+shuffled", "predformer",
                                         "predformer+shuffled", "timexer", "itransformer", "patchtst", "mtgnn",
                                         "lightgbm", "ridge", "itransformer_id"]
    for sel in transfer_selections(chosen, (16, 16)):
        build_model(sel.model, sel.params)

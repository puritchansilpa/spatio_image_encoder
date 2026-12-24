"""Several processes sharing one output folder (one per GPU on Kaggle)."""

import json
import subprocess
import sys
import textwrap

import pytest

from spatio_image_encoder.coordination import Claims, alive, owner_id

SETUP = """
import sys, time
from spatio_image_encoder import ChronologicalSplit, EncoderConfig, LayoutConfig, RenderConfig, WindowSpec, make_moving_front
from spatio_image_encoder.benchmarks.classical import SeasonalNaive
from spatio_image_encoder.experiment import Job, run_experiment
from spatio_image_encoder.tuning import TuningProblem

N = 400
RAW = make_moving_front(n_steps=N, n_sensors=12, seed=0)
PROBLEM = TuningProblem(RAW.x, RAW.y, WindowSpec(seq_len=4, horizons=(1,)), ChronologicalSplit.from_ratios(N, 0.6, 0.2),
                        EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8))),
                        check_leakage=False)


class Slow(SeasonalNaive):
    def fit(self, data):
        time.sleep(0.4)
        return self
"""


def _start(tmp_path, name, body):
    script = tmp_path / f"{name}.py"
    script.write_text(SETUP + textwrap.dedent(body))
    return subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _finish(procs):
    outs = [p.communicate(timeout=600)[0] for p in procs]
    for p, out in zip(procs, outs):
        assert p.returncode == 0, out
    return outs


def test_claims(tmp_path):
    claims = Claims(tmp_path)
    assert claims.claim("a") and claims.claim("a")  # a process may take its own claim again
    assert not claims.held_elsewhere("a")
    claims.release("a")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        other = owner_id(sleeper.pid)
        assert alive(other) and not alive(owner_id(sleeper.pid).replace(":", "x", 1))
        (tmp_path / "b.claim").write_text(other)
        assert claims.held_elsewhere("b") and not claims.claim("b")
    finally:
        sleeper.kill()
        sleeper.wait()
    assert not alive(other)
    assert claims.claim("b")  # its process died: free again
    (tmp_path / "c.claim").write_text("otherhost:1:1")
    assert claims.claim("c")


def test_two_processes_split_the_runs(tmp_path):
    body = f"""
    jobs = [Job(f"slow{{i}}", Slow()) for i in range(4)]
    rows = run_experiment(PROBLEM, r"{tmp_path / 'out'}", jobs, seeds=range(3), log=print, poll_seconds=0.5)
    """
    outs = _finish([_start(tmp_path, f"w{i}", body) for i in range(2)])
    from spatio_image_encoder.experiment import read_results

    rows = [r for r in read_results(tmp_path / "out" / "results.csv")
            if r["part"] == "test" and r["scale"] == "scaled" and r["horizon"] == "all"]
    runs = [(r["model"], r["seed"]) for r in rows]
    assert len(runs) == len(set(runs)) == 12  # every run exactly once
    trained = [sum(line.startswith("[") for line in out.splitlines()) for out in outs]
    assert sum(trained) == 12 and min(trained) >= 2  # both did a share


def test_two_processes_share_a_study_budget(tmp_path):
    pytest.importorskip("optuna")
    body = f"""
    from spatio_image_encoder.tuning import study_progress, tune
    study = tune("ridge", PROBLEM, n_trials=7, storage="sqlite:///{tmp_path / 'tuning.db'}")
    print("progress", study_progress(study))
    """
    _finish([_start(tmp_path, f"t{i}", body) for i in range(2)])
    import optuna

    study = optuna.load_study(study_name="ridge-similarity", storage=f"sqlite:///{tmp_path / 'tuning.db'}")
    assert len(study.trials) == 7 and all(t.state.is_finished() for t in study.trials)


def test_rerun_store_resumes(tmp_path):
    pytest.importorskip("optuna")
    exec(SETUP, scope := {})
    from spatio_image_encoder.tuning import rerun_top, tune

    study = tune("ridge", scope["PROBLEM"], n_trials=3)
    calls = []
    first = rerun_top(study, scope["PROBLEM"], k=2, seeds=(0, 1), store=tmp_path, before_each=lambda seconds: calls.append(seconds))
    assert len(calls) == 4
    again = rerun_top(study, scope["PROBLEM"], k=2, seeds=(0, 1), store=tmp_path, before_each=lambda seconds: calls.append(seconds))
    assert len(calls) == 4 and again.params == first.params  # nothing refitted
    lines = (tmp_path / "reruns.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["result"]["val_mse"] > 0


def test_campaign_with_two_workers(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("optuna")
    from spatio_image_encoder import ChronologicalSplit, WindowSpec, make_moving_front
    from spatio_image_encoder.benchmarks.nn.training import TrainConfig
    from spatio_image_encoder.campaign import CampaignSettings, run_campaign
    from spatio_image_encoder.experiment import read_results

    tiny = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
    n = 500
    raw = make_moving_front(n_steps=n, n_sensors=16, seed=0)
    settings = CampaignSettings(
        seeds=(0, 1), image_models=("simvp",), only=("seasonal_naive", "ridge", "simvp", "simvp+shuffled"), train=tiny,
        trials={"simvp": 3, "ridge": 2}, top_k=1, rerun_seeds=(0, 1), search_train=tiny,
        history_fractions=(1.0, 0.3), history_seeds=(0,), ablation_names=("exog:off",), ablation_seeds=(0,),
    )
    lines = []
    status = run_campaign(raw.x, raw.y, WindowSpec(seq_len=4, horizons=(1, 4)), ChronologicalSplit.from_ratios(n, 0.6, 0.2),
                          tmp_path, settings=settings, workers=2, log=lines.append)
    assert status.finished, "\n".join(lines)
    assert any(line.startswith("[gpu0]") for line in lines) and any(line.startswith("[gpu1]") for line in lines)
    import optuna

    storage = f"sqlite:///{tmp_path / 'tuning' / 'tuning.db'}"
    assert len(optuna.load_study(study_name="simvp-similarity", storage=storage).trials) == 3
    reruns = (tmp_path / "tuning" / "reruns" / "reruns.jsonl").read_text().splitlines()
    assert len(reruns) == 3 * 2  # simvp, simvp+shuffled, ridge: one trial x two seeds each, no repeats
    for folder in ("benchmark", "history/frac_0.3", "ablation"):
        rows = [r for r in read_results(tmp_path / "tuned" / folder / "results.csv")
                if r["part"] == "test" and r["scale"] == "scaled" and r["horizon"] == "all"]
        runs = [(r["model"], r["seed"]) for r in rows]
        assert runs and len(runs) == len(set(runs)), folder


def test_processes_creating_a_new_database_together(tmp_path):
    pytest.importorskip("optuna")
    body = f"""
    from spatio_image_encoder.tuning import tune
    tune("ridge", PROBLEM, n_trials=6, storage="sqlite:///{tmp_path / 'fresh.db'}")
    """
    _finish([_start(tmp_path, f"c{i}", body) for i in range(4)])
    import optuna

    study = optuna.load_study(study_name="ridge-similarity", storage=f"sqlite:///{tmp_path / 'fresh.db'}")
    assert len(study.trials) == 6


def _small_campaign_args(tmp_path):
    from spatio_image_encoder import ChronologicalSplit, WindowSpec, make_moving_front
    from spatio_image_encoder.benchmarks.nn.training import TrainConfig
    from spatio_image_encoder.campaign import CampaignSettings

    tiny = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
    raw = make_moving_front(n_steps=400, n_sensors=12, seed=0)
    settings = CampaignSettings(seeds=(0, 1), image_models=(), baselines=True, shuffled=False,
                                only=("seasonal_naive", "ridge"), train=tiny)
    from spatio_image_encoder import EncoderConfig, LayoutConfig, RenderConfig

    enc = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8)))
    return dict(x_exog=raw.x, y=raw.y, spec=WindowSpec(seq_len=4, horizons=(1,)),
                split=ChronologicalSplit.from_ratios(400, 0.6, 0.2), out_dir=str(tmp_path), tasks=("benchmark",),
                settings=settings, encoder=enc, check_leakage=False, dataset="", max_hours=None)


def test_a_crashed_worker_is_started_again(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from spatio_image_encoder.campaign import _run_workers

    flag = tmp_path / "crash"
    flag.write_text("")
    monkeypatch.setenv("SIE_WORKER_TEST", f"crash_once:{flag}")
    lines = []
    status = _run_workers(2, lines.append, _small_campaign_args(tmp_path), poll_seconds=0.5)
    assert any("crashed (exit code 3" in line for line in lines), "\n".join(lines)
    assert status.state["benchmark"] == "done"


def test_workers_past_the_deadline_are_stopped(tmp_path, monkeypatch):
    from spatio_image_encoder.campaign import _run_workers

    monkeypatch.setenv("SIE_WORKER_TEST", "hang")
    args = {**_small_campaign_args(tmp_path), "max_hours": 0.0005}
    lines = []
    status = _run_workers(2, lines.append, args, grace_hours=0.0, poll_seconds=0.5)
    assert any("stopping the workers" in line for line in lines)
    assert status.state["benchmark"] == "incomplete" and not status.finished

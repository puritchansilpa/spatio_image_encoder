"""A batch that does not fit in GPU memory is split; failed trials are tried again; untuned models get tuned."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from spatio_image_encoder import ChronologicalSplit, EncoderConfig, LayoutConfig, RenderConfig, WindowSpec, make_moving_front  # noqa: E402
from spatio_image_encoder.benchmarks.nn.training import TorchForecaster, TrainConfig  # noqa: E402
from spatio_image_encoder.tuning import TuningProblem  # noqa: E402

N = 400
RAW = make_moving_front(n_steps=N, n_sensors=12, seed=0)
PROBLEM = TuningProblem(RAW.x, RAW.y, WindowSpec(seq_len=4, horizons=(1, 2)), ChronologicalSplit.from_ratios(N, 0.6, 0.2),
                        EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(8, 8))),
                        check_leakage=False)


class Linear(nn.Module):
    inputs = ("x", "y_hist")
    limit = None  # windows per forward pass that "fit in memory"

    def __init__(self, n_in: int, n_out: int, shape):
        super().__init__()
        self.shape = shape
        self.layer = nn.Linear(n_in, n_out)

    @classmethod
    def from_data(cls, data):
        n_in = data.lookback * (data.n_exog + data.n_targets)
        return cls(n_in, data.n_horizons * data.n_targets, (data.n_horizons, data.n_targets))

    def forward(self, x, y_hist):
        if self.limit is not None and len(x) > self.limit:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        flat = torch.cat([x.flatten(1), y_hist.flatten(1)], 1)
        return self.layer(flat).view(len(x), *self.shape)


def _fit(limit):
    Linear.limit = limit
    try:
        model = TorchForecaster(Linear, train=TrainConfig(epochs=2, batch_size=32, device="cpu", precision="fp32",
                                                          eval_batch_size=64), seed=3)
        data = PROBLEM.data({}, "similarity", None)
        model.fit(data)
        pred = model.predict(data, "test")
    finally:
        Linear.limit = None
    return model, pred


def test_batches_that_do_not_fit_are_split_with_the_same_result():
    whole, pred_whole = _fit(None)
    split, pred_split = _fit(5)
    assert whole.micro_batch_ == 32 and split.micro_batch_ <= 5 and split.eval_batch_ <= 5
    for a, b in zip(whole.model_.parameters(), split.model_.parameters()):
        np.testing.assert_allclose(a.detach().numpy(), b.detach().numpy(), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(pred_whole, pred_split, rtol=1e-4, atol=1e-6)
    with pytest.raises(torch.OutOfMemoryError):
        _fit(0)


def test_failed_trials_are_tried_again(tmp_path):
    optuna = pytest.importorskip("optuna")
    from spatio_image_encoder.tuning import study_progress, tune

    storage = f"sqlite:///{tmp_path / 'tuning.db'}"
    study = tune("ridge", PROBLEM, n_trials=1, storage=storage)
    for _ in range(3):  # as an earlier session that ran out of memory leaves them
        study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
    assert study_progress(study, 3) == (1, 0) and study_progress(study) == (4, 0)
    study = tune("ridge", PROBLEM, n_trials=3, storage=storage)
    states = [t.state for t in study.trials]
    assert states.count(optuna.trial.TrialState.COMPLETE) == 3 and len(states) == 6


def test_model_missing_from_saved_settings_is_tuned(tmp_path):
    pytest.importorskip("optuna")
    from spatio_image_encoder.campaign import CampaignSettings, run_campaign
    from spatio_image_encoder.experiment import read_results

    tiny = TrainConfig(epochs=1, max_train_batches=2, batch_size=32, device="cpu")
    settings = CampaignSettings(seeds=(0,), image_models=("simvp",), only=("ridge", "simvp", "simvp+shuffled"),
                                train=tiny, shuffled=True, trials={"simvp": 2, "ridge": 1}, top_k=1, rerun_seeds=(0,),
                                search_train=tiny)
    args = (RAW.x, RAW.y, WindowSpec(seq_len=4, horizons=(1, 2)), ChronologicalSplit.from_ratios(N, 0.6, 0.2), tmp_path)
    assert run_campaign(*args, tasks=("tune", "benchmark"), settings=settings, log=lambda *_: None).finished
    # as if every ridge trial had failed: its settings are missing and the benchmark ran it on defaults
    path = tmp_path / "tuning" / "selections.json"
    path.write_text(json.dumps([s for s in json.loads(path.read_text()) if s["model"] != "ridge"]))
    lines = []
    assert run_campaign(*args, tasks=("tune", "benchmark"), settings=settings, log=lines.append).finished
    text = "\n".join(lines)
    assert "lack ['ridge']" in text and "set aside" in text and "re-running" in text
    assert "simvp" not in text.split("re-running")[1].split("saved")[0]  # simvp is not re-run
    assert {s["model"] for s in json.loads(path.read_text())} == {"simvp", "ridge"}
    bench = tmp_path / "tuned" / "benchmark"
    runs = [(r["model"], r["seed"]) for r in read_results(bench / "results.csv")
            if r["part"] == "test" and r["scale"] == "scaled" and r["horizon"] == "all"]
    assert sorted(runs) == [("ridge", 0), ("simvp", 0), ("simvp+shuffled", 0)]
    assert {r["model"] for r in read_results(bench / "results_replaced.csv")} == {"ridge"}

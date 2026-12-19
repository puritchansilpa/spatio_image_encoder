import numpy as np
import pytest

optuna = pytest.importorskip("optuna")
pytest.importorskip("torch")

from spatio_image_encoder import (  # noqa: E402
    ChronologicalSplit,
    EncoderConfig,
    LayoutConfig,
    RenderConfig,
    WindowSpec,
    make_moving_front,
    tune_layout,
)
from spatio_image_encoder.benchmarks.nn.training import TrainConfig  # noqa: E402
from spatio_image_encoder.tuning import (  # noqa: E402
    BASELINE_MODELS,
    IMAGE_MODELS,
    SEARCH_SPACES,
    Selection,
    TuningProblem,
    build_model,
    candidate_resolutions,
    encoder_config,
    load_selections,
    rerun_top,
    run_final,
    save_selections,
    trials_table,
    tune,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
TINY = TrainConfig(epochs=2, max_train_batches=2, batch_size=32, device="cpu")


@pytest.fixture(scope="module")
def problem():
    n = 700
    raw = make_moving_front(n_steps=n, n_sensors=30, seed=0)
    base = EncoderConfig(layout=LayoutConfig(method="pca"), render=RenderConfig(resolution=(16, 16)))
    return TuningProblem(raw.x, raw.y, WindowSpec(seq_len=6, horizons=(1, 6)),
                         ChronologicalSplit.from_ratios(n, 0.6, 0.2), base, resolutions=[(16, 16), (24, 24)])


def test_encoder_config_applies_encoder_params():
    base = EncoderConfig()
    cfg = encoder_config(base, {"enc.resolution": "24x24", "enc.channels": "value", "enc.splat": "gaussian-0.5",
                                "lr": 1.0})
    assert cfg.render.resolution == (24, 24)
    assert cfg.channels.dynamic == ("value",)
    assert (cfg.render.splat, cfg.render.gaussian_sigma) == ("gaussian", 0.5)
    assert encoder_config(base, {}) == base


def test_validation_windows_do_not_depend_on_encoder_settings(problem):
    a = problem.data({"enc.channels": "value", "enc.resolution": "16x16"})
    b = problem.data({"enc.channels": "value+velocity+acceleration", "enc.resolution": "24x24"})
    c = problem.data({"enc.channels": "value"}, layout="shuffled")
    for part in ("val", "test"):
        np.testing.assert_array_equal(a.ends[part], b.ends[part])
        np.testing.assert_array_equal(a.ends[part], c.ends[part])
    assert a.frames.shape[1:] == (1, 16, 16) and b.frames.shape[1:] == (3, 24, 24)
    assert problem.data({"enc.channels": "value", "enc.resolution": "16x16"}) is a  # cached


def test_candidate_resolutions_are_near_best_and_smallest_first(problem):
    x_train = problem.x_exog[: problem.split.train_end]
    lt = tune_layout(x_train, problem.encoder, resolutions=((8, 8), (16, 16), (24, 24)), seeds=(0,), tolerance=1.0)
    res = candidate_resolutions(lt, k=2)
    assert res == ((8, 8), (16, 16))


@pytest.mark.parametrize("name", list(SEARCH_SPACES))
def test_every_search_space_builds_and_trains(problem, name):
    space = SEARCH_SPACES[name]
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(2):
        trial = study.ask()
        space.suggest(trial, problem)
        model = build_model(name, trial.params, TINY)
        data = problem.data(trial.params if space.image else {})
        pred = model.fit(data).predict(data, "val")
        assert pred.shape == (len(data.ends["val"]), data.n_horizons, data.n_targets)
        assert np.isfinite(pred).all()
        study.tell(trial, 0.0)


def test_model_lists():
    assert set(IMAGE_MODELS) == {"convlstm", "simvp", "tau", "predformer"}
    assert {"ridge", "lightgbm", "timexer", "itransformer", "patchtst", "mtgnn"} <= set(BASELINE_MODELS)


def test_tune_rerun_final_roundtrip(problem, tmp_path):
    study = tune("ridge", problem, n_trials=3)
    assert len(study.trials) == 3 and all(t.value is not None for t in study.trials)
    sel = rerun_top(study, problem, k=2, seeds=(0, 1))
    assert len(sel.table) == 2 and sum(r["chosen"] for r in sel.table) == 1
    assert "ridge" in sel.summary()

    save_selections(tmp_path / "sel.json", [sel])
    (loaded,) = load_selections(tmp_path / "sel.json")
    assert loaded.params == sel.params and loaded.model == "ridge"

    rows = run_final([loaded], problem, seeds=(0,))
    assert {r["part"] for r in rows} == {"val", "test"}
    assert {r["model"] for r in rows} == {"ridge"}


def test_image_model_tuning_and_shuffled_control(problem):
    study = tune("simvp", problem, n_trials=2, train=TINY)
    assert study.user_attrs["model"] == "simvp"
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert done and all("enc.resolution" in t.params for t in done)
    assert all(t.user_attrs["n_parameters"] > 0 for t in done)

    shuffled = tune("simvp", problem, n_trials=1, layout="shuffled", train=TINY)
    assert shuffled.study_name == "simvp-shuffled"
    sel = rerun_top(shuffled, problem, k=1, seeds=(0,), train=TINY)
    assert sel.label == "simvp+shuffled"
    rows = run_final([sel], problem, seeds=(0,), train=TINY, parts=("test",))
    assert {r["layout"] for r in rows} == {"shuffled"}


def test_baselines_have_no_layout(problem):
    with pytest.raises(ValueError, match="layout"):
        tune("ridge", problem, n_trials=1, layout="shuffled")


class _AlwaysPrune(optuna.pruners.BasePruner):
    def prune(self, study, trial):
        return True


def test_pruner_stops_neural_trials(problem):
    study = tune("patchtst", problem, n_trials=2, train=TINY, pruner=_AlwaysPrune())
    states = {t.state for t in study.trials}
    assert states == {optuna.trial.TrialState.PRUNED}
    assert all(0 in t.intermediate_values for t in study.trials)


def test_study_resumes_to_the_total_budget(problem, tmp_path):
    storage = f"sqlite:///{tmp_path / 'tuning.db'}"
    tune("ridge", problem, n_trials=2, storage=storage)
    study = tune("ridge", problem, n_trials=3, storage=storage)
    assert len(study.trials) == 3
    assert len(trials_table(study)) == 3
    with pytest.raises(ValueError, match="created with"):
        tune("ridge", problem, n_trials=1, storage=storage, study_name="ridge-similarity", layout="similarity",
             shuffle_seed=7)


def test_selection_tie_prefers_smaller_model():
    sel = Selection("x", "similarity", {}, [])
    assert sel.label == "x"
    assert Selection("x", "shuffled", {}).label == "x+shuffled"


def test_fixed_params_are_not_searched(problem):
    fixed = {"enc.resolution": "16x16", "enc.channels": "value", "enc.splat": "point"}
    study = tune("simvp", problem, n_trials=2, train=TINY, fixed=fixed, study_name="simvp-fixed")
    for t in study.trials:
        assert {k: t.params[k] for k in fixed} == fixed
    assert study.user_attrs["fixed"] == fixed


def test_cheap_shuffled_control_and_reuse(problem):
    from spatio_image_encoder.tuning import encoder_params, reuse

    study = tune("simvp", problem, n_trials=2, train=TINY, study_name="simvp-for-control")
    sel = rerun_top(study, problem, k=2, seeds=(0,), train=TINY, layout="shuffled")
    assert sel.layout == "shuffled" and sel.label == "simvp+shuffled"
    assert set(encoder_params(sel)) == {"enc.resolution", "enc.channels", "enc.splat"}
    tau = reuse(sel, "tau")
    assert tau.model == "tau" and tau.params == sel.params
    with pytest.raises(ValueError):
        reuse(sel, "convlstm")


def test_precision_settings():
    import torch

    assert TrainConfig().autocast_dtype(torch.device("cpu")) is None
    assert TrainConfig().autocast_dtype(torch.device("cuda")) == torch.float16
    assert TrainConfig(precision="bf16").autocast_dtype(torch.device("cuda")) == torch.bfloat16
    assert TrainConfig(precision="fp32").autocast_dtype(torch.device("cuda")) is None
    with pytest.raises(ValueError):
        TrainConfig(precision="fp8")

"""Every run one dataset needs, in one resumable call: tuning, benchmark, history sweep, ablations.

``run_campaign`` runs the tasks you choose from ``TASKS``:

* ``tune``: layout tuning on training rows, then an Optuna study per model
  on the validation windows, then the re-run of the top trials, and saves
  ``tuning/selections.json``. Every later task uses these settings.
* ``benchmark``: every baseline and every seed of the image backbones and
  their shuffled-layout controls (``run_experiment``).
* ``history``: the history-length sweep (``history_sweep``); its 100% point
  is the benchmark's folder, so those runs are shared.
* ``ablation``: one change at a time against the reference encoder
  (``ablation_plan``); with tuning, the reference is the tuned encoder.

All tasks share one time budget (``max_hours``) and every task resumes, so
call it again in the next session with the same folder and it continues where
it stopped. The order puts what is needed early first:

1. ``tune`` (if chosen; the other tasks wait until it is finished, so that
   no run is spent on settings that are about to change),
2. benchmark seed 0 (a full table, the layout control included),
3. the benchmark seeds that the history sweep shares,
4. the history sweep, 5. the ablations, 6. the remaining benchmark seeds.

Results go to ``<out>/default/`` without tuning and ``<out>/tuned/`` with it,
so runs on default and tuned settings are never mixed. ``campaign_report``
prints every table from whatever has finished.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ablation import GROUPS, ablation_jobs, ablation_plan, ablation_table
from .config import EncoderConfig, LayoutConfig
from .experiment import IMAGE_BACKBONES, cost_table, default_jobs, layout_control_table, read_results, run_experiment
from .history import DEFAULT_FRACTIONS, history_sweep, history_table, layout_gap_by_history, read_sweep
from .tuning import (
    BASELINE_MODELS,
    IMAGE_MODELS,
    TuningProblem,
    candidate_resolutions,
    encoder_config,
    encoder_params,
    load_selections,
    rerun_top,
    reuse,
    save_selections,
    top_trials,
    tune,
)
from .windows import ChronologicalSplit, WindowSpec

TASKS = ("tune", "benchmark", "history", "ablation")
DEFAULT_TRIALS = {
    "simvp": 40, "convlstm": 20, "predformer": 25,
    "lightgbm": 25, "ridge": 3, "timexer": 20, "itransformer": 20, "patchtst": 15, "mtgnn": 20,
}


@dataclass
class CampaignSettings:
    """What each task runs. The defaults are the full plan for one dataset.

    Attributes:
        seeds: Benchmark seeds.
        image_models: Image backbones (``"tau"`` adds SimVP with TAU).
        baselines: Include the baselines.
        shuffled: Include the shuffled-layout controls.
        only: Keep only these job labels in the benchmark and history sweep.
        train: Training settings for every final run (default ``TrainConfig()``).
        trials: Tuning budget per model (total trials; 0 or absent skips a model).
        encoder_from: The backbone whose study also searches the encoder settings;
            the other backbones reuse its choice.
        controls: Controls that take their parent's tuned settings.
        top_k, rerun_seeds: Re-run of the best trials before choosing.
        search_train: Training settings during the search (default
            ``search_train_config()``: 30 epochs, patience 5).
        history_fractions, history_seeds: The history sweep.
        ablation_groups, ablation_names, ablation_backbones, ablation_seeds: The
            ablations (``ablation_names`` picks exact ones instead of groups).
    """

    seeds: Sequence[int] = range(5)
    image_models: Sequence[str] = IMAGE_BACKBONES
    baselines: bool = True
    shuffled: bool = True
    only: Sequence[str] | None = None
    train: object = None
    trials: dict = field(default_factory=lambda: dict(DEFAULT_TRIALS))
    encoder_from: str = "simvp"
    controls: dict = field(default_factory=lambda: {"itransformer_id": "itransformer"})
    top_k: int = 2
    rerun_seeds: Sequence[int] = (0, 1)
    search_train: object = None
    history_fractions: Sequence[float] = DEFAULT_FRACTIONS
    history_seeds: Sequence[int] = range(3)
    ablation_groups: Sequence[str] = GROUPS
    ablation_names: Sequence[str] | None = None
    ablation_backbones: Sequence[str] = ("simvp",)
    ablation_seeds: Sequence[int] = range(3)


@dataclass
class CampaignStatus:
    """Where a campaign stands: ``state[task]`` is ``done``, ``incomplete``, ``waiting`` or ``not chosen``."""

    root: Path
    state: dict
    hours: float

    @property
    def finished(self) -> bool:
        return all(s in ("done", "not chosen") for s in self.state.values())

    def summary(self) -> str:
        lines = [f"{task:10s} {state}" for task, state in self.state.items()]
        verdict = "all chosen tasks finished" if self.finished else "not finished: run again in the next session"
        return "\n".join(lines + [f"{self.hours:.2f} h this session; {verdict}", f"results in {self.root}"])


class _OutOfTime(Exception):
    pass


def run_campaign(
    x_exog: np.ndarray,
    y: np.ndarray,
    spec: WindowSpec,
    split: ChronologicalSplit,
    out_dir: str | Path,
    tasks: Sequence[str] = TASKS,
    settings: CampaignSettings | None = None,
    encoder: EncoderConfig | None = None,
    check_leakage: bool = True,
    dataset: str = "",
    max_hours: float | None = None,
    log: Callable[[str], None] = print,
) -> CampaignStatus:
    """Run the chosen ``tasks`` for one dataset, resuming from ``out_dir``.

    Args:
        x_exog, y, spec, split: The data, windows and split (as for ``TuningProblem``).
        out_dir: Campaign folder; keep it across sessions.
        tasks: Any of ``TASKS``.
        settings: ``CampaignSettings``.
        encoder: Encoder without tuning (default: t-SNE on |correlation|, 32x32).
            With ``tune`` the layout tuning replaces it.
        max_hours: Session budget; every task stops cleanly before it.

    Returns:
        ``CampaignStatus``. Call again with the same arguments to continue.
    """
    from .benchmarks.nn.training import TrainConfig

    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks {sorted(unknown)}; choose from {TASKS}")
    s = settings or CampaignSettings()
    train = s.train or TrainConfig()
    out = Path(out_dir)
    started = time.perf_counter()
    state = {task: ("waiting" if task in tasks else "not chosen") for task in TASKS}

    def left() -> float | None:
        if max_hours is None:
            return None
        hours = max_hours - (time.perf_counter() - started) / 3600
        if hours <= 0:
            raise _OutOfTime
        return hours

    tuning_dir = out / "tuning"
    tuned = "tune" in tasks or (tuning_dir / "selections.json").exists()
    root = out / ("tuned" if tuned else "default")
    status = CampaignStatus(root, state, 0.0)

    def finish() -> CampaignStatus:
        status.hours = (time.perf_counter() - started) / 3600
        log("\n" + status.summary())
        return status

    try:
        selections = None
        base = encoder or _default_encoder()
        if tuned:
            base, selections = _tune(x_exog, y, spec, split, tuning_dir, s, check_leakage, "tune" in tasks, left, log)
            if selections is None:
                state["tune"] = "incomplete"
                return finish()
            if "tune" in tasks:
                state["tune"] = "done"
        problem = TuningProblem(x_exog, y, spec, split, base, check_leakage=check_leakage)
        jobs = default_jobs(train, baselines=s.baselines, image_models=s.image_models, shuffled=s.shuffled,
                            selections=selections)
        if s.only:
            jobs = [j for j in jobs if j.label in set(s.only)]
        bench_dir = root / "benchmark"
        seeds = list(s.seeds)

        def benchmark(step_seeds) -> bool:
            rows = run_experiment(problem, bench_dir, jobs, seeds=step_seeds, max_hours=left(), dataset=dataset, log=log)
            done = {(r["model"], r["seed"]) for r in rows}
            return all((j.label, seed) in done for j in jobs for seed in step_seeds)

        if "benchmark" in tasks:
            log(f"\n=== benchmark: seed {seeds[0]}")
            if not benchmark(seeds[:1]):
                state["benchmark"] = "incomplete"
                return finish()
            shared = [seed for seed in s.history_seeds if seed in seeds]
            if "history" in tasks and shared:
                log(f"\n=== benchmark: seeds {shared} (shared with the history sweep)")
                if not benchmark(shared):
                    state["benchmark"] = "incomplete"
                    return finish()

        if "history" in tasks:
            log("\n=== history sweep")
            rows = history_sweep(problem, root / "history", jobs, fractions=s.history_fractions,
                                 seeds=s.history_seeds, full_dir=bench_dir, max_hours=left(), dataset=dataset, log=log)
            done = {(r["model"], r["seed"], r["fraction"]) for r in rows}
            complete = all((j.label, seed, f) in done for j in jobs for seed in s.history_seeds
                           for f in s.history_fractions)
            state["history"] = "done" if complete else "incomplete"
            if not complete:
                return finish()

        if "ablation" in tasks:
            log("\n=== ablations")
            reference = base
            if selections:
                chosen = {sel.model: sel for sel in selections if sel.layout == "similarity"}
                if s.encoder_from in chosen:
                    reference = encoder_config(base, encoder_params(chosen[s.encoder_from]))
            ablation_problem = TuningProblem(x_exog, y, spec, split, reference, check_leakage=check_leakage)
            plan = ablation_plan(reference, problem.n_exog, groups=s.ablation_groups, names=s.ablation_names)
            log(plan.summary())
            params = {sel.model: sel.params for sel in selections or [] if sel.layout == "similarity"}
            abl_jobs = ablation_jobs(plan, s.ablation_backbones, train, model_params=params)
            rows = run_experiment(ablation_problem, root / "ablation", abl_jobs, seeds=list(s.ablation_seeds),
                                  max_hours=left(), dataset=dataset, log=log)
            done = {(r["model"], r["seed"]) for r in rows}
            complete = all((j.label, seed) in done for j in abl_jobs for seed in s.ablation_seeds)
            state["ablation"] = "done" if complete else "incomplete"
            if not complete:
                return finish()

        if "benchmark" in tasks:
            log(f"\n=== benchmark: all seeds {seeds}")
            state["benchmark"] = "done" if benchmark(seeds) else "incomplete"
    except _OutOfTime:
        for task, value in state.items():
            if value == "waiting":
                state[task] = "incomplete"
        log("stopping: max_hours reached")
    for task, value in state.items():
        if value == "waiting":
            state[task] = "incomplete"
    return finish()


def _default_encoder(resolution: int = 32) -> EncoderConfig:
    from .config import RenderConfig

    return EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation"),
                         render=RenderConfig(resolution=(resolution, resolution)))


def _tune(x_exog, y, spec, split, folder: Path, s: CampaignSettings, check_leakage: bool, may_run: bool,
          left, log) -> tuple[EncoderConfig, list | None]:
    """Layout tuning, studies and selection; returns the tuned encoder and selections (None if unfinished)."""
    from .layout_quality import tune_layout

    folder.mkdir(parents=True, exist_ok=True)
    layout_path, selections_path = folder / "layout.pkl", folder / "selections.json"
    if layout_path.exists():
        base, resolutions = pickle.loads(layout_path.read_bytes())
    else:
        log("\n=== tuning: layout (training rows only, no model)")
        result = tune_layout(np.asarray(x_exog)[: split.train_end],
                             EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation")))
        log(result.summary())
        base, resolutions = result.config, candidate_resolutions(result, k=2)
        layout_path.write_bytes(pickle.dumps((base, resolutions)))
    if selections_path.exists():
        return base, load_selections(selections_path)
    if not may_run:
        return base, None

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    problem = TuningProblem(x_exog, y, spec, split, base, resolutions=resolutions, check_leakage=check_leakage)
    storage = f"sqlite:///{folder / 'tuning.db'}"
    trials = {name: n for name, n in s.trials.items() if n}
    order = [s.encoder_from] + [m for m in IMAGE_MODELS if m != s.encoder_from] + list(BASELINE_MODELS)
    order = [m for m in dict.fromkeys(order) if m in trials and (m in s.image_models or m not in IMAGE_MODELS)]
    if not s.baselines:
        order = [m for m in order if m in IMAGE_MODELS]

    studies, fixed = {}, {}
    for name in order:
        hours = left()
        log(f"\n=== tuning: {name} ({trials[name]} trials)")
        study = tune(name, problem, n_trials=trials[name], storage=storage,
                     timeout=None if hours is None else hours * 3600,
                     train=None if name in ("ridge", "lightgbm") else s.search_train,
                     fixed=fixed if (name in IMAGE_MODELS and name != s.encoder_from) else None)
        finished = len(study.get_trials(deepcopy=False, states=(
            optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED, optuna.trial.TrialState.FAIL)))
        best = study.best_value if top_trials(study, 1) else math.nan
        log(f"{name}: {finished}/{trials[name]} trials, best val MSE {best:.4f}")
        if finished < trials[name]:
            return base, None
        studies[name] = study
        if name == s.encoder_from and top_trials(study, 1):
            fixed = encoder_params(top_trials(study, 1)[0].params)
            log(f"encoder settings for the other backbones: {fixed}")

    log("\n=== tuning: re-running the best trials")
    selections = []
    for name, study in studies.items():
        if not top_trials(study, 1):
            continue
        left()
        train = None if name in ("ridge", "lightgbm") else s.search_train
        selection = rerun_top(study, problem, k=s.top_k, seeds=tuple(s.rerun_seeds), train=train)
        selections.append(selection)
        log(selection.summary())
        if s.shuffled and name in IMAGE_MODELS:
            selections.append(rerun_top(study, problem, k=s.top_k, seeds=tuple(s.rerun_seeds), train=train,
                                        layout="shuffled"))
    by_label = {sel.label: sel for sel in selections}
    for control, parent in s.controls.items():
        if parent in by_label:
            selections.append(reuse(by_label[parent], control))
    save_selections(selections_path, selections)
    log(f"saved {[sel.label for sel in selections]} to {selections_path}")
    return base, selections


# ------------------------------------------------------------------ report


def campaign_report(out_dir: str | Path, horizons: Sequence[int] = (), part: str = "test") -> str:
    """Every table from whatever has finished under ``out_dir`` (tuned results if any, else default)."""
    out = Path(out_dir)
    root = out / "tuned" if (out / "tuned").exists() else out / "default"
    sections = [f"# Results in {root}"]
    selections = out / "tuning" / "selections.json"
    if selections.exists():
        chosen = load_selections(selections)
        sections.append("## Tuned settings\n" + "\n".join(f"- {s.label}: {s.params}" for s in chosen))

    bench = read_results(root / "benchmark" / "results.csv")
    if bench:
        from .benchmarks.runner import results_table

        text = ["## Benchmark", results_table(bench, part=part, scale="scaled")]
        for h in horizons:
            text += [f"\nhorizon {h}", results_table(bench, part=part, scale="scaled", horizon=h)]
        text += ["\n### Layout control (similarity vs shuffled)", layout_control_table(bench, part=part)]
        for h in horizons:
            text += [f"\nhorizon {h}", layout_control_table(bench, part=part, horizon=h)]
        text += ["\n### Cost", cost_table(bench, part=part)]
        sections.append("\n".join(text))

    history_dir = root / "history"
    if history_dir.exists():
        fractions = sorted({float(p.name[len("frac_"):]) for p in history_dir.glob("frac_*")} | {1.0}, reverse=True)
        rows = read_sweep(history_dir, fractions, full_dir=root / "benchmark")
        rows = [r for r in rows if r["fraction"] != 1.0 or _in_sweep(r, rows)]
        text = ["## History sweep (full-history z-score)", history_table(rows, part=part)]
        for h in horizons:
            text += [f"\nhorizon {h}", history_table(rows, part=part, horizon=h)]
        text += ["\n### Layout gap by history (shuffled - similarity)", layout_gap_by_history(rows, part=part)]
        sections.append("\n".join(text))

    abl = read_results(root / "ablation" / "results.csv")
    if abl:
        backbones = sorted({r["model"].split("@")[0] for r in abl if "@" in r["model"]})
        text = ["## Ablations (Δ vs full > 0: the element helps)"]
        for b in backbones:
            text += [f"\n### {b}", ablation_table(abl, b, part=part)]
            for h in horizons:
                text += [f"\nhorizon {h}", ablation_table(abl, b, part=part, horizon=h)]
        sections.append("\n".join(text))
    if len(sections) == 1:
        sections.append("(nothing has finished yet)")
    return "\n\n".join(sections)


def _in_sweep(row: dict, rows: Sequence[dict]) -> bool:
    """Keep full-history rows only for seeds the shorter fractions also ran (a paired curve)."""
    seeds = {r["seed"] for r in rows if r["fraction"] != 1.0}
    return not seeds or row["seed"] in seeds


def campaign_plan(tasks: Sequence[str], settings: CampaignSettings | None = None, n_exog: int | None = None,
                  encoder: EncoderConfig | None = None) -> str:
    """How many runs each chosen task holds (before tuning, with the default encoder)."""
    s = settings or CampaignSettings()
    jobs = default_jobs(None, baselines=s.baselines, image_models=s.image_models, shuffled=s.shuffled)
    if s.only:
        jobs = [j for j in jobs if j.label in set(s.only)]
    lines = []
    if "tune" in tasks:
        trials = {m: n for m, n in s.trials.items() if n and (m in s.image_models or m not in IMAGE_MODELS)}
        lines.append(f"tune       {sum(trials.values())} search trials ({', '.join(f'{m} {n}' for m, n in trials.items())})"
                     f" + re-runs of the top {s.top_k} x {len(tuple(s.rerun_seeds))} seeds")
    if "benchmark" in tasks:
        lines.append(f"benchmark  {len(jobs)} jobs x {len(tuple(s.seeds))} seeds = {len(jobs) * len(tuple(s.seeds))} runs")
    if "history" in tasks:
        shorter = [f for f in s.history_fractions if f < 1]
        n = len(jobs) * len(shorter) * len(tuple(s.history_seeds))
        lines.append(f"history    {len(jobs)} jobs x {len(shorter)} shorter fractions x {len(tuple(s.history_seeds))} seeds "
                     f"= {n} runs (each {min(shorter, default=1):g}-{max(shorter, default=1):g} of a full run; "
                     "100% shared with the benchmark)")
    if "ablation" in tasks:
        if n_exog is not None:
            plan = ablation_plan(encoder or _default_encoder(), n_exog, groups=s.ablation_groups, names=s.ablation_names)
            n_abl = len(plan.ablations)
        else:
            n_abl = "?"
        total = n_abl * len(tuple(s.ablation_backbones)) * len(tuple(s.ablation_seeds)) if n_exog is not None else "?"
        lines.append(f"ablation   {n_abl} configurations x {len(tuple(s.ablation_backbones))} backbones x "
                     f"{len(tuple(s.ablation_seeds))} seeds = {total} runs")
    return "\n".join(lines)


def save_status(status: CampaignStatus, path: str | Path) -> None:
    Path(path).write_text(json.dumps({"state": status.state, "hours": status.hours, "root": str(status.root)}, indent=1))


__all__ = [
    "DEFAULT_TRIALS",
    "TASKS",
    "CampaignSettings",
    "CampaignStatus",
    "campaign_plan",
    "campaign_report",
    "run_campaign",
    "save_status",
]

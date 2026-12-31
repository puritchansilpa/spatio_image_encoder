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
import os
import pickle
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ablation import GROUPS, ablation_jobs, ablation_plan, ablation_table
from .config import EncoderConfig, LayoutConfig
from .coordination import locked
from .experiment import IMAGE_BACKBONES, discard_runs, cost_table, default_jobs, layout_control_table, read_results, run_experiment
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
    resolution_key,
    reuse,
    save_selections,
    open_storage,
    study_progress,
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
        tuned_from: Another campaign's folder (or its ``tuning/selections.json``)
            whose tuned settings to reuse instead of tuning: no trials run. The
            layout is still fitted to this dataset (no model, minutes), and the
            image models take its grid size; every other setting, baselines
            included, is copied. Tuning a model the source lacks still needs ``tune``.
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
    tuned_from: str | None = None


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
    workers: int | str = 1,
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
        workers: Processes, one per GPU (``"auto"``: one per visible GPU). They
            share ``out_dir``: trials, runs and re-runs are claimed so none runs
            twice. 1 runs here, in this process.

    Returns:
        ``CampaignStatus``. Call again with the same arguments to continue.
    """
    from .benchmarks.nn.training import TrainConfig

    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks {sorted(unknown)}; choose from {TASKS}")
    n_workers = gpu_count() if workers == "auto" else int(workers)
    if n_workers > 1:
        return _run_workers(n_workers, log, dict(
            x_exog=np.asarray(x_exog), y=np.asarray(y), spec=spec, split=split, out_dir=str(out_dir),
            tasks=tuple(tasks), settings=settings, encoder=encoder, check_leakage=check_leakage, dataset=dataset,
            max_hours=max_hours))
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
    tuned = "tune" in tasks or (tuning_dir / "selections.json").exists() or bool(s.tuned_from)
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
            base, selections = _tune(x_exog, y, spec, split, tuning_dir, s, check_leakage, "tune" in tasks, left, log,
                                     results_root=root)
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

        def benchmark(step_seeds, wait: bool) -> bool:
            rows = run_experiment(problem, bench_dir, jobs, seeds=step_seeds, max_hours=left(), dataset=dataset,
                                  log=log, wait=wait)
            if rows.out_of_time:
                raise _OutOfTime
            done = {(r["model"], r["seed"]) for r in rows}
            return all((j.label, seed) in done for j in jobs for seed in step_seeds)

        def history(wait: bool) -> bool:
            rows = history_sweep(problem, root / "history", jobs, fractions=s.history_fractions,
                                 seeds=s.history_seeds, full_dir=bench_dir, max_hours=left(), dataset=dataset,
                                 log=log, wait=wait)
            if rows.out_of_time:
                raise _OutOfTime
            done = {(r["model"], r["seed"], r["fraction"]) for r in rows}
            return all((j.label, seed, f) in done for j in jobs for seed in s.history_seeds
                       for f in s.history_fractions)

        ablation_setup = {}

        def ablation(wait: bool) -> bool:
            if not ablation_setup:
                reference = base
                if selections:
                    chosen = {sel.model: sel for sel in selections if sel.layout == "similarity"}
                    if s.encoder_from in chosen:
                        reference = encoder_config(base, encoder_params(chosen[s.encoder_from]))
                plan = ablation_plan(reference, problem.n_exog, groups=s.ablation_groups, names=s.ablation_names)
                log(plan.summary())
                params = {sel.model: sel.params for sel in selections or [] if sel.layout == "similarity"}
                ablation_setup["problem"] = TuningProblem(x_exog, y, spec, split, reference,
                                                          check_leakage=check_leakage)
                ablation_setup["jobs"] = ablation_jobs(plan, s.ablation_backbones, train, model_params=params)
            abl_jobs = ablation_setup["jobs"]
            rows = run_experiment(ablation_setup["problem"], root / "ablation", abl_jobs,
                                  seeds=list(s.ablation_seeds), max_hours=left(), dataset=dataset, log=log, wait=wait)
            if rows.out_of_time:
                raise _OutOfTime
            done = {(r["model"], r["seed"]) for r in rows}
            return all((j.label, seed) in done for j in abl_jobs for seed in s.ablation_seeds)

        # (task, heading, step) in priority order; a step skips runs another worker holds
        steps = []
        if "benchmark" in tasks:
            steps.append(("benchmark", f"benchmark: seed {seeds[0]}", lambda w: benchmark(seeds[:1], w)))
            shared = [seed for seed in s.history_seeds if seed in seeds]
            if "history" in tasks and shared:
                steps.append(("benchmark", f"benchmark: seeds {shared} (shared with the history sweep)",
                              lambda w: benchmark(shared, w)))
        if "history" in tasks:
            steps.append(("history", "history sweep", history))
        if "ablation" in tasks:
            steps.append(("ablation", "ablations", ablation))
        if "benchmark" in tasks:
            steps.append(("benchmark", f"benchmark: all seeds {seeds}", lambda w: benchmark(seeds, w)))

        complete = {}
        for task, heading, step in steps:
            log(f"\n=== {heading}")
            complete[task] = step(False)
        unfinished = [task for task in TASKS if complete.get(task) is False]
        if unfinished:
            log(f"\n=== waiting for runs held by other workers: {unfinished}")
            final = {task: step for task, _, step in steps}  # the last step of each task covers all its runs
            for task in unfinished:
                complete[task] = final[task](True)
        for task, ok in complete.items():
            state[task] = "done" if ok else "incomplete"
    except _OutOfTime:
        log("stopping: max_hours reached")
    for task, value in state.items():
        if value == "waiting":
            state[task] = "incomplete"
    return finish()


def gpu_count() -> int:
    """Visible GPUs (1 if none or unknown)."""
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001 - no torch or no driver
        return 1


def _run_workers(n: int, log, args: dict, grace_hours: float = 0.5, max_restarts: int = 3,
                 poll_seconds: float = 5.0) -> CampaignStatus:
    """Start ``n`` worker processes (one GPU each) on the same campaign and wait for them.

    A worker that crashes is started again (up to ``max_restarts`` times) while
    time is left. With ``max_hours``, workers still running ``grace_hours``
    after it are stopped, so the notebook ends (and Kaggle saves its output)
    before the 12-hour limit; their unfinished trial or run is redone next session.
    """
    import os
    import subprocess
    import sys
    import threading

    folder = Path(args["out_dir"]) / "workers"
    folder.mkdir(parents=True, exist_ok=True)
    args_path = folder / "args.pkl"
    threads = max(1, (os.cpu_count() or n) // n)
    max_hours = args.get("max_hours")
    started = time.perf_counter()
    log(f"starting {n} workers, one per GPU, {threads} CPU threads each; logs also in {folder}")

    def elapsed_hours() -> float:
        return (time.perf_counter() - started) / 3600

    def start(i: int):
        hours = None if max_hours is None else max_hours - elapsed_hours()
        args_path_i = folder / f"args{i}.pkl"
        args_path_i.write_bytes(pickle.dumps({**args, "max_hours": hours}))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "OMP_NUM_THREADS": str(threads),
               "PYTHONUNBUFFERED": "1"}
        status_path = folder / f"status{i}.json"
        status_path.unlink(missing_ok=True)
        proc = subprocess.Popen([sys.executable, "-m", "spatio_image_encoder._worker", str(args_path_i),
                                 str(status_path)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)

        def relay():
            with open(folder / f"gpu{i}.log", "a") as f:
                for line in proc.stdout:
                    f.write(line)
                    f.flush()
                    log(f"[gpu{i}] {line.rstrip()}")

        threading.Thread(target=relay, daemon=True).start()
        return proc

    procs, restarts, stopped = {}, dict.fromkeys(range(n), 0), False
    try:
        for i in range(n):
            procs[i] = start(i)
            time.sleep(2)  # the first worker takes the layout lock first
        while any(p.poll() is None for p in procs.values()):
            time.sleep(poll_seconds)
            for i, p in procs.items():
                code = p.poll()
                if code not in (None, 0) and restarts[i] < max_restarts and not stopped and (
                        max_hours is None or elapsed_hours() < max_hours - 0.25):
                    restarts[i] += 1
                    log(f"worker {i} crashed (exit code {code}; see {folder / f'gpu{i}.log'}); "
                        f"starting it again ({restarts[i]}/{max_restarts})")
                    procs[i] = start(i)
            if max_hours is not None and not stopped and elapsed_hours() > max_hours + grace_hours:
                log(f"stopping the workers: {grace_hours} h past max_hours (their current run is redone next session)")
                stopped = True
                for p in procs.values():
                    p.terminate()
                deadline = time.perf_counter() + 60
                while any(p.poll() is None for p in procs.values()) and time.perf_counter() < deadline:
                    time.sleep(1)
                for p in procs.values():
                    if p.poll() is None:
                        p.kill()
    except BaseException:
        for p in procs.values():
            p.terminate()
        raise
    time.sleep(1)  # let the log relays finish
    statuses = []
    for i, p in procs.items():
        path = folder / f"status{i}.json"
        if path.exists():
            statuses.append(json.loads(path.read_text()))
        else:
            log(f"worker {i} ended with exit code {p.returncode} and no status (see {folder / f'gpu{i}.log'})")
    if statuses:
        state = {}
        for task in TASKS:
            values = [st["state"][task] for st in statuses]
            state[task] = "done" if "done" in values else ("incomplete" if "incomplete" in values else values[0])
        status = CampaignStatus(Path(statuses[0]["root"]), state, elapsed_hours())
    else:  # no worker reported: say so, but let the notebook finish and save its output
        tasks = args["tasks"]
        state = {task: ("incomplete" if task in tasks else "not chosen") for task in TASKS}
        status = CampaignStatus(Path(args["out_dir"]), state, elapsed_hours())
        log(f"no worker finished normally; see the logs in {folder}")
    log("\n" + status.summary())
    return status


def find_selections(source: str | Path) -> Path:
    """``selections.json`` of a campaign folder, its ``tuning`` folder, or the file itself."""
    source = Path(source)
    for path in (source, source / "selections.json", source / "tuning" / "selections.json"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"no selections.json at {source} (give a campaign folder or the file)")


def fetch_tuned_settings(name: str, notebook: str | None = None, input_dir: str | Path = "/kaggle/input",
                         working_dir: str | Path = "/kaggle/working", log: Callable[[str], None] = print) -> Path:
    """Path of ``<name>/tuning/selections.json`` for ``CampaignSettings(tuned_from=...)``, kept in ``working_dir``.

    Looks under ``input_dir`` (the newest copy among the inputs), then in the
    settings shipped with the package (``tuned/<name>.json``: ``all_xy``, tuned
    on the Beijing PM2.5 data), then fetches it from ``notebook``, a Kaggle
    notebook version such as ``"owner/run-all/versions/9"``, with ``kagglehub``
    (interactive sessions only: Kaggle refuses to attach a notebook in a
    Save & Run All session). The file is copied to
    ``working_dir/<name>/tuning/``, so the session's output holds it and later
    sessions need neither the input nor the download.
    """
    import glob
    import shutil

    relative = f"{name}/tuning/selections.json"
    keep = Path(working_dir) / relative
    if keep.exists():
        return keep
    hits = sorted(glob.glob(f"{input_dir}/**/{relative}", recursive=True), key=os.path.getmtime)
    packaged = Path(__file__).parent / "tuned" / f"{name}.json"
    if not hits and packaged.exists():  # shipped with the package: no input and no download
        hits = [str(packaged)]
    if not hits and notebook:
        try:
            import kagglehub

            got = kagglehub.notebook_output_download(notebook, path=relative)
        except Exception as error:  # noqa: BLE001 - say what to check
            raise FileNotFoundError(f"could not fetch {relative} from {notebook} ({error!r}); check that this version's "
                                    f"Output holds {relative}, or add that version's output as an input") from error
        got = str(got)
        hits = [got] if os.path.isfile(got) else glob.glob(f"{got}/**/{relative}", recursive=True)
        if not hits:
            raise FileNotFoundError(f"{notebook} has no {relative} in its output: pick the version that tuned {name}")
    if not hits:
        raise FileNotFoundError(f"no {relative} under {input_dir}: set TUNED_FROM_NOTEBOOK to the notebook version "
                                f"that tuned {name} (e.g. 'owner/run-all/versions/9'), or add its output as an input")
    keep.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hits[-1], keep)
    log(f"tuned settings from {hits[-1]}")
    return keep


def transfer_selections(selections, resolution) -> list:
    """Copies of ``selections`` for another dataset: image models get ``resolution``, the rest is unchanged."""
    from dataclasses import replace

    out = []
    for sel in selections:
        params = dict(sel.params)
        if "enc.resolution" in params:
            params["enc.resolution"] = resolution_key(resolution)
        out.append(replace(sel, params=params))
    return out


def _default_encoder(resolution: int = 32) -> EncoderConfig:
    from .config import RenderConfig

    return EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation"),
                         render=RenderConfig(resolution=(resolution, resolution)))


def _tune(x_exog, y, spec, split, folder: Path, s: CampaignSettings, check_leakage: bool, may_run: bool,
          left, log, poll_seconds: float = 30.0, results_root: Path | None = None) -> tuple[EncoderConfig, list | None]:
    """Layout tuning, studies and selection; returns the tuned encoder and selections (None if unfinished).

    Several workers may run this at once: they share the studies' trials and
    the re-runs, and wait for each other where a step needs another's result.
    If saved selections lack a model that should be tuned (all its trials
    failed), that model is tuned now and its earlier runs under
    ``results_root``, made with untuned defaults, are set aside.
    """
    from .layout_quality import tune_layout

    folder.mkdir(parents=True, exist_ok=True)
    layout_path, selections_path = folder / "layout.pkl", folder / "selections.json"
    with locked(layout_path):  # one worker fits the layout, the others load it
        if layout_path.exists():
            base, resolutions = pickle.loads(layout_path.read_bytes())
        else:
            log("\n=== tuning: layout (training rows only, no model)")
            result = tune_layout(np.asarray(x_exog)[: split.train_end],
                                 EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation")))
            log(result.summary())
            base, resolutions = result.config, candidate_resolutions(result, k=2)
            layout_path.write_bytes(pickle.dumps((base, resolutions)))
    if s.tuned_from:
        with locked(selections_path):
            if not selections_path.exists():
                source = find_selections(s.tuned_from)
                copied = transfer_selections(load_selections(source), resolutions[0])
                save_selections(selections_path, copied)
                (folder / "transferred_from.txt").write_text(str(source))
                log(f"\n=== tuning: settings copied from {source} (no trials); image models use "
                    f"{resolution_key(resolutions[0])}, this dataset's grid")
    trials = {name: n for name, n in s.trials.items() if n}
    order = [s.encoder_from] + [m for m in IMAGE_MODELS if m != s.encoder_from] + list(BASELINE_MODELS)
    order = [m for m in dict.fromkeys(order) if m in trials and (m in s.image_models or m not in IMAGE_MODELS)]
    if not s.baselines:
        order = [m for m in order if m in IMAGE_MODELS]
    existing = load_selections(selections_path) if selections_path.exists() else None
    if existing is not None:
        missing = [m for m in order if m not in {sel.model for sel in existing}]
        if not missing or not may_run:
            return base, existing
        log(f"\n=== tuning: the saved settings lack {missing} (all their trials failed); tuning them now")
    if not may_run:
        return base, None
    to_tune = set(order) if existing is None else set(missing)

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    problem = TuningProblem(x_exog, y, spec, split, base, resolutions=resolutions, check_leakage=check_leakage)
    storage = f"sqlite:///{folder / 'tuning.db'}"

    def stored(name):
        try:
            return optuna.load_study(study_name=f"{name}-similarity", storage=open_storage(storage))
        except KeyError:
            return None

    def search_train(name):
        return None if name in ("ridge", "lightgbm") else s.search_train

    # studies: run each until its budget is taken; a backbone that reuses the encoder
    # settings waits until the encoder study is finished (other studies run meanwhile)
    studies, fixed, announced, waiting_logged = {}, None, set(), False
    while len(studies) < len(order):
        progressed, waiting = False, False
        for name in order:
            if name in studies:
                continue
            if name not in to_tune:  # tuned earlier: read only
                studies[name] = stored(name)
                if name == s.encoder_from and studies[name] is not None and top_trials(studies[name], 1):
                    fixed = encoder_params(top_trials(studies[name], 1)[0].params)
                progressed = True
                continue
            dependent = name in IMAGE_MODELS and name != s.encoder_from and s.encoder_from in order
            if dependent and s.encoder_from not in studies:
                waiting = True
                continue
            pinned = fixed or {}
            if dependent and stored(name) is not None:  # keep the encoder settings it was started with
                pinned = stored(name).user_attrs.get("fixed", pinned)
            hours = left()
            if name not in announced:
                log(f"\n=== tuning: {name} ({trials[name]} trials)")
                announced.add(name)
            study = tune(name, problem, n_trials=trials[name], storage=storage,
                         timeout=None if hours is None else hours * 3600, train=search_train(name),
                         fixed=pinned if dependent else None)
            finished, running = study_progress(study, trials[name])
            if finished >= trials[name] and not running:
                best = study.best_value if top_trials(study, 1) else math.nan
                log(f"{name}: {finished}/{trials[name]} trials, best val MSE {best:.4f}")
                studies[name] = study
                progressed = True
                if name == s.encoder_from and top_trials(study, 1):
                    fixed = encoder_params(top_trials(study, 1)[0].params)
                    log(f"encoder settings for the other backbones: {fixed}")
            elif finished + running >= trials[name]:
                waiting = True  # another worker is finishing the last trials
            else:
                log(f"{name}: {finished}/{trials[name]} trials (max_hours)")
                return base, None
        if len(studies) < len(order) and waiting and not progressed:
            left()
            if not waiting_logged:
                log("waiting for trials running in another worker")
                waiting_logged = True
            time.sleep(poll_seconds)

    log("\n=== tuning: re-running the best trials")
    groups = []
    for name in order:
        if name in to_tune and top_trials(studies[name], 1):
            groups.append((name, None))
            if s.shuffled and name in IMAGE_MODELS:
                groups.append((name, "shuffled"))
    reruns, waiting_logged = {}, False

    def fits(seconds: float) -> None:
        hours = left()
        if hours is not None and seconds > hours * 3600:
            log(f"stopping: the next re-run (~{seconds / 60:.0f} min) would pass max_hours")
            raise _OutOfTime
    while len(reruns) < len(groups):
        progressed = False
        for name, layout in groups:
            if (name, layout) in reruns:
                continue
            selection = rerun_top(studies[name], problem, k=s.top_k, seeds=tuple(s.rerun_seeds),
                                  train=search_train(name), layout=layout, store=folder / "reruns",
                                  before_each=fits)
            if selection is not None:
                reruns[(name, layout)] = selection
                progressed = True
                if layout is None:
                    log(selection.summary())
        if len(reruns) < len(groups) and not progressed:
            left()
            if not waiting_logged:
                log("waiting for re-runs in another worker")
                waiting_logged = True
            time.sleep(poll_seconds)
    kept = [sel for sel in existing or [] if sel.model not in to_tune and sel.model not in s.controls]
    selections = kept + [reruns[g] for g in groups]
    by_label = {sel.label: sel for sel in selections}
    for control, parent in s.controls.items():
        if parent in by_label:
            selections.append(reuse(by_label[parent], control))
    with locked(selections_path):
        if existing is not None:
            current = load_selections(selections_path)
            if {sel.model for sel in selections} <= {sel.model for sel in current}:
                return base, current  # another worker saved them (and set the old runs aside) first
            redone = {sel.label for sel in selections if sel.model in to_tune or s.controls.get(sel.model) in to_tune}
            redone |= {f"{m}+shuffled" for m in to_tune} | set(to_tune)
            if results_root is not None:
                for results in sorted(Path(results_root).glob("**/results.csv")):
                    n = discard_runs(results.parent, redone, prefixes=tuple(f"{m}@" for m in to_tune))
                    if n:
                        log(f"set aside {n} rows of {sorted(redone)} made before tuning, in {results.parent}"
                            " (results_replaced.csv)")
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
        note = out / "tuning" / "transferred_from.txt"
        origin = f" (copied from {note.read_text().strip()}, not tuned here)" if note.exists() else ""
        sections.append(f"## Tuned settings{origin}\n" + "\n".join(f"- {s.label}: {s.params}" for s in chosen))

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
    if s.tuned_from:
        lines.append(f"tune       settings copied from {s.tuned_from}: layout fit only, no trials")
    elif "tune" in tasks:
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
    "find_selections",
    "fetch_tuned_settings",
    "gpu_count",
    "run_campaign",
    "save_status",
    "transfer_selections",
]

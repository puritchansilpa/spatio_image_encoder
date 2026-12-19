"""The full benchmark: every baseline and every seed of the image backbones, resumable.

``run_experiment`` trains each job (a model on a layout) once per seed and
appends its scores to ``<out_dir>/results.csv`` as soon as it finishes, with
the scaled predictions in ``<out_dir>/predictions/``. Run it again with the
same ``out_dir`` and it skips every (model, seed) already in the CSV, so a
Kaggle session that hits its time limit loses at most the run in progress.
``max_hours`` stops cleanly before a run that would not finish in time.

Jobs come from ``default_jobs``: the baselines (``default_baselines``), the
three image backbones on the similarity layout and, as the layout control,
the same backbones on a shuffled layout (``<name>+shuffled``). Pass tuned
``selections`` (from ``spatio_image_encoder.tuning``) to replace the
defaults with the chosen configurations.

Command line (see ``python -m spatio_image_encoder.experiment --help``)::

    python -m spatio_image_encoder.experiment --dataset wind --out /kaggle/working/wind --seeds 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .benchmarks.base import Forecaster
from .benchmarks.metrics import evaluate
from .config import EncoderConfig, LayoutConfig, RenderConfig
from .tuning import SEARCH_SPACES, Selection, TuningProblem, build_model, encoder_params
from .windows import ChronologicalSplit, WindowSpec

RESULT_FIELDS = (
    "dataset", "model", "layout", "seed", "part", "scale", "horizon", "mse", "mae",
    "uses_exog", "n_parameters", "fit_seconds", "best_epoch",
)
IMAGE_BACKBONES = ("convlstm", "simvp", "predformer")


@dataclass
class Job:
    """One model on one layout; trained once per seed.

    Attributes:
        label: Name in the results (``<model>+shuffled`` for the control).
        model: The unfitted model; ``clone(seed)`` is fitted.
        layout: ``"similarity"`` or ``"shuffled"``.
        encoder: ``enc.*`` overrides for image models (from a tuned selection).
        shuffle_seed: Seed of the shuffled layout.
    """

    label: str
    model: Forecaster
    layout: str = "similarity"
    encoder: dict = field(default_factory=dict)
    shuffle_seed: int = 1


def default_jobs(
    train=None,
    baselines: bool = True,
    image_models: Sequence[str] = IMAGE_BACKBONES,
    shuffled: bool = True,
    shuffle_seed: int = 1,
    selections: Sequence[Selection] | None = None,
    include_controls: bool = True,
) -> list[Job]:
    """The benchmark's jobs: baselines, image backbones and their shuffled-layout control.

    ``selections`` replace the default model with the same label (e.g. a
    tuned ``simvp`` and ``simvp+shuffled``); models without a selection keep
    their defaults. Image models listed in ``image_models`` but missing from
    ``selections`` use the package defaults on the base encoder.
    """
    jobs: dict[str, Job] = {}
    if baselines:
        from .benchmarks.runner import default_baselines

        for name, model in default_baselines(train=train, include_controls=include_controls).items():
            jobs[name] = Job(name, model)
    if image_models:
        from .models import default_image_models

        available = default_image_models(train, include_tau="tau" in image_models)
        for name in image_models:
            jobs[name] = Job(name, available[name])
            if shuffled:
                jobs[f"{name}+shuffled"] = Job(f"{name}+shuffled", available[name], "shuffled", shuffle_seed=shuffle_seed)
    for sel in selections or ():
        image = SEARCH_SPACES[sel.model].image
        jobs[sel.label] = Job(
            sel.label, build_model(sel.model, sel.params, train), sel.layout,
            encoder_params(sel) if image else {}, sel.shuffle_seed,
        )
    return list(jobs.values())


# ------------------------------------------------------------------ results


def _typed(row: Mapping[str, str]) -> dict:
    out: dict[str, Any] = dict(row)
    for key in ("mse", "mae", "fit_seconds"):
        out[key] = float(row[key]) if row.get(key) not in (None, "") else None
    for key in ("seed", "n_parameters", "best_epoch"):
        out[key] = int(float(row[key])) if row.get(key) not in (None, "") else None
    out["horizon"] = int(row["horizon"]) if str(row["horizon"]).isdigit() else row["horizon"]
    out["uses_exog"] = str(row.get("uses_exog")) in ("True", "true", "1")
    return out


def read_results(path: str | Path) -> list[dict]:
    """Rows of a ``results.csv`` with numbers parsed (for ``results_table``)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [_typed(r) for r in csv.DictReader(f)]


def _append(path: Path, rows: Sequence[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def _fingerprint(problem: TuningProblem) -> dict:
    digest = hashlib.sha1()
    digest.update(np.ascontiguousarray(problem.x_exog).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(problem.y, dtype=np.float64)).tobytes())
    fingerprint = {
        "data_sha1": digest.hexdigest(),
        "x_shape": list(problem.x_exog.shape),
        "spec": asdict(problem.spec),
        "split": asdict(problem.split),
        "encoder": repr(problem.encoder),
        "check_leakage": problem.check_leakage,
    }
    return json.loads(json.dumps(fingerprint, default=str))  # as it reads back from experiment.json


def _describe(problem: TuningProblem) -> dict:
    prepared = problem.prepared()
    x_train = problem.x_exog[: problem.split.train_end]
    quality = prepared.encoder.layout_quality(x_train)
    return {
        "frames": list(prepared.frames.shape),
        "static": list(prepared.static.shape),
        "windows": {part: len(w.ends) for part, w in prepared.windows.items()},
        "collisions": prepared.encoder.layout_.collision_report(),
        "layout_quality": {k: v for k, v in asdict(quality).items() if isinstance(v, (int, float))},
    }


# ------------------------------------------------------------------ running


def _safe(label: str) -> str:
    """A file name for a job label (``simvp@layout:grid`` -> ``simvp@layout-grid``)."""
    return re.sub(r"[^A-Za-z0-9_.+@=-]", "-", label)


def run_experiment(
    problem: TuningProblem,
    out_dir: str | Path,
    jobs: Sequence[Job],
    seeds: Sequence[int] = range(5),
    parts: Sequence[str] = ("val", "test"),
    order: str = "seed",
    max_hours: float | None = None,
    save_predictions: bool = True,
    dataset: str = "",
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Train every job once per seed, appending results as each run ends; resumable.

    Args:
        problem: Data, split, windows and base encoder (``TuningProblem``).
        out_dir: Results folder. If it already holds results, they must come
            from the same data, split, windows and encoder, or this raises.
        jobs: From ``default_jobs``.
        seeds: Training seeds; every job runs every seed.
        parts: Parts to score.
        order: ``"seed"`` runs all jobs for seed 0, then seed 1, ... (a full
            table early, more seeds later); ``"model"`` finishes one job's
            seeds before the next.
        max_hours: Stop before starting a run expected to end after this
            many hours from the call (estimated from that job's earlier
            runs). Run again to continue.
        save_predictions: Write ``predictions/<label>__seed<k>.npz``.
        dataset: Tag stored in every row (for merging datasets later).

    Returns:
        All rows in ``results.csv``, earlier sessions' included.
    """
    if order not in ("seed", "model"):
        raise ValueError("order must be 'seed' or 'model'")
    out = Path(out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    meta_path, results_path = out / "experiment.json", out / "results.csv"
    fingerprint = _fingerprint(problem)
    if meta_path.exists():
        stored = json.loads(meta_path.read_text())
        if stored.get("fingerprint") != fingerprint:
            raise ValueError(f"{out} holds results from a different data, split or encoder; use another out_dir")
    else:
        meta_path.write_text(json.dumps({"fingerprint": fingerprint, **_describe(problem)}, indent=1, default=str))

    labels = [j.label for j in jobs]
    if len(set(labels)) != len(labels):
        raise ValueError("job labels must be unique")
    existing = read_results(results_path)
    done = {(r["model"], r["seed"]) for r in existing}
    durations: dict[str, list[float]] = {}
    for r in existing:
        if r["fit_seconds"] is not None and r["part"] == parts[0] and r["scale"] == "scaled" and r["horizon"] == "all":
            durations.setdefault(r["model"], []).append(r["fit_seconds"])

    plan = [(j, s) for s in seeds for j in jobs] if order == "seed" else [(j, s) for j in jobs for s in seeds]
    todo = [(j, s) for j, s in plan if (j.label, s) not in done]
    log(f"{len(plan) - len(todo)} of {len(plan)} runs already in {results_path}; {len(todo)} to go")
    started = time.perf_counter()

    for i, (job, seed) in enumerate(todo, 1):
        if max_hours is not None:
            estimate = float(np.mean(durations[job.label])) if job.label in durations else 0.0
            if time.perf_counter() - started + estimate > max_hours * 3600:
                log(f"stopping: {job.label} seed {seed} (~{estimate / 60:.0f} min) would pass max_hours={max_hours}")
                break
        data = problem.data(job.encoder, job.layout, job.shuffle_seed)
        model = job.model.clone(seed)
        t0 = time.perf_counter()
        model.fit(data)
        seconds = time.perf_counter() - t0
        history = getattr(model, "history_", None)
        try:
            n_parameters = int(model.n_parameters)
        except (AttributeError, RuntimeError):
            n_parameters = None
        meta = {
            "dataset": dataset, "model": job.label, "layout": job.layout, "seed": seed,
            "uses_exog": model.uses_exog and job.encoder.get("enc.exog", "on") != "off", "n_parameters": n_parameters, "fit_seconds": round(seconds, 2),
            "best_epoch": None if history is None else history.best_epoch,
        }
        rows, preds = [], {}
        for part in parts:
            pred = model.predict(data, part)
            preds[part] = pred
            rows += [{**meta, **r} for r in evaluate(pred, data, part)]
        _append(results_path, rows)
        if save_predictions:
            np.savez_compressed(
                out / "predictions" / f"{_safe(job.label)}__seed{seed}.npz",
                **{f"pred_{p}": v for p, v in preds.items()}, **{f"ends_{p}": data.ends[p] for p in parts},
            )
        durations.setdefault(job.label, []).append(seconds)
        score = next(r["mse"] for r in rows if r["part"] == parts[-1] and r["scale"] == "scaled" and r["horizon"] == "all")
        log(f"[{i}/{len(todo)}] {job.label:22s} seed {seed}  {parts[-1]} MSE {score:.4f}  {seconds:.0f}s")
        del model
        _free_gpu()
    return read_results(results_path)


def _free_gpu() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ tables


def layout_control_table(rows: Sequence[dict], part: str = "test", scale: str = "scaled", horizon="all") -> str:
    """Similarity vs shuffled layout per image model, paired by seed (the P0 test).

    ``Δ`` is shuffled minus similarity MSE (positive: the similarity layout
    helps), averaged over the seeds both have; ``wins`` counts seeds where
    the similarity layout is better.
    """
    pick = {(r["model"], r["seed"]): r["mse"] for r in rows
            if r["part"] == part and r["scale"] == scale and r["horizon"] == horizon}
    lines = [
        "| model | similarity MSE | shuffled MSE | Δ (shuffled - similarity) | wins | seeds |",
        "|---|---|---|---|---|---|",
    ]
    controls = sorted({m[: -len("+shuffled")] for m, _ in pick if m.endswith("+shuffled")})
    for name in controls:
        seeds = sorted(s for m, s in pick if m == name and (f"{name}+shuffled", s) in pick)
        if not seeds:
            continue
        sim = np.array([pick[(name, s)] for s in seeds])
        shuf = np.array([pick[(f"{name}+shuffled", s)] for s in seeds])
        diff = shuf - sim
        lines.append(
            f"| {name} | {sim.mean():.4f} ± {sim.std():.4f} | {shuf.mean():.4f} ± {shuf.std():.4f} "
            f"| {diff.mean():+.4f} ± {diff.std():.4f} | {int((diff > 0).sum())}/{len(seeds)} | {len(seeds)} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------- CLI


REAL_DATASETS = ("wind", "appliances", "air_quality")


def _load(args) -> tuple[np.ndarray, np.ndarray, bool]:
    if args.dataset in REAL_DATASETS:
        from .datasets import load_dataset

        options = {
            "wind": {"exog": args.exog or "speed"},
            "appliances": {"freq": args.freq},
            "air_quality": {"target": args.target, "exog": args.exog or "all"},
        }[args.dataset]
        data = load_dataset(args.dataset, args.csv, **options)
        print(data.summary())
        return data.x, data.y, data.check_leakage
    from .synthetic import make_clustered_exogenous, make_moving_front

    raw = (make_clustered_exogenous if args.dataset == "clusters" else make_moving_front)(n_steps=args.n_steps, seed=0)
    return raw.x, raw.y, True


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", choices=REAL_DATASETS + ("clusters", "moving_front"), default="wind")
    p.add_argument("--csv", help="data file (default: search /kaggle/input, then download for the UCI sets)")
    p.add_argument("--exog", help="wind: speed (default) or speed+power; air_quality: all (default) or sensors")
    p.add_argument("--freq", default="10min", help="appliances: 10min or 1h")
    p.add_argument("--target", default="CO(GT)", help="air_quality target column")
    p.add_argument("--n-steps", type=int, default=8000, help="length of a synthetic series")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seq-len", type=int, default=12)
    p.add_argument("--horizons", default="1,6,24")
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--resolution", type=int, default=32)
    p.add_argument("--tune-layout", action="store_true", help="choose grid size and perplexity with tune_layout")
    p.add_argument("--models", default="all", help="comma list of labels to run (default: all jobs)")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--no-shuffled", action="store_true")
    p.add_argument("--selections", help="selections.json from the tuning notebook")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--max-hours", type=float)
    p.add_argument("--order", choices=("seed", "model"), default="seed")
    p.add_argument("--ablation", help="run ablations instead of the benchmark: 'all' or groups from "
                                      "layout,size,channels,static,exog")
    p.add_argument("--ablation-names", help="exact ablations, e.g. layout:grid,exog:off (the reference always runs)")
    p.add_argument("--backbones", default="simvp", help="backbones for --ablation, comma list")
    args = p.parse_args(argv)

    from .benchmarks.nn.training import TrainConfig

    x, y, check_leakage = _load(args)
    spec = WindowSpec(seq_len=args.seq_len, horizons=tuple(int(h) for h in args.horizons.split(",")))
    split = ChronologicalSplit.from_ratios(len(y), args.train, args.val)
    encoder = EncoderConfig(layout=LayoutConfig(method="tsne", metric="abs_correlation"),
                            render=RenderConfig(resolution=(args.resolution, args.resolution)))
    if args.tune_layout:
        from .layout_quality import tune_layout

        tuning = tune_layout(x[: split.train_end], encoder)
        print(tuning.summary())
        encoder = tuning.config
    problem = TuningProblem(x, y, spec, split, encoder, check_leakage=check_leakage)

    selections = None
    if args.selections:
        from .tuning import load_selections

        selections = load_selections(args.selections)
    train = TrainConfig(epochs=args.epochs, patience=args.patience)
    if args.ablation or args.ablation_names:
        _run_ablation(args, problem, encoder, train, selections, spec)
        return
    jobs = default_jobs(train, baselines=not args.no_baselines, shuffled=not args.no_shuffled, selections=selections)
    if args.models != "all":
        wanted = set(args.models.split(","))
        jobs = [j for j in jobs if j.label in wanted]
    rows = run_experiment(problem, args.out, jobs, seeds=range(args.seeds), order=args.order,
                          max_hours=args.max_hours, dataset=args.dataset)

    from .benchmarks.runner import results_table

    print(results_table(rows, part="test", scale="scaled"))
    for h in spec.horizons:
        print(f"\nhorizon {h}\n" + results_table(rows, part="test", scale="scaled", horizon=h))
    print("\nlayout control (test, scaled, all horizons)\n" + layout_control_table(rows))


def _run_ablation(args, problem, encoder, train, selections, spec) -> None:
    from .ablation import GROUPS, ablation_jobs, ablation_plan, ablation_table

    groups = GROUPS if args.ablation in (None, "all") else tuple(args.ablation.split(","))
    names = args.ablation_names.split(",") if args.ablation_names else None
    plan = ablation_plan(encoder, problem.n_exog, groups=groups, names=names)
    print(plan.summary())
    backbones = tuple(args.backbones.split(","))
    params = {s.model: s.params for s in selections or [] if s.layout == "similarity"}
    jobs = ablation_jobs(plan, backbones, train, model_params=params)
    rows = run_experiment(problem, args.out, jobs, seeds=range(args.seeds), order=args.order,
                          max_hours=args.max_hours, dataset=args.dataset)
    for backbone in backbones:
        print(f"\n{backbone} (test, scaled, all horizons)\n" + ablation_table(rows, backbone))
        for h in spec.horizons:
            print(f"\nhorizon {h}\n" + ablation_table(rows, backbone, horizon=h))


if __name__ == "__main__":
    main()


__all__ = [
    "IMAGE_BACKBONES",
    "RESULT_FIELDS",
    "Job",
    "default_jobs",
    "layout_control_table",
    "main",
    "read_results",
    "run_experiment",
]

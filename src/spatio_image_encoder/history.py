"""History-length sweep: how each model degrades as the training history shrinks.

For each ``fraction`` the series is cut so that only the most recent
``fraction`` of the training period remains; validation and test rows are
unchanged. Everything that is fitted on training rows (scalers, the layout,
the size strategy, the static channels and every model) sees only the
shortened history, as it would in deployment with that much data.

Scores use the ``reference`` scale: the target's z-score from the **full**
training period. The per-run ``scaled`` scale uses each fraction's own
training statistics and so is not comparable across fractions.

Each fraction is a ``run_experiment`` folder (``<out>/frac_<f>``), so the
sweep resumes like the benchmark. The full-history point is an ordinary
benchmark run: point ``full_dir`` at the benchmark's folder to reuse its
runs instead of training them again. Runs go seed by seed across all
fractions, so a complete curve for seed 0 exists early.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .experiment import Job, ResultRows, read_results, run_experiment
from .tuning import TuningProblem
from .windows import ChronologicalSplit

DEFAULT_FRACTIONS = (1.0, 0.3, 0.1, 0.03)


def truncate_history(problem: TuningProblem, fraction: float) -> tuple[TuningProblem, int]:
    """``problem`` with only the last ``fraction`` of its training rows, and the number of rows cut.

    The leakage check is only run on the full history: a short training
    period with many variables can be fitted almost exactly by chance.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    split = problem.split
    if fraction == 1:
        return problem, 0
    keep = int(round(split.train_end * fraction))
    if keep < problem.spec.seq_len + max(problem.spec.horizons) + 1:
        raise ValueError(f"fraction {fraction} keeps {keep} training rows: too few for one window")
    start = split.train_end - keep
    short = TuningProblem(
        problem.x_exog[start:], problem.y[start:], problem.spec,
        ChronologicalSplit(n=split.n - start, train_end=keep, val_end=split.val_end - start),
        problem.encoder, resolutions=problem.resolutions, coordinates=problem.coordinates,
        check_leakage=False, cache_size=problem.cache_size,
    )
    return short, start


def reference_scale(problem: TuningProblem) -> tuple[np.ndarray, np.ndarray]:
    """The target's z-score statistics on the full training period (as ``prepare_data`` fits them).

    On the full history the ``reference`` scale is therefore the ``scaled``
    scale, which lets a benchmark run stand in for fraction 1.0.
    """
    prepared = problem.prepared()
    return np.asarray(prepared.target_mean), np.asarray(prepared.target_std)


def _folder(out: Path, fraction: float) -> Path:
    return out / f"frac_{fraction:g}"


def history_sweep(
    problem: TuningProblem,
    out_dir: str | Path,
    jobs: Sequence[Job],
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seeds: Sequence[int] = range(3),
    full_dir: str | Path | None = None,
    max_hours: float | None = None,
    dataset: str = "",
    save_predictions: bool = False,
    wait: bool = True,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Run every job on every history fraction and seed; resumable.

    Args:
        problem: The full-history problem (as for the benchmark).
        out_dir: Sweep folder; fraction ``f`` goes to ``<out_dir>/frac_<f>``.
        jobs: From ``default_jobs`` (or a subset).
        fractions: Fractions of the training period to keep, most recent rows.
        seeds: Training seeds.
        full_dir: Folder for fraction 1.0, e.g. the benchmark's output, so its
            finished runs are reused. Default ``<out_dir>/frac_1``.
        max_hours: Stop before a run that would end later than this.

    Returns:
        All rows of every fraction, each with ``fraction`` and
        ``train_windows`` added.
    """
    import time

    out = Path(out_dir)
    reference = reference_scale(problem)
    problems, folders = {}, {}
    full_windows = problem.data({}, "similarity", None).ends
    for f in fractions:
        short, start = truncate_history(problem, f)
        ends = short.data({}, "similarity", None).ends
        for part in ("val", "test"):
            if not np.array_equal(ends[part] + start, full_windows[part]):
                raise RuntimeError(f"fraction {f}: {part} windows differ from the full history")
        problems[f] = short
        folders[f] = Path(full_dir) if (f == 1 and full_dir is not None) else _folder(out, f)
        log(f"fraction {f:g}: {short.split.train_end} training rows, {len(ends['train'])} training windows")

    started = time.perf_counter()
    # first pass: skip runs another process holds; second pass (wait): wait for them
    for waiting in ((False, True) if wait else (False,)):
        for seed in seeds:
            for f in fractions:
                left = None
                if max_hours is not None:
                    left = max_hours - (time.perf_counter() - started) / 3600
                    if left <= 0:
                        log("stopping: max_hours reached")
                        stopped = ResultRows(read_sweep(out, fractions, full_dir))
                        stopped.out_of_time = True
                        return stopped
                rows = run_experiment(problems[f], folders[f], jobs, seeds=[seed], max_hours=left, dataset=dataset,
                                      save_predictions=save_predictions, reference=reference, log=log,
                                      wait=waiting)
                if rows.out_of_time:
                    log(f"stopping: fraction {f:g} seed {seed} is not finished (max_hours)")
                    stopped = ResultRows(read_sweep(out, fractions, full_dir))
                    stopped.out_of_time = True
                    return stopped
    return ResultRows(read_sweep(out, fractions, full_dir))


def read_sweep(out_dir: str | Path, fractions: Sequence[float] = DEFAULT_FRACTIONS,
               full_dir: str | Path | None = None) -> list[dict]:
    """The rows of every fraction folder, with ``fraction`` and ``train_windows`` added."""
    import json

    out = Path(out_dir)
    rows = []
    for f in fractions:
        folder = Path(full_dir) if (f == 1 and full_dir is not None) else _folder(out, f)
        meta = folder / "experiment.json"
        windows = json.loads(meta.read_text()).get("windows", {}).get("train") if meta.exists() else None
        found = read_results(folder / "results.csv")
        if f == 1:
            # runs from the benchmark carry no reference rows; on the full history it is the scaled scale
            have = {(r["model"], r["seed"]) for r in found if r["scale"] == "reference"}
            found += [{**r, "scale": "reference"} for r in found
                      if r["scale"] == "scaled" and (r["model"], r["seed"]) not in have]
        rows += [{**r, "fraction": f, "train_windows": windows} for r in found]
    return rows


def history_summary(rows: Sequence[dict], part: str = "test", horizon="all") -> dict[str, dict[float, tuple]]:
    """``{model: {fraction: (mean MSE, std, seeds)}}`` on the reference scale."""
    groups: dict[tuple[str, float], list[float]] = {}
    for r in rows:
        if r["part"] == part and r["scale"] == "reference" and r["horizon"] == horizon:
            groups.setdefault((r["model"], r["fraction"]), []).append(r["mse"])
    out: dict[str, dict[float, tuple]] = {}
    for (model, f), values in groups.items():
        out.setdefault(model, {})[f] = (float(np.mean(values)), float(np.std(values)), len(values))
    return out


def history_table(rows: Sequence[dict], part: str = "test", horizon="all") -> str:
    """MSE (full-history z-score) per model and history fraction, and the change from full history.

    The last column is MSE at the shortest fraction over MSE at full history:
    how much the model suffers when history is short. Models are sorted by
    MSE at the shortest fraction.
    """
    summary = history_summary(rows, part, horizon)
    fractions = sorted({f for per in summary.values() for f in per}, reverse=True)
    if not fractions:
        return "(no reference-scale rows)"
    windows = {}
    for r in rows:
        windows.setdefault(r["fraction"], r.get("train_windows"))
    head = " | ".join(f"{f:g} ({windows.get(f) or '?'} win.)" for f in fractions)
    lines = [f"| model | {head} | shortest / full |", "|---|" + "---|" * (len(fractions) + 1)]
    shortest, full = fractions[-1], fractions[0]

    def key(item):
        per = item[1]
        return per[shortest][0] if shortest in per else np.inf

    for model, per in sorted(summary.items(), key=key):
        cells = [f"{per[f][0]:.4f} ± {per[f][1]:.4f}" if f in per else "-" for f in fractions]
        ratio = f"{per[shortest][0] / per[full][0]:.2f}x" if shortest in per and full in per and shortest != full else "-"
        lines.append(f"| {model} | " + " | ".join(cells) + f" | {ratio} |")
    return "\n".join(lines)


def layout_gap_by_history(rows: Sequence[dict], part: str = "test", horizon="all") -> str:
    """Shuffled minus similarity MSE per image model and fraction, paired by seed.

    The hypothesis is that the layout helps more when history is short: the
    gap should grow as the fraction falls.
    """
    pick = {(r["model"], r["fraction"], r["seed"]): r["mse"] for r in rows
            if r["part"] == part and r["scale"] == "reference" and r["horizon"] == horizon}
    fractions = sorted({f for _, f, _ in pick}, reverse=True)
    models = sorted({m[: -len("+shuffled")] for m, _, _ in pick if m.endswith("+shuffled")})
    lines = ["| model | " + " | ".join(f"{f:g}" for f in fractions) + " |", "|---|" + "---|" * len(fractions)]
    for model in models:
        cells = []
        for f in fractions:
            seeds = [s for m, ff, s in pick if m == model and ff == f and (f"{model}+shuffled", f, s) in pick]
            if not seeds:
                cells.append("-")
                continue
            gap = np.array([pick[(f"{model}+shuffled", f, s)] - pick[(model, f, s)] for s in seeds])
            cells.append(f"{gap.mean():+.4f} ({int((gap > 0).sum())}/{len(gap)})")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_FRACTIONS",
    "history_summary",
    "history_sweep",
    "history_table",
    "layout_gap_by_history",
    "read_sweep",
    "reference_scale",
    "truncate_history",
]

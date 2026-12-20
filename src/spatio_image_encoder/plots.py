"""Figures for the technical note (matplotlib, imported only when a function is called).

* ``plot_history``: test MSE against the fraction of training history kept.
* ``plot_cost``: test MSE against training time per run, one point per model.

Both are static images: the tables (``history_table``, ``cost_table``) are
the exact numbers behind them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# validated categorical palette (light surface), in fixed slot order
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
NEUTRAL = "#8a8a8a"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
CLASSICAL = ("seasonal_naive", "ridge", "lightgbm")


def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _axes(ax, size):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=size, dpi=150)
    _style(ax)
    return ax


def plot_history(rows: Sequence[dict], models: Sequence[str], part: str = "test", horizon="all", ax=None,
                 legend: bool = True):
    """MSE (full-history z-score) against the fraction of training history, mean ± std over seeds.

    ``models`` fixes each line's colour by its position (at most 8), whether or not it ran, so a
    model keeps its colour across figures. A
    ``<name>+shuffled`` model shares its base model's colour, dashed;
    ``seasonal_naive`` is grey.
    """
    from .history import history_summary

    summary = history_summary(rows, part, horizon)
    bases = [m for m in models if not m.endswith("+shuffled") and m != "seasonal_naive"]
    if len(bases) > len(SLOTS):
        raise ValueError(f"at most {len(SLOTS)} models (shuffled controls and seasonal_naive aside)")
    colour = {m: SLOTS[i] for i, m in enumerate(bases)}
    ax = _axes(ax, (6.4, 4.0))
    fractions = sorted({f for per in summary.values() for f in per})
    for model in models:
        if model not in summary:
            continue
        per = summary[model]
        fs = sorted(per)
        mean = np.array([per[f][0] for f in fs])
        std = np.array([per[f][1] for f in fs])
        base = model[: -len("+shuffled")] if model.endswith("+shuffled") else model
        c = NEUTRAL if model == "seasonal_naive" else colour.get(base, NEUTRAL)
        style = "--" if model.endswith("+shuffled") else "-"
        ax.plot(fs, mean, style, color=c, linewidth=2, marker="o", markersize=6,
                markerfacecolor="white" if style == "--" else c, markeredgecolor=c, markeredgewidth=1.5, label=model)
        if np.any(std > 0):
            ax.fill_between(fs, mean - std, mean + std, color=c, alpha=0.12, linewidth=0)
    ax.set_xscale("log")
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{f * 100:g}%" for f in fractions])
    ax.minorticks_off()
    ax.set_xlabel("training history kept (most recent rows)", color=TEXT, fontsize=10)
    ax.set_ylabel(f"{part} MSE (z-score of full-history target)", color=TEXT, fontsize=10)
    title = "All horizons" if horizon == "all" else f"Horizon {horizon} steps"
    ax.set_title(f"{title}: error as training history shrinks (lower is better)", color=TEXT, fontsize=10, loc="left")
    if legend:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return ax


def plot_cost(rows: Sequence[dict], part: str = "test", scale: str = "scaled", horizon="all", ax=None):
    """One point per model: MSE against mean training time per run (log scale), named.

    Image backbones are blue circles (their shuffled controls hollow), neural
    baselines orange squares, classical baselines aqua triangles. Lower left
    is better; runs under one second are drawn at one second.
    """
    from .experiment import cost_summary

    ax = _axes(ax, (6.4, 4.2))
    kinds = {
        "image": dict(color=SLOTS[0], marker="o"),
        "neural baseline": dict(color=SLOTS[1], marker="s"),
        "classical baseline": dict(color=SLOTS[2], marker="^"),
    }
    seen, labels = set(), []
    for e in cost_summary(rows, part, scale, horizon):
        name = e["model"]
        base = name.split("+")[0].split("@")[0]
        kind = "classical baseline" if base in CLASSICAL else (
            "image" if base in ("convlstm", "simvp", "tau", "predformer") else "neural baseline")
        x = max((e["fit_minutes"] or 0) * 60, 1.0)
        spec = kinds[kind]
        hollow = name.endswith("+shuffled")
        label = None
        if kind not in seen and not hollow:
            label, _ = kind, seen.add(kind)
        ax.errorbar(x, e["mse"], yerr=e["mse_std"], fmt=spec["marker"], color=spec["color"], markersize=8,
                    markerfacecolor="white" if hollow else spec["color"], markeredgewidth=1.5,
                    elinewidth=1, capsize=0, label=label, zorder=3)
        labels.append((name, x, e["mse"]))
    if any(r["model"].endswith("+shuffled") for r in rows):
        ax.errorbar([], [], fmt="o", color=SLOTS[0], markerfacecolor="white", markersize=8, markeredgewidth=1.5,
                    label="image, shuffled layout")
    ax.set_xscale("log")
    _place_labels(ax, labels)
    ax.set_xlabel("training time per run (s, log scale; under 1 s drawn at 1 s)", color=TEXT, fontsize=10)
    ax.set_ylabel(f"{part} MSE ({scale})", color=TEXT, fontsize=10)
    ax.set_title("Accuracy against training cost (lower left is better)", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return ax


def _place_labels(ax, labels, size: float = 7.0) -> None:
    """Name each point to its right, moving a label down while it would overlap one already placed."""
    ax.autoscale_view()
    to_px = ax.transData.transform
    dpi_scale = ax.figure.dpi / 72
    height = 1.3 * size * dpi_scale
    placed = []  # (x0, x1, y0, y1) in pixels
    for name, x, y in sorted(labels, key=lambda item: -item[2]):
        px, py = to_px((x, y))
        width = 0.6 * size * dpi_scale * len(name)
        dy = 3 * dpi_scale
        for _ in range(20):
            box = (px + 6 * dpi_scale, px + 6 * dpi_scale + width, py + dy, py + dy + height)
            if not any(box[0] < b[1] and b[0] < box[1] and box[2] < b[3] and b[2] < box[3] for b in placed):
                break
            dy -= height
        placed.append(box)
        ax.annotate(name, (x, y), xytext=(6, dy / dpi_scale), textcoords="offset points", fontsize=size,
                    color=TEXT_2, va="bottom")


__all__ = ["plot_cost", "plot_history"]

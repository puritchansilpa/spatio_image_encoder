"""Ablations of the representation: change one element at a time, same backbone, same windows.

Each ablation is the reference encoder ("full") with one change:

* **layout**: ``shuffled`` (same pixels, variables placed at random, so
  occupancy is unchanged), ``random`` (random positions), ``grid`` (regular
  grid in column order: the "reshape the vector" image), ``pca`` (linear
  embedding instead of t-SNE), ``umap`` (if installed).
* **size**: points, fixed-size disks, disks sized by volatility,
  cross-correlation or spectral content, Gaussian blobs.
* **channels**: value only, value + velocity, value + velocity + acceleration.
* **static**: no static channels, occupancy mask only, mask + coordinates,
  and all (adds log variance and |correlation with the target|, both from
  training rows).
* **exog**: ``off``: the backbone gets blank frames, so it forecasts from the
  target history alone with the same architecture and training.

Ablations identical to the reference (for example ``size:point`` when the
reference draws points) are left out, and so are ablations that do not fit
on the grid (disks need a margin); ``ablation_plan`` reports both.

Every ablation runs through ``run_experiment``, so it is resumable and
seeds are paired; ``ablation_table`` reports the paired change against the
reference.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .config import EncoderConfig
from .experiment import Job
from .tuning import CHANNEL_SETS, SIZES, STATIC_SETS, build_model, encoder_config

GROUPS = ("layout", "size", "channels", "static", "exog")


@dataclass(frozen=True)
class Ablation:
    """One change to the reference encoder.

    Attributes:
        name: ``<group>:<value>``, or ``full`` for the reference.
        group: One of ``GROUPS`` (``reference`` for ``full``).
        description: What changes.
        encoder: ``enc.*`` overrides (see ``tuning.encoder_config``).
        layout: ``similarity`` or ``shuffled``.
    """

    name: str
    group: str
    description: str
    encoder: dict = field(default_factory=dict)
    layout: str = "similarity"


def _all_ablations() -> list[Ablation]:
    out = [Ablation("full", "reference", "the reference encoder")]
    out += [
        Ablation("layout:shuffled", "layout", "same pixels as the similarity layout, variables placed at random",
                 layout="shuffled"),
        Ablation("layout:random", "layout", "random positions (occupancy changes too)", {"enc.layout": "random"}),
        Ablation("layout:grid", "layout", "regular grid in column order, no similarity", {"enc.layout": "grid"}),
        Ablation("layout:pca", "layout", "PCA embedding instead of t-SNE", {"enc.layout": "pca"}),
        Ablation("layout:tsne", "layout", "t-SNE embedding", {"enc.layout": "tsne"}),
    ]
    if importlib.util.find_spec("umap") is not None:
        out.append(Ablation("layout:umap", "layout", "UMAP embedding", {"enc.layout": "umap"}))
    out += [Ablation(f"size:{k}", "size", _SIZE_TEXT[k], {"enc.size": k}) for k in SIZES]
    out += [Ablation(f"channels:{k}", "channels", f"dynamic channels {', '.join(CHANNEL_SETS[k])}", {"enc.channels": k})
            for k in CHANNEL_SETS]
    out += [Ablation(f"static:{k}", "static", f"static channels: {', '.join(STATIC_SETS[k]) or 'none'}", {"enc.static": k})
            for k in STATIC_SETS]
    out.append(Ablation("exog:off", "exog", "blank frames: target history only, same model", {"enc.exog": "off"}))
    return out


_SIZE_TEXT = {
    "point": "one pixel per variable",
    "disk-uniform": "disks of one size",
    "disk-volatility": "disk radius from each variable's training volatility",
    "disk-cross_correlation": "disk radius from each variable's training correlation with the others",
    "disk-fft": "disk radius from each variable's spectral content",
    "gaussian-0.5": "Gaussian blobs, sigma 0.5 px",
    "gaussian-1.0": "Gaussian blobs, sigma 1 px",
}


@dataclass
class AblationPlan:
    """The ablations that will run, and those left out with the reason."""

    ablations: list[Ablation]
    skipped: dict[str, str]

    def summary(self) -> str:
        lines = [f"{len(self.ablations)} ablations:"]
        lines += [f"  {a.name:38s} {a.description}" for a in self.ablations]
        if self.skipped:
            lines.append("left out:")
            lines += [f"  {name:38s} {why}" for name, why in self.skipped.items()]
        return "\n".join(lines)


def _fits(config: EncoderConfig, n_variables: int) -> bool:
    h, w = config.render.resolution
    m = config.render.effective_margin()
    return config.layout.collisions != "resolve" or (h - 2 * m) * (w - 2 * m) >= n_variables


def ablation_plan(base: EncoderConfig, n_variables: int, groups: Sequence[str] = GROUPS,
                  names: Sequence[str] | None = None) -> AblationPlan:
    """The reference plus every ablation in ``groups`` (or exactly ``names``) that differs from it and fits."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}; choose from {GROUPS}")
    reference = repr(base)
    chosen, skipped = [], {}
    for a in _all_ablations():
        if a.name != "full":
            if names is not None and a.name not in names:
                continue
            if names is None and a.group not in groups:
                continue
        config = encoder_config(base, a.encoder)
        if a.name != "full" and a.layout == "similarity" and "enc.exog" not in a.encoder and repr(config) == reference:
            skipped[a.name] = "same as the reference"
            continue
        if not _fits(config, n_variables):
            h, w = config.render.resolution
            skipped[a.name] = f"{n_variables} variables do not fit in {h}x{w} with a margin of {config.render.effective_margin()}"
            continue
        chosen.append(a)
    if names is not None:
        missing = set(names) - {a.name for a in chosen} - set(skipped)
        if missing:
            raise ValueError(f"unknown ablations {sorted(missing)}")
    return AblationPlan(chosen, skipped)


def ablation_jobs(plan: AblationPlan, backbones: Sequence[str] = ("simvp",), train=None,
                  model_params: dict[str, dict] | None = None, shuffle_seed: int = 1) -> list[Job]:
    """One job per (backbone, ablation), labelled ``<backbone>@<ablation>``.

    ``model_params`` gives a backbone's tuned parameters (a selection's
    ``params``); its ``enc.*`` entries are ignored, so every ablation starts
    from the same reference encoder.
    """
    from .models import default_image_models

    defaults = default_image_models(train, include_tau="tau" in backbones)
    jobs = []
    for backbone in backbones:
        params = {k: v for k, v in (model_params or {}).get(backbone, {}).items() if not k.startswith("enc.")}
        model = build_model(backbone, params, train) if params else defaults[backbone]
        for a in plan.ablations:
            jobs.append(Job(f"{backbone}@{a.name}", model, a.layout, dict(a.encoder), shuffle_seed))
    return jobs


def ablation_table(rows: Sequence[dict], backbone: str, part: str = "test", scale: str = "scaled",
                   horizon="all") -> str:
    """Each ablation against the reference for one backbone, paired by seed.

    ``Δ`` is ablation minus reference MSE: positive means the removed or
    changed element was helping. ``ref better`` counts seeds where the
    reference wins.
    """
    pick = {(r["model"], r["seed"]): r["mse"] for r in rows
            if r["part"] == part and r["scale"] == scale and r["horizon"] == horizon}
    ref = f"{backbone}@full"
    names = []
    for model, _ in pick:
        if model.startswith(f"{backbone}@") and model != ref and model not in names:
            names.append(model)
    order = {a.name: i for i, a in enumerate(_all_ablations())}
    names.sort(key=lambda m: order.get(m.split("@", 1)[1], len(order)))
    lines = [f"| {backbone}: ablation | MSE ({scale}) | Δ vs full | ref better | seeds |", "|---|---|---|---|---|"]
    ref_seeds = sorted(s for m, s in pick if m == ref)
    if ref_seeds:
        vals = np.array([pick[(ref, s)] for s in ref_seeds])
        lines.append(f"| **full** | {vals.mean():.4f} ± {vals.std():.4f} | | | {len(ref_seeds)} |")
    for name in names:
        seeds = sorted(s for m, s in pick if m == name)
        vals = np.array([pick[(name, s)] for s in seeds])
        paired = [s for s in seeds if (ref, s) in pick]
        if paired:
            diff = np.array([pick[(name, s)] - pick[(ref, s)] for s in paired])
            delta = f"{diff.mean():+.4f} ± {diff.std():.4f}"
            wins = f"{int((diff > 0).sum())}/{len(paired)}"
        else:
            delta, wins = "-", "-"
        lines.append(f"| {name.split('@', 1)[1]} | {vals.mean():.4f} ± {vals.std():.4f} | {delta} | {wins} | {len(seeds)} |")
    return "\n".join(lines)


__all__ = ["GROUPS", "Ablation", "AblationPlan", "ablation_jobs", "ablation_plan", "ablation_table"]

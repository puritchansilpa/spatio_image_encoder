"""Loaders for the real datasets.

Wind farm (``load_wind``): the "Wind Spatio-Temporal Dataset" CSV with one
row per hour, a ``Time`` column, ``Turbine<i>_Power`` and ``Turbine<i>_Speed``
for 200 turbines and ``Mast<j>_Speed`` / ``Mast<j>_Dir...`` for the met
masts. The target is total farm power (the sum of the turbine power
columns); its own history is a separate model input (``y_hist``).

Exogenous sets (``exog``):

* ``"speed"`` (default, the clean experiment): turbine and mast wind speeds
  and mast wind direction as sine and cosine. The target is not computable
  from these, so "do the exogenous variables help?" is a fair question.
* ``"speed+power"``: also every turbine's power. Total power at t is then
  exactly the sum of image columns at t. That is not future leakage (the
  target history up to t is an input anyway) but it changes the question to
  "does the per-turbine breakdown help?"; the leakage check is turned off
  for it and results must be reported as a separate setting.
"""

from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WIND_CSV_NAME = "Wind Spatio-Temporal Dataset - Filled.csv"
WIND_EXOG_SETS = ("speed", "speed+power")

_TURBINE = re.compile(r"^turb(?:ine)?[\s_-]*(\d+)[\s_-]*(power|speed)$", re.IGNORECASE)
_MAST = re.compile(r"^mast[\s_-]*(\d+)[\s_-]*(speed|dir\w*)$", re.IGNORECASE)


@dataclass
class WindDataset:
    """A wind farm series ready for ``prepare_data``.

    Attributes:
        x: Exogenous variables, (time, n_variables), float64.
        y: Total farm power, (time,).
        columns: Name of each column of ``x`` (direction columns end in
            ``_sin`` / ``_cos``).
        time: Timestamps as ``datetime64`` when the time column parses, else
            the raw strings; ``None`` without a time column.
        exog: The exogenous set used.
        check_leakage: What to pass to ``prepare_data``.
        n_turbines, n_masts: Counts found in the file.
        ignored: Columns that matched no known pattern and were left out.
    """

    x: np.ndarray
    y: np.ndarray
    columns: list[str]
    time: np.ndarray | None
    exog: str
    check_leakage: bool
    n_turbines: int
    n_masts: int
    ignored: list[str] = field(default_factory=list)

    def summary(self) -> str:
        span = ""
        if self.time is not None and np.issubdtype(self.time.dtype, np.datetime64) and len(self.time):
            steps = np.diff(self.time).astype("timedelta64[m]").astype(np.int64)
            step = int(np.median(steps)) if steps.size else 0
            gaps = int((steps != step).sum()) if steps.size else 0
            span = f", {self.time[0]} to {self.time[-1]}, step {step} min ({gaps} irregular steps)"
        missing = float(np.isnan(self.x).mean())
        return (
            f"wind: {self.x.shape[0]} rows{span}; {self.n_turbines} turbines, {self.n_masts} masts; "
            f"exog '{self.exog}' = {self.x.shape[1]} columns ({missing:.2%} missing); "
            f"target = total power (mean {np.nanmean(self.y):.3f}, std {np.nanstd(self.y):.3f})"
            + (f"; ignored columns: {self.ignored}" if self.ignored else "")
        )


def find_wind_csv(root: str | Path = "/kaggle/input", name: str = WIND_CSV_NAME) -> Path:
    """Search ``root`` recursively for the wind CSV (Kaggle input folders vary in depth)."""
    root = Path(root)
    hits = sorted(root.rglob(name))
    if not hits:
        hits = sorted(p for p in root.rglob("*.csv") if "wind" in p.name.lower())
    if not hits:
        raise FileNotFoundError(f"no {name!r} under {root}; add the dataset as a notebook input or pass the path")
    return hits[0]


def _parse_time(values: list[str]) -> np.ndarray:
    try:
        return np.array([np.datetime64(v.strip().replace(" ", "T")) for v in values])
    except ValueError:
        return np.array(values)


def load_wind(
    path: str | Path | None = None,
    exog: str = "speed",
    time_column: str = "Time",
    direction_unit: str = "auto",
) -> WindDataset:
    """Read the wind CSV and split it into exogenous variables and target.

    Args:
        path: The CSV; default ``find_wind_csv()``.
        exog: ``"speed"`` or ``"speed+power"`` (see the module docstring).
        time_column: Name of the timestamp column (skipped if absent).
        direction_unit: ``"degrees"``, ``"radians"`` or ``"auto"`` (degrees
            when any value exceeds 2*pi).
    """
    if exog not in WIND_EXOG_SETS:
        raise ValueError(f"exog must be one of {WIND_EXOG_SETS}")
    path = Path(path) if path is not None else find_wind_csv()
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]

    def column(i: int) -> np.ndarray:
        return np.array([float(r[i]) if r[i].strip() not in ("", "nan", "NaN", "NA") else np.nan for r in rows])

    power: dict[int, int] = {}
    speed: dict[int, int] = {}
    mast_speed: dict[int, int] = {}
    mast_dir: dict[int, int] = {}
    time_index, ignored = None, []
    for i, name in enumerate(header):
        if name.lower() == time_column.lower():
            time_index = i
        elif m := _TURBINE.match(name):
            (power if m.group(2).lower() == "power" else speed)[int(m.group(1))] = i
        elif m := _MAST.match(name):
            (mast_speed if m.group(2).lower() == "speed" else mast_dir)[int(m.group(1))] = i
        else:
            ignored.append(name)
    if not power:
        raise ValueError(f"no Turbine<i>_Power columns in {path}; found {header[:8]}...")
    if ignored:
        warnings.warn(f"wind CSV: ignoring columns that match no known pattern: {ignored}", stacklevel=2)

    time = _parse_time([r[time_index] for r in rows]) if time_index is not None else None
    order = np.argsort(time, kind="stable") if time is not None and np.issubdtype(time.dtype, np.datetime64) else None

    y = np.sum([column(power[k]) for k in sorted(power)], axis=0)
    names, cols = [], []
    for k in sorted(speed):
        names.append(header[speed[k]])
        cols.append(column(speed[k]))
    for k in sorted(mast_speed):
        names.append(header[mast_speed[k]])
        cols.append(column(mast_speed[k]))
    for k in sorted(mast_dir):
        angle = column(mast_dir[k])
        degrees = direction_unit == "degrees" or (direction_unit == "auto" and np.nanmax(np.abs(angle)) > 2 * np.pi)
        rad = np.deg2rad(angle) if degrees else angle
        names += [f"{header[mast_dir[k]]}_sin", f"{header[mast_dir[k]]}_cos"]
        cols += [np.sin(rad), np.cos(rad)]
    if exog == "speed+power":
        for k in sorted(power):
            names.append(header[power[k]])
            cols.append(column(power[k]))
    if not cols:
        raise ValueError("no exogenous columns found (turbine or mast speeds)")

    x = np.column_stack(cols)
    if order is not None:
        x, y, time = x[order], y[order], time[order]
        if len(np.unique(time)) != len(time):
            raise ValueError("duplicate timestamps in the wind CSV")
    return WindDataset(
        x=x, y=y, columns=names, time=time, exog=exog, check_leakage=exog == "speed",
        n_turbines=len(power), n_masts=len(set(mast_speed) | set(mast_dir)), ignored=ignored,
    )


__all__ = ["WIND_CSV_NAME", "WIND_EXOG_SETS", "WindDataset", "find_wind_csv", "load_wind"]

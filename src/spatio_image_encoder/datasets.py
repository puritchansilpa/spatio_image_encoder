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

UCI Appliances energy (``load_appliances``) and UCI Air Quality
(``load_air_quality``) are described at their functions. ``load_dataset``
loads any of the three by name.

Loaders only clean: parse, mark missing values, remove duplicate or
mostly-missing columns, remove look-ahead in the source, and apply fixed
transforms with no fitted statistics (``log1p``). They never scale: every
statistic (z-scores of the variables and the target) is fitted on the
training rows inside ``prepare_data``, and missing inputs are filled there
from the past only. Windows whose target or target history is missing are
dropped by ``prepare_data``.
"""

from __future__ import annotations

import csv
import io
import os
import re
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Sequence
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
        found = sorted(p.name for p in root.rglob("*.csv"))[:10] if root.is_dir() else []
        hint = ""
        if any(f.lower() in ("x_raw.csv", "x.csv") for f in found):
            hint = ' These look like an X/y pair: set DATASET = "xy" (load_xy).'
        raise FileNotFoundError(
            f"no {name!r} under {root}; add the wind dataset as a notebook input or pass the path. "
            f"CSV files found there: {found or 'none'}.{hint}"
        )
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




# ----------------------------------------------------------------- shared


@dataclass
class SeriesDataset:
    """A cleaned dataset ready for ``prepare_data``.

    Attributes:
        name: Dataset name.
        x: Exogenous variables, (time, n_variables), float64, NaN where missing.
        y: Target, (time,), NaN where missing, after ``target_transform``.
        columns: Name of each column of ``x``.
        time: Timestamps (``datetime64``), on a regular grid.
        target: Name of the target column.
        target_transform: ``"log1p"`` or ``None``. Scores on the ``original``
            scale are in transformed units; ``inverse_target`` maps back.
        check_leakage: What to pass to ``prepare_data``.
        step: Time step of a row, as text.
        notes: What cleaning did, one line per step.
    """

    name: str
    x: np.ndarray
    y: np.ndarray
    columns: list[str]
    time: np.ndarray
    target: str
    target_transform: str | None = None
    check_leakage: bool = True
    step: str = ""
    notes: list[str] = field(default_factory=list)

    def inverse_target(self, y: np.ndarray) -> np.ndarray:
        """Undo ``target_transform`` (for predictions in the target's own unit)."""
        return np.expm1(y) if self.target_transform == "log1p" else np.asarray(y)

    def summary(self) -> str:
        missing_x = float(np.isnan(self.x).mean())
        missing_y = float(np.isnan(self.y).mean())
        transform = f" ({self.target_transform})" if self.target_transform else ""
        lines = [
            f"{self.name}: {len(self.y)} rows of {self.step}, {self.time[0]} to {self.time[-1]}; "
            f"{self.x.shape[1]} exogenous columns ({missing_x:.1%} missing); target {self.target}{transform} "
            f"({missing_y:.1%} missing, mean {np.nanmean(self.y):.3f}, std {np.nanstd(self.y):.3f})"
        ]
        return "\n".join(lines + [f"  - {n}" for n in self.notes])


def default_cache_dir() -> Path:
    """Where downloads go: ``$SPATIO_DATA`` or ``~/.cache/spatio_image_encoder``."""
    return Path(os.environ.get("SPATIO_DATA", Path.home() / ".cache" / "spatio_image_encoder"))


def find_file(names: Sequence[str], roots: Sequence[str | Path] = ("/kaggle/input",)) -> Path | None:
    """The first file called one of ``names`` under any of ``roots`` (searched recursively)."""
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for name in names:
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    return None


def _download(urls: Sequence[str], member: str, cache_dir: Path) -> Path:
    """Fetch ``member`` (a file, or a file inside a zip) from the first URL that works."""
    target = cache_dir / member
    if target.exists():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
        except OSError as exc:  # URLError and HTTP errors
            errors.append(f"{url}: {exc}")
            continue
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = [n for n in archive.namelist() if Path(n).name == member]
                if not names:
                    errors.append(f"{url}: no {member} in the archive ({archive.namelist()})")
                    continue
                payload = archive.read(names[0])
        target.write_bytes(payload)
        return target
    raise FileNotFoundError(f"could not download {member}:\n  " + "\n  ".join(errors))


def _locate(path, names: Sequence[str], urls: Sequence[str], download: bool, cache_dir) -> Path:
    if path is not None:
        return Path(path)
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    found = find_file(names, ("/kaggle/input", cache_dir))
    if found is not None:
        return found
    if not download:
        raise FileNotFoundError(f"{names[0]} not under /kaggle/input or {cache_dir}; pass path or download=True")
    return _download(urls, names[0], cache_dir)


def _drop_mostly_missing(x: np.ndarray, columns: list[str], max_missing: float, decide_rows: int,
                         keep: Sequence[str] = ()) -> tuple[np.ndarray, list[str], list[str]]:
    """Drop columns missing on more than ``max_missing`` of the first ``decide_rows`` rows."""
    frac = np.isnan(x[:decide_rows]).mean(axis=0)
    drop = [c for c, f in zip(columns, frac) if f > max_missing and c not in keep]
    kept = [i for i, c in enumerate(columns) if c not in drop]
    return x[:, kept], [columns[i] for i in kept], drop


def _to_float(value: str, decimal_comma: bool = False) -> float:
    value = value.strip().strip('"')
    if decimal_comma:
        value = value.replace(",", ".")
    if value in ("", "nan", "NaN", "NA"):
        return np.nan
    return float(value)


# --------------------------------------------------------------- appliances

APPLIANCES_FILE = "energydata_complete.csv"
APPLIANCES_URLS = (
    "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
    "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv",
)
APPLIANCES_WEATHER = ("T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint")


def load_appliances(
    path: str | Path | None = None,
    freq: str = "10min",
    target_transform: str | None = "log1p",
    include_lights: bool = True,
    include_random: bool = True,
    download: bool = True,
    cache_dir: str | Path | None = None,
) -> SeriesDataset:
    """UCI Appliances energy prediction (Candanedo et al., 2017).

    About 4.5 months of 10-minute rows from one house: appliance energy
    (``Appliances``, Wh, the target), lighting energy (``lights``),
    temperature and humidity in 9 rooms (``T1``..``T9``, ``RH_1``..``RH_9``,
    a wireless sensor network), outdoor weather from the nearest airport
    (``T_out``, ``Press_mm_hg``, ``RH_out``, ``Windspeed``, ``Visibility``,
    ``Tdewpoint``) and two random variables (``rv1``, ``rv2``) the authors
    added to test feature selection.

    Cleaning:

    * The weather columns are hourly readings **linearly interpolated** to
      10 minutes, so a 10-minute row contains up to 50 minutes of the next
      reading (checked: zero deviation from the interpolation). With
      ``freq="10min"`` each hourly reading is held until the next one
      (causal); with ``freq="1h"`` rows are hourly.
    * ``rv2`` is an exact copy of ``rv1``; it is dropped. ``rv1`` is pure
      noise and is kept as a control (a good layout should put it apart)
      unless ``include_random=False``.
    * The target is heavy-tailed (median 60 Wh, max 1080 Wh); ``log1p`` by
      default. ``original``-scale scores are then in log1p(Wh).

    Args:
        path: The CSV; default: search ``/kaggle/input`` and the cache, else
            download (UCI, then the authors' GitHub copy).
        freq: ``"10min"`` (19,735 rows) or ``"1h"``: hourly rows, the mean of
            each hour's six 10-minute rows ending at the label, weather as
            read at the hour.
        target_transform: ``"log1p"`` or ``None`` (raw Wh).
        include_lights: Keep ``lights`` as an exogenous variable.
    """
    if freq not in ("10min", "1h"):
        raise ValueError("freq must be '10min' or '1h'")
    if target_transform not in ("log1p", None):
        raise ValueError("target_transform must be 'log1p' or None")
    path = _locate(path, (APPLIANCES_FILE,), APPLIANCES_URLS, download, cache_dir)
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and r[0].strip()]
    if "Appliances" not in header or "date" not in header:
        raise ValueError(f"{path} does not look like {APPLIANCES_FILE}: header {header[:5]}...")
    time = np.array([np.datetime64(r[header.index("date")].strip().replace(" ", "T"), "m") for r in rows])
    names = [h for h in header if h != "date"]
    data = np.array([[_to_float(r[header.index(n)]) for n in names] for r in rows])
    order = np.argsort(time, kind="stable")
    time, data = time[order], data[order]
    notes = []

    weather = [names.index(c) for c in APPLIANCES_WEATHER if c in names]
    on_hour = (time.astype("datetime64[m]").astype(np.int64) % 60) == 0
    if freq == "10min":
        held = data[:, weather].copy()
        last = np.where(on_hour, np.arange(len(time)), -1)
        np.maximum.accumulate(last, out=last)
        held = np.where(last[:, None] >= 0, held[np.clip(last, 0, None)], np.nan)
        data[:, weather] = held
        notes.append("weather columns held at the last hourly reading (the source interpolates between hours)")
        step = "10 min"
    else:
        minutes = time.astype("datetime64[m]").astype(np.int64)
        hour_end = -(-minutes // 60) * 60  # label each row with the end of its hour: (t-60, t]
        labels, inverse = np.unique(hour_end, return_inverse=True)
        sums = np.zeros((len(labels), data.shape[1]))
        np.add.at(sums, inverse, data)
        counts = np.bincount(inverse, minlength=len(labels))[:, None]
        hourly = sums / counts
        at_hour = {m: i for i, m in enumerate(minutes)}
        for j in weather:
            hourly[:, j] = [data[at_hour[m], j] if m in at_hour else np.nan for m in labels]
        complete = counts[:, 0] == 6
        data, time = hourly[complete], labels[complete].astype("datetime64[m]")
        notes.append(f"hourly: mean of the six 10-minute rows in (t-1h, t]; weather as read at t; "
                     f"{int((~complete).sum())} incomplete edge hours dropped")
        step = "1 h"

    if "rv1" in names and "rv2" in names and np.allclose(data[:, names.index("rv1")], data[:, names.index("rv2")]):
        keep = [i for i, n in enumerate(names) if n != "rv2"]
        data, names = data[:, keep], [names[i] for i in keep]
        notes.append("rv2 dropped: an exact copy of rv1")
    exog = [n for n in names if n != "Appliances"
            and (include_lights or n != "lights") and (include_random or n not in ("rv1", "rv2"))]
    if not include_random:
        notes.append("random variables rv1/rv2 left out")
    y = data[:, names.index("Appliances")]
    if target_transform == "log1p":
        y = np.log1p(y)
        notes.append("target log1p(Wh)")
    x = data[:, [names.index(n) for n in exog]]
    return SeriesDataset("appliances", x, y, exog, time, "Appliances", target_transform, True, step, notes)


# -------------------------------------------------------------- air quality

AIR_QUALITY_FILE = "AirQualityUCI.csv"
AIR_QUALITY_URLS = ("https://archive.ics.uci.edu/static/public/360/air+quality.zip",)
AIR_QUALITY_TARGETS = ("CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)")
AIR_QUALITY_MISSING = -200.0


def load_air_quality(
    path: str | Path | None = None,
    target: str = "CO(GT)",
    exog: str = "all",
    max_missing: float = 0.5,
    decide_fraction: float = 0.7,
    target_transform: str | None = None,
    download: bool = True,
    cache_dir: str | Path | None = None,
) -> SeriesDataset:
    """UCI Air Quality (De Vito et al., 2008).

    One year of hourly rows (March 2004 to April 2005) from a multisensor
    device on an Italian roadside: five metal-oxide sensor responses
    (``PT08.S1(CO)`` .. ``PT08.S5(O3)``), temperature, relative and absolute
    humidity (``T``, ``RH``, ``AH``), and hourly reference-analyser
    concentrations (``CO(GT)``, ``NMHC(GT)``, ``C6H6(GT)``, ``NOx(GT)``,
    ``NO2(GT)``).

    Cleaning:

    * The file is ``;``-separated with decimal commas, and has two empty
      trailing columns and empty trailing rows; all removed.
    * ``-200`` marks a missing value; it becomes NaN.
    * Rows are put on a complete hourly grid (missing hours become NaN rows).
    * Columns missing on more than ``max_missing`` of the first
      ``decide_fraction`` of rows (the training part, so the decision uses
      no test data) are dropped: ``NMHC(GT)`` (about 90% missing). The
      target is never dropped.

    Missing inputs are forward-filled from the past in ``prepare_data``;
    windows whose target or target history is missing are skipped.

    Args:
        target: One of ``AIR_QUALITY_TARGETS`` (default ``CO(GT)``).
        exog: ``"all"`` (sensors, weather and the other reference
            analysers) or ``"sensors"`` (the five sensors and ``T``, ``RH``,
            ``AH`` only: the low-cost-device setting).
        target_transform: ``"log1p"`` or ``None``.
    """
    if target not in AIR_QUALITY_TARGETS:
        raise ValueError(f"target must be one of {AIR_QUALITY_TARGETS}")
    if exog not in ("all", "sensors"):
        raise ValueError("exog must be 'all' or 'sensors'")
    path = _locate(path, (AIR_QUALITY_FILE,), AIR_QUALITY_URLS, download, cache_dir)
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    first = text.splitlines()[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    decimal_comma = delimiter == ";"
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = [h.strip() for h in next(reader)]
    keep = [i for i, h in enumerate(header) if h]
    header = [header[i] for i in keep]
    if "Date" not in header or "Time" not in header:
        raise ValueError(f"{path} does not look like {AIR_QUALITY_FILE}: header {header[:5]}...")
    rows = [[r[i] if i < len(r) else "" for i in keep] for r in reader]
    rows = [r for r in rows if r[header.index("Date")].strip()]

    def stamp(date: str, clock: str) -> np.datetime64:
        d, m, yr = date.strip().split("/")
        hh, mm, ss = clock.strip().replace(":", ".").split(".")
        return np.datetime64(f"{int(yr):04d}-{int(m):02d}-{int(d):02d}T{int(hh):02d}:{int(mm):02d}", "h")

    time = np.array([stamp(r[header.index("Date")], r[header.index("Time")]) for r in rows])
    names = [h for h in header if h not in ("Date", "Time")]
    data = np.array([[_to_float(r[header.index(n)], decimal_comma) for n in names] for r in rows])
    data[data == AIR_QUALITY_MISSING] = np.nan
    notes = [f"{AIR_QUALITY_MISSING:g} marks missing values: set to NaN"]

    order = np.argsort(time, kind="stable")
    time, data = time[order], data[order]
    if len(np.unique(time)) != len(time):
        raise ValueError("duplicate timestamps in the air quality file")
    grid = np.arange(time[0], time[-1] + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    if len(grid) != len(time):
        full = np.full((len(grid), data.shape[1]), np.nan)
        full[(time - grid[0]).astype(np.int64)] = data
        notes.append(f"{len(grid) - len(time)} missing hours inserted as empty rows")
        data, time = full, grid

    decide_rows = max(1, int(len(time) * decide_fraction))
    data, names, dropped = _drop_mostly_missing(data, names, max_missing, decide_rows, keep=(target,))
    if dropped:
        notes.append(f"dropped (> {max_missing:.0%} missing in the first {decide_fraction:.0%} of rows): {dropped}")
    exog_names = [n for n in names if n != target]
    if exog == "sensors":
        exog_names = [n for n in exog_names if n.startswith("PT08") or n in ("T", "RH", "AH")]
        notes.append("exogenous = metal-oxide sensors and T, RH, AH only")
    y = data[:, names.index(target)]
    if target_transform == "log1p":
        y = np.log1p(y)
        notes.append("target log1p")
    elif target_transform is not None:
        raise ValueError("target_transform must be 'log1p' or None")
    x = data[:, [names.index(n) for n in exog_names]]
    return SeriesDataset("air_quality", x, y, exog_names, time, target, target_transform, True, "1 h", notes)


# ------------------------------------------------------------------ registry

# ------------------------------------------------------------ any X / y pair
XY_FILES = (("X_raw.csv", "X.csv", "x.csv", "X_raw.CSV"), ("y_raw.csv", "Y_raw.csv", "y.csv", "Y.csv"))
_TIME_NAMES = {"time", "date", "datetime", "timestamp", "date_time", "time_stamp"}
_INDEX_NAMES = {"", "unnamed: 0", "index", "no", "id"}
_CALENDAR = ("year", "month", "day", "hour")
_COMPASS = {d: i * 22.5 for i, d in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}


def _read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        rows = list(csv.reader(f, delimiter=delimiter))
    header = [h.strip().strip('"').lstrip("\ufeff") for h in rows[0]]
    return header, [r for r in rows[1:] if any(v.strip() for v in r)]


def _split_columns(header, rows, notes, label):
    """Numeric columns as floats, plus a time axis (or None) from time, calendar or index columns."""
    lower = [h.lower() for h in header]
    time, used = None, set()
    for i, name in enumerate(lower):
        if name in _TIME_NAMES:
            time, used = _parse_time([r[i] for r in rows]), {i}
            notes.append(f"{label}: time from column {header[i]!r}")
            break
    if time is None and all(c in lower for c in _CALENDAR):
        idx = [lower.index(c) for c in _CALENDAR]
        stamps = [f"{int(float(r[idx[0]])):04d}-{int(float(r[idx[1]])):02d}-{int(float(r[idx[2]])):02d}"
                  f"T{int(float(r[idx[3]])):02d}:00" for r in rows]
        time, used = np.array(stamps, dtype="datetime64[m]"), set(idx)
        notes.append(f"{label}: time from columns year, month, day, hour (dropped as variables)")
    for i, name in enumerate(lower):
        if name in _INDEX_NAMES and i not in used:
            used.add(i)
            notes.append(f"{label}: dropped index column {header[i] or '(unnamed)'!r}")
    columns, values = [], []
    for i, name in enumerate(header):
        if i in used:
            continue
        raw = [r[i].strip().strip('"') if i < len(r) else "" for r in rows]
        try:
            values.append([_to_float(v) for v in raw])
            columns.append(name)
            continue
        except ValueError:
            pass
        present = {v.upper() for v in raw if v not in ("", "nan", "NaN", "NA")}
        if present and present <= set(_COMPASS):
            angle = np.deg2rad([_COMPASS.get(v.upper(), np.nan) if v else np.nan for v in raw])
            values += [list(np.sin(angle)), list(np.cos(angle))]
            columns += [f"{name}_sin", f"{name}_cos"]
            notes.append(f"{label}: compass column {name!r} encoded as sine and cosine")
        else:
            notes.append(f"{label}: dropped non-numeric column {name!r}")
    data = np.array(values, dtype=np.float64).T if values else np.empty((len(rows), 0))
    return columns, data, time


def load_xy(
    path: str | Path | None = None,
    y_path: str | Path | None = None,
    target: str | Sequence[str] | None = None,
    max_missing: float = 0.5,
    decide_fraction: float = 0.7,
    check_leakage: bool = True,
    name: str = "xy",
) -> SeriesDataset:
    """Any dataset given as two CSV files: the variables (``X``) and the target(s) (``y``).

    Without paths, finds ``X_raw.csv`` / ``y_raw.csv`` (or ``X.csv`` / ``y.csv``)
    under ``/kaggle/input``. Rows must be in time order. They are matched on
    a shared time column if both files have one, otherwise by position (the
    files must then have the same number of rows).

    Cleaning:
    * A ``time``/``date``/``datetime``/``timestamp`` column, or ``year``,
      ``month``, ``day`` and ``hour`` columns, become the time axis; an index
      column (unnamed, ``index``, ``No``) is dropped.
    * Compass directions (``N``, ``NNE``, ...) become sine and cosine; other
      text columns are dropped. Empty cells and ``NA`` are missing.
    * Variables missing on more than ``max_missing`` of the first
      ``decide_fraction`` of rows are dropped (decided on early rows only).

    Args:
        target: A column of ``y`` or a list of them (several are predicted
            jointly); default: every column of ``y``.
    """
    if path is None:
        path = find_file(XY_FILES[0])
    if y_path is None:
        y_path = find_file(XY_FILES[1], (Path(path).parent,) if path is not None else ()) or find_file(XY_FILES[1])
    if path is None or y_path is None:
        raise FileNotFoundError(f"no {XY_FILES[0][0]} and {XY_FILES[1][0]} under /kaggle/input; pass path and y_path")
    path, y_path = Path(path), Path(y_path)
    notes = [f"files {path.name} and {y_path.name}"]
    x_cols, x, x_time = _split_columns(*_read_table(path), notes, "X")
    y_cols, y, y_time = _split_columns(*_read_table(y_path), notes, "y")
    if not y_cols:
        raise ValueError(f"{y_path} has no numeric column")

    if x_time is not None and y_time is not None:
        common, xi, yi = np.intersect1d(x_time, y_time, return_indices=True)
        if len(common) < max(len(x_time), len(y_time)):
            notes.append(f"matched {len(common)} rows on time ({len(x_time)} in X, {len(y_time)} in y)")
        x, y, time = x[xi], y[yi], common
    else:
        if len(x) != len(y):
            raise ValueError(f"{path.name} has {len(x)} rows and {y_path.name} {len(y)}, and no shared time column")
        time = x_time if x_time is not None else y_time
        if time is None:
            time = np.arange(len(x))
            notes.append("no time column: rows are taken to be equally spaced and in order")
    if time.dtype.kind == "M" and len(time) > 1 and np.any(np.diff(time) <= np.timedelta64(0)):
        raise ValueError("time is not strictly increasing; sort the files and remove duplicate times")

    wanted = [target] if isinstance(target, str) else list(target) if target is not None else list(y_cols)
    missing = [t for t in wanted if t not in y_cols]
    if missing:
        raise ValueError(f"target {missing} not in {y_path.name}; its columns are {y_cols}")
    y = y[:, [y_cols.index(t) for t in wanted]]
    overlap = [c for c in x_cols if c in wanted]
    if overlap:
        keep = [i for i, c in enumerate(x_cols) if c not in overlap]
        x, x_cols = x[:, keep], [x_cols[i] for i in keep]
        notes.append(f"dropped {overlap} from X: they are the target")

    decide = max(1, int(len(x) * decide_fraction))
    x, x_cols, dropped = _drop_mostly_missing(x, x_cols, max_missing, decide)
    if dropped:
        notes.append(f"dropped {len(dropped)} variables missing on > {max_missing:.0%} of the first "
                     f"{decide_fraction:.0%} of rows: {dropped}")
    constant = [c for c, col in zip(x_cols, x.T) if np.nanstd(col[:decide]) == 0]
    if constant:
        keep = [i for i, c in enumerate(x_cols) if c not in constant]
        x, x_cols = x[:, keep], [x_cols[i] for i in keep]
        notes.append(f"dropped {len(constant)} constant variables: {constant}")
    if time.dtype.kind == "M" and len(time) > 1:
        steps = np.diff(time)
        step = steps.min()
        irregular = float((steps != step).mean())
        step_text = str(step.astype("timedelta64[m]")).replace(" minutes", " min")
        if irregular:
            notes.append(f"{irregular:.1%} of steps are longer than {step_text} (gaps are not filled)")
    else:
        step_text = "row"
    if y.shape[1] == 1:
        y = y[:, 0]
    return SeriesDataset(
        name=name, x=x, y=y, columns=x_cols, time=time, target=", ".join(wanted), check_leakage=check_leakage,
        step=step_text, notes=notes,
    )


DATASETS: dict[str, Callable] = {
    "wind": load_wind, "appliances": load_appliances, "air_quality": load_air_quality, "xy": load_xy,
}


def load_dataset(name: str, path: str | Path | None = None, **kwargs):
    """Load ``"wind"``, ``"appliances"``, ``"air_quality"`` or ``"xy"`` (any ``X_raw.csv`` + ``y_raw.csv`` pair).

    The result has ``x``, ``y``, ``check_leakage`` and ``summary()`` whatever
    the dataset, so notebooks can switch with one setting.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name](path, **kwargs)


__all__ = [
    "AIR_QUALITY_FILE",
    "AIR_QUALITY_TARGETS",
    "APPLIANCES_FILE",
    "DATASETS",
    "SeriesDataset",
    "WIND_CSV_NAME",
    "WIND_EXOG_SETS",
    "WindDataset",
    "default_cache_dir",
    "find_file",
    "find_wind_csv",
    "load_air_quality",
    "load_appliances",
    "load_dataset",
    "load_wind",
    "load_xy",
]

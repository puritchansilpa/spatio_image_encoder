"""Encode many exogenous time series as a sequence of images laid out by similarity."""

from .config import ChannelConfig, EncoderConfig, LayoutConfig, RenderConfig
from .datasets import WindDataset, find_wind_csv, load_wind
from .derivatives import causal_forward_fill, causal_savgol
from .encoder import SpatialTimeSeriesEncoder
from .layout import Layout, fit_layout
from .layout_quality import LayoutQuality, LayoutTuning, layout_quality, tune_layout
from .pipeline import (
    PreparedData,
    TargetLeakageError,
    check_target_not_in_exog,
    prepare_data,
    reencode,
    shuffled_layout,
)
from .render import Raster, build_raster
from .synthetic import MovingFrontSeries, SyntheticSeries, make_clustered_exogenous, make_moving_front, power_curve
from .utils import seed_everything
from .windows import ChronologicalSplit, FrameWindows, WindowSpec, window_ends

__all__ = [
    "ChannelConfig",
    "ChronologicalSplit",
    "EncoderConfig",
    "FrameWindows",
    "Layout",
    "LayoutConfig",
    "LayoutQuality",
    "LayoutTuning",
    "MovingFrontSeries",
    "PreparedData",
    "Raster",
    "RenderConfig",
    "SpatialTimeSeriesEncoder",
    "SyntheticSeries",
    "TargetLeakageError",
    "WindDataset",
    "WindowSpec",
    "build_raster",
    "causal_forward_fill",
    "causal_savgol",
    "check_target_not_in_exog",
    "find_wind_csv",
    "fit_layout",
    "layout_quality",
    "load_wind",
    "make_clustered_exogenous",
    "make_moving_front",
    "power_curve",
    "prepare_data",
    "reencode",
    "seed_everything",
    "shuffled_layout",
    "tune_layout",
    "window_ends",
]

__version__ = "0.1.0"

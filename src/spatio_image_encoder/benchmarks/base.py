"""The interface every benchmark model implements."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np

from .data import BenchmarkData


class Forecaster(ABC):
    """A model fitted on ``data`` train windows and scored on any part.

    Subclasses set ``uses_exog`` to say whether the exogenous variables are
    an input, so results tables can state what each baseline saw.
    ``fit`` may use the ``val`` windows for early stopping or model selection,
    never ``test``.
    """

    uses_exog: bool = True

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    @abstractmethod
    def fit(self, data: BenchmarkData) -> Forecaster:
        """Fit on ``data.ends['train']``; may use ``data.ends['val']``."""

    @abstractmethod
    def predict(self, data: BenchmarkData, part: str) -> np.ndarray:
        """Scaled predictions, (n_windows, n_horizons, n_targets), in ``data.ends[part]`` order."""

    def clone(self, seed: int | None = None) -> Forecaster:
        """An unfitted copy, optionally with another seed. Call before ``fit``."""
        other = copy.deepcopy(self)
        if seed is not None:
            other.seed = seed
        return other

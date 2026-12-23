"""One training loop for every neural baseline, so tuning budgets match."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ...utils import seed_everything
from ..base import Forecaster
from ..data import BenchmarkData


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings shared by all neural baselines.

    Use the same values for the image backbones. Training stops when the
    validation MSE has not improved for ``patience`` epochs, and the best
    epoch's weights are kept.

    ``precision``: ``"auto"`` (default) trains in float16 mixed precision
    with loss scaling on CUDA and float32 on CPU; ``"bf16"`` uses bfloat16
    (Ampere or newer; not T4 or P100); ``"fp32"`` turns mixed precision off.
    Weights, the loss and the reported MSE stay float32 either way.
    """

    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 10
    grad_clip: float | None = 5.0
    device: str | None = None
    max_train_batches: int | None = None  # cap per epoch, for smoke tests
    precision: str = "auto"
    eval_batch_size: int | None = None  # default 4 x batch_size (no gradients kept)

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")

    def resolved_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def autocast_dtype(self, device: torch.device) -> torch.dtype | None:
        """The mixed-precision dtype on ``device``, or ``None`` for float32."""
        if self.precision == "fp32" or device.type != "cuda":
            return None
        if self.precision == "bf16":
            return torch.bfloat16
        return torch.float16

    @property
    def resolved_eval_batch_size(self) -> int:
        return self.eval_batch_size or 4 * self.batch_size


PRECISIONS = ("auto", "fp16", "bf16", "fp32")


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1
    seconds: float = 0.0


class _Batcher:
    """Gathers batches by index from tensors kept on the device.

    Each batch is ``(inputs, target)`` where ``inputs`` follows ``names``:
    ``x`` (B, lookback, n_exog), ``y_hist`` (B, lookback, n_targets) and
    ``frames`` (B, seq_len, channels, H, W). Only the requested inputs are
    moved to the device.
    """

    def __init__(self, data: BenchmarkData, device: torch.device, names: tuple[str, ...] = ("x", "y_hist")) -> None:
        self.names = names
        self.y = torch.as_tensor(data.y, dtype=torch.float32, device=device)
        self.x = torch.as_tensor(data.x, dtype=torch.float32, device=device) if "x" in names else None
        if "frames" in names:
            if data.frames is None:
                raise ValueError("this model needs frames; build the data with make_benchmark_data(prepared)")
            self.frames = torch.as_tensor(data.frames, dtype=torch.float32, device=device)
            self.frame_offsets = torch.as_tensor(data.frame_offsets, device=device)
        self.data = data
        self.device = device
        self.offsets = torch.arange(data.lookback, device=device) - data.lookback + 1
        self.horizons = torch.as_tensor(data.horizons, device=device)

    def _inputs(self, t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hist = t[:, None] + self.offsets[None, :]
        out = []
        for name in self.names:
            if name == "x":
                out.append(self.x[hist])
            elif name == "y_hist":
                out.append(self.y[hist])
            elif name == "frames":
                out.append(self.frames[t[:, None] + self.frame_offsets[None, :]])
            else:
                raise ValueError(f"unknown model input {name!r}")
        return tuple(out)

    def batches(self, part: str, batch_size: int, shuffle: bool, generator: torch.Generator | None = None):
        ends = torch.as_tensor(self.data.ends[part], device=self.device)
        order = (
            torch.randperm(len(ends), generator=generator).to(self.device)
            if shuffle
            else torch.arange(len(ends), device=self.device)
        )
        for start in range(0, len(ends), batch_size):
            t = ends[order[start : start + batch_size]]
            yield self._inputs(t), self.y[t[:, None] + self.horizons[None, :]]


def _empty_cache(device: torch.device) -> None:
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class TorchForecaster(Forecaster):
    """Wraps a baseline network with the shared training loop.

    Args:
        model_cls: A module class with ``from_data(data, **model_kwargs)`` and
            ``forward(*inputs) -> (B, n_horizons, n_targets)``, where the
            class attribute ``inputs`` names the inputs (default
            ``("x", "y_hist")``; image models use ``("frames", "y_hist")``).
        train: Shared optimisation settings.
        seed: Seeds initialisation and batch order.
        **model_kwargs: Architecture hyperparameters.

    Set ``epoch_callback`` to a function ``(epoch, val_mse) -> None`` to see
    every epoch's validation MSE; hyperparameter search uses it to stop poor
    trials early (an exception raised there ends ``fit``).
    """

    def __init__(self, model_cls: type[nn.Module], train: TrainConfig | None = None, seed: int = 0, **model_kwargs) -> None:
        super().__init__(seed)
        self.model_cls = model_cls
        self.train_config = train or TrainConfig()
        self.model_kwargs = model_kwargs
        self.uses_exog = getattr(model_cls, "uses_exog", True)
        self.inputs = tuple(getattr(model_cls, "inputs", ("x", "y_hist")))
        self.epoch_callback: Callable[[int, float], None] | None = None
        self.model_: nn.Module | None = None
        self.history_: TrainHistory | None = None

    @property
    def n_parameters(self) -> int:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)

    def fit(self, data: BenchmarkData) -> TorchForecaster:
        cfg = self.train_config
        seed_everything(self.seed)
        device = cfg.resolved_device()
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True  # fixed input shapes: let cuDNN pick the fastest kernels
        amp_dtype = cfg.autocast_dtype(device)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        model = self.model_cls.from_data(data, **self.model_kwargs).to(device)
        optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        loss_fn = nn.MSELoss()
        batcher = _Batcher(data, device, self.inputs)
        generator = torch.Generator().manual_seed(self.seed)
        history = TrainHistory()
        self.micro_batch_ = cfg.batch_size
        self.eval_batch_ = cfg.resolved_eval_batch_size
        best_state, best_val, stale = None, np.inf, 0
        started = time.perf_counter()

        for epoch in range(cfg.epochs):
            model.train()
            losses = []
            for i, (inputs, target) in enumerate(batcher.batches("train", cfg.batch_size, True, generator)):
                if cfg.max_train_batches is not None and i >= cfg.max_train_batches:
                    break
                while True:  # a batch that does not fit is split, with the gradients added up (same batch)
                    optimiser.zero_grad(set_to_none=True)
                    try:
                        loss = self._backward(model, inputs, target, loss_fn, scaler, device, amp_dtype)
                        break
                    except torch.OutOfMemoryError:
                        pass
                    optimiser.zero_grad(set_to_none=True)
                    _empty_cache(device)
                    if self.micro_batch_ <= 1:
                        raise torch.OutOfMemoryError("CUDA out of memory with one window per micro-batch")
                    self.micro_batch_ = max(1, min(self.micro_batch_, len(target)) // 2)
                if cfg.grad_clip is not None:
                    scaler.unscale_(optimiser)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimiser)
                scaler.update()
                losses.append(loss.detach())
            history.train_loss.append(float(torch.stack(losses).mean()) if losses else float("nan"))

            val = self._mse(model, batcher, "val") if len(data.ends["val"]) else history.train_loss[-1]
            history.val_loss.append(val)
            if self.epoch_callback is not None:
                self.epoch_callback(epoch, val)
            if val < best_val:
                best_val, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
                history.best_epoch = epoch
            else:
                stale += 1
                if stale >= cfg.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        history.seconds = time.perf_counter() - started
        self.model_, self.history_ = model, history
        return self

    def _backward(self, model, inputs, target, loss_fn, scaler, device, amp_dtype) -> torch.Tensor:
        """Loss of one batch and its gradients, in micro-batches of ``micro_batch_`` windows."""
        n, step, total = len(target), self.micro_batch_, None
        for start in range(0, n, step):
            part = slice(start, start + step)
            with self._autocast(device, amp_dtype):
                out = model(*(x[part] for x in inputs))
            loss = loss_fn(out.float(), target[part]) * (len(target[part]) / n)
            scaler.scale(loss).backward()
            total = loss.detach() if total is None else total + loss.detach()
        return total

    def predict(self, data: BenchmarkData, part: str) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        device = next(self.model_.parameters()).device
        return self._predict(self.model_, _Batcher(data, device, self.inputs), part)

    @staticmethod
    def _autocast(device: torch.device, dtype: torch.dtype | None):
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)

    def _predict(self, model: nn.Module, batcher: _Batcher, part: str) -> np.ndarray:
        model.eval()
        amp_dtype = self.train_config.autocast_dtype(batcher.device)
        size = getattr(self, "eval_batch_", None) or self.train_config.resolved_eval_batch_size
        while True:  # halve the batch until a pass fits in memory
            outs = []
            try:
                with torch.inference_mode(), self._autocast(batcher.device, amp_dtype):
                    for inputs, _ in batcher.batches(part, size, False):
                        outs.append(model(*inputs).float().cpu().numpy())
                break
            except torch.OutOfMemoryError:
                pass
            outs = []
            _empty_cache(batcher.device)
            if size <= 1:
                raise torch.OutOfMemoryError("CUDA out of memory with one window per batch")
            size = max(1, size // 2)
            self.eval_batch_ = size
        if not outs:
            return np.zeros((0, batcher.data.n_horizons, batcher.data.n_targets))
        return np.concatenate(outs).astype(np.float64)

    def _mse(self, model: nn.Module, batcher: _Batcher, part: str) -> float:
        pred = self._predict(model, batcher, part)
        return float(np.mean((pred - batcher.data.targets(part)) ** 2))

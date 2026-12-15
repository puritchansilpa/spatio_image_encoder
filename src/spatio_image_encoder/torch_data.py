"""PyTorch adapter. Import only when torch is installed."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .windows import FrameWindows


class TorchFrameWindows(Dataset):
    """Wraps ``FrameWindows`` so a ``DataLoader`` yields float tensors.

    Each item is a dict with ``frames`` (seq_len, C, H, W), ``y_hist``
    (history_len, n_targets), ``target`` (n_horizons, n_targets) and ``t``.
    Static channels are not repeated per sample; pass
    ``torch.from_numpy(prepared.static)`` to the model once.
    """

    def __init__(self, windows: FrameWindows) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.windows[i]
        return {
            "frames": torch.from_numpy(np.ascontiguousarray(item["frames"], dtype=np.float32)),
            "y_hist": torch.from_numpy(np.ascontiguousarray(item["y_hist"], dtype=np.float32)),
            "target": torch.from_numpy(np.ascontiguousarray(item["target"], dtype=np.float32)),
            "t": torch.tensor(int(item["t"])),
        }

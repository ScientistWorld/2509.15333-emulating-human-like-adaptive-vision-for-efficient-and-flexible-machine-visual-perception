"""Deterministic multi-digit visual-search data matching the paper's task.

The paper uses 224x224 images populated with 6-10 non-repeating 28x28 MNIST
digits and asks the model to localize arbitrary requested digit classes. This
module keeps that procedure but exposes a scaled image size for quick
experiments; the same generator can be run at 224x224 by changing arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from data.mnist_idx import load_mnist


@dataclass(frozen=True)
class SearchConfig:
    image_size: int = 224
    digit_size: int = 28
    grid_size: int = 8
    min_digits: int = 6
    max_digits: int = 10
    target_counts: tuple[int, ...] = (1, 2, 3, 5)
    seed: int = 0


class VisualSearchDataset(Dataset):
    def __init__(
        self,
        split: str,
        length: int,
        config: SearchConfig,
        mnist_root: str | Path = "data/downloads/mnist/raw",
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        self.split = split
        self.length = int(length)
        self.config = config
        images, labels = load_mnist(mnist_root, train=(split == "train"))
        self.images = torch.from_numpy(images[:, None])
        self.labels = labels
        self.by_digit = {d: np.flatnonzero(labels == d) for d in range(10)}
        self.base_seed = config.seed + (0 if split == "train" else 1_000_000)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        cfg = self.config
        rng = np.random.default_rng(self.base_seed + int(index))
        n_digits = int(rng.integers(cfg.min_digits, cfg.max_digits + 1))
        digits = rng.choice(np.arange(10), size=n_digits, replace=False)
        n_targets = int(rng.choice(np.asarray(cfg.target_counts)))
        targets = set(int(d) for d in rng.choice(digits, size=n_targets, replace=False))

        image = torch.zeros(1, cfg.image_size, cfg.image_size, dtype=torch.float32)
        cell_occ = np.zeros((cfg.grid_size, cfg.grid_size), dtype=bool)
        digit_cells = torch.full((10,), -1, dtype=torch.long)
        target_mask = torch.zeros(10, dtype=torch.float32)

        for digit in digits:
            while True:
                row = int(rng.integers(0, cfg.grid_size))
                col = int(rng.integers(0, cfg.grid_size))
                if not cell_occ[row, col]:
                    cell_occ[row, col] = True
                    break
            sample_id = int(rng.choice(self.by_digit[int(digit)]))
            patch = F.interpolate(
                self.images[sample_id : sample_id + 1],
                size=(cfg.digit_size, cfg.digit_size),
                mode="bilinear",
                align_corners=False,
            )[0]
            stride = cfg.image_size // cfg.grid_size
            jitter = max(0, stride - cfg.digit_size)
            top = row * stride + int(rng.integers(0, jitter + 1))
            left = col * stride + int(rng.integers(0, jitter + 1))
            image[:, top : top + cfg.digit_size, left : left + cfg.digit_size] = torch.maximum(
                image[:, top : top + cfg.digit_size, left : left + cfg.digit_size], patch
            )
            digit_cells[int(digit)] = row * cfg.grid_size + col
            if int(digit) in targets:
                target_mask[int(digit)] = 1.0

        return {
            "index": torch.tensor(index, dtype=torch.long),
            "image": image,
            "target_mask": target_mask,
            "digit_cells": digit_cells,
            "target_count": torch.tensor(n_targets, dtype=torch.long),
        }


def collate_search(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([item[key] for item in batch], dim=0) for key in batch[0]}

"""Fast, numerically identical data path for re-running the reference method.

The reference trainer (method/train_adaptive.py) spends most of each epoch on
CPU-side scene synthesis (1 CPU per job) and on per-sample `.item()` syncs in
`AdaptiveSearchNet._crop_cells`. For the red-team seed / variant reruns we keep
the method code untouched and only swap two pure-plumbing pieces:

* `make_loader`  -> scenes are rebuilt on the GPU from the *same* per-index RNG
  stream as `data.visual_search.VisualSearchDataset` (same digits, cells, MNIST
  sample ids, targets). Because stride == digit_size == 28 the jitter is 0 and
  the 28->28 bilinear resize is the identity, so the pixels are identical.
* `_crop_cells`  -> a vectorised gather that returns the same patches.

`redteam/_lib/equivalence.py` asserts both identities inside the job before any
training run uses them.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from data.mnist_idx import load_mnist

TARGET_COUNTS = (1, 2, 3, 5)
_SCENE_CACHE: dict[tuple, "GPUScenes"] = {}


def scene_meta(
    split: str,
    length: int,
    seed: int = 7,
    image_size: int = 224,
    digit_size: int = 28,
    grid_size: int = 8,
    min_digits: int = 6,
    max_digits: int = 10,
    target_counts: tuple[int, ...] = TARGET_COUNTS,
):
    """Replay VisualSearchDataset.__getitem__'s RNG calls without drawing pixels."""
    images, labels = load_mnist(train=(split == "train"))
    by_digit = {d: np.flatnonzero(labels == d) for d in range(10)}
    base = seed + (0 if split == "train" else 1_000_000)
    n_cells = grid_size * grid_size
    sample_ids = np.full((length, n_cells), -1, dtype=np.int64)
    target_mask = np.zeros((length, 10), dtype=np.float32)
    digit_cells = np.full((length, 10), -1, dtype=np.int64)
    target_count = np.zeros(length, dtype=np.int64)
    stride = image_size // grid_size
    jitter = max(0, stride - digit_size)
    if jitter != 0 or stride != digit_size:
        raise ValueError("fast path assumes digits tile the grid exactly (stride == digit_size)")
    tc = np.asarray(target_counts)
    ar10 = np.arange(10)
    for index in range(length):
        rng = np.random.default_rng(base + int(index))
        n_digits = int(rng.integers(min_digits, max_digits + 1))
        digits = rng.choice(ar10, size=n_digits, replace=False)
        n_targets = int(rng.choice(tc))
        targets = set(int(d) for d in rng.choice(digits, size=n_targets, replace=False))
        occ = np.zeros((grid_size, grid_size), dtype=bool)
        for digit in digits:
            while True:
                row = int(rng.integers(0, grid_size))
                col = int(rng.integers(0, grid_size))
                if not occ[row, col]:
                    occ[row, col] = True
                    break
            sid = int(rng.choice(by_digit[int(digit)]))
            _top = int(rng.integers(0, jitter + 1))
            _left = int(rng.integers(0, jitter + 1))
            cell = row * grid_size + col
            sample_ids[index, cell] = sid
            digit_cells[index, int(digit)] = cell
            if int(digit) in targets:
                target_mask[index, int(digit)] = 1.0
        target_count[index] = n_targets
    meta = {
        "sample_ids": sample_ids,
        "target_mask": target_mask,
        "digit_cells": digit_cells,
        "target_count": target_count,
    }
    return images, meta


class GPUScenes:
    def __init__(self, split: str, length: int, device: torch.device, seed: int = 7, grid_size: int = 8, digit_size: int = 28):
        images, meta = scene_meta(split, length, seed=seed, grid_size=grid_size, digit_size=digit_size)
        self.length = int(length)
        self.grid = grid_size
        self.ds = digit_size
        self.device = device
        bank = torch.from_numpy(images).float()
        bank = torch.cat([bank, torch.zeros(1, digit_size, digit_size)], dim=0)
        self.bank = bank.to(device)
        empty = len(images)
        sids = np.where(meta["sample_ids"] < 0, empty, meta["sample_ids"])
        self.sample_ids = torch.from_numpy(sids).to(device)
        self.target_mask = torch.from_numpy(meta["target_mask"]).to(device)
        self.digit_cells = torch.from_numpy(meta["digit_cells"]).to(device)
        self.target_count = torch.from_numpy(meta["target_count"]).to(device)
        self.meta = meta

    def __len__(self) -> int:
        return self.length

    def batch(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        idx = idx.to(self.device)
        digits = self.bank[self.sample_ids[idx]]  # (B, 64, 28, 28)
        b = digits.shape[0]
        g, s = self.grid, self.ds
        image = digits.view(b, g, g, s, s).permute(0, 1, 3, 2, 4).reshape(b, 1, g * s, g * s).contiguous()
        return {
            "index": idx,
            "image": image,
            "target_mask": self.target_mask[idx],
            "digit_cells": self.digit_cells[idx],
            "target_count": self.target_count[idx],
        }


class FastLoader:
    def __init__(self, scenes: GPUScenes, batch_size: int, shuffle: bool):
        self.scenes = scenes
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)

    def __len__(self) -> int:
        return (len(self.scenes) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.scenes)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            yield self.scenes.batch(order[start : start + self.batch_size])


def get_scenes(split: str, length: int, seed: int = 7, device: torch.device | None = None) -> GPUScenes:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (split, int(length), int(seed), str(device))
    if key not in _SCENE_CACHE:
        _SCENE_CACHE[key] = GPUScenes(split, length, device, seed=seed)
    return _SCENE_CACHE[key]


def fast_make_loader(split, length, cfg, batch_size, shuffle):
    return FastLoader(get_scenes(split, length, seed=cfg.seed), batch_size, shuffle)


def fast_crop_cells(self, image: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Vectorised, value-identical replacement for AdaptiveSearchNet._crop_cells."""
    bsz = image.shape[0]
    stride = self.image_size // self.grid_size
    rows = torch.div(cells, self.grid_size, rounding_mode="floor")
    cols = cells % self.grid_size
    centers_y = rows * stride + stride // 2
    centers_x = cols * stride + stride // 2
    half = self.patch_size // 2
    padded = F.pad(image, (half, half, half, half))
    ar = torch.arange(self.patch_size, device=image.device)
    ys = (centers_y[:, None] + ar[None, :]).long()
    xs = (centers_x[:, None] + ar[None, :]).long()
    b = torch.arange(bsz, device=image.device)
    patches = padded[b[:, None, None], :, ys[:, :, None], xs[:, None, :]]  # (B, P, P, C)
    return patches.permute(0, 3, 1, 2).contiguous()


def install_fast_paths() -> None:
    from method import adaptive_model, train_adaptive

    adaptive_model.AdaptiveSearchNet._crop_cells = fast_crop_cells
    train_adaptive.make_loader = fast_make_loader

"""Minimal MNIST IDX reader used by the visual-search benchmark."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np


MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols).astype(np.float32) / 255.0


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(count).astype(np.int64)


def load_mnist(root: str | Path = "data/downloads/mnist/raw", train: bool = True) -> tuple[np.ndarray, np.ndarray]:
    root = Path(root)
    image_key = "train_images" if train else "test_images"
    label_key = "train_labels" if train else "test_labels"
    image_path = root / MNIST_FILES[image_key]
    label_path = root / MNIST_FILES[label_key]
    missing = [str(p) for p in (image_path, label_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing MNIST files: "
            + ", ".join(missing)
            + ". Run scripts/download.sh on a networked node first."
        )
    return _read_images(image_path), _read_labels(label_path)

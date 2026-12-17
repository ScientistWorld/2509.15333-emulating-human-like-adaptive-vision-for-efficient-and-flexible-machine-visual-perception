"""Client side of the visual-search observation protocol.

A method takes part in evaluation by registering a command in
``submissions/<name>.json``::

    {"command": ["python", "-m", "method.policy", "--checkpoint", "checkpoints/x.pt"]}

``scripts/evaluate_train.sh`` (visible scenes) and the hidden test start that
command from the workspace root and talk to it over two pipes whose file
descriptors are passed in the ``VS_PROTOCOL_FDS`` environment variable. The
method never receives a full scene. Per scene it gets the 42x42 coarse glance
and the requested digit classes, and then only the 28x28 high-resolution crops
it asks for. The evaluator counts every crop and enforces the budget:

* at most ``max_fixations_per_scene`` (5) crops per scene, and
* at most ``fixation_budget`` crops in total per batch (5 per scene in the
  per-target-count experiments, 2 per scene on average in the fixed-budget
  experiment).

Asking for more, or sending a malformed message, fails the run: it is scored
with worst values in every experiment. stdout and stderr are free for logging.

Usage::

    from data.search_client import SearchEnvClient

    env = SearchEnvClient()
    for batch in env.batches():
        glance = batch.glance            # (B, 42, 42) float32 in [0, 1]
        wanted = batch.target_mask       # (B, 10) uint8, 1 = digit class requested
        crops = batch.fixate(scene_ids, ys, xs)   # (n, 28, 28) float32, top-left (y, x)
        crops = batch.fixate_cells(scene_ids, cells)  # same, aligned to the 8x8 cell grid
        batch.predict(pred_cells)        # (B, 10) ints: grid cell 0..63 per digit class, -1 = absent

Only the cells of requested digit classes are scored. A crop's top-left corner
(y, x) may be any integer pixel position in [0, 196]; it need not align with
the grid.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Iterator

import numpy as np

IMAGE_SIZE = 224
GRID_SIZE = 8
CELL_SIZE = 28
GLANCE_SIZE = 42
PATCH_SIZE = 28
MAX_COORD = IMAGE_SIZE - PATCH_SIZE


class ProtocolError(RuntimeError):
    pass


def cells_to_yx(cells) -> tuple[np.ndarray, np.ndarray]:
    """Top-left pixel corner of the crop that exactly covers each grid cell."""
    cells = np.asarray(cells, dtype=np.int64)
    return (cells // GRID_SIZE) * CELL_SIZE, (cells % GRID_SIZE) * CELL_SIZE


class Batch:
    def __init__(self, client: "SearchEnvClient", header: dict, arrays: dict) -> None:
        self._client = client
        self.experiment: str = header["experiment"]
        self.batch_index: int = int(header["batch_index"])
        self.num_batches: int = int(header["num_batches"])
        self.num_scenes: int = int(header["num_scenes"])
        self.max_fixations_per_scene: int = int(header["max_fixations_per_scene"])
        self.fixation_budget: int = int(header["fixation_budget"])
        self.glance: np.ndarray = arrays["glance"]
        self.target_mask: np.ndarray = arrays["target_mask"]
        self.fixations_used = 0
        self.fixations_per_scene = np.zeros(self.num_scenes, dtype=np.int64)
        self.answered = False

    @property
    def remaining_budget(self) -> int:
        return self.fixation_budget - self.fixations_used

    def fixate(self, scene, y, x) -> np.ndarray:
        if self.answered:
            raise ProtocolError("batch already answered")
        scene = np.asarray(scene, dtype=np.int64).reshape(-1)
        y = np.asarray(y, dtype=np.int64).reshape(-1)
        x = np.asarray(x, dtype=np.int64).reshape(-1)
        if scene.size == 0:
            raise ProtocolError("fixate() needs at least one scene")
        if not (scene.size == y.size == x.size):
            raise ProtocolError("scene, y and x must have the same length")
        if scene.min() < 0 or scene.max() >= self.num_scenes:
            raise ProtocolError("scene index out of range")
        if min(y.min(), x.min()) < 0 or max(y.max(), x.max()) > MAX_COORD:
            raise ProtocolError(f"crop corner outside [0, {MAX_COORD}]")
        per_scene = self.fixations_per_scene + np.bincount(scene, minlength=self.num_scenes)
        if per_scene.max() > self.max_fixations_per_scene:
            raise ProtocolError("per-scene fixation limit exceeded")
        if scene.size > self.remaining_budget:
            raise ProtocolError("batch fixation budget exceeded")
        self._client._send({"type": "fixate", "scene": scene.tolist(), "y": y.tolist(), "x": x.tolist()})
        header, arrays = self._client._recv()
        if header.get("type") != "crops":
            raise ProtocolError(f"expected crops, got {header.get('type')!r}")
        self.fixations_per_scene = per_scene
        self.fixations_used += int(scene.size)
        return arrays["crops"]

    def fixate_cells(self, scene, cells) -> np.ndarray:
        y, x = cells_to_yx(cells)
        return self.fixate(scene, y, x)

    def predict(self, pred_cells) -> None:
        if self.answered:
            raise ProtocolError("batch already answered")
        pred = np.asarray(pred_cells, dtype=np.int64)
        if pred.shape != (self.num_scenes, 10):
            raise ProtocolError(f"pred_cells must have shape ({self.num_scenes}, 10)")
        self._client._send({"type": "predict", "pred_cells": pred.tolist()})
        self.answered = True


class SearchEnvClient:
    def __init__(self, fds: str | None = None) -> None:
        spec = fds or os.environ.get("VS_PROTOCOL_FDS")
        if not spec:
            raise ProtocolError(
                "VS_PROTOCOL_FDS is not set: this command must be started by an evaluator "
                "(scripts/evaluate_train.sh) through submissions/<name>.json"
            )
        read_fd, write_fd = (int(v) for v in spec.split(","))
        self._r = os.fdopen(read_fd, "rb")
        self._w = os.fdopen(write_fd, "wb")
        header, _ = self._recv()
        if header.get("type") != "hello":
            raise ProtocolError("expected hello")
        self.hello = header
        self._send({"type": "ready"})

    def batches(self) -> Iterator[Batch]:
        while True:
            header, arrays = self._recv()
            kind = header.get("type")
            if kind == "end":
                return
            if kind != "batch":
                raise ProtocolError(f"unexpected message {kind!r}")
            batch = Batch(self, header, arrays)
            yield batch
            if not batch.answered:
                raise ProtocolError("each batch must be answered with predict()")

    # -- framing -----------------------------------------------------------

    def _read_exact(self, n: int) -> bytearray:
        buf = bytearray(n)
        view = memoryview(buf)
        pos = 0
        while pos < n:
            got = self._r.readinto(view[pos:])
            if not got:
                raise ProtocolError("evaluator closed the pipe")
            pos += got
        return buf

    def _recv(self) -> tuple[dict, dict]:
        (length,) = struct.unpack(">I", bytes(self._read_exact(4)))
        header = json.loads(bytes(self._read_exact(length)).decode("utf-8"))
        arrays = {}
        for spec in header.get("arrays", []):
            dtype = np.dtype(spec["dtype"])
            shape = tuple(int(s) for s in spec["shape"])
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            arrays[spec["name"]] = np.frombuffer(self._read_exact(nbytes), dtype=dtype).reshape(shape)
        return header, arrays

    def _send(self, msg: dict) -> None:
        raw = json.dumps(msg).encode("utf-8")
        self._w.write(struct.pack(">I", len(raw)))
        self._w.write(raw)
        self._w.flush()

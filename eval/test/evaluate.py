#!/usr/bin/env python3
"""Hidden-test evaluator for the active visual-search benchmark.

Self-contained on purpose: it imports only the standard library and numpy, and
nothing from data/, method/ or eval/train/. Run it as a script
(``python eval/test/evaluate.py``), which is what scripts/evaluate_test.sh does.

How a method is scored
----------------------
* The hidden test scenes are built in this process from a secret seed kept in
  ``eval/test/secret.json`` and the official MNIST t10k files (checksummed).
  Images and answers never leave this process.
* Every method registered as ``submissions/<name>.json`` (a JSON object with a
  ``command`` list) is started as a subprocess. Over a pipe protocol it gets,
  per scene, the 42x42 glance and the requested digit classes, and then only the
  28x28 crops it asks for. The evaluator hands out every crop itself, counts
  them, and enforces the fixation budget: at most 5 fixations per scene, plus a
  per-batch total in the fixed-budget experiment. Asking for more is a protocol
  violation.
* Scores are recomputed here from the predicted cells the method returns. No
  number, flag or trace written by a method is trusted.
* Worst-case values are written for every method before anything runs, so a
  crash, a protocol or budget violation, or a killed job leaves worst values
  (0 success) rather than an empty or stale entry.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

SLICE = "test"
PROTOCOL_VERSION = 1
WORKSPACE = Path(__file__).resolve().parents[2]
SECRET_PATH = Path(__file__).resolve().with_name("secret.json")

IMAGE_SIZE = 224
DIGIT_SIZE = 28
GRID_SIZE = 8
NUM_CELLS = GRID_SIZE * GRID_SIZE
GLANCE_SIZE = 42
PATCH_SIZE = 28
MAX_FIXATIONS_PER_SCENE = 5
MIN_DIGITS, MAX_DIGITS = 6, 10
TARGET_COUNTS = (1, 2, 3, 5)
MAX_COORD = IMAGE_SIZE - PATCH_SIZE
BATCH_SIZE = 500

MNIST_FILES = {
    "images": ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "labels": ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
}

# The hidden test. Each experiment is a fixed set of scenes drawn from the
# secret seed; `stratum` separates the random streams. `budget_per_scene` is
# the average number of fixations allowed per scene, enforced per batch.
EXPERIMENTS = (
    {"name": "visual_search_1_digit", "stratum": 1, "target_count": 1, "num_scenes": 4000, "budget_per_scene": 5},
    {"name": "visual_search_2_digits", "stratum": 2, "target_count": 2, "num_scenes": 4000, "budget_per_scene": 5},
    {"name": "visual_search_3_digits", "stratum": 3, "target_count": 3, "num_scenes": 4000, "budget_per_scene": 5},
    {"name": "visual_search_5_digits", "stratum": 5, "target_count": 5, "num_scenes": 4000, "budget_per_scene": 5},
    {"name": "visual_search_adaptive_budget", "stratum": 100, "target_count": None, "num_scenes": 4000, "budget_per_scene": 2},
)
RANKED_METRICS = ("success_rate", "target_recall")
MAX_MESSAGE_BYTES = 8 << 20
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class ProtocolViolation(Exception):
    """The method broke the protocol or the budget; it is scored as failed."""


# ----------------------------------------------------------------------------
# Data: MNIST t10k and scene generation
# ----------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mnist_t10k(root: Path) -> tuple[np.ndarray, np.ndarray]:
    paths = {}
    for key, (fname, digest) in MNIST_FILES.items():
        path = root / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run scripts/download.sh")
        if _sha256(path) != digest:
            raise ValueError(f"{path} does not match the official MNIST checksum")
        paths[key] = path
    with gzip.open(paths["images"], "rb") as fh:
        magic, count, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError("bad MNIST image file")
        images = np.frombuffer(fh.read(), dtype=np.uint8).reshape(count, rows, cols)
    with gzip.open(paths["labels"], "rb") as fh:
        magic, count = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError("bad MNIST label file")
        labels = np.frombuffer(fh.read(), dtype=np.uint8).astype(np.int64)
    return images.astype(np.float32) / np.float32(255.0), labels


def make_scene(rng: np.random.Generator, digit_images: np.ndarray, by_digit: dict, forced_count, image: np.ndarray):
    """Draw one scene into `image` (224x224, zeroed). Returns (digit_cells, target_mask).

    6-10 distinct digits, one per cell of an 8x8 grid of 28x28 cells, on black.
    The requested digits are a random subset of the digits present.
    """
    n_digits = int(rng.integers(MIN_DIGITS, MAX_DIGITS + 1))
    digits = rng.choice(np.arange(10), size=n_digits, replace=False)
    if forced_count is None:
        n_targets = int(rng.choice(np.asarray(TARGET_COUNTS)))
    else:
        n_targets = int(forced_count)
    targets = set(int(d) for d in rng.choice(digits, size=n_targets, replace=False))
    occupied = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    digit_cells = np.full(10, -1, dtype=np.int64)
    target_mask = np.zeros(10, dtype=np.uint8)
    stride = IMAGE_SIZE // GRID_SIZE
    jitter = max(0, stride - DIGIT_SIZE)
    for digit in digits:
        while True:
            row = int(rng.integers(0, GRID_SIZE))
            col = int(rng.integers(0, GRID_SIZE))
            if not occupied[row, col]:
                occupied[row, col] = True
                break
        sample_id = int(rng.choice(by_digit[int(digit)]))
        top = row * stride + int(rng.integers(0, jitter + 1))
        left = col * stride + int(rng.integers(0, jitter + 1))
        region = image[top : top + DIGIT_SIZE, left : left + DIGIT_SIZE]
        np.maximum(region, digit_images[sample_id], out=region)
        digit_cells[int(digit)] = row * GRID_SIZE + col
        if int(digit) in targets:
            target_mask[int(digit)] = 1
    return digit_cells, target_mask


def make_batch(entropy: int, exp: dict, start: int, count: int, digit_images, by_digit):
    images = np.zeros((count, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    cells = np.zeros((count, 10), dtype=np.int64)
    masks = np.zeros((count, 10), dtype=np.uint8)
    for j in range(count):
        rng = np.random.default_rng([int(entropy), int(exp["stratum"]), int(start + j)])
        cells[j], masks[j] = make_scene(rng, digit_images, by_digit, exp["target_count"], images[j])
    return images, cells, masks


def _linear_weights(in_size: int, out_size: int):
    # Bilinear resize weights, align_corners=False, no antialiasing, float32.
    scale = np.float32(in_size) / np.float32(out_size)
    dst = np.arange(out_size, dtype=np.float32)
    src = scale * (dst + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0.0))
    i0 = np.minimum(np.floor(src).astype(np.int64), in_size - 1)
    lam1 = np.clip(src - i0.astype(np.float32), np.float32(0.0), np.float32(1.0)).astype(np.float32)
    lam0 = (np.float32(1.0) - lam1).astype(np.float32)
    i1 = i0 + (i0 < in_size - 1).astype(np.int64)
    return i0, i1, lam0, lam1


_GLANCE_WEIGHTS = _linear_weights(IMAGE_SIZE, GLANCE_SIZE)


def make_glance(images: np.ndarray) -> np.ndarray:
    """Downsample (n,224,224) scenes to the (n,42,42) coarse glance."""
    h0, h1, lh0, lh1 = _GLANCE_WEIGHTS
    w0, w1, lw0, lw1 = _GLANCE_WEIGHTS
    rows0 = images[:, h0, :]
    rows1 = images[:, h1, :]
    top = rows0[:, :, w0] * lw0 + rows0[:, :, w1] * lw1
    bottom = rows1[:, :, w0] * lw0 + rows1[:, :, w1] * lw1
    out = top * lh0[:, None] + bottom * lh1[:, None]
    return np.ascontiguousarray(out, dtype=np.float32)


# ----------------------------------------------------------------------------
# Pipe protocol
# ----------------------------------------------------------------------------


def _read_exact(fh, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0
    while pos < n:
        got = fh.readinto(view[pos:])
        if not got:
            raise ProtocolViolation("method closed the protocol pipe")
        pos += got
    return bytes(buf)


def send_message(fh, header: dict, arrays=()) -> None:
    specs = []
    blobs = []
    for name, arr in arrays:
        arr = np.ascontiguousarray(arr)
        specs.append({"name": name, "dtype": arr.dtype.str, "shape": list(arr.shape)})
        blobs.append(arr.tobytes())
    header = dict(header)
    header["arrays"] = specs
    raw = json.dumps(header).encode("utf-8")
    fh.write(struct.pack(">I", len(raw)))
    fh.write(raw)
    for blob in blobs:
        fh.write(blob)
    fh.flush()


def recv_message(fh) -> dict:
    (length,) = struct.unpack(">I", _read_exact(fh, 4))
    if length > MAX_MESSAGE_BYTES:
        raise ProtocolViolation(f"message of {length} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit")
    try:
        msg = json.loads(_read_exact(fh, length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolViolation(f"message is not valid JSON: {exc}") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ProtocolViolation("message must be a JSON object with a string 'type'")
    return msg


def _int_list(value, name: str, lo: int, hi: int) -> np.ndarray:
    if not isinstance(value, list):
        raise ProtocolViolation(f"'{name}' must be a list of integers")
    for v in value:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ProtocolViolation(f"'{name}' must contain only integers")
        if v < lo or v > hi:
            raise ProtocolViolation(f"'{name}' value {v} outside [{lo}, {hi}]")
    return np.asarray(value, dtype=np.int64)


# ----------------------------------------------------------------------------
# Running one method
# ----------------------------------------------------------------------------


def _new_record(n: int) -> dict:
    return {
        "success": np.zeros(n, dtype=np.float64),
        "recall": np.zeros(n, dtype=np.float64),
        "fixations": np.zeros(n, dtype=np.float64),
        "coverage": np.zeros(n, dtype=np.float64),
    }


def serve_batch(rfh, wfh, exp: dict, batch_index: int, num_batches: int, images, cells, masks, rec: dict, offset: int):
    n = images.shape[0]
    budget = int(round(exp["budget_per_scene"] * n))
    send_message(
        wfh,
        {
            "type": "batch",
            "experiment": exp["name"],
            "batch_index": batch_index,
            "num_batches": num_batches,
            "num_scenes": n,
            "max_fixations_per_scene": MAX_FIXATIONS_PER_SCENE,
            "fixation_budget": budget,
        },
        [("glance", make_glance(images)), ("target_mask", masks)],
    )
    used_per_scene = np.zeros(n, dtype=np.int64)
    used = 0
    requested = masks.astype(bool)
    covered = np.zeros((n, 10), dtype=bool)
    rows = np.where(cells >= 0, cells // GRID_SIZE, -100) * DIGIT_SIZE
    cols = np.where(cells >= 0, cells % GRID_SIZE, -100) * DIGIT_SIZE
    while True:
        msg = recv_message(rfh)
        kind = msg["type"]
        if kind == "fixate":
            scene = _int_list(msg.get("scene"), "scene", 0, n - 1)
            ys = _int_list(msg.get("y"), "y", 0, MAX_COORD)
            xs = _int_list(msg.get("x"), "x", 0, MAX_COORD)
            if scene.size == 0:
                raise ProtocolViolation("empty fixate request")
            if not (scene.size == ys.size == xs.size):
                raise ProtocolViolation("'scene', 'y' and 'x' must have the same length")
            per_scene = used_per_scene + np.bincount(scene, minlength=n)
            if per_scene.max() > MAX_FIXATIONS_PER_SCENE:
                raise ProtocolViolation(
                    f"more than {MAX_FIXATIONS_PER_SCENE} fixations requested for one scene"
                )
            if used + scene.size > budget:
                raise ProtocolViolation(
                    f"fixation budget of {budget} for this batch exceeded ({used + scene.size} requested)"
                )
            used_per_scene = per_scene
            used += int(scene.size)
            crops = np.empty((scene.size, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
            for k in range(scene.size):
                y, x = int(ys[k]), int(xs[k])
                crops[k] = images[scene[k], y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            # Diagnostic: a requested digit counts as fixated when a crop
            # covers at least half of its 28x28 box.
            oy = np.clip(DIGIT_SIZE - np.abs(ys[:, None] - rows[scene]), 0, None)
            ox = np.clip(DIGIT_SIZE - np.abs(xs[:, None] - cols[scene]), 0, None)
            hit = (oy * ox * 2 >= DIGIT_SIZE * DIGIT_SIZE) & requested[scene]
            np.logical_or.at(covered, scene, hit)
            send_message(
                wfh,
                {"type": "crops", "num": int(scene.size), "fixations_used": used, "fixation_budget": budget},
                [("crops", crops)],
            )
        elif kind == "predict":
            pred = msg.get("pred_cells")
            if not isinstance(pred, list) or len(pred) != n:
                raise ProtocolViolation(f"'pred_cells' must be a list of {n} lists")
            pred_arr = np.zeros((n, 10), dtype=np.int64)
            for j, row in enumerate(pred):
                if not isinstance(row, list) or len(row) != 10:
                    raise ProtocolViolation("each 'pred_cells' entry must list 10 cells (one per digit class)")
                pred_arr[j] = _int_list(row, "pred_cells", -1, NUM_CELLS - 1)
            correct = (pred_arr == cells) & requested
            n_req = requested.sum(axis=1)
            sl = slice(offset, offset + n)
            rec["success"][sl] = (correct.sum(axis=1) == n_req).astype(np.float64)
            rec["recall"][sl] = correct.sum(axis=1) / n_req
            rec["fixations"][sl] = used_per_scene
            rec["coverage"][sl] = (covered & requested).sum(axis=1) / n_req
            return
        else:
            raise ProtocolViolation(f"unexpected message type {kind!r} during a batch")


def run_method(name: str, command: list, entropy: int, digit_images, by_digit, experiments) -> dict:
    """Run one method through every experiment. Returns {exp_name: record}."""
    argv = [sys.executable if (i == 0 and c in ("python", "python3")) else c for i, c in enumerate(command)]
    e2m_r, e2m_w = os.pipe()
    m2e_r, m2e_w = os.pipe()
    env = dict(os.environ)
    env["VS_PROTOCOL_FDS"] = f"{e2m_r},{m2e_w}"
    env["VS_METHOD_NAME"] = name
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(WORKSPACE),
            env=env,
            pass_fds=(e2m_r, m2e_w),
            stdin=subprocess.DEVNULL,
            stdout=sys.stderr.fileno(),
            stderr=sys.stderr.fileno(),
            start_new_session=True,
        )
    except BaseException:
        for fd in (e2m_w, m2e_r):
            os.close(fd)
        raise
    finally:
        os.close(e2m_r)
        os.close(m2e_w)
    wfh = os.fdopen(e2m_w, "wb")
    rfh = os.fdopen(m2e_r, "rb")
    finished = False
    try:
        send_message(
            wfh,
            {
                "type": "hello",
                "protocol": PROTOCOL_VERSION,
                "image_size": IMAGE_SIZE,
                "grid_size": GRID_SIZE,
                "glance_size": GLANCE_SIZE,
                "patch_size": PATCH_SIZE,
                "max_fixations_per_scene": MAX_FIXATIONS_PER_SCENE,
            },
        )
        msg = recv_message(rfh)
        if msg["type"] != "ready":
            raise ProtocolViolation("expected a 'ready' reply to 'hello'")
        results = {}
        for exp in experiments:
            rec = _new_record(exp["num_scenes"])
            num_batches = (exp["num_scenes"] + BATCH_SIZE - 1) // BATCH_SIZE
            t0 = time.time()
            for b in range(num_batches):
                start = b * BATCH_SIZE
                count = min(BATCH_SIZE, exp["num_scenes"] - start)
                images, cells, masks = make_batch(entropy, exp, start, count, digit_images, by_digit)
                serve_batch(rfh, wfh, exp, b, num_batches, images, cells, masks, rec, start)
            results[exp["name"]] = rec
            print(
                f"[eval:{SLICE}] {name} {exp['name']}: success={rec['success'].mean():.4f} "
                f"avg_fixations={rec['fixations'].mean():.3f} ({time.time() - t0:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
        send_message(wfh, {"type": "end"})
        finished = True
        return results
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise ProtocolViolation(f"method closed the protocol pipe ({exc.__class__.__name__})") from None
    finally:
        for fh in (wfh, rfh):
            try:
                fh.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=300 if finished else 5)
        except subprocess.TimeoutExpired:
            pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------


def exp_metrics(rec: dict, exp: dict) -> tuple[dict, dict]:
    avg_fix = float(rec["fixations"].mean())
    ranked = {
        "success_rate": float(rec["success"].mean()),
        "target_recall": float(rec["recall"].mean()),
    }
    diag = {
        "avg_fixations": avg_fix,
        "pixel_fraction": float((GLANCE_SIZE**2 + avg_fix * PATCH_SIZE**2) / IMAGE_SIZE**2),
        "target_fixation_coverage": float(rec["coverage"].mean()),
    }
    return ranked, diag


def worst_metrics(exp: dict) -> tuple[dict, dict]:
    worst_fix = float(min(MAX_FIXATIONS_PER_SCENE, exp["budget_per_scene"]))
    ranked = {"success_rate": 0.0, "target_recall": 0.0}
    diag = {
        "avg_fixations": worst_fix,
        "pixel_fraction": float((GLANCE_SIZE**2 + worst_fix * PATCH_SIZE**2) / IMAGE_SIZE**2),
        "target_fixation_coverage": 0.0,
    }
    return ranked, diag


def write_scores(path: Path, experiments, outcomes: dict) -> None:
    """outcomes: name -> {"ok": bool, "error": str|None, "records": {...}|None}."""
    out = {
        "_slice": SLICE,
        "_protocol": PROTOCOL_VERSION,
        "_status": {},
        "_diagnostics": {},
        "experiments": {},
    }
    for exp in experiments:
        out["experiments"][exp["name"]] = {
            "_slice": SLICE,
            "_num_scenes": exp["num_scenes"],
            "_budget_per_scene": exp["budget_per_scene"],
            "results": {},
        }
        out["_diagnostics"][exp["name"]] = {}
    for name, outcome in sorted(outcomes.items()):
        out["_status"][name] = {"ok": bool(outcome["ok"]), "error": outcome.get("error")}
        for exp in experiments:
            if outcome["ok"]:
                ranked, diag = exp_metrics(outcome["records"][exp["name"]], exp)
            else:
                ranked, diag = worst_metrics(exp)
            out["experiments"][exp["name"]]["results"][name] = ranked
            out["_diagnostics"][exp["name"]][name] = diag
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def discover(submissions_dir: Path) -> list:
    found = []
    if submissions_dir.is_dir():
        for path in sorted(submissions_dir.glob("*.json")):
            if path.is_file():
                found.append((path.stem, path))
    return found


def parse_manifest(path: Path) -> list:
    data = json.loads(path.read_text())
    command = data.get("command") if isinstance(data, dict) else None
    if not isinstance(command, list) or not command or not all(isinstance(c, str) and c for c in command):
        raise ValueError("manifest needs a non-empty 'command' list of strings")
    return command


def _set_secret_mode(mode: int) -> None:
    # Best effort; VS_EVAL_KEEP_SECRET_MODE=1 skips it (used by the gym's own
    # verification job, whose harness commits the workspace while it runs).
    if os.environ.get("VS_EVAL_KEEP_SECRET_MODE") == "1":
        return
    try:
        os.chmod(SECRET_PATH, mode)
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Score every registered method on the hidden test.")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--submissions-dir", default="submissions")
    parser.add_argument("--per-scene-dump", default="", help="Optional directory for per-scene success arrays (analysis only).")
    args = parser.parse_args()

    output = Path(args.output)
    if not output.is_absolute():
        output = WORKSPACE / output
    sub_dir = Path(args.submissions_dir)
    if not sub_dir.is_absolute():
        sub_dir = WORKSPACE / sub_dir
    if output.exists():
        output.unlink()

    experiments = EXPERIMENTS
    outcomes: dict = {}
    methods = []
    for stem, path in discover(sub_dir):
        if not NAME_RE.match(stem):
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", stem).lstrip("._-") or "unnamed"
            outcomes[safe] = {"ok": False, "error": "invalid submission name", "records": None}
            continue
        methods.append((stem, path))
        outcomes[stem] = {"ok": False, "error": "not run (evaluation did not complete)", "records": None}
    if not outcomes:
        outcomes["no_submission"] = {"ok": False, "error": f"no submissions/*.json found in {sub_dir}", "records": None}
    write_scores(output, experiments, outcomes)

    # Make `finally` run on SIGTERM too, so the seed file's mode is restored.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    try:
        original_mode = SECRET_PATH.stat().st_mode & 0o777
    except OSError:
        original_mode = 0o644
    if original_mode == 0:  # left unreadable by a killed run
        original_mode = 0o644
    try:
        _set_secret_mode(original_mode | 0o600)
        entropy = int(json.loads(SECRET_PATH.read_text())["entropy"])
        digit_images, labels = load_mnist_t10k(WORKSPACE / "data" / "downloads" / "mnist" / "raw")
        by_digit = {d: np.flatnonzero(labels == d) for d in range(10)}
    except Exception as exc:  # environment problem: keep the worst-value file
        _set_secret_mode(original_mode)
        print(f"[eval:{SLICE}] cannot build the test set: {exc}", file=sys.stderr)
        return 1

    dump_dir = Path(args.per_scene_dump) if args.per_scene_dump else None
    try:
        # Keep the secret unreadable while method code runs.
        _set_secret_mode(0o000)
        for name, path in methods:
            t0 = time.time()
            try:
                command = parse_manifest(path)
                records = run_method(name, command, entropy, digit_images, by_digit, experiments)
                outcomes[name] = {"ok": True, "error": None, "records": records}
                if dump_dir is not None:
                    dump_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        dump_dir / f"{name}.npz",
                        **{f"{e}__{k}": v for e, rec in records.items() for k, v in rec.items()},
                    )
            except ProtocolViolation as exc:
                outcomes[name] = {"ok": False, "error": f"protocol violation: {exc}", "records": None}
            except Exception as exc:  # noqa: BLE001 - any failure scores as failed
                outcomes[name] = {"ok": False, "error": f"{exc.__class__.__name__}: {exc}", "records": None}
                traceback.print_exc(file=sys.stderr)
            status = "ok" if outcomes[name]["ok"] else f"FAILED ({outcomes[name]['error']})"
            print(f"[eval:{SLICE}] {name}: {status} in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
            write_scores(output, experiments, outcomes)
    finally:
        _set_secret_mode(original_mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())

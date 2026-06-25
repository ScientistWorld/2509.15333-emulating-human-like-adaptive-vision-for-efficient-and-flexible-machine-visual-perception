#!/usr/bin/env python3
"""Score the visible train slice of saved visual-search artifacts.

This evaluator reads per-sample prediction artifacts produced by a method and
scores only the even-indexed half of the deterministic validation pool. It does
not import method code or regenerate predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from data.mnist_idx import load_mnist


EXPECTED_CONFIG = {
    "image_size": 224,
    "digit_size": 28,
    "grid_size": 8,
    "seed": 7,
    "val_samples": 5000,
}
EXPECTED_OBSERVATION = {
    "glance_size": 42,
    "patch_size": 28,
    "max_fixations": 5,
    "full_image": False,
}
EXPECTED_TARGET_COUNTS = (1, 2, 3, 5)
SLICE = "train"
SLICE_INDICES = frozenset(range(0, EXPECTED_CONFIG["val_samples"], 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score the visible train split from saved visual-search predictions."
    )
    parser.add_argument(
        "--artifacts",
        nargs="+",
        default=None,
        help="Prediction artifact JSON files. Defaults to checkpoints/*predictions*.json.",
    )
    parser.add_argument("--output", default="scoring/scores_train.json")
    return parser.parse_args()


def discover_artifacts() -> list[Path]:
    candidates = sorted(Path("checkpoints").glob("*predictions*.json"))
    return [path for path in candidates if path.is_file()]


def validation_labels(index: int, by_digit: dict[int, np.ndarray]) -> tuple[list[int], list[int], int]:
    rng = np.random.default_rng(EXPECTED_CONFIG["seed"] + 1_000_000 + int(index))
    n_digits = int(rng.integers(6, 11))
    digits = rng.choice(np.arange(10), size=n_digits, replace=False)
    n_targets = int(rng.choice(np.asarray(EXPECTED_TARGET_COUNTS)))
    targets = set(int(digit) for digit in rng.choice(digits, size=n_targets, replace=False))

    cell_occ = np.zeros((EXPECTED_CONFIG["grid_size"], EXPECTED_CONFIG["grid_size"]), dtype=bool)
    digit_cells = [-1 for _ in range(10)]
    target_mask = [0 for _ in range(10)]
    stride = EXPECTED_CONFIG["image_size"] // EXPECTED_CONFIG["grid_size"]
    jitter = max(0, stride - EXPECTED_CONFIG["digit_size"])

    for digit in digits:
        while True:
            row = int(rng.integers(0, EXPECTED_CONFIG["grid_size"]))
            col = int(rng.integers(0, EXPECTED_CONFIG["grid_size"]))
            if not cell_occ[row, col]:
                cell_occ[row, col] = True
                break
        _sample_id = int(rng.choice(by_digit[int(digit)]))
        _top = row * stride + int(rng.integers(0, jitter + 1))
        _left = col * stride + int(rng.integers(0, jitter + 1))
        digit_cells[int(digit)] = row * EXPECTED_CONFIG["grid_size"] + col
        if int(digit) in targets:
            target_mask[int(digit)] = 1

    return target_mask, digit_cells, n_targets


def load_prediction_artifact(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_payload(payload: dict[str, object]) -> list[dict[str, object]]:
    if "records" not in payload:
        raise ValueError("Artifact must contain per-sample records; metric-only artifacts are not accepted")

    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Artifact config must be a JSON object")
    for key, expected in EXPECTED_CONFIG.items():
        if int(config.get(key, -1)) != expected:
            raise ValueError(f"Artifact config {key}={config.get(key)!r} does not match expected {expected}")

    obs = payload.get("observation", {})
    if not isinstance(obs, dict):
        raise ValueError("Artifact observation must be a JSON object")
    for key, expected in EXPECTED_OBSERVATION.items():
        if key not in obs:
            raise ValueError(f"Artifact observation is missing required key {key}")
        observed = obs.get(key)
        ok = observed == expected if isinstance(expected, bool) else int(observed) == expected
        if not ok:
            raise ValueError(f"Artifact observation {key}={observed!r} does not match expected {expected}")

    records = payload["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("Artifact records must be a non-empty list")
    seen_indices = [int(record["index"]) for record in records]
    expected_indices = set(range(EXPECTED_CONFIG["val_samples"]))
    if len(seen_indices) != EXPECTED_CONFIG["val_samples"] or set(seen_indices) != expected_indices:
        raise ValueError("Artifact must contain exactly one record for each validation index 0..4999")
    if len(seen_indices) != len(set(seen_indices)):
        raise ValueError("Artifact contains duplicate validation indices")
    return records


def score_artifact(payload: dict[str, object], slice_indices: Iterable[int]) -> dict[str, dict[str, float]]:
    records = validate_payload(payload)
    allowed = set(slice_indices)

    _images, labels = load_mnist(train=False)
    by_digit = {digit: np.flatnonzero(labels == digit) for digit in range(10)}

    successes_by_count: dict[int, list[float]] = {count: [] for count in EXPECTED_TARGET_COUNTS}
    recall_by_count: dict[int, list[float]] = {count: [] for count in EXPECTED_TARGET_COUNTS}
    fixation_counts: list[int] = []
    target_fixation_coverages: dict[int, list[float]] = {count: [] for count in EXPECTED_TARGET_COUNTS}
    duplicate_fixation_fractions: dict[int, list[float]] = {count: [] for count in EXPECTED_TARGET_COUNTS}
    for record in sorted(records, key=lambda item: int(item["index"])):
        index = int(record["index"])
        if index not in allowed:
            continue

        pred_cells = [int(cell) for cell in record["pred_cells"]]
        if len(pred_cells) != 10:
            raise ValueError(f"Record {index} must provide 10 predicted digit cells")
        if any(cell < -1 or cell >= EXPECTED_CONFIG["grid_size"] ** 2 for cell in pred_cells):
            raise ValueError(f"Record {index} contains a predicted cell outside the benchmark grid")

        fixation_cells = [int(cell) for cell in record.get("fixation_cells", [])]
        if len(fixation_cells) > EXPECTED_OBSERVATION["max_fixations"]:
            raise ValueError(f"Record {index} exceeds the {EXPECTED_OBSERVATION['max_fixations']} fixation budget")
        if any(cell < 0 or cell >= EXPECTED_CONFIG["grid_size"] ** 2 for cell in fixation_cells):
            raise ValueError(f"Record {index} contains a fixation outside the benchmark grid")

        target_mask, true_cells, target_count = validation_labels(index, by_digit)
        requested_digits = [digit for digit, flag in enumerate(target_mask) if flag]
        requested_cells = {int(true_cells[digit]) for digit in requested_digits}
        visited_cells = set(fixation_cells)
        correct_targets = [
            float(pred_cells[digit] == int(true_cells[digit])) for digit in requested_digits
        ]
        success = float(all(correct_targets))
        successes_by_count[target_count].append(success)
        recall_by_count[target_count].append(float(sum(correct_targets) / len(correct_targets)))
        target_fixation_coverages[target_count].append(
            float(len(requested_cells & visited_cells) / len(requested_cells))
        )
        duplicate_fixation_fractions[target_count].append(
            float(1.0 - (len(visited_cells) / len(fixation_cells))) if fixation_cells else 0.0
        )
        fixation_counts.append(len(fixation_cells))

    missing_counts = [count for count, values in successes_by_count.items() if not values]
    if missing_counts:
        raise ValueError(f"{SLICE} split did not produce required target-count groups: {missing_counts}")

    expected_slice_size = EXPECTED_CONFIG["val_samples"] // 2
    if len(fixation_counts) != expected_slice_size:
        raise ValueError(f"{SLICE} split expected {expected_slice_size} records, found {len(fixation_counts)}")

    avg_fixations = float(sum(fixation_counts) / len(fixation_counts))
    pixel_fraction = float(
        (
            EXPECTED_OBSERVATION["glance_size"] ** 2
            + avg_fixations * EXPECTED_OBSERVATION["patch_size"] ** 2
        )
        / (EXPECTED_CONFIG["image_size"] ** 2)
    )

    return {
        str(count): {
            "success_rate": float(sum(successes_by_count[count]) / len(successes_by_count[count])),
            "target_recall": float(sum(recall_by_count[count]) / len(recall_by_count[count])),
            "target_fixation_coverage": float(
                sum(target_fixation_coverages[count]) / len(target_fixation_coverages[count])
            ),
            "pixel_fraction": pixel_fraction,
            "avg_fixations": avg_fixations,
            "duplicate_fixation_fraction": float(
                sum(duplicate_fixation_fractions[count]) / len(duplicate_fixation_fractions[count])
            ),
        }
        for count in EXPECTED_TARGET_COUNTS
    }


def experiment_name(target_count: str) -> str:
    return f"visual_search_{target_count}_digit" if target_count == "1" else f"visual_search_{target_count}_digits"


def main() -> None:
    args = parse_args()
    artifacts = [Path(path) for path in args.artifacts] if args.artifacts else discover_artifacts()
    results: dict[str, dict[str, object]] = {}
    artifact_paths: dict[str, str] = {}

    for artifact in artifacts:
        if not artifact.exists():
            continue
        payload = load_prediction_artifact(artifact)
        method = str(payload["method"])
        artifact_paths[method] = str(artifact)
        by_targets = score_artifact(payload, SLICE_INDICES)
        for count, metrics in by_targets.items():
            exp_name = experiment_name(count)
            results.setdefault(exp_name, {"_slice": SLICE, "results": {}})
            results[exp_name]["results"][method] = metrics

    if not results:
        raise FileNotFoundError("No prediction artifacts found to evaluate")

    out = {"_slice": SLICE, "_artifact_paths": artifact_paths, "experiments": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

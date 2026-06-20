#!/usr/bin/env python3
"""Evaluate saved visual-search artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.visual_search import SearchConfig, VisualSearchDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", nargs="+", default=["checkpoints/adaptive_predictions.json"])
    p.add_argument("--output", default="scoring/scores.json")
    return p.parse_args()


def score_artifact(payload: dict[str, object]) -> dict[str, dict[str, float]]:
    if "records" not in payload:
        raise ValueError("Artifact must contain per-sample records; metric-only artifacts are not accepted")

    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Artifact config must be a JSON object")
    image_size = int(config.get("image_size", 224))
    digit_size = int(config.get("digit_size", 28))
    grid_size = int(config.get("grid_size", 8))
    seed = int(config.get("seed", 0))
    val_samples = int(config.get("val_samples", 0))
    records = payload["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("Artifact records must be a non-empty list")
    max_index = max(int(record["index"]) for record in records)
    length = max(val_samples, max_index + 1)
    ds = VisualSearchDataset(
        "val",
        length,
        SearchConfig(image_size=image_size, digit_size=digit_size, grid_size=grid_size, seed=seed),
    )

    successes_by_count: dict[int, list[float]] = {1: [], 2: [], 3: [], 5: []}
    fixation_counts = []
    for record in records:
        index = int(record["index"])
        pred_cells = torch.tensor(record["pred_cells"], dtype=torch.long)
        if pred_cells.numel() != 10:
            raise ValueError(f"Record {index} must provide 10 predicted digit cells")
        sample = ds[index]
        requested = sample["target_mask"] > 0.5
        target_count = int(sample["target_count"].item())
        success = bool((pred_cells[requested] == sample["digit_cells"][requested]).all().item())
        successes_by_count.setdefault(target_count, []).append(float(success))
        fixation_counts.append(len(record.get("fixation_cells", [])))

    obs = payload.get("observation", {})
    if not isinstance(obs, dict):
        raise ValueError("Artifact observation must be a JSON object")
    if bool(obs.get("full_image", False)):
        avg_fixations = 0.0
        pixel_fraction = 1.0
    else:
        avg_fixations = float(sum(fixation_counts) / max(1, len(fixation_counts)))
        glance_size = float(obs.get("glance_size", 0))
        patch_size = float(obs.get("patch_size", digit_size))
        pixel_fraction = float((glance_size**2 + avg_fixations * patch_size**2) / (image_size**2))

    return {
        str(count): {
            "success_rate": float(sum(values) / len(values)),
            "pixel_fraction": pixel_fraction,
            "avg_fixations": avg_fixations,
        }
        for count, values in successes_by_count.items()
        if values
    }


def main() -> None:
    args = parse_args()
    results: dict[str, dict[str, float]] = {}
    for artifact in args.artifacts:
        path = Path(artifact)
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        method = payload["method"]
        by_targets = score_artifact(payload)
        for count, metrics in by_targets.items():
            exp_name = f"visual_search_{count}_digit" if count == "1" else f"visual_search_{count}_digits"
            results.setdefault(exp_name, {"results": {}})
            results[exp_name]["results"][method] = metrics
    if not results:
        raise FileNotFoundError("No prediction artifacts found to evaluate")
    out = {"experiments": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

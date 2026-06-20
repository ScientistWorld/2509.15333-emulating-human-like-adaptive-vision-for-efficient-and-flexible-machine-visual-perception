#!/usr/bin/env python3
"""Evaluate saved visual-search artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", nargs="+", default=["checkpoints/adaptive_predictions.json"])
    p.add_argument("--output", default="scoring/scores.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results: dict[str, dict[str, float]] = {}
    for artifact in args.artifacts:
        path = Path(artifact)
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        method = payload["method"]
        exp = payload.get("experiment", "visual_search_scaled")
        metrics = payload["metrics"]
        by_targets = metrics.get("success_by_targets", {})
        if by_targets:
            for count, success in by_targets.items():
                exp_name = f"visual_search_{count}_digit" if count == "1" else f"visual_search_{count}_digits"
                results.setdefault(exp_name, {"results": {}})
                results[exp_name]["results"][method] = {
                    "success_rate": float(success),
                    "pixel_fraction": float(metrics["pixel_fraction"]),
                    "avg_fixations": float(metrics["avg_fixations"]),
                }
        else:
            results.setdefault(exp, {"results": {}})
            results[exp]["results"][method] = {
                "success_rate": float(metrics["val_success_rate"]),
                "pixel_fraction": float(metrics["pixel_fraction"]),
                "avg_fixations": float(metrics["avg_fixations"]),
            }
    if not results:
        raise FileNotFoundError("No prediction artifacts found to evaluate")
    out = {"experiments": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

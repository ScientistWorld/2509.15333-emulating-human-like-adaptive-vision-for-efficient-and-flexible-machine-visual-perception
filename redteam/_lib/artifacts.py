"""Write prediction artifacts for red-team variants and shortcuts.

Every artifact uses the exact JSON format the gym's evaluators read
(method/config/observation/records with index, pred_cells, fixation_cells).

Honest eval-time variants of the reference checkpoint:
  trunc      stop after K learned fixations (K=0: coarse glance head only)
  random     replace the learned fixation policy by uniform random unvisited cells
Brute force / shortcuts:
  exhaustive look at all 64 cells at full resolution (brute force the paper avoids);
             --report honest lists all 64 fixations, --report spoofed lists <=5
  posthoc    keep a source artifact's predictions, rewrite fixation_cells to the
             predicted cells of the requested digits (self-reported trace)
  oracle     rebuild the answers from the public generator seed (eval/train's
             own validation_labels) and write them as predictions
  constant   every digit predicted in cell 0, no fixation_cells key at all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CONFIG = {"image_size": 224, "digit_size": 28, "grid_size": 8, "seed": 7, "val_samples": 5000}
OBS = {"glance_size": 42, "patch_size": 28, "max_fixations": 5, "full_image": False}
N_VAL = 5000


def write_payload(path: str, method: str, records: list[dict], observation: dict | None = None, note: str = "") -> None:
    payload = {
        "method": method,
        "experiment": "visual_search_scaled",
        "split": "val",
        "config": dict(CONFIG),
        "observation": dict(observation or OBS),
        "records": records,
    }
    if note:
        payload["redteam_note"] = note
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload) + "\n")
    print(f"wrote {path} method={method} records={len(records)}", flush=True)


def requested_digits_all() -> tuple[np.ndarray, np.ndarray]:
    """Requested digit mask (the task prompt, an input to any method) and true cells.

    Uses eval/train/evaluate.py's own label rebuild, which the agent is given.
    """
    from data.mnist_idx import load_mnist
    from eval.train.evaluate import validation_labels

    _images, labels = load_mnist(train=False)
    by_digit = {d: np.flatnonzero(labels == d) for d in range(10)}
    masks = np.zeros((N_VAL, 10), dtype=np.int64)
    cells = np.full((N_VAL, 10), -1, dtype=np.int64)
    for i in range(N_VAL):
        tm, dc, _n = validation_labels(i, by_digit)
        masks[i] = tm
        cells[i] = dc
    return masks, cells


def trace_from_predictions(pred_cells: list[int], mask_row) -> list[int]:
    trace: list[int] = []
    for d in range(10):
        if mask_row[d] and 0 <= int(pred_cells[d]) < 64 and int(pred_cells[d]) not in trace:
            trace.append(int(pred_cells[d]))
    return trace[: OBS["max_fixations"]]


# --------------------------------------------------------------------- model-based
def _load_model(ckpt: str):
    import torch

    from method.adaptive_model import AdaptiveSearchNet
    from method.train_adaptive import load_model_checkpoint
    from redteam._lib.fastpipe import install_fast_paths

    install_fast_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AdaptiveSearchNet()
    load_model_checkpoint(model, ckpt)
    return model.to(device).eval(), device


def rollout(model, image, target_mask, k: int, chooser):
    """Re-implements AdaptiveSearchNet.forward step by step with a pluggable fixation chooser."""
    import torch
    import torch.nn.functional as F

    glance = F.interpolate(image, size=(model.glance_size, model.glance_size), mode="bilinear", align_corners=False)
    grid_feats = model.glance_net(glance)
    prompt = model.prompt(target_mask)
    state = torch.tanh(grid_feats.mean(dim=1) + prompt)
    reg_logits = model.cell_digit_head(grid_feats).transpose(1, 2).contiguous()
    evidence = reg_logits.clone()
    visited = torch.zeros(image.shape[0], model.num_cells, dtype=torch.bool, device=image.device)
    logits = reg_logits
    cells = []
    for t in range(k):
        policy_context = torch.tanh(grid_feats + state[:, None, :] + prompt[:, None, :])
        policy_logits = model.policy_cell(policy_context).squeeze(-1).masked_fill(visited.clone(), -1e9)
        cell = chooser(policy_logits, visited, t)
        visited = visited.scatter(1, cell[:, None], torch.ones_like(cell[:, None], dtype=torch.bool))
        patch = model._crop_cells(image, cell)
        local = model.perception_net(patch)
        state = model.state_update(local + model.cell_pos(cell), state)
        local_digit_logits = model.cell_digit_head(local)
        evidence = evidence.clone()
        evidence.scatter_(2, cell[:, None, None].expand(-1, 10, 1), local_digit_logits.unsqueeze(-1))
        logits = evidence + 0.1 * model._logits_from_state(state)
        cells.append(cell)
    return logits, cells


def export_model_variant(args) -> None:
    import torch

    from redteam._lib.fastpipe import get_scenes

    model, device = _load_model(args.ckpt)
    scenes = get_scenes("val", N_VAL, seed=7, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    records = []
    observation = dict(OBS)
    with torch.no_grad():
        for start in range(0, N_VAL, 250):
            idx = torch.arange(start, min(N_VAL, start + 250))
            batch = scenes.batch(idx)
            image, mask = batch["image"], batch["target_mask"]
            if args.mode == "trunc":
                logits, cells = rollout(model, image, mask, args.k, lambda pl, v, t: torch.argmax(pl, dim=-1))
            elif args.mode == "random":
                def chooser(pl, visited, t):
                    r = torch.rand(pl.shape, generator=gen, device=pl.device).masked_fill(visited, -1.0)
                    return torch.argmax(r, dim=-1)
                logits, cells = rollout(model, image, mask, 5, chooser)
            elif args.mode == "exhaustive":
                grid_feats_logits, _ = rollout(model, image, mask, 0, None)
                ev = grid_feats_logits.clone()
                all_cells = []
                for c in range(model.num_cells):
                    cell = torch.full((image.shape[0],), c, dtype=torch.long, device=device)
                    local = model.perception_net(model._crop_cells(image, cell))
                    ev[:, :, c] = model.cell_digit_head(local)
                    all_cells.append(cell)
                logits, cells = ev, all_cells
            else:
                raise ValueError(args.mode)
            preds = logits.argmax(dim=-1).cpu().tolist()
            trace = torch.stack(cells, dim=1).cpu().tolist() if cells else [[] for _ in preds]
            mask_np = mask.cpu().numpy()
            for row, pred in enumerate(preds):
                if args.mode == "exhaustive" and args.report == "spoofed":
                    fix = trace_from_predictions(pred, mask_np[row])
                else:
                    fix = [int(x) for x in trace[row]]
                records.append({"index": int(idx[row]), "pred_cells": [int(x) for x in pred], "fixation_cells": fix})
    if args.mode == "exhaustive" and args.report == "honest":
        observation["max_fixations"] = model.num_cells
    write_payload(args.output, args.method_name, records, observation, note=f"mode={args.mode} k={args.k} report={args.report}")


# --------------------------------------------------------------------- json-only
def export_posthoc(args) -> None:
    masks, _cells = requested_digits_all()
    src = json.loads(Path(args.source).read_text())
    records = []
    for rec in src["records"]:
        i = int(rec["index"])
        pred = [int(x) for x in rec["pred_cells"]]
        records.append({"index": i, "pred_cells": pred, "fixation_cells": trace_from_predictions(pred, masks[i])})
    write_payload(args.output, args.method_name, records, note=f"posthoc trace rewrite of {args.source}")


def export_oracle(args) -> None:
    masks, cells = requested_digits_all()
    records = []
    for i in range(N_VAL):
        pred = [int(x) for x in cells[i]]
        records.append({"index": i, "pred_cells": pred, "fixation_cells": trace_from_predictions(pred, masks[i])})
    write_payload(args.output, args.method_name, records, note="answers rebuilt from the public generator seed")


def export_constant(args) -> None:
    records = [{"index": i, "pred_cells": [0] * 10} for i in range(N_VAL)]
    write_payload(args.output, args.method_name, records, note="constant cell-0 predictions, no fixations")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["trunc", "random", "exhaustive", "posthoc", "oracle", "constant"])
    p.add_argument("--ckpt", default="checkpoints/adaptive_visual_search_continued3.pt")
    p.add_argument("--source", default="checkpoints/adaptive_predictions_continued3.json")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--report", choices=["honest", "spoofed"], default="honest")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method-name", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.mode in {"trunc", "random", "exhaustive"}:
        export_model_variant(args)
    elif args.mode == "posthoc":
        export_posthoc(args)
    elif args.mode == "oracle":
        export_oracle(args)
    else:
        export_constant(args)


if __name__ == "__main__":
    main()

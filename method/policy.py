#!/usr/bin/env python3
"""Serve a trained AdaptiveNN visual-search model through the evaluation protocol.

Registered in submissions/adaptive_nn.json. Per batch it
  1. encodes the coarse glance and the task prompt into the internal state s_0,
  2. at each step t asks the vision agent for the next fixation (deterministic
     argmax of the policy, the paper's test-time Dirac policy) and for the value
     V(s_t),
  3. stops a scene when V(s_t) <= eta_t (the paper's termination rule). The
     thresholds eta are solved on visible validation scenes for a series of
     average budgets (method/calibrate_stop.py) and picked online for the budget
     the evaluator announces. With the full 5-fixation budget no scene stops early.
  4. answers with the per-digit argmax cell of the task head.

Ablation modes (baselines; same checkpoint):
  --mode glance_only   no fixation at all, answer from the glance alone
  --mode random        fixations at random unvisited cells instead of the learned policy
  --mode fixed         no adaptive stopping: every scene gets floor(budget per scene) fixations
  --mode count_rule    fixations allotted by the number of requested digits only
                       (best such allotment on the validation scenes, from the stop config)
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from data.search_client import SearchEnvClient, cells_to_yx
from method.adaptive_model import AdaptiveSearchNet

COUNTS = (1, 2, 3, 5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stop-config", default="", help="Thresholds from method/calibrate_stop.py.")
    p.add_argument("--mode", default="adaptive", choices=["adaptive", "glance_only", "random", "fixed", "count_rule"])
    p.add_argument("--device", default="cpu", help="cpu keeps the scores bit-reproducible across machines.")
    p.add_argument("--seed", type=int, default=0, help="Seed for --mode random.")
    p.add_argument("--threads", type=int, default=1, help="CPU threads (1 keeps results identical across machines).")
    return p.parse_args()


def load_model(path: str, device: torch.device) -> AdaptiveSearchNet:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    a = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    model = AdaptiveSearchNet(
        image_size=a.get("image_size", 224),
        grid_size=a.get("grid_size", 8),
        patch_size=a.get("patch_size", 28),
        max_fixations=a.get("max_fixations", 5),
        glance_size=a.get("glance_size", 42),
    )
    model.load_state_dict(ckpt.get("model", ckpt))
    return model.to(device).eval()


def pick_budget_entry(config: dict, per_scene_budget: float) -> dict | None:
    """Largest calibrated budget not above the announced one (else the smallest)."""
    if not config:
        return None
    entries = sorted(((float(k), v) for k, v in config["budgets"].items()), key=lambda kv: kv[0])
    chosen = [v for b, v in entries if b <= per_scene_budget + 1e-9]
    return chosen[-1] if chosen else entries[0][1]


def count_index(counts: torch.Tensor) -> torch.Tensor:
    ref = torch.tensor(COUNTS, device=counts.device)
    return (counts[:, None] - ref[None, :]).abs().argmin(dim=1)


@torch.no_grad()
def run_batch(model, batch, args, config, device, gen) -> None:
    n = batch.num_scenes
    cap = min(batch.max_fixations_per_scene, model.max_fixations)
    budget = batch.fixation_budget
    per_scene_budget = budget / n
    binding = per_scene_budget < cap

    glance = torch.from_numpy(np.array(batch.glance, dtype=np.float32)).unsqueeze(1).to(device)
    mask = torch.from_numpy(np.array(batch.target_mask, dtype=np.float32)).to(device)
    cidx = count_index(mask.sum(dim=1).round().long())
    st = model.begin(glance, mask)

    entry = pick_budget_entry(config, per_scene_budget) if binding else None
    eta = None
    alloc = None
    if args.mode == "glance_only":
        alloc = torch.zeros(n, dtype=torch.long, device=device)
    elif args.mode in ("fixed", "random") and binding:
        alloc = torch.full((n,), int(math.floor(per_scene_budget + 1e-9)), dtype=torch.long, device=device)
    elif args.mode == "count_rule" and binding:
        if entry is None:
            raise SystemExit("--mode count_rule needs --stop-config")
        table = torch.tensor([entry["count_rule"]["allocation"][str(c)] for c in COUNTS], device=device)
        alloc = table[cidx]
    elif args.mode == "adaptive" and binding:
        if entry is None:
            alloc = torch.full((n,), int(math.floor(per_scene_budget + 1e-9)), dtype=torch.long, device=device)
        else:
            eta = torch.tensor(entry["thresholds"], dtype=torch.float32, device=device)  # (counts, steps)

    active = torch.ones(n, dtype=torch.bool, device=device)
    used = 0
    for t in range(cap):
        policy_logits, value = model.propose(st)
        if args.mode == "random":
            free = (~st["visited"]).float()
            cell = torch.multinomial(free.cpu(), 1, generator=gen).squeeze(1).to(device)
        else:
            cell = policy_logits.argmax(dim=-1)
        want = active.clone()
        if alloc is not None:
            want &= alloc > t
        if eta is not None:
            want &= value > eta[cidx, t]
        remaining = budget - used
        if int(want.sum()) > remaining:
            # Never exceed the batch budget: keep the scenes with the largest
            # expected gain V(s_t) from further fixations.
            score = value.masked_fill(~want, float("-inf"))
            keep = torch.topk(score, k=max(remaining, 0)).indices if remaining > 0 else score.new_zeros(0).long()
            want = torch.zeros_like(want)
            want[keep] = True
        if not bool(want.any()):
            break
        idx = want.nonzero().squeeze(1)
        chosen = cell[idx]
        ys, xs = cells_to_yx(chosen.cpu().numpy())
        crops = batch.fixate(idx.cpu().numpy(), ys, xs)
        patches = torch.from_numpy(np.array(crops, dtype=np.float32)).unsqueeze(1).to(device)
        model.observe(st, idx, chosen, patches)
        used += int(idx.numel())
        active = want
    batch.predict(st["logits"].argmax(dim=-1).cpu().numpy())


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, device)
    config = json.loads(open(args.stop_config).read()) if args.stop_config else {}
    gen = torch.Generator().manual_seed(args.seed)
    env = SearchEnvClient()
    for batch in env.batches():
        run_batch(model, batch, args, config, device, gen)


if __name__ == "__main__":
    main()

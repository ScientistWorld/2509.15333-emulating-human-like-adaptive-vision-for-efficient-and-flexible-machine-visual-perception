#!/usr/bin/env python3
"""Solve AdaptiveNN's termination thresholds for a series of fixation budgets.

Paper, Sec. 5.3.1 / Eq. 19: the thresholds {eta_t} are found by maximising task
performance subject to an average-cost budget B, with a genetic algorithm, on
data the model was not evaluated on; a series of B gives a family of thresholds
so the cost can be adjusted online without retraining. Here:

* D = the visible validation pool of data/visual_search.py (seed 7, held out
  from training, the same scenes the trainer selects checkpoints on);
* P = exact-success rate, C = average number of fixations per scene;
* a scene stops before fixation t+1 when V(s_t) <= eta[c, t], with one
  threshold per step t and per task setting c (number of requested digits);
* the GA is seeded with the count-only allotments and fixed-K policies, which
  the threshold family contains, and then refined by coordinate search.

Writes a JSON consumed by method/policy.py (--stop-config).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.visual_search import SearchConfig, VisualSearchDataset, collate_search
from method.policy import COUNTS, load_model

NEG, POS = -1e30, 1e30


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=7, help="Data seed of the validation pool (as in training).")
    p.add_argument("--budgets", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--device", default="cpu")
    p.add_argument("--generations", type=int, default=150)
    p.add_argument("--population", type=int, default=96)
    p.add_argument("--levels", type=int, default=49, help="Quantile levels per threshold (plus never/always stop).")
    p.add_argument("--ga-seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def rollouts(model, loader, device, max_fix: int):
    """Full deterministic rollouts. Returns V (N,T), correct (N,T+1), count index (N,)."""
    values, correct, cidx = [], [], []
    ref = torch.tensor(COUNTS)
    for batch in loader:
        image = batch["image"].to(device)
        mask = batch["target_mask"].to(device)
        cells = batch["digit_cells"].to(device)
        requested = mask > 0.5
        glance = F.interpolate(image, size=(model.glance_size, model.glance_size), mode="bilinear", align_corners=False)
        st = model.begin(glance, mask)
        n = image.shape[0]
        idx = torch.arange(n, device=device)

        def success() -> torch.Tensor:
            pred = st["logits"].argmax(dim=-1)
            return ((pred == cells) | ~requested).all(dim=1)

        v_rows, c_rows = [], [success()]
        for _ in range(max_fix):
            policy_logits, value = model.propose(st)
            cell = policy_logits.argmax(dim=-1)
            v_rows.append(value)
            rows = torch.div(cell, model.grid_size, rounding_mode="floor") * model.patch_size
            cols = (cell % model.grid_size) * model.patch_size
            patches = torch.stack(
                [image[i, :, rows[i] : rows[i] + model.patch_size, cols[i] : cols[i] + model.patch_size] for i in range(n)]
            )
            model.observe(st, idx, cell, patches)
            c_rows.append(success())
        values.append(torch.stack(v_rows, dim=1).cpu())
        correct.append(torch.stack(c_rows, dim=1).cpu())
        counts = mask.sum(dim=1).round().long().cpu()
        cidx.append((counts[:, None] - ref[None, :]).abs().argmin(dim=1))
    return (
        torch.cat(values).numpy().astype(np.float64),
        torch.cat(correct).numpy().astype(np.float64),
        torch.cat(cidx).numpy(),
    )


class Problem:
    def __init__(self, V: np.ndarray, S: np.ndarray, cidx: np.ndarray, levels: int) -> None:
        self.V, self.S, self.cidx = V, S, cidx
        self.N, self.T = V.shape
        self.C = len(COUNTS)
        q = np.linspace(0.0, 1.0, levels)
        # grid[c, t, l]: candidate thresholds; level 0 = never stop, last = always stop.
        self.grid = np.empty((self.C, self.T, levels + 2))
        for c in range(self.C):
            sel = cidx == c
            for t in range(self.T):
                vals = np.quantile(V[sel, t], q) if sel.any() else np.zeros(levels)
                self.grid[c, t] = np.concatenate([[NEG], vals, [POS]])
        self.L = levels + 2
        self.rows = np.arange(self.N)

    def thresholds(self, ind: np.ndarray) -> np.ndarray:
        return np.take_along_axis(self.grid, ind[:, :, None], axis=2)[:, :, 0]

    def evaluate(self, ind: np.ndarray) -> tuple[float, float]:
        eta = self.thresholds(ind)[self.cidx]  # (N, T)
        stop_mask = self.V <= eta
        stop = np.where(stop_mask.any(axis=1), stop_mask.argmax(axis=1), self.T)
        return float(self.S[self.rows, stop].mean()), float(stop.mean())

    def encode_allocation(self, alloc) -> np.ndarray:
        ind = np.zeros((self.C, self.T), dtype=np.int64)
        for c, k in enumerate(alloc):
            ind[c, int(k):] = self.L - 1
        return ind


def fitness(prob: Problem, ind: np.ndarray, budget: float) -> float:
    succ, cost = prob.evaluate(ind)
    return succ - 10.0 * max(0.0, cost - budget)


def best_allocation(prob: Problem, budget: float):
    best = None
    for alloc in itertools.product(range(prob.T + 1), repeat=prob.C):
        ind = prob.encode_allocation(alloc)
        succ, cost = prob.evaluate(ind)
        if cost <= budget + 1e-12 and (best is None or succ > best[1]):
            best = (alloc, succ, cost)
    return best


def solve(prob: Problem, budget: float, args, rng: np.random.Generator):
    seeds = []
    for alloc in itertools.product(range(prob.T + 1), repeat=prob.C):
        ind = prob.encode_allocation(alloc)
        succ, cost = prob.evaluate(ind)
        if cost <= budget:
            seeds.append((succ, ind))
    seeds.sort(key=lambda s: -s[0])
    pop = [ind.copy() for _, ind in seeds[: args.population // 3]]
    while len(pop) < args.population:
        pop.append(rng.integers(0, prob.L, size=(prob.C, prob.T)))
    fit = np.array([fitness(prob, ind, budget) for ind in pop])
    n_elite = max(2, args.population // 12)
    for _ in range(args.generations):
        order = np.argsort(-fit)
        new = [pop[i].copy() for i in order[:n_elite]]
        while len(new) < args.population:
            a, b = (pop[max(rng.choice(len(pop), 3), key=lambda i: fit[i])] for _ in range(2))
            child = np.where(rng.random(a.shape) < 0.5, a, b)
            mut = rng.random(child.shape) < 0.15
            child = np.where(mut, child + rng.integers(-6, 7, size=child.shape), child)
            reset = rng.random(child.shape) < 0.02
            child = np.where(reset, rng.choice([0, prob.L - 1], size=child.shape), child)
            new.append(np.clip(child, 0, prob.L - 1))
        pop = new
        fit = np.array([fitness(prob, ind, budget) for ind in pop])
    best = pop[int(np.argmax(fit))].copy()
    best_fit = fitness(prob, best, budget)
    for _ in range(3):  # coordinate refinement
        improved = False
        for c in range(prob.C):
            for t in range(prob.T):
                for level in range(prob.L):
                    cand = best.copy()
                    cand[c, t] = level
                    f = fitness(prob, cand, budget)
                    if f > best_fit + 1e-12:
                        best, best_fit, improved = cand, f, True
        if not improved:
            break
    return best


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    model = load_model(args.checkpoint, device)
    cfg = SearchConfig(
        image_size=model.image_size, digit_size=28, grid_size=model.grid_size, seed=args.seed
    )
    ds = VisualSearchDataset(split="val", length=args.val_samples, config=cfg)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_search)
    V, S, cidx = rollouts(model, loader, device, model.max_fixations)
    prob = Problem(V, S, cidx, args.levels)
    rng = np.random.default_rng(args.ga_seed)

    out = {
        "checkpoint": args.checkpoint,
        "calibration_data": {"split": "val", "seed": args.seed, "num_scenes": int(prob.N)},
        "counts": list(COUNTS),
        "max_fixations": int(prob.T),
        "val_success_by_fixations": [float(S[:, k].mean()) for k in range(prob.T + 1)],
        "budgets": {},
    }
    print(f"val success after k=0..{prob.T} fixations: " + " ".join(f"{s:.4f}" for s in out["val_success_by_fixations"]))
    for budget in args.budgets:
        target = budget * 0.99
        ind = solve(prob, target, args, rng)
        succ, cost = prob.evaluate(ind)
        alloc, a_succ, a_cost = best_allocation(prob, target)
        k = int(np.floor(budget + 1e-9))
        f_succ, f_cost = prob.evaluate(prob.encode_allocation([min(k, prob.T)] * prob.C))
        out["budgets"][f"{budget:g}"] = {
            "thresholds": prob.thresholds(ind).tolist(),
            "val_success": succ,
            "val_avg_fixations": cost,
            "count_rule": {
                "allocation": {str(c): int(a) for c, a in zip(COUNTS, alloc)},
                "val_success": a_succ,
                "val_avg_fixations": a_cost,
            },
            "fixed": {"fixations": k, "val_success": f_succ, "val_avg_fixations": f_cost},
        }
        print(
            f"budget {budget:g}: value-threshold success={succ:.4f} (avg fix {cost:.3f}) | "
            f"count rule {dict(zip(COUNTS, alloc))} success={a_succ:.4f} (avg {a_cost:.3f}) | "
            f"fixed K={k} success={f_succ:.4f}",
            flush=True,
        )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.output + ".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()

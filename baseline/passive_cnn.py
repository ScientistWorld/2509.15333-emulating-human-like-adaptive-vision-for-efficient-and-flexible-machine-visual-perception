#!/usr/bin/env python3
"""Passive full-image baseline for visual search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.search_metrics import exact_success, target_cell_loss
from data.visual_search import SearchConfig, VisualSearchDataset, collate_search


class PassiveCNN(nn.Module):
    def __init__(self, grid_size: int = 8) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_cells = grid_size * grid_size
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, 256),
            nn.GELU(),
            nn.Linear(256, 10 * self.num_cells),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image).view(image.shape[0], 10, self.num_cells)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/passive_predictions.json")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--train-samples", type=int, default=20000)
    p.add_argument("--val-samples", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--digit-size", type=int, default=28)
    p.add_argument("--grid-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=11)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SearchConfig(image_size=args.image_size, digit_size=args.digit_size, grid_size=args.grid_size, seed=args.seed)
    train_ds = VisualSearchDataset("train", args.train_samples, cfg)
    val_ds = VisualSearchDataset("val", args.val_samples, cfg)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_search)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_search)
    model = PassiveCNN(args.grid_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            image = batch["image"].to(device)
            mask = batch["target_mask"].to(device)
            cells = batch["digit_cells"].to(device)
            logits = model(image)
            loss = target_cell_loss(logits, cells, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        metrics = evaluate(model, val_loader, device)
        print(json.dumps({"epoch": epoch + 1, **metrics}), flush=True)
    records = collect_predictions(model, val_loader, device)
    payload = {
        "method": "passive_cnn",
        "experiment": "visual_search_scaled",
        "split": "val",
        "config": {
            "image_size": args.image_size,
            "digit_size": args.digit_size,
            "grid_size": args.grid_size,
            "seed": args.seed,
            "val_samples": args.val_samples,
        },
        "observation": {
            "glance_size": 0,
            "patch_size": args.image_size,
            "max_fixations": 0,
            "full_image": True,
        },
        "records": records,
    }
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    Path(args.predictions).write_text(json.dumps(payload, indent=2) + "\n")


@torch.no_grad()
def evaluate(model: PassiveCNN, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    successes = []
    by_count: dict[int, list[torch.Tensor]] = {1: [], 2: [], 3: [], 5: []}
    for batch in loader:
        logits = model(batch["image"].to(device))
        success = exact_success(logits, batch["digit_cells"].to(device), batch["target_mask"].to(device)).cpu()
        successes.append(success)
        target_count = batch["target_count"].cpu()
        for count in by_count:
            selected = target_count == count
            if selected.any():
                by_count[count].append(success[selected])
    return {
        "val_success_rate": torch.cat(successes).mean().item(),
        "success_by_targets": {
            str(count): float(torch.cat(values).mean().item()) if values else 0.0
            for count, values in by_count.items()
        },
    }


@torch.no_grad()
def collect_predictions(model: PassiveCNN, loader: DataLoader, device: torch.device) -> list[dict[str, object]]:
    model.eval()
    records = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        pred_cells = logits.argmax(dim=-1).cpu()
        for row in range(pred_cells.shape[0]):
            records.append(
                {
                    "index": int(batch["index"][row].item()),
                    "pred_cells": [int(x) for x in pred_cells[row].tolist()],
                    "fixation_cells": [],
                }
            )
    return records


if __name__ == "__main__":
    main()

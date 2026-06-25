#!/usr/bin/env python3
"""Train AdaptiveNN on the scaled visual-search benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.search_metrics import exact_success, target_cell_loss, target_cell_loss_per_sample
from data.visual_search import SearchConfig, VisualSearchDataset, collate_search
from method.adaptive_model import AdaptiveSearchNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="checkpoints/adaptive_visual_search.pt")
    p.add_argument("--predictions", default="checkpoints/adaptive_predictions.json")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--train-samples", type=int, default=50000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--digit-size", type=int, default=28)
    p.add_argument("--grid-size", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=28)
    p.add_argument("--max-fixations", type=int, default=5)
    p.add_argument("--glance-size", type=int, default=42)
    p.add_argument(
        "--policy-target-weight",
        type=float,
        default=0.0,
        help=(
            "Optional supervised fixation stabilizer. The paper-aligned default is 0, "
            "so policy learning is driven by self-rewarding policy gradients from task loss."
        ),
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--resume", default="", help="Checkpoint to load before eval-only export or continued training.")
    p.add_argument("--eval-only", action="store_true", help="Load --resume and export predictions without training.")
    p.add_argument(
        "--adaptive-stop",
        action="store_true",
        help="During prediction export, stop once the learned post-fixation value falls below --stop-threshold.",
    )
    p.add_argument("--stop-threshold", type=float, default=0.0)
    p.add_argument("--min-fixations", type=int, default=1)
    p.add_argument("--method-name", default="adaptive_nn")
    return p.parse_args()


def make_loader(split: str, length: int, cfg: SearchConfig, batch_size: int, shuffle: bool) -> DataLoader:
    ds = VisualSearchDataset(split=split, length=length, config=cfg)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, collate_fn=collate_search, pin_memory=True)


def clone_state_dict(model: AdaptiveSearchNet) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_model_checkpoint(model: AdaptiveSearchNet, checkpoint_path: str) -> None:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state)


def target_policy_loss(
    policy_logits: list[torch.Tensor],
    sampled_cells: list[torch.Tensor],
    digit_cells: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    losses = []
    visited_targets = torch.zeros_like(target_mask, dtype=torch.bool)
    requested = target_mask > 0.5
    for logits, sampled_cell in zip(policy_logits, sampled_cells):
        valid_digits = requested & (~visited_targets)
        valid_cells = digit_cells.clamp_min(0)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        valid_cell_mask = (
            torch.nn.functional.one_hot(valid_cells, num_classes=logits.shape[1]).bool()
            & valid_digits.unsqueeze(-1)
        ).any(dim=1)
        has_target = valid_cell_mask.any(dim=1)
        target_mass = torch.logsumexp(log_probs.masked_fill(~valid_cell_mask, -1e9), dim=1)
        losses.append(torch.where(has_target, -target_mass, torch.zeros_like(target_mass)).mean())
        visited_targets = visited_targets | ((digit_cells == sampled_cell[:, None]) & requested)
    return torch.stack(losses).mean()


def train() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SearchConfig(image_size=args.image_size, digit_size=args.digit_size, grid_size=args.grid_size, seed=args.seed)
    train_loader = make_loader("train", args.train_samples, cfg, args.batch_size, True)
    val_loader = make_loader("val", args.val_samples, cfg, args.batch_size, False)

    model = AdaptiveSearchNet(
        image_size=args.image_size,
        grid_size=args.grid_size,
        patch_size=args.patch_size,
        max_fixations=args.max_fixations,
        glance_size=args.glance_size,
    ).to(device)
    if args.resume:
        load_model_checkpoint(model, args.resume)
    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval-only requires --resume")
        write_predictions(model, val_loader, device, args)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_state = clone_state_dict(model)
    best_metrics: dict[str, object] | None = None
    best_epoch = 0
    best_success = -1.0
    if args.resume:
        best_metrics = evaluate_model(model, val_loader, device, args)
        best_success = best_metrics["val_success_rate"]
        print(json.dumps({"epoch": 0, "resume": args.resume, **best_metrics}), flush=True)

    for epoch in range(args.epochs):
        model.train()
        totals = {"loss": 0.0, "success": 0.0, "count": 0}
        for batch in train_loader:
            image = batch["image"].to(device)
            mask = batch["target_mask"].to(device)
            cells = batch["digit_cells"].to(device)
            out = model(image, mask, sample=True)
            per_sample_step_losses = torch.stack([target_cell_loss_per_sample(logits, cells, mask) for logits in out["logits_steps"]])
            step_losses = per_sample_step_losses.mean(dim=1)
            rep_loss = per_sample_step_losses.mean()
            reg_loss = target_cell_loss(out["reg_logits"], cells, mask)
            final_logits = out["logits_steps"][-1].detach()
            distill = torch.stack([
                torch.nn.functional.kl_div(
                    torch.nn.functional.log_softmax(logits, dim=-1),
                    torch.nn.functional.softmax(final_logits, dim=-1),
                    reduction="batchmean",
                )
                for logits in out["logits_steps"][:-1]
            ]).mean()

            step_rewards = -per_sample_step_losses.detach() / len(out["logits_steps"])
            differential_rewards = []
            prev_reward = torch.zeros_like(step_rewards[0])
            for reward_t in step_rewards:
                differential_rewards.append(reward_t - prev_reward)
                prev_reward = reward_t
            returns = []
            running = torch.zeros(image.shape[0], device=device)
            for reward in reversed(differential_rewards):
                running = reward + 0.9 * running
                returns.append(running)
            returns = list(reversed(returns))
            returns_tensor = torch.stack(returns)
            returns_tensor = (returns_tensor - returns_tensor.mean()) / returns_tensor.std().clamp_min(1e-6)
            returns = list(returns_tensor.unbind(0))
            policy_loss = torch.stack([
                -(ret - val.detach()) * logp - 0.01 * ent
                for ret, val, logp, ent in zip(returns, out["values"], out["log_probs"], out["entropies"])
            ]).mean()
            value_loss = torch.stack([
                torch.nn.functional.smooth_l1_loss(val, ret)
                for ret, val in zip(returns, out["values"])
            ]).mean()
            if args.policy_target_weight:
                policy_target = target_policy_loss(out["policy_logits_steps"], out["cells"], cells, mask)
            else:
                policy_target = torch.zeros((), device=device)
            loss = (
                rep_loss
                + 2.0 * reg_loss
                + distill
                + 0.2 * policy_loss
                + 0.5 * value_loss
                + args.policy_target_weight * policy_target
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                success = exact_success(out["logits_steps"][-1], cells, mask).sum().item()
            totals["loss"] += float(loss.item()) * image.shape[0]
            totals["success"] += success
            totals["count"] += image.shape[0]
        val_metrics = evaluate_model(model, val_loader, device, args)
        if val_metrics["val_success_rate"] > best_success:
            best_success = val_metrics["val_success_rate"]
            best_epoch = epoch + 1
            best_metrics = val_metrics
            best_state = clone_state_dict(model)
        print(
            json.dumps({
                "epoch": epoch + 1,
                "train_loss": totals["loss"] / totals["count"],
                "train_success": totals["success"] / totals["count"],
                **val_metrics,
            }),
            flush=True,
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    model.to(device)
    torch.save({"model": best_state, "args": vars(args), "best_epoch": best_epoch, "best_metrics": best_metrics}, args.output)
    write_predictions(model, val_loader, device, args)


@torch.no_grad()
def evaluate_model(model: AdaptiveSearchNet, loader: DataLoader, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    model.eval()
    successes = []
    by_count: dict[int, list[torch.Tensor]] = {1: [], 2: [], 3: [], 5: []}
    for batch in loader:
        image = batch["image"].to(device)
        mask = batch["target_mask"].to(device)
        cells = batch["digit_cells"].to(device)
        out = model(image, mask, sample=False)
        success = exact_success(out["logits_steps"][-1], cells, mask).cpu()
        successes.append(success)
        target_count = batch["target_count"].cpu()
        for count in by_count:
            selected = target_count == count
            if selected.any():
                by_count[count].append(success[selected])
    success_rate = torch.cat(successes).mean().item()
    pixel_fraction = (args.glance_size**2 + args.max_fixations * args.patch_size**2) / (args.image_size**2)
    return {
        "val_success_rate": success_rate,
        "success_by_targets": {
            str(count): float(torch.cat(values).mean().item()) if values else 0.0
            for count, values in by_count.items()
        },
        "avg_fixations": float(args.max_fixations),
        "pixel_fraction": float(pixel_fraction),
    }


@torch.no_grad()
def write_predictions(model: AdaptiveSearchNet, loader: DataLoader, device: torch.device, args: argparse.Namespace) -> None:
    model.eval()
    records = []
    for batch in loader:
        image = batch["image"].to(device)
        mask = batch["target_mask"].to(device)
        out = model(image, mask, sample=False)
        logits_by_step = torch.stack(out["logits_steps"], dim=1)
        fixation_cells_all = torch.stack(out["cells"], dim=1).cpu()
        if args.adaptive_stop:
            post_values = torch.stack(out["post_values"], dim=1).cpu()
            stop_steps = torch.full((image.shape[0],), args.max_fixations, dtype=torch.long)
            min_fixations = max(1, min(args.min_fixations, args.max_fixations))
            for step in range(min_fixations - 1, args.max_fixations):
                should_stop = (post_values[:, step] <= args.stop_threshold) & (stop_steps == args.max_fixations)
                stop_steps[should_stop] = step + 1
        else:
            stop_steps = torch.full((image.shape[0],), args.max_fixations, dtype=torch.long)
        for row in range(image.shape[0]):
            step_index = int(stop_steps[row].item()) - 1
            pred_cells = logits_by_step[row, step_index].argmax(dim=0).cpu()
            records.append(
                {
                    "index": int(batch["index"][row].item()),
                    "pred_cells": [int(x) for x in pred_cells.tolist()],
                    "fixation_cells": [int(x) for x in fixation_cells_all[row, : step_index + 1].tolist()],
                }
            )
    payload = {
        "method": args.method_name,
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
            "glance_size": args.glance_size,
            "patch_size": args.patch_size,
            "max_fixations": args.max_fixations,
            "adaptive_stop": bool(args.adaptive_stop),
            "stop_threshold": float(args.stop_threshold),
            "min_fixations": int(args.min_fixations),
            "full_image": False,
        },
        "records": records,
    }
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    Path(args.predictions).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    train()

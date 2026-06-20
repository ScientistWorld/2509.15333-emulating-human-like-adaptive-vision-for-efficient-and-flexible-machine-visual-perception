"""Task losses and metrics for the visual-search benchmark."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def target_cell_loss(logits: torch.Tensor, digit_cells: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    return target_cell_loss_per_sample(logits, digit_cells, target_mask).mean()


def target_cell_loss_per_sample(logits: torch.Tensor, digit_cells: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    safe_cells = digit_cells.clamp_min(0)
    gathered = log_probs.gather(2, safe_cells.unsqueeze(-1)).squeeze(-1)
    nll = -gathered * target_mask
    denom = target_mask.sum(dim=1).clamp_min(1.0)
    return nll.sum(dim=1) / denom


def exact_success(logits: torch.Tensor, digit_cells: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    pred = logits.argmax(dim=-1)
    requested = target_mask > 0.5
    correct = (pred == digit_cells) | (~requested)
    return correct.all(dim=1).float()

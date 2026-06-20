"""AdaptiveNN implementation for the visual-search reproduction."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, hidden, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class AdaptiveSearchNet(nn.Module):
    """Sequential fixation model with policy, value, and recurrent state.

    It implements the paper's computational pieces for visual search: a low-res
    glance, sampled fixations, a perception net for each fixation, recurrent
    state updates, a task head after each step, and a policy/value vision agent.
    """

    def __init__(
        self,
        image_size: int = 224,
        grid_size: int = 8,
        patch_size: int = 28,
        max_fixations: int = 5,
        hidden: int = 128,
        glance_size: int = 42,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.max_fixations = max_fixations
        self.glance_size = glance_size
        self.num_cells = grid_size * grid_size

        self.glance_net = ConvEncoder(1, hidden)
        self.perception_net = ConvEncoder(1, hidden)
        self.prompt = nn.Linear(10, hidden)
        self.state_update = nn.GRUCell(hidden, hidden)
        self.policy = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, self.num_cells))
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1), nn.Softplus())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 10 * self.num_cells))
        self.reg_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 10 * self.num_cells))

    def _crop_cells(self, image: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
        bsz = image.shape[0]
        stride = self.image_size // self.grid_size
        rows = torch.div(cells, self.grid_size, rounding_mode="floor")
        cols = cells % self.grid_size
        centers_y = rows * stride + stride // 2
        centers_x = cols * stride + stride // 2
        half = self.patch_size // 2
        padded = F.pad(image, (half, half, half, half))
        patches = []
        for i in range(bsz):
            top = int(centers_y[i].item())
            left = int(centers_x[i].item())
            patches.append(padded[i : i + 1, :, top : top + self.patch_size, left : left + self.patch_size])
        return torch.cat(patches, dim=0)

    def _logits_from_state(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(state).view(state.shape[0], 10, self.num_cells)

    def forward(self, image: torch.Tensor, target_mask: torch.Tensor, sample: bool = True) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        glance = F.interpolate(image, size=(self.glance_size, self.glance_size), mode="bilinear", align_corners=False)
        state = torch.tanh(self.glance_net(glance) + self.prompt(target_mask))

        logits_steps: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        cells: list[torch.Tensor] = []

        for _ in range(self.max_fixations):
            policy_logits = self.policy(state)
            dist = Categorical(logits=policy_logits)
            cell = dist.sample() if sample else torch.argmax(policy_logits, dim=-1)
            log_probs.append(dist.log_prob(cell))
            entropies.append(dist.entropy())
            values.append(self.value(state).squeeze(-1))
            cells.append(cell)

            patch = self._crop_cells(image, cell)
            local = self.perception_net(patch)
            state = self.state_update(local, state)
            logits_steps.append(self._logits_from_state(state))

        reg_logits = self.reg_head(self.perception_net(glance)).view(image.shape[0], 10, self.num_cells)
        return {
            "logits_steps": logits_steps,
            "log_probs": log_probs,
            "entropies": entropies,
            "values": values,
            "cells": cells,
            "reg_logits": reg_logits,
        }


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

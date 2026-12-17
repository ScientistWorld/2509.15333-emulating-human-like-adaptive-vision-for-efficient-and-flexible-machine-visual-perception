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


class GlanceGridEncoder(nn.Module):
    """Low-resolution spatial encoder that preserves the 8x8 search layout."""

    def __init__(self, hidden: int = 128, grid_size: int = 8) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, hidden, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.net(x)
        return feats.flatten(2).transpose(1, 2)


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

        self.glance_net = GlanceGridEncoder(hidden, grid_size)
        self.perception_net = ConvEncoder(1, hidden)
        self.prompt = nn.Linear(10, hidden)
        self.cell_pos = nn.Embedding(self.num_cells, hidden)
        self.state_update = nn.GRUCell(hidden, hidden)
        self.policy_cell = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 10 * self.num_cells))
        self.cell_digit_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 10))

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
        grid_feats = self.glance_net(glance)
        prompt = self.prompt(target_mask)
        state = torch.tanh(grid_feats.mean(dim=1) + prompt)
        reg_logits = self.cell_digit_head(grid_feats).transpose(1, 2).contiguous()
        evidence_logits = reg_logits.clone()
        visited = torch.zeros(image.shape[0], self.num_cells, dtype=torch.bool, device=image.device)

        logits_steps: list[torch.Tensor] = []
        policy_logits_steps: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        post_values: list[torch.Tensor] = []
        cells: list[torch.Tensor] = []

        for _ in range(self.max_fixations):
            policy_context = torch.tanh(grid_feats + state[:, None, :] + prompt[:, None, :])
            policy_logits = self.policy_cell(policy_context).squeeze(-1)
            policy_logits = policy_logits.masked_fill(visited.clone(), -1e9)
            dist = Categorical(logits=policy_logits)
            cell = dist.sample() if sample else torch.argmax(policy_logits, dim=-1)
            policy_logits_steps.append(policy_logits)
            log_probs.append(dist.log_prob(cell))
            entropies.append(dist.entropy())
            values.append(self.value(state).squeeze(-1))
            cells.append(cell)
            visited = visited.scatter(
                1,
                cell[:, None],
                torch.ones_like(cell[:, None], dtype=torch.bool, device=image.device),
            )

            patch = self._crop_cells(image, cell)
            local = self.perception_net(patch)
            local_with_pos = local + self.cell_pos(cell)
            state = self.state_update(local_with_pos, state)
            local_digit_logits = self.cell_digit_head(local)
            evidence_logits = evidence_logits.clone()
            evidence_logits.scatter_(2, cell[:, None, None].expand(-1, 10, 1), local_digit_logits.unsqueeze(-1))
            logits_steps.append(evidence_logits + 0.1 * self._logits_from_state(state))
            post_values.append(self.value(state).squeeze(-1))

        return {
            "logits_steps": logits_steps,
            "policy_logits_steps": policy_logits_steps,
            "log_probs": log_probs,
            "entropies": entropies,
            "values": values,
            "post_values": post_values,
            "cells": cells,
            "reg_logits": reg_logits,
        }

    # ------------------------------------------------------------------
    # Step-wise inference. Same computation as forward(sample=False), but the
    # fixation crops come from outside (the evaluation environment), and each
    # scene can stop on its own. All operations are per-sample, so running a
    # step on a subset of scenes gives the same result as on the full batch.
    # ------------------------------------------------------------------

    @torch.no_grad()
    def begin(self, glance: torch.Tensor, target_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Initial internal state s_0 from the coarse glance (B,1,42,42) and the task prompt."""
        grid_feats = self.glance_net(glance)
        prompt = self.prompt(target_mask)
        state = torch.tanh(grid_feats.mean(dim=1) + prompt)
        reg_logits = self.cell_digit_head(grid_feats).transpose(1, 2).contiguous()
        return {
            "grid_feats": grid_feats,
            "prompt": prompt,
            "state": state,
            "evidence": reg_logits.clone(),
            "logits": reg_logits.clone(),  # answer if the scene stops before any fixation
            "visited": torch.zeros(glance.shape[0], self.num_cells, dtype=torch.bool, device=glance.device),
        }

    @torch.no_grad()
    def propose(self, st: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy logits over unvisited cells and the value V(s_t) for every scene."""
        policy_context = torch.tanh(st["grid_feats"] + st["state"][:, None, :] + st["prompt"][:, None, :])
        policy_logits = self.policy_cell(policy_context).squeeze(-1).masked_fill(st["visited"], -1e9)
        value = self.value(st["state"]).squeeze(-1)
        return policy_logits, value

    @torch.no_grad()
    def observe(self, st: dict[str, torch.Tensor], idx: torch.Tensor, cells: torch.Tensor, patches: torch.Tensor) -> None:
        """Update scenes `idx` with fixation crops `patches` (n,1,28,28) taken at grid `cells`."""
        local = self.perception_net(patches)
        state = self.state_update(local + self.cell_pos(cells), st["state"][idx])
        evidence = st["evidence"][idx]
        evidence.scatter_(2, cells[:, None, None].expand(-1, 10, 1), self.cell_digit_head(local).unsqueeze(-1))
        st["state"][idx] = state
        st["evidence"][idx] = evidence
        st["logits"][idx] = evidence + 0.1 * self._logits_from_state(state)
        st["visited"][idx, cells] = True

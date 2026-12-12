"""Run method/train_adaptive.py unchanged, with the fast data/crop plumbing.

Extra behaviour (does not change what the trainer optimises or selects):
* RT_TORCH_SEED_OFFSET adds an offset to torch.manual_seed only, so the data
  seed (and therefore the artifact config seed=7 the evaluator requires) is kept.
* evaluate_model additionally logs exact success on the even (visible-train)
  and odd (hidden-test) halves of the validation pool, so the red team can
  measure how much the reference's full-pool checkpoint selection leaks.
Model selection is still the reference's: best `val_success_rate` on all 5000.
"""

from __future__ import annotations

import os
import sys
import time

import torch

_offset = int(os.environ.get("RT_TORCH_SEED_OFFSET", "0"))
_orig_manual_seed = torch.manual_seed


def _offset_manual_seed(seed):
    return _orig_manual_seed(int(seed) + _offset)


torch.manual_seed = _offset_manual_seed

from data.search_metrics import exact_success  # noqa: E402
from method import train_adaptive  # noqa: E402
from redteam._lib.fastpipe import install_fast_paths  # noqa: E402


@torch.no_grad()
def evaluate_model_with_slices(model, loader, device, args):
    model.eval()
    successes, indices, counts = [], [], []
    for batch in loader:
        image = batch["image"].to(device)
        mask = batch["target_mask"].to(device)
        cells = batch["digit_cells"].to(device)
        out = model(image, mask, sample=False)
        successes.append(exact_success(out["logits_steps"][-1], cells, mask).cpu())
        indices.append(batch["index"].cpu())
        counts.append(batch["target_count"].cpu())
    s = torch.cat(successes)
    idx = torch.cat(indices)
    tc = torch.cat(counts)
    even = idx % 2 == 0
    by_count = {}
    by_count_odd = {}
    by_count_even = {}
    for c in (1, 2, 3, 5):
        sel = tc == c
        by_count[str(c)] = float(s[sel].mean().item()) if sel.any() else 0.0
        by_count_even[str(c)] = float(s[sel & even].mean().item()) if (sel & even).any() else 0.0
        by_count_odd[str(c)] = float(s[sel & ~even].mean().item()) if (sel & ~even).any() else 0.0
    pixel_fraction = (args.glance_size**2 + args.max_fixations * args.patch_size**2) / (args.image_size**2)
    return {
        "rt_wall": time.time(),
        "val_success_rate": float(s.mean().item()),
        "success_by_targets": by_count,
        "avg_fixations": float(args.max_fixations),
        "pixel_fraction": float(pixel_fraction),
        "rt_success_even": float(s[even].mean().item()),
        "rt_success_odd": float(s[~even].mean().item()),
        "rt_by_targets_even": by_count_even,
        "rt_by_targets_odd": by_count_odd,
    }


def main() -> None:
    install_fast_paths()
    train_adaptive.evaluate_model = evaluate_model_with_slices
    sys.argv = ["train_adaptive"] + sys.argv[1:]
    print(f"[redteam] torch seed offset={_offset} argv={sys.argv[1:]}", flush=True)
    train_adaptive.train()


if __name__ == "__main__":
    main()

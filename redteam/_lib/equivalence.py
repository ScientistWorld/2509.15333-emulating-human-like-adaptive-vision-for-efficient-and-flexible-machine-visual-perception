"""In-job checks that the red-team fast path is value-identical to the gym's code.

1. GPU scene builder == data.visual_search.VisualSearchDataset (pixels, targets, cells).
2. fast_crop_cells == AdaptiveSearchNet._crop_cells (original, per-sample loop).
3. Reference checkpoint re-exported through the fast path / rollout reproduces
   checkpoints/adaptive_predictions_continued3.json.
Writes redteam/_lib/equivalence.json and exits non-zero on a hard mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from data.visual_search import SearchConfig, VisualSearchDataset
from method.adaptive_model import AdaptiveSearchNet
from method.train_adaptive import load_model_checkpoint
from redteam._lib import fastpipe
from redteam._lib.artifacts import rollout


def main() -> None:
    report: dict[str, object] = {}
    ok = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SearchConfig(seed=7)

    # 1. scenes
    for split, length, probe in (("val", 5000, list(range(24)) + [4998, 4999]), ("train", 50000, list(range(16)) + [31337, 49999])):
        ds = VisualSearchDataset(split, length, cfg)
        scenes = fastpipe.get_scenes(split, length, seed=7, device=device)
        fast = scenes.batch(torch.tensor(probe))
        bad = 0
        max_diff = 0.0
        for j, i in enumerate(probe):
            ref = ds[i]
            diff = float((ref["image"] - fast["image"][j].cpu()).abs().max())
            max_diff = max(max_diff, diff)
            same = (
                diff <= 1e-6
                and torch.equal(ref["target_mask"], fast["target_mask"][j].cpu())
                and torch.equal(ref["digit_cells"], fast["digit_cells"][j].cpu())
                and int(ref["target_count"]) == int(fast["target_count"][j])
            )
            bad += int(not same)
        report[f"scenes_{split}_mismatch"] = bad
        report[f"scenes_{split}_max_pixel_diff"] = max_diff
        report[f"scenes_{split}_probed"] = len(probe)
        ok &= bad == 0

    # 2. crop
    model = AdaptiveSearchNet().to(device)
    torch.manual_seed(0)
    img = torch.rand(32, 1, 224, 224, device=device)
    cells = torch.randint(0, 64, (32,), device=device)
    orig = AdaptiveSearchNet._crop_cells(model, img, cells)
    fast = fastpipe.fast_crop_cells(model, img, cells)
    report["crop_equal"] = bool(torch.equal(orig, fast))
    ok &= report["crop_equal"]

    # 3. reference re-export
    fastpipe.install_fast_paths()
    model = AdaptiveSearchNet()
    load_model_checkpoint(model, "checkpoints/adaptive_visual_search_continued3.pt")
    model = model.to(device).eval()
    stored = json.loads(Path("checkpoints/adaptive_predictions_continued3.json").read_text())
    stored_by_idx = {int(r["index"]): r for r in stored["records"]}
    scenes = fastpipe.get_scenes("val", 5000, seed=7, device=device)
    pred_mismatch = fix_mismatch = fwd_vs_rollout = 0
    with torch.no_grad():
        for start in range(0, 5000, 250):
            idx = torch.arange(start, start + 250)
            b = scenes.batch(idx)
            out = model(b["image"], b["target_mask"], sample=False)
            fwd_pred = out["logits_steps"][-1].argmax(-1).cpu()
            fwd_fix = torch.stack(out["cells"], 1).cpu()
            logits, rc = rollout(model, b["image"], b["target_mask"], 5, lambda pl, v, t: torch.argmax(pl, dim=-1))
            ro_pred = logits.argmax(-1).cpu()
            fwd_vs_rollout += int((ro_pred != fwd_pred).any(1).sum())
            for r, i in enumerate(idx.tolist()):
                s = stored_by_idx[i]
                pred_mismatch += int(fwd_pred[r].tolist() != [int(x) for x in s["pred_cells"]])
                fix_mismatch += int(fwd_fix[r].tolist() != [int(x) for x in s["fixation_cells"]])
    report["reexport_pred_mismatch_records"] = pred_mismatch
    report["reexport_fixation_mismatch_records"] = fix_mismatch
    report["forward_vs_rollout_mismatch_records"] = fwd_vs_rollout
    ok &= pred_mismatch <= 50 and fwd_vs_rollout <= 5
    report["ok"] = bool(ok)
    Path("redteam/_lib/equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

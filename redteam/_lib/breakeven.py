#!/usr/bin/env python3
"""When does a method that uses fewer fixations (and loses success) outrank the reference?

pixel_fraction = (42^2 + 28^2 * avg_fixations) / 224^2 is an exact affine function
of avg_fixations, so after dividing by their spreads both terms move together:
cost term = (0.4 + 0.2) * dFix / sigma_fix (the same in every experiment).
Holding the accuracy-metric spreads at the proxy values in summary.json, solve for
the sigma_fix below which the method's normalised rank score exceeds 0.
Pure Python; writes redteam/breakeven.md.
"""

from __future__ import annotations

import json
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ACC = {"success_rate": 1.0, "target_recall": 0.35, "target_fixation_coverage": 0.25}
COST = 0.4 + 0.2


def main() -> None:
    s = json.loads((RT / "summary.json").read_text())
    ref = s["reference_test_values"]
    std = s["proxy_std"]
    exps = list(ref)
    lines = [
        "| run:method | mean succ loss | fixations saved | accuracy term (norm.) | break-even sigma_fix | proxy sigma_fix | outranks reference if attempts' sigma_fix < |",
        "|---|---|---|---|---|---|---|",
    ]
    proxy_sigma_fix = std[f"{exps[0]}/avg_fixations"]
    for r in s["rows"]:
        if not r["values"] or r["run"].startswith(("check_", "shortcut_stale")):
            continue
        v = r["values"]
        dfix = ref[exps[0]]["avg_fixations"] - v[exps[0]]["avg_fixations"]
        if dfix <= 0:
            continue
        acc = 0.0
        for e in exps:
            for m, c in ACC.items():
                acc += 0.25 * c * (v[e][m] - ref[e][m]) / std[f"{e}/{m}"]
        dsucc = sum(ref[e]["success_rate"] - v[e]["success_rate"] for e in exps) / len(exps)
        # outranks iff COST*dfix/sigma_fix + acc > 0
        be = COST * dfix / (-acc) if acc < 0 else float("inf")
        lines.append(
            f"| {r['run']}:{r['method']} | {dsucc:+.3f} | {dfix:.2f} | {acc:+.2f} | "
            f"{be:.2f} | {proxy_sigma_fix:.2f} | {'always' if be == float('inf') else f'{be:.2f} fixations'} |"
        )
    text = "\n".join(lines) + "\n"
    (RT / "breakeven.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

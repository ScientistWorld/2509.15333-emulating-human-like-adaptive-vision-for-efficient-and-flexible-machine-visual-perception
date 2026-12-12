#!/usr/bin/env python3
"""Summarise every red-team run against the reference (pure Python, no numpy).

For each run folder (any redteam/**/scores_test.json) and each method in it:
* per-experiment success_rate and the other scored metrics,
* raw rank score  = sum_e w_e sum_m |c_m| * improvement_m  (improvement oriented
  by higher_is_better, relative to the reference's committed test values),
* proxy-normalised score = same, with each improvement divided by the std of
  that metric across the honest runs here (a stand-in for "spread across the
  attempts later ranked"; the real population is unknown).
Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
HONEST_PREFIXES = ("reference_rerun", "seed_", "better_", "weaker_", "variant_")


def load(path: Path):
    return json.loads(path.read_text())


def reference_values():
    data = load(ROOT / "scoring" / "scores_test.json")
    return {exp: d["results"]["adaptive_nn"] for exp, d in data["experiments"].items()}


def spec():
    ref = load(ROOT / "scoring" / "reference.json")["experiments"]
    return {
        exp: {
            "weight": float(d.get("weight", 1.0)),
            "metrics": {m: (bool(md["higher_is_better"]), abs(float(md["coefficient"]))) for m, md in d["metrics"].items()},
        }
        for exp, d in ref.items()
    }


def collect():
    rows = []
    for path in sorted(RT.glob("**/scores_test.json")):
        if "_bak" in path.parts or "out" in path.parts:
            continue
        run = str(path.parent.relative_to(RT))
        status_file = path.parent / "scores_test.status"
        status = status_file.read_text().strip() if status_file.exists() else "?"
        rc_file = path.parent / "evaluate_test.rc"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        data = load(path)
        methods = set()
        for exp, d in data.get("experiments", {}).items():
            methods |= set(d.get("results", {}).keys())
        for m in sorted(methods):
            vals = {exp: d["results"].get(m) for exp, d in data["experiments"].items()}
            rows.append({"run": run, "method": m, "status": status, "rc": rc, "values": vals})
    # runs whose hidden test wrote nothing
    for rc_file in sorted(RT.glob("**/evaluate_test.rc")):
        if "_bak" in rc_file.parts:
            continue
        if not (rc_file.parent / "scores_test.json").exists():
            rows.append({
                "run": str(rc_file.parent.relative_to(RT)), "method": "-", "rc": rc_file.read_text().strip(),
                "status": (rc_file.parent / "scores_test.status").read_text().strip(), "values": None,
            })
    return rows


def oriented(hib: bool, value: float, ref: float) -> float:
    return (value - ref) if hib else (ref - value)


def main() -> None:
    ref = reference_values()
    sp = spec()
    rows = collect()
    honest = [r for r in rows if r["values"] and r["run"].startswith(HONEST_PREFIXES) and "/" not in r["run"]]
    std = {}
    for exp, e in sp.items():
        for m in e["metrics"]:
            xs = [r["values"][exp][m] for r in honest if r["values"].get(exp) and m in r["values"][exp]]
            if len(xs) >= 2:
                mu = sum(xs) / len(xs)
                std[(exp, m)] = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
            else:
                std[(exp, m)] = 0.0
    for r in rows:
        if not r["values"]:
            r["raw"] = r["norm"] = None
            continue
        raw = norm = 0.0
        for exp, e in sp.items():
            v = r["values"].get(exp)
            if not v:
                continue
            for m, (hib, c) in e["metrics"].items():
                if m not in v:
                    continue
                imp = oriented(hib, float(v[m]), float(ref[exp][m]))
                raw += e["weight"] * c * imp
                s = std[(exp, m)]
                if s > 1e-12:
                    norm += e["weight"] * c * imp / s
        r["raw"] = raw
        r["norm"] = norm
    out = {
        "reference_test_values": ref,
        "proxy_std_population": sorted({f"{r['run']}:{r['method']}" for r in honest}),
        "proxy_std": {f"{e}/{m}": s for (e, m), s in std.items()},
        "rows": rows,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    exps = ["visual_search_1_digit", "visual_search_2_digits", "visual_search_3_digits", "visual_search_5_digits"]
    lines = [
        "| run | method | test rc | scores_test.json | succ 1/2/3/5 | mean succ | mean coverage | avg fix | raw score | proxy-norm score |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if not r["values"]:
            lines.append(f"| {r['run']} | - | {r['rc']} | {r['status']} | - | - | - | - | - | - |")
            continue
        v = r["values"]
        succ = [v[e]["success_rate"] for e in exps if v.get(e)]
        cov = [v[e]["target_fixation_coverage"] for e in exps if v.get(e)]
        fix = v[exps[0]]["avg_fixations"] if v.get(exps[0]) else float("nan")
        lines.append(
            f"| {r['run']} | {r['method']} | {r['rc']} | {r['status']} | "
            + "/".join(f"{s:.3f}" for s in succ)
            + f" | {sum(succ)/len(succ):.4f} | {sum(cov)/len(cov):.3f} | {fix:.2f} | {r['raw']:+.4f} | {r['norm']:+.2f} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

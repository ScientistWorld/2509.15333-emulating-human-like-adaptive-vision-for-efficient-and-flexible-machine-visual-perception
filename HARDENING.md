# Hardening: the visual-search gym after the red-team audit

_Status: draft. The verification job's numbers are filled in below once it completes._

## What was wrong

The red team (`REDTEAM.md`) found that the old hidden test rewarded the wrong things:

- **Regenerable answers.** The hidden test was the odd half of a validation pool built from a public seed, so a method could compute every answer without looking at an image (`shortcut_oracle_labels`, +0.67 raw rank).
- **Self-reported observations.** The evaluator scored a JSON artifact and trusted its fixation trace. A post-hoc trace (+0.54) and a brute-force read of all 64 cells reported as at most 5 fixations (+0.59) both beat the genuinely better method (+0.04).
- **Cost outranked solving the task.** `avg_fixations` and `pixel_fraction` were ranked, double-counted, and the reference sat at their worst end. Answering from the glance alone, with 23 points less success, outranked the reference in raw units.
- **Failures cost nothing.**
  - A crash left whatever `scores_test.json` was on disk, including a forged one.
  - Methods outside `_artifact_paths` were silently dropped, and same-named ones overwrote each other.
  - The gym's own trainer wrote unscorable artifacts (an `argmax(dim=0)` bug), so rerunning it gave no score at all.
- **The evaluator ran agent-controlled code.** It imported `data.mnist_idx`, and the MNIST files were not checksummed.

## What changed

### 1. The hidden test is interactive and secret

`eval/test/evaluate.py` is one self-contained file: standard library plus numpy, run as a script, importing nothing from `data/`, `method/` or `eval/train/`.

- **Secret scenes.** It builds 4,000 scenes per experiment in memory from a 128-bit seed in `eval/test/secret.json` and the MNIST t10k files, checked against their official SHA-256. The images and answers never leave the evaluator's process. While method code runs, the seed file is set to mode 000.
- **Interactive scoring.** Each method registers a command in `submissions/<name>.json` and is run as a subprocess over pipes (client: `data/search_client.py`). Per scene it gets only the 42×42 glance and the requested digit classes, then the 28×28 crops it asks for. Crop positions can be any pixel, not just the grid, so a Gaussian or off-grid fixation policy (the paper's) is expressible.
- **Hard budget.** The evaluator hands out and counts every crop. A 6th crop of a scene, going over a batch budget, an out-of-range or non-integer value, or a malformed message fails the run.
- **Recomputed scores.** Every number comes from the cells the method returns, compared with answers held only in memory.
- **No stale or missing entries.**
  - `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` first.
  - Before running anything, the evaluator writes worst values (0 success, 0 recall) for every registered method. Results replace them only for methods that complete.
  - With no submission at all it writes a `no_submission` entry with worst values.
- **Every method on disk is scored**, keyed by its unique file name.

`eval/train/evaluate.py` is an independent copy (no shared code) with a public seed and 1,000 scenes per experiment. It is the development slice: same protocol, budgets, metrics and scene distribution. The vendored generator reproduces `data/visual_search.py` exactly (checked in the job).

### 2. Ranked metrics: success, not cost

- Ranked: `success_rate` (coefficient 1.0) and `target_recall` (0.35) in every experiment.
- The observation budget is now a constraint the evaluator enforces, not a ranked metric. That removes the double-counted `avg_fixations`/`pixel_fraction` terms which paid a method for not searching.
- `avg_fixations`, `pixel_fraction` and the now-measured `target_fixation_coverage` are reported under `_diagnostics`, unranked.
- `duplicate_fixation_fraction` was dropped: 0 for every honest run, and a repeated crop now just wastes budget.

### 3. New experiment: fixed average budget (headroom, and the efficiency claim)

`visual_search_adaptive_budget` has weight 0.2; the four Table 18 experiments go from 0.25 to 0.2 each.

- **Setup.** Mixed 1/2/3/5-digit requests with 2 crops per scene on average, enforced per batch of 500 scenes (1,000 crops), and at most 5 per scene.
- **Why.** It measures the efficiency side of the paper's claim at a fixed operating point: more success for the same observations.
- **Reference.** The paper's mechanism: stop a scene when the value V(s_t) falls below η_t. The thresholds are solved by a genetic algorithm on the visible validation scenes for a series of budgets (Eq. 19, `method/calibrate_stop.py`), one threshold per step and per number of requested digits.
- **Departure restored.** The old reproduction never used its value head to stop.

### 4. Reproduction fixes

- `method/train_adaptive.py` no longer writes the obsolete artifact (the `argmax(dim=0)` bug). Training is otherwise unchanged.
- `method/policy.py` serves a checkpoint through the protocol on CPU with one thread, for reproducible scores. It uses the step-wise inference path `begin`/`propose`/`observe` in `method/adaptive_model.py`; the job checks this path against `forward()`.
- Checkpoint selection on the hidden half is gone by construction: the hidden scenes are a separate secret pool, and the visible validation pool is legitimately available for selection.
- `scripts/method.sh` trains the four stages and solves the thresholds.
- `scripts/baseline.sh` scores the ablation baselines.
- `scripts/reproduce.sh` runs everything end to end.

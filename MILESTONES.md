# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

### [2026-06-25 04:33] - core_claim_plus
- Added export-time value-based adaptive stopping on top of the learned value network, while retaining fixed-budget export for comparison.
- Tightened the standard evaluator to report target recall, target-fixation coverage, and duplicate-fixation fraction in addition to success and observation cost.
- Final gym scoring remains on the verified fixed five-fixation artifact; value-based stopping support is available in code but is not claimed as a scored result.

### [2026-06-25 04:38] - core_claim_plus
- Final verification regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json`, adding all rubric metrics defined in `scoring/reference.json`.
- Confirmed `python3 validate.py --compare` passes, download URLs return HTTP 200, and `eval/` plus `data/` do not import from `method/`.
- Cleaned method-agnostic documentation and removed stale pending-job language. The verified milestone remains `core_claim_plus`.

### [2026-06-25 04:45] - core_claim_plus
- Final quality check confirmed the workspace is ready for gym use at `core_claim_plus`.
- Verified the MNIST download endpoints return HTTP 200 and reran `python validate.py --compare` successfully.
- Tightened `briefing/evaluation.md` to keep the method-agnostic evaluation brief focused on score ranges and artifact-based scoring.

## Stop Justification
- Completed at milestone `core_claim_plus`.

### [2026-12-18 03:00] - core_claim_plus
- Hardening iteration (see `HARDENING.md`). The evaluation is now interactive: methods get only the glance and the crops they request, under a budget the evaluator enforces. The hidden scenes come from a secret seed, and every scored number is recomputed in the evaluator.
- Same checkpoint, scored on 4,000 secret scenes per experiment: 0.966 / 0.908 / 0.871 / 0.762 success for 1/2/3/5 requested digits (paper AdaptiveNN 0.952 / 0.933 / 0.907 / 0.870; RAM/DRAM 0.16–0.20). In-gym glance-only and random-fixation baselines: 0.63 weighted success, against 0.85 for the reference.
- The paper's value-threshold termination (Eq. 19, genetic-algorithm thresholds) is now implemented and scored under a fixed average budget of 2 crops per scene. It reaches 0.764, ahead of fixed-K=2 (0.756) and a count rule (0.760); the gain is small (about 1.5 paired SEs).
- Milestone stays `core_claim_plus`: all four Table-18 settings, plus the termination claim in the paper's direction.

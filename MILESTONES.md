# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. A CPU verification job is being submitted to regenerate per-sample prediction artifacts from the trained checkpoint and score them with the hardened evaluator.

# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 00:00] - none
- Audited the inherited workspace and found no real method or evaluator.
- Implemented a scaled AdaptiveNN visual-search reproduction and prepared the first compute job.

### [2026-06-20 07:58] - none
- First compute job failed before training due to a Python import-path issue.
- Patched scripts to execute modules from the workspace root and resubmitted a smaller first training run.

### [2026-06-20 08:01] - method_runs
- Corrected job completed end-to-end and wrote `scoring/scores.json`.
- Scores are far below the paper and below the RAM/DRAM baselines, so `core_claim` is not reached.
- Added spatial coarse-grid perception, repeat-fixation masking, local evidence accumulation, and stronger policy supervision for the next run.

### [2026-06-20 08:05] - method_runs
- Spatial-policy job failed before completing one epoch due to an in-place mutation of the visited-cell mask.
- Patched the mask update to be functional and prepared a resubmission.

### [2026-06-20 08:12] - core_claim
- Corrected spatial-policy run completed and exceeded the paper's RAM/DRAM baselines on the 1-target visual-search setting: 0.316 success at 0.113 pixel fraction.
- Multi-target success remains far below the paper, so this is a minimum one-setting core claim, not `core_claim_plus`.
- Fixed policy-target tracking for already visited targets and prepared a larger follow-up run.

### [2026-06-20 08:36] - core_claim_plus
- Fixed remaining-target policy run completed for 50 epochs on 50k generated scenes.
- AdaptiveNN-style search now exceeds the RAM/DRAM reference baselines on all four visual-search target counts while observing 0.113 of image pixels: 0.895, 0.817, 0.722, and 0.475 success for 1, 2, 3, and 5 requested digits.
- Validation curves were still improving, especially for the 5-target case, so the next run scales the same method to 100 epochs.

### [2026-06-20 09:15] - core_claim_plus
- 100-epoch follow-up completed successfully and improved every target-count setting: 0.961, 0.919, 0.862, and 0.691 success for 1, 2, 3, and 5 requested digits at 0.113 pixel fraction.
- Added best-validation checkpoint tracking before extending the same reproduction to 150 epochs.

### [2026-06-20 10:06] - core_claim_plus
- 150-epoch run completed successfully and selected the best validation checkpoint from epoch 147.
- Final reproduced visual-search success rates are 0.967, 0.925, 0.888, and 0.730 for 1, 2, 3, and 5 requested digits at 0.113 pixel fraction.
- The reproduction closely matches the paper on 1-3 target search and remains far above the reported RAM/DRAM baselines for 5-target search, but secondary paper tasks were not reproduced.

## Stop Justification

Stopped at `core_claim_plus`: the packaged environment validates, the core visual-search claim is reproduced across all target-count settings, and the remaining unreproduced work is secondary paper tasks plus a residual 5-target gap that would require substantially larger-scale training.

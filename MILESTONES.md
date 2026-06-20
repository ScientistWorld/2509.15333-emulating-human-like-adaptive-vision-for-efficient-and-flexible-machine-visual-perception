# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification

Not stopped.

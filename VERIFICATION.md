# Verification Report

## Initial Assessment
The workspace already contained a functioning narrowed visual-search reproduction at `core_claim_plus`. The method implementation, saved artifacts, and evaluator supported the core claim: the reproduced active visual-search system beats the paper's RAM/DRAM baselines across 1, 2, 3, and 5 requested-digit settings while reporting the fixed observation budget.

## Issues Found
- **Minor**: `scoring/scores.json` had only success, pixel fraction, and average-fixation values even though `scoring/reference.json` defined additional nonzero metrics (`target_recall`, `target_fixation_coverage`, and `duplicate_fixation_fraction`).
- **Minor**: Problem-facing documentation contained some method-specific phrasing in `briefing/evaluation.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `data/__init__.py`.
- **Minor**: `scripts/run.sh`, `PROGRESS.md`, and `MILESTONES.md` still described a pending value-threshold sweep that had not been verified.

## Fixes Applied
- Regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json` with the standard evaluator, adding all rubric metrics for every scored experiment.
- Reworded method-agnostic and method-safe documentation to describe the visual-search problem, observation budget, and allowed research direction without leaking architecture or training details.
- Replaced `scripts/run.sh` with a fixed-artifact verification/evaluation entry point and updated progress records to make clear that final scores use the verified fixed five-fixation artifact.
- Verified all MNIST URLs in `scripts/download.sh` return HTTP 200, removed Python cache directories, and confirmed no committed code references `shared/`.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced visual-search slice. Improve-mode agents can build from the existing method and scored artifact. From-scratch agents can use the method-agnostic problem, data, and evaluation path without importing `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: The gym covers the paper's visual-search claim at reduced scale, not the paper's broader ImageNet/OOD/segmentation results.

# Evaluation Targets

Every target is scored by `bash scripts/evaluate_train.sh` (visible scenes) and by the hidden test (`scripts/evaluate_test.sh`, unseen scenes) for each method registered in `submissions/<name>.json`. Ranked metrics: `success_rate` (coefficient 1.0) and `target_recall` (0.35), both higher-is-better. Each experiment has weight 0.2.

## Primary: visual_search_1_digit
Exact localization of one requested digit class, at most 5 high-resolution crops per scene.
- **Metric**: `success_rate`; supporting `target_recall`
- **Constraint (enforced, not ranked)**: one 42x42 glance plus at most five 28x28 crops per scene (pixel fraction at most 0.1125). Exceeding it fails the run.
- **Paper**: AdaptiveNN 0.952, DRAM 0.203, RAM 0.164

## Primary: visual_search_2_digits
Exact localization of two requested digit classes under the same budget.
- **Metric**: `success_rate`; supporting `target_recall`
- **Constraint (enforced)**: as above
- **Paper**: AdaptiveNN 0.933, DRAM 0.196

## Primary: visual_search_3_digits
Exact localization of three requested digit classes under the same budget.
- **Metric**: `success_rate`; supporting `target_recall`
- **Constraint (enforced)**: as above
- **Paper**: AdaptiveNN 0.907, DRAM 0.191

## Primary: visual_search_5_digits
Exact localization of five requested digit classes under the same budget.
- **Metric**: `success_rate`; supporting `target_recall`
- **Constraint (enforced)**: as above
- **Paper**: AdaptiveNN 0.870, DRAM 0.189

## Secondary: visual_search_adaptive_budget
Mixed 1/2/3/5-digit requests with an average of 2 crops per scene (1,000 per batch of 500 scenes, at most 5 per scene). This tests the paper's adaptive-termination claim at a fixed operating point.
- **Metric**: `success_rate`; supporting `target_recall`
- **Constraint (enforced)**: average 2 crops per scene per batch (pixel fraction at most 0.066). Exceeding it fails the run.
- **Paper**: no number (the paper shows adaptive termination for this task qualitatively). The reference value is this gym's reference run.

Diagnostics reported in the score files but not ranked: `avg_fixations`, `pixel_fraction` and `target_fixation_coverage` (under `_diagnostics`), and per-method failures (under `_status`).

The reference method is `submissions/adaptive_nn.json`. Its files are produced by `bash scripts/method.sh`.

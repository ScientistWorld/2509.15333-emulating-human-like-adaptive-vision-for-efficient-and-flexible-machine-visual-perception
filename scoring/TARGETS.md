# Evaluation Targets

## Primary: visual_search_1_digit
Tests exact localization when a scene contains one requested digit class.
- **Metric**: `success_rate` (higher is better)
- **Supporting metrics**: `target_recall` and `target_fixation_coverage` (higher is better)
- **Constraint metrics**: `pixel_fraction`, `avg_fixations`, and `duplicate_fixation_fraction` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts <prediction_artifact.json>`

## Primary: visual_search_2_digits
Tests exact localization when a scene contains two requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Supporting metrics**: `target_recall` and `target_fixation_coverage` (higher is better)
- **Constraint metrics**: `pixel_fraction`, `avg_fixations`, and `duplicate_fixation_fraction` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts <prediction_artifact.json>`

## Primary: visual_search_3_digits
Tests exact localization when a scene contains three requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Supporting metrics**: `target_recall` and `target_fixation_coverage` (higher is better)
- **Constraint metrics**: `pixel_fraction`, `avg_fixations`, and `duplicate_fixation_fraction` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts <prediction_artifact.json>`

## Primary: visual_search_5_digits
Tests exact localization when a scene contains five requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Supporting metrics**: `target_recall` and `target_fixation_coverage` (higher is better)
- **Constraint metrics**: `pixel_fraction`, `avg_fixations`, and `duplicate_fixation_fraction` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts <prediction_artifact.json>`

The reproduced fixed-budget artifact is `checkpoints/adaptive_predictions_continued3.json` after running `scripts/reproduce.sh`.

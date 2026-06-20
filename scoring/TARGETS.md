# Evaluation Targets

## Primary: visual_search_1_digit
Tests exact localization when a scene contains one requested digit class.
- **Metric**: `success_rate` (higher is better)
- **Constraint metrics**: `pixel_fraction` and `avg_fixations` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json`

## Primary: visual_search_2_digits
Tests exact localization when a scene contains two requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Constraint metrics**: `pixel_fraction` and `avg_fixations` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json`

## Primary: visual_search_3_digits
Tests exact localization when a scene contains three requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Constraint metrics**: `pixel_fraction` and `avg_fixations` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json`

## Primary: visual_search_5_digits
Tests exact localization when a scene contains five requested digit classes.
- **Metric**: `success_rate` (higher is better)
- **Constraint metrics**: `pixel_fraction` and `avg_fixations` (lower is better)
- **Run**: `bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json`

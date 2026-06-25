# Evaluation

## Metrics

`success_rate` is the fraction of validation scenes where every requested digit is localized in the correct grid cell. One missing target or extra/wrong location makes the sample unsuccessful.

`pixel_fraction` is the high-resolution and low-resolution observed pixel budget divided by full image pixels. Lower is better.

`avg_fixations` is the average number of high-resolution local observations used per image. Lower is better when success is preserved.

## Baselines and Targets

The paper reports prior visual-search baselines around 16-20% success and a proposed active visual-search system around 87-95% success, depending on the number of requested digits. The reference values are recorded in `scoring/reference.json`.

## Evaluation Protocol

Run `scripts/evaluate.sh` after a method writes a prediction artifact in the expected JSON format. The evaluator reads artifacts only; it does not train a model or import from `method/`. Experiments are split by target count: 1, 2, 3, and 5 requested digits.

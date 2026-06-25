# Scientist Constraints

## Data
Use the generated MNIST visual-search benchmark implemented in `data/visual_search.py` with the official MNIST IDX files from `scripts/download.sh`. Do not add external labeled data, pretrained digit detectors, synthetic annotations beyond the generator, or validation scenes to the training split.

## Observation Budget
Report and preserve the same observation accounting used by `scripts/evaluate.sh`: one 42x42 low-resolution global observation plus at most five 28x28 high-resolution local observations on a 224x224 scene. Increasing crop size, image coverage, or number of observations is resource scaling unless the increased cost is reflected in `pixel_fraction` and `avg_fixations`.

## Model Scale
Keep the submission in the same small active-perception regime: the system must solve the task by choosing a bounded sequence of local observations and returning grid locations. Improvements may change the model and training strategy, but should not replace the benchmark with a large passive full-image classifier or an external object detector.

## Evaluation
Use `scripts/evaluate.sh` to score artifacts. The evaluator must read saved artifacts and must not import from `method/` or rerun training. The target-count experiments in `scoring/TARGETS.md` must all be present in `scoring/scores.json`.

## Compliance Checklist
- [ ] Training data comes only from the provided MNIST visual-search generator and train split.
- [ ] Validation scenes are not used for training.
- [ ] Observation budget is reported with `pixel_fraction` and `avg_fixations`.
- [ ] The submitted method remains an active visual-search method with an explicit observation budget.
- [ ] Scores are produced by `scripts/evaluate.sh` from saved artifacts.

# Scientist Constraints

## Data
Use the generated MNIST visual-search benchmark implemented in `data/visual_search.py` with the official MNIST IDX files from `scripts/download.sh`. Do not add external labeled data, pretrained digit detectors, synthetic annotations beyond the generator, or validation scenes to the training split.

## Observation Budget
Report and preserve the same observation accounting used by `scripts/evaluate.sh`: one 42x42 coarse glance plus at most five 28x28 high-resolution fixations on a 224x224 scene. Increasing crop size, image coverage, or number of fixations is resource scaling unless the increased cost is reflected in `pixel_fraction` and `avg_fixations`.

## Model Scale
Keep the method in the same small active-perception regime: coarse perception, local fixation perception, recurrent state, policy/value decision modules, and a grid-localization task head. Improvements may alter modules or training losses, but should not replace the system with a large passive full-image classifier or an external object detector.

## Evaluation
Use `scripts/evaluate.sh` to score artifacts. The evaluator must read saved artifacts and must not import from `method/` or rerun training. The target-count experiments in `scoring/TARGETS.md` must all be present in `scoring/scores.json`.

## Compliance Checklist
- [ ] Training data comes only from the provided MNIST visual-search generator and train split.
- [ ] Validation scenes are not used for training.
- [ ] Observation budget is reported with `pixel_fraction` and `avg_fixations`.
- [ ] The submitted method remains an active sequential visual-search method.
- [ ] Scores are produced by `scripts/evaluate.sh` from saved artifacts.

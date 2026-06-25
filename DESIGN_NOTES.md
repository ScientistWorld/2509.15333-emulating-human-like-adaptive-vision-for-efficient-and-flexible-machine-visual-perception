# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed both slice evaluators read saved prediction artifacts and do not import from `method/`.
- Confirmed the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed neither wrapper hardcodes a single method name; artifacts are discovered from `checkpoints/*predictions*.json` or passed explicitly.
- Grepped for train/test cross-imports and forbidden paper-agreement metric names in the split evaluators and train/test scripts.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test wrapper scripts.

## Changed

- Relaxed fixation validation in both slices from exactly five high-resolution fixations to at most five fixations. This makes `avg_fixations` and `pixel_fraction` meaningful anti-shortcut constraints instead of constants for every valid artifact.
- Added `target_fixation_coverage` to both slices. It rewards artifacts whose submitted fixation trace actually visits the requested target cells, making it harder to win by emitting final cell predictions unsupported by active visual search behavior.
- Added `duplicate_fixation_fraction` to both slices. It penalizes degenerate traces that repeatedly report the same fixation location.
- Updated `scoring/reference.json` so every nonzero metric has `higher_is_better`, `coefficient`, and `description`, and added the new fixation-trace metrics to every visual-search target-count experiment.

## Runtime Concerns For Runner Iteration

- The split remains an even/odd partition of a deterministic validation pool. It should catch methods that tune only to the visible train slice, but a malicious method could still reconstruct all validation labels from the public generator and emit oracle predictions for every index. A stronger future design would need a genuinely hidden generated pool or an inference interface that can be run on hidden scenes.
- Existing reproduced artifacts likely use five fixations on every sample, so the newly meaningful `avg_fixations` and `pixel_fraction` constraints may initially match the previous constant values. Future methods can now improve these constraints by using fewer fixations without changing the evaluator.
- `target_fixation_coverage` depends on the recorded `fixation_cells` field matching the method's true observation trace. The runner should watch for artifacts that fabricate plausible traces after prediction; the metric improves anti-shortcut pressure but cannot cryptographically prove provenance.

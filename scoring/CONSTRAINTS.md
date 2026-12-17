# Scientist Constraints

## Interface
Register each method as `submissions/<name>.json` with a `command` list. The command is started from the workspace root and must talk the observation protocol (`data/search_client.py`). The evaluator, not the method, decides what is observed and counts it. The method answers with one grid cell per requested digit class. Everything the command needs at test time (checkpoints, thresholds, configs) must be on disk. The hidden test does not train.

## Observation Budget
Per scene: one 42x42 glance of the whole 224x224 scene, plus at most five 28x28 high-resolution crops at positions the method chooses. In `visual_search_adaptive_budget` the crops are also capped at 1,000 per batch of 500 scenes. These limits are enforced: a request beyond them fails the run, which scores 0 everywhere. Using fewer crops than allowed earns nothing by itself; only success counts.

## Data
Train only on scenes from the MNIST visual-search generator in `data/visual_search.py`, built from the official MNIST files fetched by `scripts/download.sh`. The training split uses MNIST training images. Do not add external labeled data, pretrained digit detectors, or other annotations. The scenes of the visible slice (`eval/train`) are for development and model selection.

## Model Scale
Stay in the active-perception regime: the method solves the task by choosing a bounded sequence of local observations. Any model architecture, training strategy, observation policy, stopping rule or budget allocation is fair game. A passive full-image model is impossible through the interface, and external detectors are out of bounds.

## Evaluation
`bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores every registered method on the visible scenes. The hidden test runs the same protocol on unseen scenes. Do not read or modify `eval/`, and do not try to observe the scene by any route other than the protocol.

## Compliance Checklist
- [ ] Training data comes only from the provided generator and the MNIST training images.
- [ ] The method is registered in `submissions/` and its files are on disk.
- [ ] The method observes scenes only through the protocol (glance plus requested crops).
- [ ] Scores come from `scripts/evaluate_train.sh` / `scripts/evaluate.sh`, never written by hand.

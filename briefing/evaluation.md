# Evaluation

## How a method is evaluated

Evaluation is interactive. A method registers a command in `submissions/<name>.json`:

```json
{"command": ["python", "-m", "my_method.policy", "--checkpoint", "checkpoints/my_model.pt"]}
```

The evaluator starts that command from the workspace root and talks to it over a pipe protocol, implemented for methods in `data/search_client.py`:

```python
from data.search_client import SearchEnvClient

env = SearchEnvClient()
for batch in env.batches():                    # batches of 500 scenes
    batch.glance                               # (B, 42, 42) float32, whole scene downsampled
    batch.target_mask                          # (B, 10) uint8, requested digit classes
    batch.max_fixations_per_scene, batch.fixation_budget, batch.experiment
    crops = batch.fixate(scene_ids, ys, xs)    # (n, 28, 28) high-resolution crops, top-left corner (y, x) in [0, 196]
    batch.predict(pred_cells)                  # (B, 10) ints: cell 0..63 per digit class (row * 8 + col), -1 if absent
```

- The method never receives a full scene. It gets each crop only after asking for it, and may ask for more crops after seeing earlier ones.
- The evaluator counts every crop it hands out. Asking for a 6th crop of a scene, going over the batch budget, or sending malformed output fails the run.
- A failed run, a crash, or a missing trained file scores 0 in every metric of every experiment.
- Only the cells of requested digits are scored.
- stdout and stderr are free for logging.

The evaluator never trains anything and never imports `method/`. Every number is computed by the evaluator from the cells the method returns.

## Experiments

| experiment | requested digits | scenes (train / hidden test) | crop budget |
|---|---|---|---|
| `visual_search_1_digit` | 1 | 1,000 / 4,000 | at most 5 per scene |
| `visual_search_2_digits` | 2 | 1,000 / 4,000 | at most 5 per scene |
| `visual_search_3_digits` | 3 | 1,000 / 4,000 | at most 5 per scene |
| `visual_search_5_digits` | 5 | 1,000 / 4,000 | at most 5 per scene |
| `visual_search_adaptive_budget` | 1, 2, 3 or 5, mixed | 1,000 / 4,000 | 2 per scene on average (1,000 per batch of 500), at most 5 per scene |

Each experiment has weight 0.2.

## Metrics

- `success_rate` (ranked, coefficient 1.0): fraction of scenes where every requested digit is in its correct cell. One wrong or missing target fails the scene.
- `target_recall` (ranked, coefficient 0.35): mean fraction of requested digits placed correctly.

The observation budget is a hard constraint, not a ranked metric: a method cannot observe more than the budget allows. The score files also report, under `_diagnostics`, the average number of crops used, the pixel fraction (glance plus crops over 224²), and the fraction of requested digits a crop covered at least half of. A per-method `_status` records failures.

## Slices

- `bash scripts/evaluate_train.sh` scores every registered method on visible scenes drawn from a public seed and writes `scoring/scores_train.json`.
  - `--methods NAME ...` scores a subset.
  - `--num-scenes N` runs a quick check on N scenes per experiment.
  - `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- The hidden test (`scripts/evaluate_test.sh`, no arguments) runs the same protocol on 4,000 unseen scenes per experiment and scores every method registered in `submissions/`. Its scenes come from the same distribution, and nothing outside the evaluator can regenerate them.
- The trained files a method needs (checkpoints, configs) must be on disk when the hidden test runs. It does not retrain.

## Baselines and targets

Published values for the per-target-count experiments are in `scoring/reference.json`: about 16-20% exact success for earlier sequential-attention models, and 87-95% for the strongest published system. The fixed-budget experiment is not in the publication; its reference value is the gym's own reference run.

The registered reference method (`submissions/adaptive_nn.json`) needs `scripts/method.sh` to have produced its files.

`scripts/baseline.sh` scores ablation baselines of that method on the visible slice:
- glance only;
- random crop positions;
- the same number of crops for every scene;
- crops allotted by the number of requested digits only.

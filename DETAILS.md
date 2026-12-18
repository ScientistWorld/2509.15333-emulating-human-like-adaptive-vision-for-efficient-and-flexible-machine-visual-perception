# Overview

- **Paper ID:** 2509.15333
- **Title:** Emulating Human-like Adaptive Vision for Efficient and Flexible Machine Visual Perception
- **Domain:** Computer Vision / Efficient Active Perception
- **TL;DR:** AdaptiveNN actively selects a small sequence of task-relevant visual fixations, reducing visual computation while preserving accuracy.

## Short Summary

The paper argues that passive full-image processing creates an efficiency bottleneck for modern high-resolution vision. AdaptiveNN addresses this with a coarse-to-fine sequential perception loop: glance, choose a fixation, update state, and stop when enough evidence has been gathered. The reproduction focuses on the paper's visual-search benchmark, where requested digit classes must be localized in cluttered MNIST scenes.

## Key Results

- Visual search success is reported near 87-95% for AdaptiveNN across target counts, versus about 19-20% for DRAM.
- On image classification and real driving scenes, the paper reports large reductions in FLOPs without sacrificing accuracy.
- The model's fixation behavior provides an interpretable record of which regions supported each decision.

---

# Problem Definition

## Research Question

Can a vision system solve demanding visual search tasks in cluttered scenes when it may only look at a small, explicitly budgeted part of each image at high resolution, and spend those looks where they matter?

## Why It Matters

High-resolution perception is expensive when every pixel is processed uniformly. A useful solution keeps task success high while the visual input it consumes is bounded by the evidence the task needs, not by the size of the scene. The same budget should go further when it is spent adaptively: easy scenes need few looks, hard ones more.

## The Task

Each scene is a 224x224 black image holding 6-10 distinct MNIST digits, one per cell of an 8x8 grid of 28x28 cells. The task names 1, 2, 3 or 5 digit classes that are present in the scene; the system must return the grid cell of every requested digit.

The system never receives the full scene. Per scene it gets:

- a 42x42 downsampled view of the whole scene (the glance), and the list of requested digit classes;
- up to 5 high-resolution 28x28 crops at positions it chooses, one request at a time, each answered before the next.

That is at most 11.3% of the scene's pixels. A second setting gives an average of only 2 crops per scene, shared across a batch of 500 scenes (still at most 5 for any one scene).

## Success Criteria

A scene is solved only when every requested digit is placed in its correct cell. The benchmark reports the exact-success rate separately for 1, 2, 3 and 5 requested digits under the 5-crop budget, and for mixed requests under the 2-crops-per-scene average budget. Published systems reach about 87-95% exact success at the 5-crop budget; earlier sequential-attention models reach 16-20%.

---

# Paper's Method

## Key Contribution

AdaptiveNN reformulates visual perception as active, coarse-to-fine sequential decision-making. Instead of processing a whole high-resolution image at once, the model begins with a coarse glance, chooses local visual fixations, updates an internal representation, and decides when further observation is no longer worth the cost.

## Approach

The method combines a perception network for local crops, a recurrent internal visual state, a policy network that selects the next fixation, a value network that estimates the gain from more observation, and a task head used after each step. Training decomposes into representation learning over outputs at different fixation lengths and self-rewarding reinforcement learning for the non-differentiable fixation choices. The paper augments the representation objective with a downsampled-image regularizer and self-distillation from the final step to earlier steps.

## Main Claims

The central claim is that active visual perception can preserve task performance while substantially reducing inference cost. Secondary claims include online cost adjustability through value thresholds, improved interpretability from fixation patterns, and flexibility across tasks including visual search, classification, medical images, and embodied multimodal control.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 50m | **GPU**: 1.8h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Audited the inherited workspace and found no real method or evaluator.
- Implemented a scaled AdaptiveNN visual-search reproduction and prepared the first compute job.

### [2026-06-20 07:58] - none
- First compute job failed before training due to a Python import-path issue.
- Patched scripts to execute modules from the workspace root and resubmitted a smaller first training run.

### [2026-06-20 08:01] - method_runs
- Corrected job completed end-to-end and wrote `scoring/scores.json`.
- Scores are far below the paper and below the RAM/DRAM baselines, so `core_claim` is not reached.
- Added spatial coarse-grid perception, repeat-fixation masking, local evidence accumulation, and stronger policy supervision for the next run.

### [2026-06-20 08:05] - method_runs
- Spatial-policy job failed before completing one epoch due to an in-place mutation of the visited-cell mask.
- Patched the mask update to be functional and prepared a resubmission.

### [2026-06-20 08:12] - core_claim
- Corrected spatial-policy run completed and exceeded the paper's RAM/DRAM baselines on the 1-target visual-search setting: 0.316 success at 0.113 pixel fraction.
- Multi-target success remains far below the paper, so this is a minimum one-setting core claim, not `core_claim_plus`.
- Fixed policy-target tracking for already visited targets and prepared a larger follow-up run.

### [2026-06-20 08:36] - core_claim_plus
- Fixed remaining-target policy run completed for 50 epochs on 50k generated scenes.
- AdaptiveNN-style search now exceeds the RAM/DRAM reference baselines on all four visual-search target counts while observing 0.113 of image pixels: 0.895, 0.817, 0.722, and 0.475 success for 1, 2, 3, and 5 requested digits.
- Validation curves were still improving, especially for the 5-target case, so the next run scales the same method to 100 epochs.

### [2026-06-20 09:15] - core_claim_plus
- 100-epoch follow-up completed successfully and improved every target-count setting: 0.961, 0.919, 0.862, and 0.691 success for 1, 2, 3, and 5 requested digits at 0.113 pixel fraction.
- Added best-validation checkpoint tracking before extending the same reproduction to 150 epochs.

### [2026-06-20 10:06] - core_claim_plus
- 150-epoch run completed successfully and selected the best validation checkpoint from epoch 147.
- Final reproduced visual-search success rates are 0.967, 0.925, 0.888, and 0.730 for 1, 2, 3, and 5 requested digits at 0.113 pixel fraction.
- The reproduction closely matches the paper on 1-3 target search and remains far above the reported RAM/DRAM baselines for 5-target search, but secondary paper tasks were not reproduced.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.8h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 07:59] - none
- Started from a partial/template workspace for paper 2509.15333.
- Identified AdaptiveNN as a sequential active-vision framework with fixations, recurrent state, task loss, and self-rewarding policy-gradient training.

### [2026-06-20 08:37] - method_runs
- Implemented deterministic MNIST visual-search scene generation.
- Added an AdaptiveNN-style model with coarse glance encoding, local fixation crops, recurrent state updates, fixation policy, value head, and per-step task predictions.

### [2026-06-20 10:07] - core_claim_plus
- Trained the scaled visual-search reproduction for 150 epochs on 50k generated scenes and evaluated on 5k scenes.
- Reproduced the core efficiency claim across 1, 2, 3, and 5 requested digit settings: strong exact localization while observing 0.113 of image pixels.
- Results exceed the paper's RAM/DRAM visual-search baselines on all target-count settings and are close to the reported AdaptiveNN result for 1-3 targets.

### [2026-06-20 10:20] - core_claim_plus
- Audited the implementation for reproduction integrity.
- Disabled the optional supervised fixation-policy stabilizer by default and prepared a fresh run driven by self-rewarding policy-gradient training.

### [2026-06-20 10:45] - core_claim
- Continuation audit reset the trusted milestone to `core_claim` pending a fresh post-fix run.
- Replaced hand-shaped target-hit rewards with differential task-loss rewards matching the paper's self-rewarding RL objective.

### [2026-06-20 11:10] - core_claim_plus
- Completed a fresh 150-epoch post-audit run with the supervised fixation stabilizer disabled and task-loss differential rewards as the policy-learning signal.
- Reproduced the visual-search efficiency claim across 1, 2, 3, and 5 requested digit settings: success rates 0.957, 0.888, 0.866, and 0.742 while observing 0.113 of image pixels with 5 fixations.
- The trusted artifact now beats the paper's RAM/DRAM visual-search baselines on all target-count settings and validates the reusable environment through `python validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 18m | **GPU**: 0.9h
- **Jobs**: 13 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 13 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 13 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

### [2026-06-25 04:33] - core_claim_plus
- Added export-time value-based adaptive stopping on top of the learned value network, while retaining fixed-budget export for comparison.
- Tightened the standard evaluator to report target recall, target-fixation coverage, and duplicate-fixation fraction in addition to success and observation cost.
- Final gym scoring remains on the verified fixed five-fixation artifact; value-based stopping support is available in code but is not claimed as a scored result.

### [2026-06-25 04:38] - core_claim_plus
- Final verification regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json`, adding all rubric metrics defined in `scoring/reference.json`.
- Confirmed `python3 validate.py --compare` passes, download URLs return HTTP 200, and `eval/` plus `data/` do not import from `method/`.
- Cleaned method-agnostic documentation and removed stale pending-job language. The verified milestone remains `core_claim_plus`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

### [2026-06-25 04:33] - core_claim_plus
- Added export-time value-based adaptive stopping on top of the learned value network, while retaining fixed-budget export for comparison.
- Tightened the standard evaluator to report target recall, target-fixation coverage, and duplicate-fixation fraction in addition to success and observation cost.
- Final gym scoring remains on the verified fixed five-fixation artifact; value-based stopping support is available in code but is not claimed as a scored result.

### [2026-06-25 04:38] - core_claim_plus
- Final verification regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json`, adding all rubric metrics defined in `scoring/reference.json`.
- Confirmed `python3 validate.py --compare` passes, download URLs return HTTP 200, and `eval/` plus `data/` do not import from `method/`.
- Cleaned method-agnostic documentation and removed stale pending-job language. The verified milestone remains `core_claim_plus`.

### [2026-06-25 04:45] - core_claim_plus
- Final quality check confirmed the workspace is ready for gym use at `core_claim_plus`.
- Verified the MNIST download endpoints return HTTP 200 and reran `python validate.py --compare` successfully.
- Tightened `briefing/evaluation.md` to keep the method-agnostic evaluation brief focused on score ranges and artifact-based scoring.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 2.4h
- **Jobs**: 16 total (13 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

### [2026-06-25 04:33] - core_claim_plus
- Added export-time value-based adaptive stopping on top of the learned value network, while retaining fixed-budget export for comparison.
- Tightened the standard evaluator to report target recall, target-fixation coverage, and duplicate-fixation fraction in addition to success and observation cost.
- Final gym scoring remains on the verified fixed five-fixation artifact; value-based stopping support is available in code but is not claimed as a scored result.

### [2026-06-25 04:38] - core_claim_plus
- Final verification regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json`, adding all rubric metrics defined in `scoring/reference.json`.
- Confirmed `python3 validate.py --compare` passes, download URLs return HTTP 200, and `eval/` plus `data/` do not import from `method/`.
- Cleaned method-agnostic documentation and removed stale pending-job language. The verified milestone remains `core_claim_plus`.

### [2026-06-25 04:45] - core_claim_plus
- Final quality check confirmed the workspace is ready for gym use at `core_claim_plus`.
- Verified the MNIST download endpoints return HTTP 200 and reran `python validate.py --compare` successfully.
- Tightened `briefing/evaluation.md` to keep the method-agnostic evaluation brief focused on score ranges and artifact-based scoring.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 42m | **GPU**: 0.0h
- **Jobs**: 19 total (15 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 00:00] - none
- Started from a partially populated reproduction workspace for AdaptiveNN.
- Read the paper markdown, focusing on the AdaptiveNN formulation, self-rewarding RL objective, visual-search benchmark, and reported Supplementary Data Table 18 numbers.

### [2026-06-20 00:00] - method_runs
- Verified that `method/` contains a recognizable AdaptiveNN-style visual-search implementation: coarse glance, learned sequential fixation policy, recurrent state updates, per-fixation task predictions, policy-gradient loss, and value baseline.
- Confirmed `scripts/method.sh` runs the method entry point and writes an artifact consumed by the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Previously validated reproduced visual-search scores with `python validate.py --compare`.
- The reproduced AdaptiveNN artifact strongly exceeds the paper's RAM/DRAM visual-search baselines while observing only 0.113 of the full image pixels.
- A final audit found that the old evaluator copied method-reported metrics, so this milestone is pending revalidation with the hardened per-sample prediction evaluator.

### [2026-06-20 00:00] - core_claim_plus
- The same evaluated artifact covers all four target-count settings used in the paper's visual-search result: 1, 2, 3, and 5 requested digits.
- Current reproduced success rates are 0.957, 0.888, 0.866, and 0.742 respectively, versus paper AdaptiveNN references of 0.952, 0.933, 0.907, and 0.870.
- These numbers are expected to be recovered by the next CPU verification job from the saved checkpoint using independently recomputed labels and metrics.

### [2026-06-25 00:30] - method_runs
- Audited method fidelity and kept the current milestone conservative pending a successful container-side hardened evaluation.
- Fixed `scripts/evaluate.sh` to run the evaluator as a module from the workspace root, avoiding the `data` import failure seen in the previous CPU verification job.
- The next submitted CPU test job will regenerate per-sample predictions from the saved AdaptiveNN checkpoint and rerun the independent evaluator.

### [2026-06-25 00:30] - core_claim
- Continuation audit reset the working milestone to `core_claim` as instructed.
- Confirmed the method is a genuine scaled active-vision implementation rather than a passive surrogate: low-resolution glance, sequential fixation policy, local perception, recurrent state update, policy-gradient reward, value baseline, and task logits are all present.
- Hardened the evaluator to reject changed benchmark settings, partial validation subsets, duplicate indices, invalid fixation cells, and observation-budget mismatches before submitting a container-side verification job.

### [2026-06-25 00:45] - core_claim_plus
- CPU verification job `e2140975-40f` completed with exit code 0.
- The hardened evaluator regenerated per-sample predictions from the saved AdaptiveNN checkpoint, recomputed all four visual-search target-count experiments, and `python validate.py --compare` passed.
- Restored `core_claim_plus` for the narrowed visual-search reproduction: 1, 2, 3, and 5 requested digit settings all exceed the paper's RAM/DRAM baselines while using 0.113 pixel fraction and 5 fixations.

### [2026-06-25 01:58] - core_claim_plus
- GPU continuation job `8850599f-6f0` completed with exit code 0.
- Continued training from the verified AdaptiveNN checkpoint for 60 epochs and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.966, 0.901, 0.877, and 0.763 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The validation curve still improved late in the run, so the next job continues from the improved checkpoint at a smaller learning rate.

### [2026-06-25 02:21] - core_claim_plus
- GPU continuation job `97e030ac-1c2` completed with exit code 0.
- Continued from `adaptive_visual_search_continued.pt` for another 60 epochs at a smaller learning rate and reran the hardened evaluator successfully.
- Improved reproduced visual-search success rates to 0.970, 0.911, 0.882, and 0.777 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The method remains a narrowed visual-search reproduction rather than secondary paper-task coverage, so the milestone stays `core_claim_plus`.

### [2026-06-25 04:08] - core_claim_plus
- GPU continuation job `df7cf75d-968` completed with exit code 0.
- Continued from `adaptive_visual_search_continued2.pt` for another 60 epochs at 2.5e-5 learning rate and reran the hardened evaluator successfully.
- Final reproduced visual-search success rates are 0.969, 0.910, 0.885, and 0.784 for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations.
- The third continuation improved overall success only slightly and selected an early-run checkpoint, so further same-setting continuation is not an efficient use of budget.

### [2026-06-25 04:33] - core_claim_plus
- Added export-time value-based adaptive stopping on top of the learned value network, while retaining fixed-budget export for comparison.
- Tightened the standard evaluator to report target recall, target-fixation coverage, and duplicate-fixation fraction in addition to success and observation cost.
- Final gym scoring remains on the verified fixed five-fixation artifact; value-based stopping support is available in code but is not claimed as a scored result.

### [2026-06-25 04:38] - core_claim_plus
- Final verification regenerated `scoring/scores.json` from `checkpoints/adaptive_predictions_continued3.json`, adding all rubric metrics defined in `scoring/reference.json`.
- Confirmed `python3 validate.py --compare` passes, download URLs return HTTP 200, and `eval/` plus `data/` do not import from `method/`.
- Cleaned method-agnostic documentation and removed stale pending-job language. The verified milestone remains `core_claim_plus`.

### [2026-06-25 04:45] - core_claim_plus
- Final quality check confirmed the workspace is ready for gym use at `core_claim_plus`.
- Verified the MNIST download endpoints return HTTP 200 and reran `python validate.py --compare` successfully.
- Tightened `briefing/evaluation.md` to keep the method-agnostic evaluation brief focused on score ranges and artifact-based scoring.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.

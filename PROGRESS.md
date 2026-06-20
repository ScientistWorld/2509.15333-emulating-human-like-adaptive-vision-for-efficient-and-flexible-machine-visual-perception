# Progress

## What Works

The empty/template workspace has been replaced with a scaled reproduction of the paper's visual-search experiment. The current implementation includes:

- MNIST IDX loading and deterministic visual-search scene generation.
- An AdaptiveNN-style model with coarse glance perception, local fixation perception, recurrent state updates, a fixation policy, value estimates, task predictions at every step, regularization, and self-distillation.
- An independent evaluator that reads saved JSON artifacts and writes `scoring/scores.json`.
- Idempotent MNIST download, method, baseline, evaluation, and reproduction scripts.

## Results

The corrected job completed end-to-end, so `method_runs` is reached. It does not support the core claim: the 5-epoch smoke run reached only 0.014 success on 1-target scenes and 0.0 on 2/3/5-target scenes.

Reference visual-search success rates from the paper are recorded in `scoring/reference.json`: AdaptiveNN reports 0.952, 0.933, 0.907, and 0.870 success for 1, 2, 3, and 5 requested digits, with RAM/DRAM baselines near 0.16-0.20.

## Remaining

- Run the corrected spatial-policy model and inspect `scoring/scores.json`.
- If success remains below the RAM/DRAM baseline, continue diagnosing training, data generation, or reward issues before claiming `core_claim`.
- Optionally add the passive CNN baseline artifact once the adaptive method is confirmed working.

## Issues

The previous workspace did not contain a real method or evaluation implementation. This turn added the missing implementation and packaging instead of preserving the empty template.

The first compute submission failed before training because Python executed `method/train_adaptive.py` as a file, which hid the workspace root from `sys.path` and made `data.visual_search` unimportable. The scripts now use `python -m ...` from `/home/user`, with package markers added for `data/`, `method/`, `baseline/`, and `eval/`.

The first successful training run did not learn the search task. The main cause was likely that the coarse glance encoder globally pooled spatial information before the fixation policy, leaving the policy without a usable map of candidate digit locations. The model now preserves an 8x8 coarse grid, masks repeated fixations, injects selected-cell position embeddings into the recurrent state, and accumulates local high-resolution evidence into the task logits.

The first corrected spatial-policy job failed on the first backward pass because the recurrent fixation loop mutated the boolean visited-cell mask after using it in `masked_fill`. The mask update is now functional, avoiding autograd version conflicts.

## Deviations from Paper

- The paper trains the visual-search setting at much larger scale: 500k training scenes, 50k validation scenes, batch size 1024, and 200 epochs. This reproduction currently uses 30k training scenes, 5k validation scenes, batch size 128, and 20 epochs to fit the scheduler window.
- The paper uses PPO/GAE for the self-rewarding RL step. The reproduction implements the same self-reward idea with sampled sequential fixations, learned value estimates, entropy regularization, and policy-gradient returns rather than a full PPO update.
- The paper parameterizes fixation location with a Gaussian policy. The reproduction uses a categorical policy over the natural 8x8 grid cells created by 28x28 MNIST digit placements.

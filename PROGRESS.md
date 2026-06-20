# Progress

## What Works

The empty/template workspace has been replaced with a scaled reproduction of the paper's visual-search experiment. The current implementation includes:

- MNIST IDX loading and deterministic visual-search scene generation.
- An AdaptiveNN-style model with coarse glance perception, local fixation perception, recurrent state updates, a fixation policy, value estimates, task predictions at every step, regularization, and self-distillation.
- An independent evaluator that reads saved JSON artifacts and writes `scoring/scores.json`.
- Idempotent MNIST download, method, baseline, evaluation, and reproduction scripts.

## Results

The corrected spatial-policy job completed end-to-end and supports the minimum core claim on one setting. On 1-target scenes it reached 0.316 success while observing 0.113 of image pixels, exceeding the paper's RAM/DRAM reference baselines of 0.164/0.203 for that setting. Multi-target results remain weak: 0.091, 0.026, and 0.001 success for 2, 3, and 5 targets.

Reference visual-search success rates from the paper are recorded in `scoring/reference.json`: AdaptiveNN reports 0.952, 0.933, 0.907, and 0.870 success for 1, 2, 3, and 5 requested digits, with RAM/DRAM baselines near 0.16-0.20.

## Remaining

- Run the corrected policy-target model and inspect `scoring/scores.json`.
- Improve 2/3/5-target success before claiming `core_claim_plus`.
- Optionally add the passive CNN baseline artifact once the adaptive method is confirmed working.

## Issues

The previous workspace did not contain a real method or evaluation implementation. This turn added the missing implementation and packaging instead of preserving the empty template.

The first compute submission failed before training because Python executed `method/train_adaptive.py` as a file, which hid the workspace root from `sys.path` and made `data.visual_search` unimportable. The scripts now use `python -m ...` from `/home/user`, with package markers added for `data/`, `method/`, `baseline/`, and `eval/`.

The first successful training run did not learn the search task. The main cause was likely that the coarse glance encoder globally pooled spatial information before the fixation policy, leaving the policy without a usable map of candidate digit locations. The model now preserves an 8x8 coarse grid, masks repeated fixations, injects selected-cell position embeddings into the recurrent state, and accumulates local high-resolution evidence into the task logits.

The first corrected spatial-policy job failed on the first backward pass because the recurrent fixation loop mutated the boolean visited-cell mask after using it in `masked_fill`. The mask update is now functional, avoiding autograd version conflicts.

The first successful spatial-policy run exposed an error in the policy target loss: remaining-target bookkeeping followed the deterministic argmax rather than the sampled fixation path used during training, so already visited targets could still receive masked logits and create very large losses. The target policy objective now maximizes probability mass on any remaining requested cell and updates remaining targets from the sampled cell.

## Deviations from Paper

- The paper trains the visual-search setting at much larger scale: 500k training scenes, 50k validation scenes, batch size 1024, and 200 epochs. This reproduction currently uses 50k training scenes, 5k validation scenes, batch size 128, and 50 epochs to fit the scheduler window.
- The paper uses PPO/GAE for the self-rewarding RL step. The reproduction implements the same self-reward idea with sampled sequential fixations, learned value estimates, entropy regularization, and policy-gradient returns rather than a full PPO update.
- The paper parameterizes fixation location with a Gaussian policy. The reproduction uses a categorical policy over the natural 8x8 grid cells created by 28x28 MNIST digit placements.

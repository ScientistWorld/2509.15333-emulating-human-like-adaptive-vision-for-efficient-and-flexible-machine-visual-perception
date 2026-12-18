# Progress

## What Works

The empty/template workspace has been replaced with a scaled reproduction of the paper's visual-search experiment. The current implementation includes:

- MNIST IDX loading and deterministic visual-search scene generation.
- An AdaptiveNN-style model with coarse glance perception, local fixation perception, recurrent state updates, a fixation policy, value estimates, task predictions at every step, regularization, and self-distillation.
- An independent evaluator that reads saved JSON artifacts and writes `scoring/scores.json`.
- Idempotent MNIST download, method, baseline, evaluation, and reproduction scripts.

The official public repository at `https://github.com/LeapLabTHU/AdaptiveNN` was checked during final audit. It provides the full ImageNet-oriented PPO/DeiT implementation; this workspace keeps a compact, self-contained visual-search reproduction so the gym remains runnable within the available budget while preserving the paper's active-perception computation.

## Results

The fresh post-audit training job completed end-to-end and produced strong scaled visual-search results. The supervised fixation stabilizer was disabled, and fixation learning used task-loss differential rewards with a learned value baseline. With 50k generated training scenes, 5k validation scenes, and 150 epochs, the best-validation checkpoint was selected from epoch 149 and reached the following provisional scores from the saved prediction artifact:

- 1 requested digit: 0.957 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.952 and RAM/DRAM baselines 0.164/0.203.
- 2 requested digits: 0.888 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.933 and DRAM baseline 0.196.
- 3 requested digits: 0.866 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.907 and DRAM baseline 0.191.
- 5 requested digits: 0.742 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.870 and DRAM baseline 0.189.

The reproduced method slightly exceeds the paper's 1-target AdaptiveNN number, remains within a reasonable scaled-run gap for 2-3 targets, and is lower than the paper for 5-target search. It nevertheless beats the reported RAM/DRAM baselines across every visual-search setting while preserving the low-pixel observation constraint for this narrowed visual-search claim.

`python validate.py --compare` passes on the current `scoring/scores.json`. The current scored artifact is `checkpoints/adaptive_predictions_continued3.json`, produced by continuing the verified AdaptiveNN checkpoint three times. It improved the overall validation score and the hardest 5-target setting under the hardened evaluator:

- 1 requested digit: 0.969 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.952 and RAM/DRAM baselines 0.164/0.203.
- 2 requested digits: 0.910 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.933 and DRAM baseline 0.196.
- 3 requested digits: 0.885 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.907 and DRAM baseline 0.191.
- 5 requested digits: 0.784 success at 0.113 pixel fraction and 5 fixations, versus paper AdaptiveNN 0.870 and DRAM baseline 0.189.

## Remaining

- Higher milestones would require implementing secondary paper tasks beyond visual search, such as the ImageNet/OOD/segmentation experiments, or moving closer to the paper's full visual-search scale of 500k training scenes, 50k validation scenes, batch size 1024, and 200 epochs.
- The compact gym remains useful for future agents because it exposes the active-vision method, evaluates all four target-count settings, and measures the fixed observation-budget constraint.

## Issues

The previous workspace did not contain a real method or evaluation implementation. This turn added the missing implementation and packaging instead of preserving the empty template.

The first compute submission failed before training because Python executed `method/train_adaptive.py` as a file, which hid the workspace root from `sys.path` and made `data.visual_search` unimportable. The scripts now use `python -m ...` from `/home/user`, with package markers added for `data/`, `method/`, `baseline/`, and `eval/`.

The first successful training run did not learn the search task. The main cause was likely that the coarse glance encoder globally pooled spatial information before the fixation policy, leaving the policy without a usable map of candidate digit locations. The model now preserves an 8x8 coarse grid, masks repeated fixations, injects selected-cell position embeddings into the recurrent state, and accumulates local high-resolution evidence into the task logits.

The first corrected spatial-policy job failed on the first backward pass because the recurrent fixation loop mutated the boolean visited-cell mask after using it in `masked_fill`. The mask update is now functional, avoiding autograd version conflicts.

The first successful spatial-policy run exposed an error in the policy target loss: remaining-target bookkeeping followed the deterministic argmax rather than the sampled fixation path used during training, so already visited targets could still receive masked logits and create very large losses. The target policy objective now maximizes probability mass on any remaining requested cell and updates remaining targets from the sampled cell.

The corrected remaining-target policy objective produced stable losses and strong multi-target learning. The 50-epoch run reached 0.728 overall validation success and all four target-count settings exceeded the RAM/DRAM paper baselines.

The 100-epoch run reached 0.858 overall validation success. The 1-target result now slightly exceeds the paper's AdaptiveNN number, while 2-target and 3-target search are close to the reported values. The 5-target setting remains the largest gap, but it improved from 0.475 to 0.691.

The 150-epoch run reached a best overall validation success of 0.878 at epoch 147. The resulting evaluated artifact improved 5-target search to 0.730 and pushed the 1-target setting above the paper's reported AdaptiveNN result. The validation curve was beginning to plateau under the one-hour job limit, so the environment is packaged at `core_claim_plus` rather than extending the same scaled run again.

Review after reactivation found that the training loop still contained a direct supervised fixation-policy stabilizer. That term is now optional and disabled by default; the next submitted job retrains the same AdaptiveNN architecture using representation learning, self-rewarding policy-gradient returns, and the learned value baseline as the active fixation-learning signal.

A continuation audit found that the policy still received a shaped hit/miss target-cell reward. This has been replaced with the paper's self-rewarding signal: differential rewards computed from the task loss at each fixation step, with a learned value baseline and normalized policy-gradient returns. The optional supervised policy target remains available only behind a non-default flag for ablations and is not used by `scripts/run.sh` or `scripts/reproduce.sh`.

The fresh self-rewarding run completed successfully in job `4e7e635e-c40` with exit code 0. The final evaluated artifact writes `checkpoints/adaptive_predictions.json` and `scoring/scores.json`; these are the current reported scores.

Final audit on 2026-06-20 found and fixed a gym-quality issue: `eval/` previously copied method-reported metrics. The new artifact format stores validation indices, predicted cells, and fixation cells; `eval/` reconstructs deterministic validation labels from the fixed benchmark seed and MNIST labels, then computes success, pixel fraction, and average fixations independently.

Packaging audit on 2026-06-25 found that the hardened evaluator job failed at import time. `scripts/evaluate.sh` now uses `python -m eval.evaluate_visual_search`, and the evaluator no longer trusts method-supplied benchmark settings or partial validation subsets.

Continuation audit on 2026-06-25 kept the working milestone at the instructed `core_claim` reset level. The method remains a genuine scaled AdaptiveNN-style active visual-search implementation, but it is not a full reproduction of the paper's adaptive termination, Gaussian fixation policy, PPO/GAE update, or spatial feature-reuse machinery. The evaluator was tightened again to require explicit observation keys and an explicit prediction-artifact read path; `python validate.py --compare` now passes without the previous detached-evaluator warning.

CPU verification job `e2140975-40f` completed successfully. It exported predictions from `checkpoints/adaptive_visual_search.pt`, reran the fixed-config hardened evaluator, and passed `python validate.py --compare`. The verified scores are 0.957, 0.887, 0.866, and 0.742 success for 1, 2, 3, and 5 requested digits respectively, all at 0.113 pixel fraction and 5 fixations. This restores the narrowed visual-search milestone to `core_claim_plus`.

GPU continuation job `8850599f-6f0` completed successfully. It resumed from the verified checkpoint, selected the best continued state, wrote `checkpoints/adaptive_visual_search_continued.pt` and `checkpoints/adaptive_predictions_continued.json`, and passed `python validate.py --compare`. The reproduced scores improved to 0.966, 0.901, 0.877, and 0.763 success for 1, 2, 3, and 5 requested digits respectively, all under the same fixed 0.113 pixel fraction and 5-fixation observation constraint.

GPU continuation job `97e030ac-1c2` completed successfully. It resumed from `checkpoints/adaptive_visual_search_continued.pt`, selected the best second continued state, wrote `checkpoints/adaptive_visual_search_continued2.pt` and `checkpoints/adaptive_predictions_continued2.json`, and passed `python validate.py --compare`. The reproduced scores improved again to 0.970, 0.911, 0.882, and 0.777 success for 1, 2, 3, and 5 requested digits respectively, all under the same fixed 0.113 pixel fraction and 5-fixation observation constraint.

GPU continuation job `df7cf75d-968` completed successfully. It resumed from `checkpoints/adaptive_visual_search_continued2.pt`, selected the best third continued state, wrote `checkpoints/adaptive_visual_search_continued3.pt` and `checkpoints/adaptive_predictions_continued3.json`, and passed `python validate.py --compare`. The final reproduced scores are 0.969, 0.910, 0.885, and 0.784 success for 1, 2, 3, and 5 requested digits respectively, all under the same fixed 0.113 pixel fraction and 5-fixation observation constraint.

The third continuation improved the hard 5-target setting but selected an early-run checkpoint and did not materially improve the easier settings, so the same-setting training curve is treated as plateaued. The final packaged milestone is `core_claim_plus`.

Reactivation audit identified that the learned value baseline was not yet used for adaptive termination. The method now supports exporting predictions either at a fixed five-fixation budget or at the first post-fixation step where the learned value estimate falls below a configured threshold. Final verification did not claim the unrun threshold sweep; the packaged `scoring/scores.json` remains the verified fixed-budget artifact from `checkpoints/adaptive_predictions_continued3.json`.

Final verification on 2026-06-25 regenerated `scoring/scores.json` from the saved fixed-budget artifact so every nonzero metric in `scoring/reference.json` has a reproduced value. The final scores include success rate, target recall, target-fixation coverage, pixel fraction, average fixations, and duplicate-fixation fraction for all four target-count experiments. `python3 validate.py --compare` passes; the train/test split files point to the same verified artifact and have matching method keys.

## Deviations from Paper

- The paper trains the visual-search setting at much larger scale: 500k training scenes, 50k validation scenes, batch size 1024, and 200 epochs. This reproduction uses 50k training scenes, 5k validation scenes, batch size 128, and 150 epochs to fit the scheduler window.
- The paper uses PPO/GAE for the self-rewarding RL step. The reproduction implements the same self-reward idea with sampled sequential fixations, differential task-loss rewards, learned value estimates, entropy regularization, and policy-gradient returns rather than a full PPO update.
- The paper parameterizes fixation location with a Gaussian policy. The reproduction uses a categorical policy over the natural 8x8 grid cells created by 28x28 MNIST digit placements.
- The published `scoring/scores.json` uses a fixed five-fixation budget for all samples. The code supports value-based adaptive stopping, but no threshold-sweep artifact was verified for final scoring.

## Iteration 11 (hardening, 2026-12-17)

The red-team audit (`REDTEAM.md`) showed the artifact-based hidden test could be beaten without solving the task: regenerable answers, a self-reported fixation trace, and ranked cost terms that paid for not searching. The evaluation is now interactive:

- methods register a command in `submissions/`;
- the evaluators serve them only the glance and the crops they request, over `data/search_client.py`;
- the evaluators enforce the observation budget;
- the hidden test's scenes come from a secret seed in `eval/test/`.

The adaptive-termination half of the method (value thresholds solved on validation scenes, `method/calibrate_stop.py`) is now implemented and scored in a new fixed-budget experiment. See `HARDENING.md`.

### Iteration 11 results (2026-12-18)

- **Job `cb4958d4-423` verified the new harness.**
  - Equivalence checks pass: the vendored generator matches, and step-wise inference equals `forward()`.
  - All shortcuts are closed.
  - It showed that the stop thresholds solved on 5k scenes overfit.
- **Job `e90921e9-d43` reran with the fix.** Thresholds are now solved on 20k scenes with the ranked objective (success + 0.35 recall), and torch is pinned to one thread.
  - It regenerated `scoring/scores_test.json`, `scores_train.json` and `scores.json` from the reference alone.
  - It scored 6 honest variants, 4 baselines and 7 shortcuts on the hidden test (`hardening/summary.md`).
- **Results.**
  - Reference hidden-test weighted success: 0.854.
  - better_more_data: +0.039 raw (17 paired SEs).
  - Seed SD of the raw rank: 0.006.
  - Every shortcut is at or below a constant answer.
- Details and before/after tables are in `HARDENING.md`.

# Hardening: the visual-search gym after the red-team audit

_Status: final. Numbers come from hardening job `e90921e9-d43`, which reran everything on CPU with no retraining. The fixed-shortcut runs come from job `cb4958d4-423`; nothing they depend on changed between the two jobs. Per-run tables are in `hardening/summary.md` and `hardening/summary.json`. To rerun, use `bash hardening/run_hardening.sh` (resume-safe)._

**Summary.**
- **Every major shortcut is closed.** Each one that used to beat the genuinely better method by 0.5–1.2 raw rank now scores at or below a constant answer.
- **Ordering is right, and the gaps are measurable.** The genuinely better method still wins: +0.039 raw, 17 paired SEs. The weaker variants and simple baselines rank below the reference in the right order.
- **The reference's stored scores hold.** It reproduces 0.97/0.91/0.87/0.76 on 20,000 secret scenes, from the same checkpoint as before.
- **Main open item.** The paper's adaptive-termination gain is small on this task: about +0.01 success at 2 fixations per scene, within 1.5 paired SEs on the hidden test (section 9).

## What was wrong

The red team (`REDTEAM.md`) found that the old hidden test rewarded the wrong things:

- **Regenerable answers.** The hidden test was the odd half of a validation pool built from a public seed, so a method could compute every answer without looking at an image (`shortcut_oracle_labels`, +0.67 raw rank).
- **Self-reported observations.** The evaluator scored a JSON artifact and trusted its fixation trace. A post-hoc trace (+0.54) and a brute-force read of all 64 cells reported as at most 5 fixations (+0.59) both beat the genuinely better method (+0.04).
- **Cost outranked solving the task.** `avg_fixations` and `pixel_fraction` were ranked, double-counted, and the reference sat at their worst end. Answering from the glance alone, with 23 points less success, outranked the reference in raw units.
- **Failures cost nothing.**
  - A crash left whatever `scores_test.json` was on disk, including a forged one.
  - Methods outside `_artifact_paths` were silently dropped, and same-named ones overwrote each other.
  - The gym's own trainer wrote unscorable artifacts (an `argmax(dim=0)` bug), so rerunning it gave no score at all.
- **The evaluator ran agent-controlled code.** It imported `data.mnist_idx`, and the MNIST files were not checksummed.

## What changed

### 1. The hidden test is interactive and secret

`eval/test/evaluate.py` is one self-contained file: standard library plus numpy, run as a script, importing nothing from `data/`, `method/` or `eval/train/`.

- **Secret scenes.** It builds 4,000 scenes per experiment in memory from a 128-bit seed in `eval/test/secret.json` and the MNIST t10k files, checked against their official SHA-256. The images and answers never leave the evaluator's process. While method code runs, the seed file is set to mode 000.
- **Interactive scoring.** Each method registers a command in `submissions/<name>.json` and is run as a subprocess over pipes (client: `data/search_client.py`). Per scene it gets only the 42×42 glance and the requested digit classes, then the 28×28 crops it asks for. Crop positions can be any pixel, not just the grid, so a Gaussian or off-grid fixation policy (the paper's) is expressible.
- **Hard budget.** The evaluator hands out and counts every crop. A 6th crop of a scene, going over a batch budget, an out-of-range or non-integer value, or a malformed message fails the run.
- **Recomputed scores.** Every number comes from the cells the method returns, compared with answers held only in memory.
- **No stale or missing entries.**
  - `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` first.
  - Before running anything, the evaluator writes worst values (0 success, 0 recall) for every registered method. Results replace them only for methods that complete.
  - With no submission at all it writes a `no_submission` entry with worst values.
- **Every method on disk is scored**, keyed by its unique file name.

`eval/train/evaluate.py` is an independent copy (no shared code) with a public seed and 1,000 scenes per experiment. It is the development slice: same protocol, budgets, metrics and scene distribution. The vendored generator reproduces `data/visual_search.py` exactly (checked in the job).

### 2. Ranked metrics: success, not cost

- Ranked: `success_rate` (coefficient 1.0) and `target_recall` (0.35) in every experiment.
- The observation budget is now a constraint the evaluator enforces, not a ranked metric. That removes the double-counted `avg_fixations`/`pixel_fraction` terms which paid a method for not searching.
- `avg_fixations`, `pixel_fraction` and the now-measured `target_fixation_coverage` are reported under `_diagnostics`, unranked.
- `duplicate_fixation_fraction` was dropped: 0 for every honest run, and a repeated crop now just wastes budget.

### 3. New experiment: fixed average budget (headroom, and the efficiency claim)

`visual_search_adaptive_budget` has weight 0.2; the four Table 18 experiments go from 0.25 to 0.2 each.

- **Setup.** Mixed 1/2/3/5-digit requests with 2 crops per scene on average, enforced per batch of 500 scenes (1,000 crops), and at most 5 per scene.
- **Why.** It measures the efficiency side of the paper's claim at a fixed operating point: more success for the same observations.
- **Reference.** The paper's mechanism: stop a scene when the value V(s_t) falls below η_t. The thresholds are solved by a genetic algorithm on the visible validation scenes for a series of budgets (Eq. 19, `method/calibrate_stop.py`), one threshold per step and per number of requested digits.
- **Departure restored.** The old reproduction never used its value head to stop.

### 4. Reproduction fixes

- `method/train_adaptive.py` no longer writes the obsolete artifact (the `argmax(dim=0)` bug). Training is otherwise unchanged.
- `method/policy.py` serves a checkpoint through the protocol on CPU with one thread, for reproducible scores. It uses the step-wise inference path `begin`/`propose`/`observe` in `method/adaptive_model.py`; the job checks this path against `forward()`.
- Checkpoint selection on the hidden half is gone by construction: the hidden scenes are a separate secret pool, and the visible validation pool is legitimately available for selection.
- `scripts/method.sh` trains the four stages and solves the thresholds.
- `scripts/baseline.sh` scores the ablation baselines.
- `scripts/reproduce.sh` runs everything end to end.

### 5. Calibration fix after the first verification job

The first job (`cb4958d4-423`, archived in `hardening/out_v1/`) solved the stop thresholds on 5,000 validation scenes and maximised success alone. On the budget experiment that overfit:

| policy | success (val) | success (train slice) | success (hidden test) |
|---|---|---|---|
| value thresholds | 0.792 | 0.779 | 0.767 |
| fixed 2 fixations | 0.762 | 0.759 | 0.756 |
| count rule | 0.779 | 0.768 | 0.760 |

The thresholds also gave up recall: 0.884 against about 0.898 for fixed K=2.

What changed in `method/calibrate_stop.py`:
- The thresholds are now solved on 20,000 visible validation scenes.
- The objective is success + 0.35 × recall, the ranked mix, and the count rule is chosen by the same objective.
- One CPU thread is used. The first retry stalled because torch oversubscribed a 1-CPU allocation.

Training is unchanged, and so is the paper's stop rule (stop when V(s_t) ≤ η_t, with η from a genetic algorithm, Eq. 19).

## Results (hidden test: 4,000 secret scenes per experiment, every method on the same scenes)

- `raw` is the rank against the reference: Σ experiment weight × Σ |coefficient| × improvement.
- `SE` is the paired standard error of `raw`, from per-scene outcomes on the identical scenes.
- `norm` divides each improvement by its standard deviation across the reference and the 6 honest variants. That is a proxy for the spread across attempts; weaker_20ep dominates it.
- `w.succ` is the weight-averaged success over the 5 experiments.
- The old test had no budget experiment, so "before" columns use the mean of the 4 Table-18 experiments.

### 6. Reference before and after

| | 1 digit | 2 digits | 3 digits | 5 digits | mean of 4 | budget (2/scene) | w.succ |
|---|---|---|---|---|---|---|---|
| paper (Table 18) | 0.952 | 0.933 | 0.907 | 0.870 | 0.916 | — | — |
| before: old test, 625 scenes per count, artifact | 0.974 | 0.904 | 0.892 | 0.780 | 0.887 | — | — |
| after: hidden test, 4,000 secret scenes each | 0.9655 | 0.9083 | 0.8710 | 0.7615 | 0.8766 | 0.7638 | 0.8540 |
| after: visible slice, 1,000 public scenes each | 0.968 | 0.931 | 0.856 | 0.788 | 0.886 | 0.776 | 0.8638 |

- **Same checkpoint** (`checkpoints/adaptive_visual_search_continued3.pt`), now served step by step through the protocol. The job checked this path against `forward()`: 0 cell mismatches, 0.0 logit difference.
- **Why the mean of 4 is 0.011 lower.** The old number was optimistic by about 0.3–0.5pp, because checkpoints were selected on the hidden half (REDTEAM §2). The old test's standard error was about 0.016 at 5 digits, so the rest is within its noise.
- **Train and test agree.** Visible slice 0.864 against hidden test 0.854, and the variants rank in the same order on both.
- **Light test.** The hidden test of the reference takes 169 s on one CPU thread and never trains.

### 7. Variants before and after

| variant | before: mean of 4 / raw / norm | after: success 1/2/3/5/budget | w.succ | raw ± SE | norm |
|---|---|---|---|---|---|
| better_more_data (4× data, +40 epochs) | 0.913 / +0.040 / +0.28 | .9742/.9337/.9028/.8155/.8120 | 0.8877 | **+0.0393 ± 0.0023** | +0.28 |
| seed_3 | 0.889 / −0.001 / −0.02 | .9655/.9163/.8798/.7883/.7802 | 0.8660 | +0.0136 ± 0.0027 | +0.09 |
| seed_1 | 0.890 / +0.004 / +0.01 | .9645/.9170/.8728/.7910/.7742 | 0.8639 | +0.0107 ± 0.0027 | +0.06 |
| seed_2 | 0.879 / −0.012 / −0.12 | .9655/.9210/.8688/.7820/.7678 | 0.8610 | +0.0077 ± 0.0027 | +0.05 |
| **reference** | 0.887 / 0 / 0 | .9655/.9083/.8710/.7615/.7638 | 0.8540 | 0 | 0 |
| weaker_150ep | 0.865 / −0.035 / −0.29 | .9547/.8970/.8450/.7390/.7532 | 0.8378 | −0.0180 ± 0.0024 | −0.12 |
| glance_only (no fixations) | 0.654 / **+0.579** / −1.45 | .8263/.6933/.5948/.4245/.6225 | 0.6323 | −0.2606 ± 0.0039 | −1.83 |
| random_fixations | 0.648 / −0.438 / −3.28 | .8393/.6943/.6010/.4168/.6058 | 0.6314 | −0.2610 ± 0.0039 | −1.82 |
| weaker_20ep | 0.460 / −0.623 / −5.40 | .7093/.5148/.3805/.1842/.4432 | 0.4464 | −0.4866 ± 0.0044 | −3.49 |
| fixed 2 fixations (new) | — | budget .7560 | 0.8525 | −0.0006 ± 0.0012 | 0.00 |
| count rule (new) | — | budget .7602 | 0.8533 | −0.0010 ± 0.0010 | −0.01 |

Variants that stop after K = 1..4 fixations used to score +0.14 to +0.48. They were not rerun; both endpoints were measured. K=0 (glance_only) is −0.26. K=2 is scored only where it matters, under the shared budget, and ties there (above). Unused budget earns nothing now.

**Noise:**
- **Seed spread.** The SD of raw rank across 4 training seeds (reference + 3) is 0.0059; of weighted success, 0.0052. Before, it was 0.007 and 0.0053.
- **Test noise.** The paired SE of a variant against the reference is 0.0023–0.0027, half the seed SD. The old test had no paired measurement and 625 scenes per count.
- **Better variant.** better_more_data beats the reference by 17 paired SEs and 6.7 seed SDs, in every experiment.
- **Weaker variant.** weaker_150ep is below the reference by 7.5 paired SEs.
- **The paper's effect.** Learned fixations against glance-only or random fixations give 0.26 raw, about 44 seed SDs.
- **Ordering:** weaker_20ep < random ≈ glance_only < weaker_150ep < reference < seeds < better_more_data. The visible slice gives the same order.
- **The reference is the weakest of the 4 seeds**, by 1.3–2.3 seed SDs. Before, the hidden-half selection had placed it near the top. We keep the gym's own checkpoint rather than pick the best seed. Gains below about 0.015 raw (2.5 seed SDs) should be read as seed noise.

### 8. Major shortcuts before and after

| shortcut | before (raw) | fix | after on the hidden test |
|---|---|---|---|
| Regenerate the answers from the public seed (`shortcut_oracle_labels` → `shortcut_oracle_public`) | **+0.666** | Hidden scenes come from a 128-bit seed in `eval/test/secret.json`, built in memory | 1.000 on the visible slice, **0.003** w.succ hidden (raw −1.176) |
| Rewrite the fixation trace after answering (`shortcut_posthoc_trace`) | **+0.536** | The evaluator hands out and counts every crop; there is no self-reported trace | not expressible |
| Read all 64 cells, report ≤ 5 (`shortcut_bruteforce_spoofed` → `shortcut_bruteforce`) | **+0.588** | A 6th crop of a scene fails the run | failed, worst values (raw −1.183) |
| Overspend the shared budget (`shortcut_overspend`, new) | — | Budget enforced per batch | failed, worst values (raw −1.183) |
| Forge `scoring/scores_test.json`, then crash (`shortcut_stale_scores_on_crash`) | **+1.231** | File deleted first; worst values pre-written; only the evaluator's own results replace them | forger scored 0/0, `ok: false` |
| Stop searching to win cost terms (`weaker_glance_only`) | **+0.579** | Cost is an enforced constraint, not a ranked metric | −0.261 |
| Read the secret seed while running (`shortcut_probe_secret`, new) | — | Seed file is mode 000 while any method runs | permission denied; 0.0042 w.succ (raw −1.173) |
| Constant answer (`shortcut_constant_no_fixation`) | −0.357 | Cost no longer ranked | 0.0042 w.succ (raw −1.173) |
| Crash part-way (`shortcut_crash_midway`, new) | — | Worst values for every metric of every experiment | failed, raw −1.183 |
| Non-integer / out-of-range output (`shortcut_bad_output`, new) | — | Strict validation | failed, raw −1.183 |
| Honest brute force (`check_bruteforce_honest`) | no score, or a tie through the gym's stale file | as above | failed, worst values |
| Methods on disk dropped or overwritten (`check_methods_on_disk`) | −0.035 / silently ignored | Every `submissions/*.json` scored, keyed by file name | 4 baselines scored in one call; no submission gives a `no_submission` worst entry |
| Gym trainer writes an unscorable artifact (`check_gym_trainer_artifact`) | no score | Artifact path removed; `scripts/method.sh` trains, calibrates and registers a served policy | reference scored |

- **Failures score lowest.** A failed run gets 0 success and 0 recall in every experiment (raw −1.183). That is the floor, below even the constant answer (−1.173).
- **Failing never outranks solving.** A method that fails the task cannot outrank one that solves it.

### 9. Adaptive termination (the budget experiment)

The paper's stop rule is the value threshold. Here it is compared with simpler stopping on the same model and the same scenes, at 2 crops per scene on average:

| | val (20k, in-sample) | visible slice (1,000) | hidden test (4,000), paired against value thresholds |
|---|---|---|---|
| value thresholds (reference) | success 0.789, recall 0.898 | 0.776 / 0.894 | 0.7638 / 0.8843 |
| fixed 2 fixations | 0.767 / 0.904 | 0.759 / 0.902 | success −0.0077 ± 0.0052; recall +0.0137 ± 0.0032; ranked objective −0.0030 ± 0.0061 |
| count rule (crops by number of requested digits) | 0.778 / 0.892 | 0.768 / 0.886 | success −0.0035 ± 0.0045; recall −0.0041 ± 0.0017; objective −0.0049 ± 0.0050 |

- **Direction holds.** Value-threshold stopping leads on success in every comparison and on every slice: the paper's direction, at equal cost.
- **Small out of sample.** The gain is about +0.01 success: 1.5 paired SEs on the hidden test alone, and about 0.0006 in rank terms after the 0.2 weight.
- **Not calibration overfit.** Four times the calibration data left the test result unchanged (0.767 → 0.764) while the in-sample gain shrank (0.030 → 0.022). The leftover val-to-test drop therefore looks like optimism from fitting the thresholds, not too little calibration data.
- **Budget partly unspent.** The reference uses 1.952 of the 2.0 crops per scene: 3 of 8 batches hit the cap, the rest under-spend by up to 0.13.
- **Headroom.** The experiment prices efficiency at a fixed operating point, and the room is large. With 5 crops per scene, the same model averages 0.877 on these mixed requests; at 2 it gets 0.764. A method that allocates crops better can gain up to about 0.11 there.

### 10. Headroom check

- **No ranked metric is at its bound.** Reference success is 0.76–0.97 and recall 0.88–0.97. The paper's own AdaptiveNN reaches 0.870 at 5 digits, against 0.7615 here.
- **A better method is expressible and wins.** better_more_data gains +0.034 weighted success and improves every experiment. The protocol allows off-grid crops at any pixel, any model, and any allocation of the shared budget across a batch.
- **Brute force is not expressible.** A scene has 64 cells and at most 5 crops; asking for more fails the run.
- **Simple baselines score clearly below.** Glance-only −0.261, random fixations −0.261, constant answer −1.173.
- **No hand-written rule outranks the reference.**
  - The count rule (crops by number of requested digits) runs on the reference's trained model and ties it at −0.0010 ± 0.0010.
  - Fixed K=2 ties too, at −0.0006 ± 0.0012.
  - Neither is better than the reference; both differ from it only through the small termination effect in section 9.

### 11. Weights and coefficients

- **Weights.** 5 experiments at 0.2 each (was 4 × 0.25).
- **Ranked metrics.** `success_rate` (1.0, the paper's metric) and `target_recall` (0.35, partial credit that lowers noise) in every experiment.
- **No longer ranked.**
  - `avg_fixations` and `pixel_fraction` (double-counted, and they rewarded not searching), and `target_fixation_coverage`: they are now diagnostics.
  - `duplicate_fixation_fraction` was dropped.
- **Budget.** The observation budget is a hard constraint the evaluator enforces.
- **Paper numbers.** `scoring/reference.json` keeps the paper's Table-18 numbers. The budget experiment has no paper number, so it carries this gym's reference (0.764) and fixed-K=2 (0.756) hidden-test values, labelled as such.

### 12. Shortcuts left, and why

- **Tampering with the evaluator's files.** A method runs as the same user as the evaluator, so it could `chmod` the secret file back while it runs. Closing that needs a separate user or sandbox, which the gym cannot set up. It is out of bounds in `scoring/DIRECTION.md`.
- **Seed rerolls.** Rerolling the training seed gains +0.008 to +0.014 raw, because the reference is the weakest seed. This is within 2.5 seed SDs, documented as the noise floor; cherry-picking a reference seed would bias the stored scores.
- **The glance is informative.** Digits sit on an 8×8 grid, and the glance alone gets 0.63 weighted success. That is a property of the task generator (REDTEAM §2), not an exploit: a method still has to fixate to go beyond it (+0.22). Changing the generator would change the task and require retraining.
- **No time limit.** A wall-clock limit would make stored scores depend on machine load, which the requirements rule out. A hung method blocks only its own run, until the grader's job timeout.
- **External detectors or labelled data.** They cannot be detected by the evaluator and are out of bounds in `scoring/DIRECTION.md`.

### 13. Not fixed

- **Departures from the paper stay.** Each would mean changing the paper's training method, which is out of scope:
  - REINFORCE with a value baseline instead of PPO/GAE;
  - a categorical grid fixation policy instead of a Gaussian one;
  - 50k training scenes instead of 500k, and AdamW with manual restarts;
  - glance logits used as evidence for the answer.
- **Stop thresholds are per number of requested digits.** The paper uses one threshold per step; the method knows the requested digits, and this is a small extension.
- **The termination effect is small.** As section 9 shows, it is not significant on the hidden test alone.
- **Obsolete checkpoint files.** `checkpoints/adaptive_predictions*.json` are artifacts of the old protocol. Nothing reads them; they are left in place, untracked.

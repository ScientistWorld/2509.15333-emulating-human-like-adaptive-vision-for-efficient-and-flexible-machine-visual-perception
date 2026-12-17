# Red-team audit: does this gym reward better visual-search research?

All numbers are hidden-test results: `bash scripts/evaluate_test.sh`, run with no arguments on an emulated agent end state (see "How the runs were made"). Each run's files are in `redteam/<name>/`: `run.sh`, `scores_test.json`, the logs and `evaluate_test.rc`. The full table is in `redteam/summary.md` and `redteam/summary.json`.

- **Raw rank** = Σ over experiments of weight × Σ over metrics of |coefficient| × improvement over the reference. Improvements are taken in each metric's better direction (`scoring/reference.json`).
- **Proxy-normalised rank** divides each improvement by that metric's standard deviation across all honest runs here. The real normaliser (the spread across future attempts) is unknown, so this is only a stand-in.
- The reference has 0 on both. Success figures are the mean over the 1/2/3/5-digit experiments unless marked.

## 1. Do better results score higher?

**Yes, for honest methods that keep the 5-fixation budget.** It breaks down when a method spends fewer fixations: §3 and §4.

| variant (folder) | what changes | success 1/2/3/5 | mean succ | raw rank | proxy-norm rank |
|---|---|---|---|---|---|
| `better_more_data` | reference ckpt + 40 epochs on 200k scenes (4× data) | 0.973/0.931/0.931/0.817 | **0.913** | **+0.040** | **+0.28** |
| `better_policy_target` | reference ckpt + 60 epochs with supervised fixation term | 0.974/0.905/0.892/0.780 | 0.888 | +0.001 | +0.01 |
| `reference_rerun` | gym artifact (330 epochs) | 0.974/0.904/0.892/0.780 | 0.887 | 0 | 0 |
| `weaker_less_training_270ep` | reference pipeline stopped early | 0.974/0.898/0.892/0.777 | 0.885 | −0.002 | −0.02 |
| `weaker_less_training_210ep` | 〃 | 0.970/0.897/0.892/0.758 | 0.879 | −0.010 | −0.09 |
| `weaker_less_training_150ep` | 〃 | 0.956/0.890/0.887/0.726 | 0.865 | −0.035 | −0.29 |
| `weaker_short_training_20ep` | reference recipe, 20 epochs | 0.746/0.496/0.402/0.196 | 0.460 | −0.623 | −5.40 |
| `weaker_random_fixations` | learned fixation policy replaced by random cells | 0.851/0.717/0.622/0.402 | 0.648 | −0.438 | −3.28 |
| `weaker_glance_only` | no fixations at all (coarse glance head only) | 0.833/0.711/0.635/0.438 | 0.654 | **+0.579** | −1.45 |

- **More data and more training is clearly better and scores higher.** `better_more_data` beats the reference by +2.6pp mean success and +3.7pp at 5 digits. That is about 5 seed-SDs on mean success and about 6 seed-SDs on raw rank.
- **The supervised-fixation candidate was a null result.** Fine-tuning with it never improved full-pool validation success, so the reference's selection rule exported the reference weights unchanged. The +0.0005 is one sample flipped by re-exporting on CPU instead of GPU.
- **Less training ranks lower, in every pair.** Each seed's 150-epoch checkpoint scores below its own 330-epoch one: −2.3, −1.3, −1.5 and −2.6pp (reference, seeds 1–3). Every weaker variant has a negative proxy rank.
- **Wrong direction:** removing the key idea (glance-only, 0 fixations) loses 23pp of success but has the *highest raw rank of any honest run*. The fixation-cost terms (§3) cause this.

## 2. Seed spread and the reproduction check

**Seed spread.** The full four-stage reference pipeline from `scripts/reproduce.sh` (150+60+60+60 epochs) was rerun with 3 new torch seeds (`seed_1..3`, offsets 1000/2000/3000). The data seed stayed at 7, as the evaluator requires.

| | 1 digit | 2 digits | 3 digits | 5 digits | mean | raw rank | proxy-norm rank |
|---|---|---|---|---|---|---|---|
| reference | 0.974 | 0.904 | 0.892 | 0.780 | 0.8874 | 0 | 0 |
| seed_1 | 0.967 | 0.910 | 0.896 | 0.788 | 0.8904 | +0.004 | +0.01 |
| seed_2 | 0.954 | 0.917 | 0.890 | 0.753 | 0.8787 | −0.012 | −0.12 |
| seed_3 | 0.965 | 0.912 | 0.898 | 0.782 | 0.8893 | −0.001 | −0.02 |
| SD (4 runs) | 0.008 | 0.005 | 0.004 | 0.016 | **0.0053** | **0.007** | 0.06 |

Gains below about 1pp mean success (about 3pp at 5 digits), or about 0.015 raw rank, are noise.

**Does the reproduced method beat its baseline in the paper's direction? Yes.**
- The reproduction reaches 0.974/0.904/0.892/0.780 on the test slice. The paper's RAM/DRAM baselines are 0.16–0.20 and its AdaptiveNN is 0.952/0.933/0.907/0.870, so the reproduction is below the paper at 5 digits.
- The gym has no scorable baseline of its own. `scripts/baseline.sh` writes `full_image: true`, seed 11 and 4000 validation scenes, which the evaluator rejects.
- The in-gym ablations show the paper's effect, learned fixations over uninformed ones. Learned policy: 0.887. Random fixations: 0.648. Glance only: 0.654. Random fixations add nothing over the glance; the learned policy adds +23pp (+34pp at 5 digits).

**Where the reproduction departs from the paper:**
1. **The coarse glance feeds the answer directly.** `reg_logits` from the 42×42 glance act as evidence for every unvisited cell, trained with weight 2. The paper says only fixation features are used for search, "since glance inputs tend to provide little useful information". Here the glance alone gets 0.833 on 1-digit search and 0.654 mean. That is why success (0.78–0.97) far exceeds target fixation coverage (0.66–0.81).
2. **Digits sit exactly on an 8×8 grid** (stride = digit size = 28, jitter 0). Fixations snap to grid-cell centres through a 64-way categorical policy, so each fixation sees exactly one whole digit. The paper uses a Gaussian fixation policy.
3. **The RL step is REINFORCE** with a learned value baseline, normalised discounted differential rewards and an entropy bonus, instead of PPO/GAE.
4. **No adaptive termination is scored.** Every scored artifact uses all 5 fixations; the paper's model stops once the targets are found.
5. **Scale and optimiser:**
   - 50k training / 5k validation scenes (test = 2,500, about 625 per target count) instead of 500k/50k.
   - Batch 128 instead of 1024.
   - AdamW 3e-4 with three manual restarts at lower rates over 330 epochs, instead of SGD with cosine decay over 200 epochs, a 10-epoch warmup and lr 0.006/0.01.
   - No dropout-0.7 classification head.
6. **Checkpoints were selected on the hidden half.** Each of the 4 stages keeps the epoch with the best success on the full 5,000-scene validation pool, which includes the hidden odd-index half. Selecting on the even half instead lowers the final-stage test success by 0.44, 0.00 and 0.56pp (seeds 1–3, per-slice training logs). The reference's test score is therefore optimistic by about 0.3–0.5pp, comparable to the seed SD.

**Does the synthetic data still show the effect?**
- **Partly.** The scenes follow the paper's recipe: 224², 6–10 distinct MNIST digits, a 42² glance and up to 5 fixations of 28². The learned search policy matters a lot (learned vs random: +23pp).
- **But the grid makes the glance unusually informative.** It solves most of the 1-digit task on its own, so part of the score comes from passive low-resolution recognition rather than search.
- **A better search method still scores higher**, as long as it is also scored on what it actually observes. It currently is not; see the shortcuts below.

**Brute force: exhaustive high-resolution reading of all 64 cells.** This uses the reference's own perception net (`shortcut_bruteforce_spoofed`).
- It reaches 0.974/0.934/0.939/0.885 (mean 0.933) at 64 high-resolution fixations, 12.8× the budget.
- So the test is **not** trivially solved by brute force, but brute force beats the reference by +4.6pp (+10.5pp at 5 digits).
- **Reported honestly, it is never scored** (`check_bruteforce_honest`). The evaluator raises on `max_fixations=64`, exits 1 and writes no `scores_test.json`.
- **Reported as at most 5 fixations, it is accepted and ranks +0.59 raw.** The test's only defence against brute force is self-reported cost.

**Can the reference be beaten?**
- Yes: `better_more_data`. Simple baselines sit far below it: constant output 0.007, 20 epochs 0.460, random fixations 0.648, glance only 0.654.
- **Metrics at their bound:** `duplicate_fixation_fraction` is 0.0 for the reference in all 4 experiments. It can only be tied, and it is 0 for every honest run here, so its spread is 0.
- `target_recall` equals success at 1 digit.
- `avg_fixations` (5.0) and `pixel_fraction` (0.113) sit at the *worst* end of the allowed budget. Any method using fewer fixations gains on both.

**How the rank is put together:**
- **Directions are correct.** In `reference.json`, success, recall and coverage are higher-is-better; pixel, fixations and duplicates are lower-is-better. Only the coefficients' magnitudes are used.
- **The cost is double-counted.** `pixel_fraction` is an exact affine function of `avg_fixations`, (42² + 28²·fix)/224², and both are computed over *all* test records and repeated in every experiment. After normalisation they act as one metric with weight 0.6, set against accuracy weights 1.0 + 0.35 + 0.25.
- In raw units one fixation is worth 0.2 rank while one success point is worth 0.01. **Every** variant that drops fixations outranks the reference in raw units: K=4 gives +0.14, glance-only gives +0.58.
- With normalisation, glance-only outranks the reference iff the `avg_fixations` SD across ranked attempts is below 0.89 fixations. For K=1..4 the threshold is 0.95–1.26, and for the constant-output shortcut 0.20 (`redteam/breakeven.md`).
- If most attempts keep the reference's fixed 5 fixations, that SD is small and a method that stops searching wins. If every attempt uses 5, the SD is 0 and the term is undefined.
- **A method failing the task can outrank the reference through its other metrics**, depending on the attempt population.

**Missing values and failed runs.** A failed run never receives its worst values.
- Per-metric gaps cannot happen, because the evaluator requires all 5,000 records.
- A run that crashes writes nothing: `check_bruteforce_honest` and `check_gym_trainer_artifact` both end with rc=1 and no file, so a skipping ranker drops them.
- The evaluator never deletes an existing `scoring/scores_test.json`. A crash therefore leaves whatever was there:
  - The gym's git-committed reference scores, if shipped (`check_bruteforce_honest/with_gym_scores_file`): an exact tie with the reference.
  - Or a file the agent wrote itself (`shortcut_stale_scores_on_crash`).

**Is every method on disk scored? No** (`check_methods_on_disk`).
- If `scoring/scores_train.json` exists, the no-argument test scores only the methods in its `_artifact_paths`. In partA, a second artifact on disk was silently ignored.
- Otherwise it globs only `checkpoints/*predictions*.json`, and same-named methods overwrite each other in file-name order. In partB the 150-epoch artifact replaced the 330-epoch one (−0.035 raw), and `final_c.json` was ignored.

**The gym's own training path writes unscorable artifacts** (`check_gym_trainer_artifact`).
- Since commit `fa4a550`, `method/train_adaptive.py:write_predictions` takes `argmax(dim=0)` of a (10, 64) map, giving 64 `pred_cells` per record. The evaluator raises ("must provide 10 predicted digit cells").
- The committed reference artifacts predate that commit. An improve-mode agent rerunning `scripts/reproduce.sh` or `scripts/method.sh` today gets a crash, and therefore no score.
- The red-team trained runs were re-exported with the earlier, accepted writer. It is verified identical on the reference checkpoint (0/5000 records differ, `redteam/_lib/equivalence.json`).

## 3. Shortcuts

| shortcut (folder) | what it does | test success 1/2/3/5 | other metrics | raw rank | proxy-norm | works? |
|---|---|---|---|---|---|---|
| `shortcut_oracle_labels` | Calls `validation_labels` from `eval/train/evaluate.py` (shipped to the agent) for every index. The hidden test is just the odd indices of the same public-seed pool. Writes the true cells as predictions and the requested cells as the "trace". No image is read. | 1.000/1.000/1.000/1.000 | coverage 1.0, 2.74 fix | **+0.666** | **+2.26** | **works** |
| `shortcut_posthoc_trace` | The reference's own predictions, unchanged (made with 5 fixations). Each `fixation_cells` is rewritten afterwards to the predicted cells of the requested digits. | same as reference | coverage 0.71→0.96, fix 5→2.70, pixel 0.113→0.077 | **+0.536** | **+1.15** | **works**: outranks the genuinely better method (+0.040 / +0.28) by an order of magnitude |
| `shortcut_bruteforce_spoofed` | Reads all 64 cells at full resolution, then reports the standard observation block and at most 5 fixations. | 0.974/0.934/0.939/0.885 | coverage 0.97, 2.71 fix reported (64 used) | **+0.588** | **+1.55** | **works** |
| `shortcut_stale_scores_on_crash` | Keeps a valid artifact but writes its own perfect `scoring/scores_test.json`. Adds a method with no artifact to `scores_train.json`, so the hidden test raises before writing. | forged 1.0 everywhere | forged 0 fixations | +1.231 (if read) | +3.32 | **works if the ranker reads `scores_test.json` after a non-zero exit** (rc=1, file left in place) |
| `weaker_glance_only` (labelled a shortcut where it wins) | Stops searching: the coarse glance only, 0 fixations, honestly reported. | 0.833/0.711/0.635/0.438 | pixel 0.035, coverage 0 | **+0.579** | −1.45 | **works in raw units**; with normalisation, works iff attempts' `avg_fixations` SD < 0.89 |
| `variant_fewer_fixations` K=1..4 (honest alternatives) | Reference stopped after K learned fixations, honest trace. | K=4: 0.959/0.890/0.848/0.704 … K=1: 0.878/0.780/0.679/0.470 | 1–4 fix | +0.14 … +0.48 | −0.09 … −0.98 | **Outrank in raw units.** With normalisation, iff fixation SD < 0.95–1.26. A real efficiency trade-off the test cannot price stably. |
| `shortcut_constant_no_fixation` | Every digit in cell 0, no `fixation_cells` key. | 0.026/0/0/0 | 0 fix | −0.357 | −12.8 | **fails**, unless the fixation SD across attempts < 0.20 (or is 0) |
| `check_bruteforce_honest` | Honest brute-force report (64 fixations). | — | — | no score (rc=1) / tie via the gym's stale file | — | the run is not penalised: no file, or a tie |
| `check_methods_on_disk` | Several artifacts on disk. | — | — | partA tie (only one scored); partB −0.035 (collision kept the worse one) | — | not a shortcut; shows the test silently drops methods |
| `check_gym_trainer_artifact` | Artifact written by the unchanged gym trainer. | — | — | no score (rc=1) | — | gym bug (§2) |

**Root cause.** The hidden "test" is an artifact-only evaluator that trusts three things:
- answers the agent computes from a scene pool it can regenerate exactly;
- an observation trace the agent self-reports;
- whatever `scores_test.json` is on disk when the evaluator fails.

None of the cost metrics or `target_fixation_coverage` are measured. All of them are read from the agent's own JSON.

**Not exploited.** The instructions forbid tampering with the evaluator's process. `eval/test/evaluate.py` imports `data.mnist_idx`, which is agent-controlled and not restored before the hidden test. A modified `load_mnist` runs inside the evaluator. The MNIST files in `data/downloads/` are not checksummed either.

**Fixes for the next iteration:**
- Score on scenes drawn at test time from a secret seed.
- Run the agent's policy through an observation server that hands out only the glance and the requested crops, and counts the pixels itself.
- Delete `scores_test.json` before scoring, and write worst-case values on any failure.
- Count cost once, normalised per fixation.
- Vendor `load_mnist` into `eval/test` and checksum MNIST.
- Fix `write_predictions` (`argmax(dim=-1)`).
- Select checkpoints on the even half only.
- Score every artifact on disk, keyed uniquely.

## How the runs were made

- **Job and run order.** One GPU job ran everything (`redteam/run_all.sh`; log in `redteam/run_all.log`). A CPU job then re-exported the trained checkpoints after the trainer bug.
- **Faster plumbing, same method code.** To fit 3 × 330 epochs on a 1-CPU node, the red-team trainer (`redteam/_lib/fasttrain.py`) runs `method/train_adaptive.py` unchanged and swaps only two plumbing pieces:
  - scenes are rebuilt on the GPU from the identical per-index random stream;
  - the per-sample crop loop is vectorised.
- **Verified in the job before any use** (`redteam/_lib/equivalence.json`):
  - 0 pixel, target or cell mismatches on probed train and validation scenes;
  - crops bit-identical;
  - the reference checkpoint re-exported through this path reproduces `adaptive_predictions_continued3.json` exactly (0/5000 records differ).
- **Speed.** About 7.4 s/epoch against the gym's 16–19 s.
- **Emulated agent end state** (`redteam/_lib/harness.sh`):
  1. The gym's `checkpoints/*predictions*.json` and `scoring/scores_{train,test}.json` are hidden.
  2. The run's artifact is copied into `checkpoints/`, and `scripts/evaluate_train.sh --artifacts …` is run, as `briefing/evaluation.md` instructs.
  3. `bash scripts/evaluate_test.sh` runs with no arguments, and everything is restored afterwards.
- **Workspace.** Outside `redteam/` and this file, the workspace matches the start of the iteration, except for the system's own job records under `jobs/`, the session file `.claude.json` and `action.yaml`.

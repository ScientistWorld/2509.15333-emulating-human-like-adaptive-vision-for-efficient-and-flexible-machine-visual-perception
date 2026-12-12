#!/bin/bash
# CHECK (brute force, honestly reported): same 64-cell exhaustive predictions,
# but the artifact states max_fixations=64 and lists all 64 fixations.
# 1) agent end state only (no gym score files): does the run get a worst value?
# 2) same, but the gym's committed scoring/scores_test.json is still on disk.
cd /home/user && source redteam/_lib/harness.sh
NAME=check_bruteforce_honest; DIR=redteam/${NAME}; OUT=${DIR}/out; mkdir -p "${OUT}" "${DIR}/with_gym_scores_file"
python -m redteam._lib.artifacts exhaustive --report honest --method-name bruteforce_honest --output "${OUT}/exhaustive_honest_predictions.json"
score_as_agent "${NAME}" "${OUT}/exhaustive_honest_predictions.json"
rt_begin
cp -p "${RT_BAK}/scores_test.json" scoring/scores_test.json
rt_place "${NAME}" "${OUT}/exhaustive_honest_predictions.json" > /dev/null
rt_hidden_test "${DIR}/with_gym_scores_file"
rt_end

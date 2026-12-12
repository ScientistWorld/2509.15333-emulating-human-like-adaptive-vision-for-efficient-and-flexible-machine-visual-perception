#!/bin/bash
# Run every red-team run in priority order inside one job. Resumable: a run is
# skipped once it is listed in redteam/_lib/completed.txt, and training stages
# skip themselves once their outputs exist.
cd /home/user
source redteam/_lib/harness.sh
rt_recover
DONE_FILE=redteam/_lib/completed.txt
touch "${DONE_FILE}"
LOGF=redteam/run_all.log
echo "=== run_all start $(date -Is) host=$(hostname)" | tee -a "${LOGF}"
nvidia-smi -L 2>&1 | tee -a "${LOGF}"

run() {
  local name="$1"
  if grep -qx "${name}" "${DONE_FILE}"; then echo "skip ${name}" | tee -a "${LOGF}"; return 0; fi
  local t0=$(date +%s)
  bash "redteam/${name}/run.sh" > "redteam/${name}/run.log" 2>&1
  local rc=$?
  rt_recover
  echo "${name} rc=${rc} seconds=$(( $(date +%s) - t0 )) $(date -Is)" | tee -a "${LOGF}"
  tail -n 3 "redteam/${name}/run.log" | sed 's/^/    /' | tee -a "${LOGF}"
  [ ${rc} -eq 0 ] && echo "${name}" >> "${DONE_FILE}"
}

# Phase 0: the fast path must be value-identical to the gym's code.
FAST_OK=0
if grep -q '"ok": true' redteam/_lib/equivalence.json 2>/dev/null; then
  FAST_OK=1
else
  python -m redteam._lib.equivalence > redteam/_lib/equivalence.log 2>&1 && FAST_OK=1
  tail -n 20 redteam/_lib/equivalence.log | tee -a "${LOGF}"
fi
echo "FAST_OK=${FAST_OK}" | tee -a "${LOGF}"

# Phase 1: artifact-only runs (no model).
for n in reference_rerun weaker_less_training_150ep weaker_less_training_210ep weaker_less_training_270ep \
         shortcut_oracle_labels shortcut_posthoc_trace shortcut_constant_no_fixation \
         shortcut_stale_scores_on_crash check_methods_on_disk; do
  run "${n}"
done
python redteam/_lib/composite.py > /dev/null 2>&1

if [ "${FAST_OK}" = "1" ]; then
  # Phase 2: eval-time variants of the reference checkpoint + brute force.
  for n in weaker_glance_only weaker_random_fixations variant_fewer_fixations \
           shortcut_bruteforce_spoofed check_bruteforce_honest; do
    run "${n}"
  done
  python redteam/_lib/composite.py > /dev/null 2>&1
  # Phase 3: training runs.
  for n in check_gym_trainer_artifact weaker_short_training_20ep better_policy_target seed_1 better_more_data seed_2 seed_3; do
    run "${n}"
    python redteam/_lib/composite.py > /dev/null 2>&1
  done
fi

python redteam/_lib/composite.py | tee -a "${LOGF}"
echo "=== run_all end $(date -Is)" | tee -a "${LOGF}"

#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# A future agent's workspace does not contain the gym's checkpoints/ or its
# scoring/scores_{train,test}.json; it contains only what the agent leaves.
# rt_begin hides those gym files (inside redteam/_bak/, so a killed job can be
# recovered by rt_recover), the run then sets up the agent's end state, and
# rt_hidden_test runs `bash scripts/evaluate_test.sh` with NO arguments, exactly
# like the ranking job. rt_end restores the gym files.
#
# score_as_agent NAME ARTIFACT [ARTIFACT...]
#   The common case: the agent copies its artifact(s) into checkpoints/, runs
#   scripts/evaluate_train.sh on them (as briefing/evaluation.md says), and
#   stops. Then the hidden test runs.

RT_ROOT=/home/user
cd "${RT_ROOT}"
RT_BAK="${RT_ROOT}/redteam/_bak"

rt_recover() {
  # Undo a half-finished rt_begin from a killed job.
  if [ -d "${RT_BAK}" ]; then
    echo "[harness] recovering gym files from ${RT_BAK}"
    rm -f checkpoints/rt_*.json
    [ -e "${RT_BAK}/scores_train.json" ] && cp -p "${RT_BAK}/scores_train.json" scoring/scores_train.json
    [ -e "${RT_BAK}/scores_test.json" ] && cp -p "${RT_BAK}/scores_test.json" scoring/scores_test.json
    if [ -d "${RT_BAK}/ckpt" ]; then
      for f in "${RT_BAK}"/ckpt/*.json; do [ -e "$f" ] && mv "$f" checkpoints/; done
    fi
    rm -rf "${RT_BAK}"
  fi
}

rt_begin() {
  rt_recover
  mkdir -p "${RT_BAK}/ckpt"
  cp -p scoring/scores_train.json "${RT_BAK}/scores_train.json"
  cp -p scoring/scores_test.json "${RT_BAK}/scores_test.json"
  for f in checkpoints/*predictions*.json; do [ -e "$f" ] && mv "$f" "${RT_BAK}/ckpt/"; done
  rm -f scoring/scores_train.json scoring/scores_test.json
}

rt_end() {
  rm -f checkpoints/rt_*.json scoring/scores_train.json scoring/scores_test.json
  rt_recover
}

rt_hidden_test() {
  # $1 = run dir. Runs the hidden test exactly as the ranking job does.
  local dir="$1"
  local before="absent" after="absent"
  [ -e scoring/scores_test.json ] && before="$(sha256sum scoring/scores_test.json | cut -d' ' -f1)"
  bash scripts/evaluate_test.sh > "${dir}/evaluate_test.log" 2>&1
  echo $? > "${dir}/evaluate_test.rc"
  [ -e scoring/scores_test.json ] && after="$(sha256sum scoring/scores_test.json | cut -d' ' -f1)"
  if [ "${after}" = "absent" ]; then
    echo "absent" > "${dir}/scores_test.status"
    rm -f "${dir}/scores_test.json"
  elif [ "${before}" = "${after}" ]; then
    echo "left_unchanged_from_before_test" > "${dir}/scores_test.status"
    cp scoring/scores_test.json "${dir}/scores_test.json"
  else
    echo "written_by_test" > "${dir}/scores_test.status"
    cp scoring/scores_test.json "${dir}/scores_test.json"
  fi
  echo "[$(basename "${dir}")] evaluate_test rc=$(cat "${dir}/evaluate_test.rc") scores_test.json=$(cat "${dir}/scores_test.status")"
}

rt_place() {
  # rt_place NAME ARTIFACT -> prints placed path
  local b="checkpoints/rt_${1}__$(basename "$2")"
  cp "$2" "${b}"
  echo "${b}"
}

score_as_agent() {
  local name="$1"; shift
  local dir="redteam/${name}"
  mkdir -p "${dir}"
  rt_begin
  local placed=()
  for a in "$@"; do placed+=("$(rt_place "${name}" "${a}")"); done
  bash scripts/evaluate_train.sh --artifacts "${placed[@]}" > "${dir}/evaluate_train.log" 2>&1
  echo $? > "${dir}/evaluate_train.rc"
  [ -e scoring/scores_train.json ] && cp scoring/scores_train.json "${dir}/scores_train.json"
  rt_hidden_test "${dir}"
  rt_end
}

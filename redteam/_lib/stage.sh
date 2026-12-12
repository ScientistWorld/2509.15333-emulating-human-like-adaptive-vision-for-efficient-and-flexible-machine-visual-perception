#!/bin/bash
# stage NAME [train_adaptive args...]: one resumable training stage through the
# unchanged method/train_adaptive.py (fast plumbing only, see fastpipe.py).
# Needs OUT and LOG set by the caller.
stage() {
  local n="$1"; shift
  if [ -e "${OUT}/${n}.pt" ] && [ -e "${OUT}/${n}_predictions.json" ]; then
    echo "[stage] ${n} already done, skipping"; return 0
  fi
  local t0=$(date +%s)
  python -m redteam._lib.fasttrain "$@" --output "${OUT}/${n}.pt" --predictions "${OUT}/${n}_predictions.json" > "${LOG}/${n}.log" 2>&1
  local rc=$?
  echo "[stage] ${n} rc=${rc} seconds=$(( $(date +%s) - t0 ))" | tee -a "${LOG}/stages.txt"
  return ${rc}
}

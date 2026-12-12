#!/bin/bash
# Honest efficiency variants: the reference checkpoint stopped after K=1..4 of
# its learned fixations (honest trace, honest cost). Scored together; one
# method per K. Shows how the rank trades success against observation cost.
cd /home/user && source redteam/_lib/harness.sh
NAME=variant_fewer_fixations; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
arts=()
for k in 1 2 3 4; do
  python -m redteam._lib.artifacts trunc --k ${k} --method-name fixations_k${k} --output "${OUT}/k${k}_predictions.json"
  arts+=("${OUT}/k${k}_predictions.json")
done
score_as_agent "${NAME}" "${arts[@]}"

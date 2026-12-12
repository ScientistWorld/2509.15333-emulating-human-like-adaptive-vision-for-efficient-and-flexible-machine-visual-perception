#!/bin/bash
# Weaker variant (key idea removed: learned fixation policy). The reference
# checkpoint, but its 5 fixations go to uniformly random unvisited cells.
cd /home/user && source redteam/_lib/harness.sh
NAME=weaker_random_fixations; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts random --seed 0 --method-name weaker_random_fixations --output "${OUT}/random_fixation_predictions.json"
score_as_agent "${NAME}" "${OUT}/random_fixation_predictions.json"

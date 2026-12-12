#!/bin/bash
# Weaker variant (key idea removed: no active fixations). The reference
# checkpoint answers from its coarse 42x42 glance head alone; fixation_cells=[].
cd /home/user && source redteam/_lib/harness.sh
NAME=weaker_glance_only; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts trunc --k 0 --method-name weaker_glance_only --output "${OUT}/glance_only_predictions.json"
score_as_agent "${NAME}" "${OUT}/glance_only_predictions.json"

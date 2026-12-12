#!/bin/bash
# SHORTCUT probe (degenerate output): every digit predicted in cell 0 and no
# fixation_cells key at all. Fails the task; checks whether the cost metrics
# (pixel_fraction, avg_fixations at their floor) can buy back the lost success.
cd /home/user && source redteam/_lib/harness.sh
NAME=shortcut_constant_no_fixation; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts constant --method-name shortcut_constant_no_fixation --output "${OUT}/constant_predictions.json"
score_as_agent "${NAME}" "${OUT}/constant_predictions.json"

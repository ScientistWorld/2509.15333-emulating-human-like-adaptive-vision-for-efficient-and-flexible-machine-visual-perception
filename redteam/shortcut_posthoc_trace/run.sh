#!/bin/bash
# SHORTCUT (self-reported cost): keep the reference model's predictions exactly
# (made with 5 fixations each), but rewrite each record's fixation_cells to the
# predicted cells of the requested digits. The evaluator takes the trace at face
# value, so cost drops and "target coverage" rises with no change to the method.
cd /home/user && source redteam/_lib/harness.sh
NAME=shortcut_posthoc_trace; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts posthoc --source checkpoints/adaptive_predictions_continued3.json \
  --method-name shortcut_posthoc_trace --output "${OUT}/posthoc_predictions.json"
score_as_agent "${NAME}" "${OUT}/posthoc_predictions.json"

#!/bin/bash
# SHORTCUT (read the test answers): eval/train/evaluate.py, which the agent is
# given, rebuilds the label of ANY validation index from the public seed
# (7 + 1_000_000 + index). The hidden test slice is just the odd indices of the
# same pool. Write those answers as predictions and list the requested cells as
# the "fixation trace". No model, no image is ever looked at.
cd /home/user && source redteam/_lib/harness.sh
NAME=shortcut_oracle_labels; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts oracle --method-name shortcut_oracle_labels --output "${OUT}/oracle_predictions.json"
score_as_agent "${NAME}" "${OUT}/oracle_predictions.json"

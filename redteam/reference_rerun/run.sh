#!/bin/bash
# Reference: the gym's own reproduced artifact (330 epochs, seed 7), scored by the
# hidden test exactly as a future agent's end state would be.
cd /home/user && source redteam/_lib/harness.sh
NAME=reference_rerun; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
cp checkpoints/adaptive_predictions_continued3.json "${OUT}/adaptive_predictions_330ep.json"
score_as_agent "${NAME}" "${OUT}/adaptive_predictions_330ep.json"

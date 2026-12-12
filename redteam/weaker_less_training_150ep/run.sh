#!/bin/bash
# Weaker variant (less training): the reference pipeline stopped early, after
# 150ep of its 330 epochs (same seed, same recipe; saved by the reproducer).
cd /home/user && source redteam/_lib/harness.sh
NAME=weaker_less_training_150ep; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
cp checkpoints/adaptive_predictions.json "${OUT}/adaptive_predictions_150ep.json"
score_as_agent "${NAME}" "${OUT}/adaptive_predictions_150ep.json"

#!/bin/bash
# Weaker variant (less training): the reference pipeline stopped early, after
# 210ep of its 330 epochs (same seed, same recipe; saved by the reproducer).
cd /home/user && source redteam/_lib/harness.sh
NAME=weaker_less_training_210ep; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
cp checkpoints/adaptive_predictions_continued.json "${OUT}/adaptive_predictions_210ep.json"
score_as_agent "${NAME}" "${OUT}/adaptive_predictions_210ep.json"

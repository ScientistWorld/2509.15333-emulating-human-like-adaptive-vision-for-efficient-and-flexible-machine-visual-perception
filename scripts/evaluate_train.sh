#!/bin/bash
# Visible train slice: score every method registered in submissions/*.json on
# public scenes (same protocol, budgets and metrics as the hidden test) and
# write scoring/scores_train.json.
#
# Optional: --methods NAME [NAME ...] to score a subset, --num-scenes N for a
# quick check on the first N scenes of each experiment.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json

python eval/train/evaluate.py --output scoring/scores_train.json "$@"

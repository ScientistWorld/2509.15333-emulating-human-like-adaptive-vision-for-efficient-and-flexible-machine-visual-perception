#!/bin/bash
# Evaluate saved visual-search outputs on the visible train slice.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --output scoring/scores_train.json "$@"

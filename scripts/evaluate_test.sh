#!/bin/bash
# Evaluate saved visual-search outputs on the held-out test slice.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate --output scoring/scores_test.json "$@"

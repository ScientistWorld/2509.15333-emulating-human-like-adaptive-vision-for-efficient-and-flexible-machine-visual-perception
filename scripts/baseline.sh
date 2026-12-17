#!/bin/bash
# Score the in-gym baselines on the visible slice.
#
# The paper's own baselines (RAM, DRAM: 16-20% success) are recorded in
# scoring/reference.json. The in-gym baselines are ablations of the reproduced
# model (they need scripts/method.sh to have run first):
#   glance_only       answer from the coarse glance, no fixations
#   random_fixations  random fixation cells instead of the learned policy
#   no_adaptive_stop  same number of fixations for every scene under a fixed budget
#   count_rule        fixations allotted by the number of requested digits only
#
# Usage:
#   bash scripts/baseline.sh                 # all baselines
#   bash scripts/baseline.sh glance_only     # one baseline

set -e

cd /home/user

if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --submissions-dir baseline/submissions \
    --output baseline/scores_train.json --methods "$@"
else
  python eval/train/evaluate.py --submissions-dir baseline/submissions \
    --output baseline/scores_train.json
fi

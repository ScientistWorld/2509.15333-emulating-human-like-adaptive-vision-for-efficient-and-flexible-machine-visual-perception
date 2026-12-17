#!/bin/bash
# Reproduce the gym's reference end to end (inside the compute container,
# after scripts/download.sh on a networked node):
#   1. train AdaptiveNN and solve its termination thresholds (scripts/method.sh),
#   2. score the in-gym baselines on the visible slice (scripts/baseline.sh),
#   3. score the registered submissions on the visible slice and the hidden test.

set -e

cd /home/user

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare

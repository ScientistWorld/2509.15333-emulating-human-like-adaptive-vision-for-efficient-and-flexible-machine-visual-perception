#!/bin/bash
# Standard evaluation entry point: scores every method registered in
# submissions/*.json on the visible slice (eval/train) and writes
# scoring/scores.json. Uses only code in eval/; it does not import method/.
#
# A method registers itself with submissions/<name>.json:
#   {"command": ["python", "-m", "my_method.policy", "--checkpoint", "checkpoints/x.pt"]}
# and talks to the evaluator through data/search_client.py.
#
# Usage:
#   bash scripts/evaluate.sh                      # all registered methods
#   bash scripts/evaluate.sh --methods adaptive_nn

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py --output scoring/scores.json "$@"

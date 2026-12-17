#!/bin/bash
# Final verification job: score the reproduced fixed-budget visual-search artifact.

set -e

cd /home/user

artifact="${1:-checkpoints/adaptive_predictions_continued3.json}"

if [ ! -e "${artifact}" ]; then
  echo "Missing ${artifact}. Run scripts/reproduce.sh first, or pass an artifact path." >&2
  exit 1
fi

bash scripts/evaluate.sh --artifacts "${artifact}"
bash scripts/evaluate_train.sh --artifacts "${artifact}"
bash scripts/evaluate_test.sh --artifacts "${artifact}"
python validate.py --compare

#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python -m method.train_adaptive \
  --resume checkpoints/adaptive_visual_search.pt \
  --epochs 60 \
  --train-samples 50000 \
  --val-samples 5000 \
  --batch-size 128 \
  --lr 1e-4 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search_continued.pt \
  --predictions checkpoints/adaptive_predictions_continued.json

bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions_continued.json
python validate.py --compare

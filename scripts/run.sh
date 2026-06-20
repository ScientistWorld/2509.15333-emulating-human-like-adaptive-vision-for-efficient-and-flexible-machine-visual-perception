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
  --eval-only \
  --resume checkpoints/adaptive_visual_search.pt \
  --epochs 1 \
  --train-samples 1 \
  --val-samples 5000 \
  --batch-size 128 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search.pt \
  --predictions checkpoints/adaptive_predictions.json

bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json
python validate.py --compare

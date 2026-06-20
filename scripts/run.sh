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
  --epochs 5 \
  --train-samples 10000 \
  --val-samples 2000 \
  --batch-size 96 \
  --output checkpoints/adaptive_visual_search.pt \
  --predictions checkpoints/adaptive_predictions.json

bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions.json
